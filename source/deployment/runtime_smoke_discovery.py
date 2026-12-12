"""Runtime discovery, plan construction, fixture export, and BSP inspection."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import uuid
from typing import Iterable, Sequence

import numpy as np

from core import (
    Base,
    Faction,
    GridSampling,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteType,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
)

from ..compiler import resolve_vbsp_launcher
from ..empires_starter import EmpiresStarterProfile, build_empires_starter_document
from ..export import SourceExportSettings, build_vmf_document, write_vmf_file
from .map_deploy import assert_not_original_server, original_server_root
from .runtime_smoke_models import (
    BSPInspection,
    PROJECT_ROOT,
    REQUIRED_ENTITY_COUNTS,
    RuntimeDiagnostic,
    RuntimePlan,
    RuntimeResolution,
    VARIABLE_RESOURCE_COUNTS,
    _SAFE_NAME,
)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_kind(path: Path) -> str:
    try:
        header = path.read_bytes()[:4]
    except OSError:
        return "missing"
    if header.startswith(b"MZ"):
        return "windows"
    if header.startswith(b"\x7fELF") or header.startswith(b"\xcf\xfa\xed\xfe") or header.startswith(b"\xfe\xed\xfa\xcf"):
        return "native"
    if header.startswith(b"#!"):
        return "native-script"
    return "unknown"


def _is_elf32(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return stream.read(5) == b"\x7fELF\x01"
    except OSError:
        return False


def _executable(path: Path | None) -> bool:
    return bool(path and path.is_file() and os.access(path, os.X_OK))


def _launcher_available(executable: str) -> bool:
    if not executable:
        return False
    if os.path.isabs(executable) or os.sep in executable or (os.altsep and os.altsep in executable):
        return _executable(Path(executable))
    return shutil.which(executable) is not None


def _steam_library_roots() -> tuple[Path, ...]:
    """Return bounded, local Steam roots without traversing arbitrary disks."""

    home = Path.home()
    roots = [
        Path(value).expanduser()
        for key in ("TERRAIN_STEAM_ROOT", "STEAM_ROOT")
        if (value := os.environ.get(key))
    ]
    roots.extend(
        (
            home / ".steam/steam",
            home / ".local/share/Steam",
            home / "SteamLibrary",
        )
    )
    library_files = tuple(root / "steamapps/libraryfolders.vdf" for root in roots)
    for library_file in library_files:
        try:
            text = library_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in re.finditer(r'"path"\s+"([^"]+)"', text, re.IGNORECASE):
            roots.append(Path(match.group(1).replace("\\\\", "/")))
    return tuple(dict.fromkeys(root.expanduser() for root in roots))


def _is_original_server_path(path: Path) -> bool:
    try:
        assert_not_original_server(path)
    except ValueError:
        return True
    return False


def _original_server_diagnostic() -> RuntimeDiagnostic:
    return RuntimeDiagnostic(
        "original_server_forbidden",
        "the original read-only server is never used implicitly; pass an explicit isolated --server and --game",
    )


def _official_package_roots() -> tuple[Path, ...]:
    values: list[Path] = []
    for key in ("TERRAIN_EMPIRES_SERVER_ROOT", "TERRAIN_EMPIRES_ROOT"):
        if os.environ.get(key):
            value = Path(os.environ[key]).expanduser()
            values.append(value if value.name.casefold() != "empires" else value.parent)
    for root in _steam_library_roots():
        values.extend(
            (
                root / "steamapps/common/Empires Dedicated Server",
                root / "steamapps/common/empires dedicated server",
            )
        )
    return tuple(dict.fromkeys(value for value in values if value.is_dir() and not _is_original_server_path(value)))


def _official_game_paths() -> tuple[Path, ...]:
    return tuple(root / "empires" for root in _official_package_roots())


def _official_app_id(game: Path) -> str | None:
    for candidate in (game / "steam.inf", game / "steam_appid.txt"):
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        match = re.search(r"(?:ServerAppId|AppId|SteamAppId)\s*[=: ]\s*(460040)\b", text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


@dataclass(frozen=True)
class _ServerSelection:
    server_path: Path
    vendor_launcher: tuple[str, ...] = ()
    steamclient_path: Path | None = None
    package_root: Path | None = None
    official_package: bool = False
    evidence: tuple[str, ...] = ()


def _inspect_official_server(server_path: Path, game_path: Path) -> tuple[_ServerSelection | None, RuntimeDiagnostic | None]:
    """Validate the AppID 460040 package without changing it."""

    candidate = server_path
    if candidate.name.casefold() == "srcds_run":
        candidate = candidate.parent / "srcds_linux"
    package_root = candidate.parent
    required = {
        "srcds_linux": candidate,
        "srcds_run": package_root / "srcds_run",
        "server_srv.so": package_root / "empires/bin/server_srv.so",
        "steam.inf": package_root / "empires/steam.inf",
        "steamclient.so": package_root / "steamclient.so",
    }
    missing = tuple(name for name, path in required.items() if not path.is_file())
    if missing:
        return None, RuntimeDiagnostic(
            "official_server_package_invalid",
            "AppID 460040 package markers are missing: " + ", ".join(missing),
        )
    if _file_kind(candidate) != "native" or not _is_elf32(candidate) or not _is_elf32(required["server_srv.so"]) or not _executable(required["srcds_run"]):
        return None, RuntimeDiagnostic("official_server_package_invalid", "AppID 460040 requires executable native srcds_linux and srcds_run")
    app_id = _official_app_id(game_path)
    package_game = package_root / "empires"
    if game_path.expanduser().resolve() != package_game.resolve():
        return None, RuntimeDiagnostic("official_game_mismatch", "official AppID 460040 runtime and game directory must come from the same package")
    if app_id != "460040":
        return None, RuntimeDiagnostic("official_app_id_missing", "official Empires server game directory does not identify ServerAppId 460040")
    if _file_kind(required["steamclient.so"]) != "native" or not _is_elf32(required["steamclient.so"]):
        return None, RuntimeDiagnostic("steamclient_invalid", "package-provided steamclient.so must be a native ELF32 library")
    return _ServerSelection(
        server_path=candidate,
        vendor_launcher=(os.fspath(required["srcds_run"]),),
        steamclient_path=required["steamclient.so"],
        package_root=package_root,
        official_package=True,
        evidence=(
            "official AppID 460040 package verified",
            "srcds_linux verified",
            "srcds_run vendor wrapper verified",
            "empires/bin/server_srv.so verified",
            "empires/steam.inf ServerAppId=460040 verified",
            "package steamclient.so verified",
        ),
    ), None


def _candidate_game_paths() -> tuple[Path, ...]:
    values: list[Path] = []
    for key in ("TERRAIN_EMPIRES_GAME", "TERRAIN_GAME"):
        if os.environ.get(key):
            values.append(Path(os.environ[key]))
    if os.environ.get("TERRAIN_EMPIRES_ROOT"):
        values.append(Path(os.environ["TERRAIN_EMPIRES_ROOT"]) / "empires")
    home = Path.home()
    values.extend(_official_game_paths())
    values.extend(
        (
            home / ".steam/steam/steamapps/common/Empires/empires",
            home / ".local/share/Steam/steamapps/common/Empires/empires",
            home / "SteamLibrary/steamapps/common/Empires/empires",
        )
    )
    media_root = Path("/run/media") / (os.environ.get("USER") or home.name)
    if media_root.is_dir():
        try:
            values.extend(media_root.glob("*/SteamLibrary/steamapps/common/Empires/empires"))
        except OSError:
            pass
    return tuple(dict.fromkeys(value.expanduser() for value in values))


def _resolve_game(explicit: Path | None) -> tuple[Path | None, RuntimeDiagnostic | None]:
    if explicit is not None:
        path = explicit.expanduser()
        if _is_original_server_path(path):
            return None, _original_server_diagnostic()
        if not path.is_dir():
            return None, RuntimeDiagnostic("game_directory_invalid", "configured game directory is missing")
        if not (path / "gameinfo.txt").is_file():
            return None, RuntimeDiagnostic("game_directory_invalid", "configured game directory lacks gameinfo.txt")
        maps = path / "maps"
        if not maps.is_dir():
            return None, RuntimeDiagnostic("maps_directory_invalid", "configured game directory lacks a maps directory")
        if maps.is_symlink():
            return None, RuntimeDiagnostic("unsafe_maps_directory", "refusing a symlink maps directory")
        return path, None
    for candidate in _candidate_game_paths():
        if candidate.is_dir() and (candidate / "gameinfo.txt").is_file() and (candidate / "maps").is_dir() and not (candidate / "maps").is_symlink():
            return candidate, None
    return None, RuntimeDiagnostic("game_directory_missing", "no Empires game directory with gameinfo.txt and maps/ was discovered")


def _resolve_compiler(game: Path, explicit: Path | None) -> tuple[Path | None, RuntimeDiagnostic | None]:
    if explicit is not None:
        path = explicit.expanduser()
        return (path, None) if path.is_file() else (None, RuntimeDiagnostic("compiler_missing", "configured VBSP executable is missing"))
    candidates = [
        Path(value) for key in ("TERRAIN_VBSP",) if (value := os.environ.get(key))
    ]
    candidates.extend((game.parent / "bin/vbsp.exe", game.parent / "bin/vbsp", game / "bin/vbsp.exe"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate, None
    return None, RuntimeDiagnostic("compiler_missing", "no VBSP executable was discovered")


def _resolve_server(game: Path, explicit: Path | None) -> tuple[_ServerSelection | None, RuntimeDiagnostic | None]:
    if explicit is not None:
        path = explicit.expanduser()
        if _is_original_server_path(path):
            return None, _original_server_diagnostic()
        if not path.is_file() or not os.access(path, os.X_OK):
            return None, RuntimeDiagnostic("runtime_executable_missing", "configured runtime executable is missing or not executable")
        if path.name.casefold() == "hl2.exe":
            return None, RuntimeDiagnostic("full_client_not_default", "full graphical client is never selected as the default smoke runtime")
        if path.name.casefold() in {"srcds_linux", "srcds_run"}:
            selection, error = _inspect_official_server(path, game)
            if error is not None:
                return None, error
            return selection, None
        return _ServerSelection(server_path=path, evidence=("explicit runtime path",)), None
    values: list[Path] = []
    for key in ("TERRAIN_EMPIRES_SERVER", "TERRAIN_RUNTIME_SERVER", "TERRAIN_RUNTIME"):
        if os.environ.get(key):
            values.append(Path(os.environ[key]))
    values.extend(root / "srcds_linux" for root in _official_package_roots())
    values.extend(
        (
            game / "srcds_linux",
            game.parent / "srcds_linux",
            game.parent.parent / "Source SDK Base 2013 Dedicated Server/srcds_linux",
        )
    )
    package_error: RuntimeDiagnostic | None = None
    for candidate in values:
        if _is_original_server_path(candidate):
            package_error = package_error or _original_server_diagnostic()
            continue
        if _executable(candidate):
            if candidate.name.casefold() == "srcds_linux":
                selection, error = _inspect_official_server(candidate, game)
                if selection is not None:
                    return selection, None
                package_error = error
                continue
            return _ServerSelection(server_path=candidate, evidence=("dedicated server preferred", "native dedicated server discovered")), None
    if package_error is None and original_server_root().is_dir():
        package_error = _original_server_diagnostic()
    return None, package_error or RuntimeDiagnostic("runtime_executable_missing", "no local dedicated server executable was discovered")


def discover_runtime(
    *,
    server: Path | None = None,
    game: Path | None = None,
    compiler: Path | None = None,
    launcher: Sequence[str] | None = None,
    host_platform: str | None = None,
) -> RuntimeResolution:
    """Discover runtime inputs read-only, honoring explicit paths first."""

    game_path, game_error = _resolve_game(game)
    if game_error is not None or game_path is None:
        return RuntimeResolution(available=False, diagnostic=game_error)
    compiler_path, compiler_error = _resolve_compiler(game_path, compiler)
    if compiler_error is not None or compiler_path is None:
        return RuntimeResolution(available=False, game_path=game_path, maps_path=game_path / "maps", diagnostic=compiler_error)
    selection, server_error = _resolve_server(game_path, server)
    if server_error is not None or selection is None:
        client = game_path.parent / "hl2.exe"
        return RuntimeResolution(
            available=False,
            game_path=game_path,
            maps_path=game_path / "maps",
            compiler_path=compiler_path,
            client_path=client if client.is_file() else None,
            diagnostic=server_error,
            evidence=(("full client discovered but not selected",) if client.is_file() else ()),
        )
    server_path = selection.server_path
    evidence = selection.evidence
    platform_name = host_platform or sys.platform
    if _file_kind(server_path) == "windows":
        if launcher and not _launcher_available(launcher[0]):
            return RuntimeResolution(
                available=False,
                server_path=server_path,
                game_path=game_path,
                maps_path=game_path / "maps",
                compiler_path=compiler_path,
                diagnostic=RuntimeDiagnostic("launcher_missing", f"configured runtime launcher was not found: {launcher[0]}"),
            )
        wine = launcher[0] if launcher else shutil.which("wine") or shutil.which("wine64")
        if not wine:
            return RuntimeResolution(
                available=False,
                game_path=game_path,
                maps_path=game_path / "maps",
                compiler_path=compiler_path,
                diagnostic=RuntimeDiagnostic("launcher_missing", "Windows runtime requires a verified Wine launcher"),
            )
        server_launcher = tuple(launcher or (wine,))
        server_mode = "wine"
    else:
        if launcher and not _launcher_available(launcher[0]):
            return RuntimeResolution(
                available=False,
                server_path=server_path,
                game_path=game_path,
                maps_path=game_path / "maps",
                compiler_path=compiler_path,
                diagnostic=RuntimeDiagnostic("launcher_missing", f"configured runtime launcher was not found: {launcher[0]}"),
            )
        server_launcher = tuple(launcher or ())
        server_mode = "official-native" if selection.official_package else "native" if not server_launcher else "explicit"
    compiler_resolution = resolve_vbsp_launcher(
        compiler_path,
        host_platform="Windows" if platform_name.casefold().startswith("win") else "Linux",
        configured_launcher=None,
    )
    if launcher and _file_kind(compiler_path) == "windows":
        compiler_resolution = resolve_vbsp_launcher(
            compiler_path,
            host_platform="Windows" if platform_name.casefold().startswith("win") else "Linux",
            configured_launcher=tuple(launcher),
        )
    if compiler_resolution.diagnostic_code:
        return RuntimeResolution(
            available=False,
            server_path=server_path,
            game_path=game_path,
            maps_path=game_path / "maps",
            compiler_path=compiler_path,
            server_launcher=server_launcher,
            server_mode=server_mode,
            diagnostic=RuntimeDiagnostic(compiler_resolution.diagnostic_code, compiler_resolution.diagnostic_message or "compiler launcher unavailable"),
            evidence=evidence,
            package_root=selection.package_root,
            vendor_launcher=selection.vendor_launcher,
            steamclient_path=selection.steamclient_path,
            official_package=selection.official_package,
        )
    return RuntimeResolution(
        available=True,
        server_path=server_path,
        game_path=game_path,
        maps_path=game_path / "maps",
        compiler_path=compiler_path,
        server_launcher=server_launcher,
        compiler_launcher=tuple(compiler_resolution.launcher),
        server_mode=server_mode,
        compiler_mode=compiler_resolution.mode.value,
        client_path=(game_path.parent / "hl2.exe") if (game_path.parent / "hl2.exe").is_file() else None,
        evidence=evidence + ("gameinfo.txt verified", "maps directory verified", "dedicated server selected before full client"),
        package_root=selection.package_root,
        vendor_launcher=selection.vendor_launcher,
        steamclient_path=selection.steamclient_path,
        official_package=selection.official_package,
    )


def generate_map_name(*, short_commit: str = "unknown", run_id: str | None = None) -> str:
    """Return a lowercase Source-safe, deterministic name for explicit IDs."""

    short = re.sub(r"[^a-z0-9]", "", short_commit.casefold())[:12] or "unknown"
    if run_id is None:
        suffix = uuid.uuid4().hex[:8]
    else:
        if not _SAFE_NAME.fullmatch(run_id) or ".." in run_id or "/" in run_id or "\\" in run_id:
            raise ValueError("run_id must contain lowercase safe characters only")
        suffix = run_id
    name = f"tg_runtime_smoke_{short}_{suffix}"
    if not _SAFE_NAME.fullmatch(name) or len(name) > 63:
        raise ValueError("generated map name is not Source-safe")
    return name


def _choose_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _git_short_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2.0,
            check=False,
            shell=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _validate_external_root(path: Path, *, game_path: Path | None = None) -> None:
    resolved = path.expanduser().resolve()
    if resolved == PROJECT_ROOT.resolve() or PROJECT_ROOT.resolve() in resolved.parents:
        raise ValueError("output directory must be outside the repository")
    if game_path is not None:
        game_root = game_path.resolve()
        if resolved == game_root or game_root in resolved.parents:
            raise ValueError("output directory must be outside the Empires installation")


def _make_run_root(output: Path | None, game_path: Path | None) -> Path:
    if output is None:
        return Path(tempfile.mkdtemp(prefix="terrain-generator-v2-runtime-"))
    root = output.expanduser()
    _validate_external_root(root, game_path=game_path)
    if root.exists() and not root.is_dir():
        raise ValueError("output path exists but is not a directory")
    root.mkdir(parents=True, exist_ok=True)
    run_root = root / f"tg-runtime-{uuid.uuid4().hex[:8]}"
    run_root.mkdir()
    return run_root


def build_runtime_command(
    resolution: RuntimeResolution,
    *,
    map_name: str,
    port: int,
    password: str,
) -> tuple[str, ...]:
    if not resolution.server_path or not resolution.game_path:
        raise ValueError("runtime resolution is incomplete")
    # Every item is an argument, never a shell command.  The flags are backed
    # by local srcds/engine evidence: game/map, LAN, password, no master,
    # insecure VAC-free operation, loopback binding, dynamic port, and quit.
    if resolution.vendor_launcher:
        executable_prefix = (*resolution.vendor_launcher, "-norestart", "-nohltv")
    else:
        executable_prefix = (*resolution.server_launcher, os.fspath(resolution.server_path))
    return (
        *executable_prefix,
        "-game",
        os.fspath(resolution.game_path),
        "-console",
        "-insecure",
        "-nomaster",
        "-ip",
        "127.0.0.1",
        "-port",
        str(port),
        "+sv_lan",
        "1",
        "+sv_password",
        password,
        "+sv_cheats",
        "0",
        "+tv_enable",
        "0",
        "+log",
        "on",
        "+map",
        map_name,
    )


def build_runtime_plan(
    resolution: RuntimeResolution,
    *,
    map_name: str,
    run_root: Path,
    timeout_seconds: float = 120.0,
    port: int | None = None,
    allow_existing_map: bool = False,
) -> RuntimePlan:
    if (not resolution.available or not resolution.server_path or not resolution.game_path or not resolution.maps_path
        or (not allow_existing_map and not resolution.compiler_path)):
        raise ValueError("runtime resolution is unavailable")
    if timeout_seconds <= 0.0 or not np.isfinite(timeout_seconds):
        raise ValueError("timeout must be finite and greater than zero")
    if not _SAFE_NAME.fullmatch(map_name) or ".." in map_name:
        raise ValueError("map name is unsafe")
    selected_port = _choose_port() if port is None else int(port)
    if not 1024 <= selected_port <= 65535:
        raise ValueError("port must be in the user-port range")
    bsp_target = resolution.maps_path / f"{map_name}.bsp"
    if not allow_existing_map and any(path.exists() or path.is_symlink() for path in resolution.maps_path.glob(f"{map_name}.*")):
        raise FileExistsError(f"deployment collision for map name {map_name}")
    if not allow_existing_map and (bsp_target.exists() or bsp_target.is_symlink()):
        raise FileExistsError("deployment target already exists")
    if not allow_existing_map and not os.access(resolution.maps_path, os.W_OK):
        raise PermissionError("maps directory is not writable")
    password = f"tg_{uuid.uuid4().hex}"
    command = build_runtime_command(resolution, map_name=map_name, port=selected_port, password=password)
    return RuntimePlan(
        map_name=map_name,
        timeout_seconds=float(timeout_seconds),
        port=selected_port,
        server_path=resolution.server_path,
        game_path=resolution.game_path,
        maps_path=resolution.maps_path,
        compiler_path=resolution.compiler_path,
        server_launcher=resolution.server_launcher,
        compiler_launcher=resolution.compiler_launcher,
        command=command,
        expected_log_paths=(resolution.game_path / "logs", run_root / "stdout.log", run_root / "stderr.log"),
        deploy_paths=() if allow_existing_map else (bsp_target,),
        remove_paths=() if allow_existing_map else (bsp_target,),
        safety={
            "dedicated_server_only": True,
            "full_client_default": False,
            "loopback": True,
            "sv_lan": True,
            "no_master": True,
            "insecure_vac": True,
            "dynamic_loopback_port": True,
            "workshop_download": False,
            "shell": False,
            "finite_timeout": True,
            "vendor_launcher": bool(resolution.vendor_launcher),
            "isolated_home": bool(resolution.steamclient_path),
            "pty_console_control": resolution.official_package,
        },
        steamclient_path=resolution.steamclient_path,
        pty_control=resolution.official_package,
        official_package=resolution.official_package,
    )


def _fixture_state() -> ProjectState:
    width, height = 8192.0, 4096.0
    return ProjectState(
        map_name="pha_d3_runtime_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=303,
        be_base=Base(Faction.BE, -2500.0, 0.0),
        nf_base=Base(Faction.NF, 2500.0, 0.0),
        resources=(Resource("d3-resource-west", -1500.0, -600.0), Resource("d3-resource-east", 1500.0, 600.0)),
        routes=(Route("d3-main-route", RouteType.MAIN, (Point2D(-2500.0, 0.0), Point2D(0.0, 0.0), Point2D(2500.0, 0.0)), 512.0),),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )


def _build_fixture(
    run_root: Path,
    *,
    project_state: ProjectState | None = None,
    # Keep the historical runtime fixture's explicit spawn entities stable.
    # The product starter default is Barracks-only; runtime spawn-control
    # experiments opt into this legacy four-point profile deliberately.
    starter_profile: EmpiresStarterProfile = EmpiresStarterProfile(spawn_count_per_faction=4),
) -> tuple[ProjectState, TerrainResult, Path, Path, Path, tuple[tuple[str, int], ...], tuple[tuple[str, str], ...], object]:
    if project_state is None:
        state = _fixture_state()
        terrain = generate_terrain(state, sampling=GridSampling(65, 33))
        committed_state = replace(state, terrain_result=terrain)
    else:
        committed_state = project_state
        terrain = committed_state.terrain_result
        if not isinstance(terrain, TerrainResult):
            raise ValueError("deployment gate requires ProjectState.terrain_result")
        state = committed_state
    starter = build_empires_starter_document(committed_state, terrain, starter_profile)
    document = starter.require_document()
    terrain_path = run_root / "terrain_source.vmf"
    candidate_path = run_root / "starter_candidate.vmf"
    wrapper_path = run_root / "starter_compile_wrapper.vmf"
    terrain_document = build_vmf_document(
        committed_state,
        terrain,
        SourceExportSettings(
            power=2,
            tiles_x=4,
            tiles_y=2,
            base_brush_depth_hu=1.0,
            material="dev/dev_measuregeneric01",
        ),
    )
    write_vmf_file(terrain_document, terrain_path)
    write_vmf_file(document, candidate_path)
    write_vmf_file(document, wrapper_path)
    artifact_digests = tuple((path.name, _digest(path)) for path in (terrain_path, candidate_path, wrapper_path))
    inventory = tuple(sorted((("worldspawn", 1), *starter.entity_inventory)))
    return committed_state, terrain, terrain_path, candidate_path, wrapper_path, inventory, artifact_digests, starter


def _read_entity_lump(path: Path) -> BSPInspection:
    try:
        with path.open("rb") as stream:
            header = stream.read(8)
            if len(header) < 8 or header[:4] != b"VBSP":
                return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", "BSP header is missing or invalid"))
            _version = struct.unpack("<i", header[4:8])[0]
            lumps = stream.read(64 * 16)
            if len(lumps) != 64 * 16:
                return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", "BSP lump table is truncated"))
            offset, length, _lump_version, _fourcc = struct.unpack_from("<iiii", lumps, 0)
            file_size = path.stat().st_size
            if offset < 0 or length < 0 or offset + length > file_size:
                return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", "BSP entity lump lies outside the file"))
            stream.seek(offset)
            text = stream.read(length).decode("utf-8", errors="replace")
    except (OSError, struct.error) as error:
        return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", f"could not inspect BSP entity lump: {error}"))
    entities: list[tuple[tuple[str, str], ...]] = []
    for block in re.findall(r"\{(.*?)\}", text, re.DOTALL):
        pairs = tuple((key, value) for key, value in re.findall(r'"([^"\\]+)"\s+"((?:\\.|[^"\\])*)"', block))
        if pairs:
            entities.append(pairs)
    counts: dict[str, int] = {}
    for entity in entities:
        classname = dict(entity).get("classname")
        if classname:
            counts[classname] = counts.get(classname, 0) + 1
    return BSPInspection(True, tuple(sorted(counts.items())), tuple(entities))


def inspect_bsp_entities(path: Path) -> BSPInspection:
    """Public safe standard-library BSP entity-lump inspection."""

    return _read_entity_lump(path)


def _count_map(inventory: Iterable[tuple[str, int]]) -> dict[str, int]:
    return dict(inventory)


def _validate_inventory(inspection: BSPInspection) -> tuple[RuntimeDiagnostic, ...]:
    if not inspection.valid:
        return (inspection.diagnostic or RuntimeDiagnostic("invalid_bsp", "BSP inspection failed"),)
    counts = _count_map(inspection.entity_counts)
    errors: list[RuntimeDiagnostic] = []
    for classname, expected in REQUIRED_ENTITY_COUNTS:
        found = counts.get(classname, 0)
        if classname in VARIABLE_RESOURCE_COUNTS:
            if found < VARIABLE_RESOURCE_COUNTS[classname]:
                errors.append(RuntimeDiagnostic("missing_mandatory_entity", f"{classname}: expected at least {VARIABLE_RESOURCE_COUNTS[classname]}, found {found}"))
            continue
        if found != expected:
            errors.append(RuntimeDiagnostic("missing_mandatory_entity", f"{classname}: expected {expected}, found {counts.get(classname, 0)}"))
    if counts.get("emp_resource_point", 0) != counts.get("emp_resource_point_prop", 0):
        errors.append(RuntimeDiagnostic("missing_mandatory_entity", f"emp_resource_point ({counts.get('emp_resource_point', 0)}) and emp_resource_point_prop ({counts.get('emp_resource_point_prop', 0)}) differ"))
    targetnames = {dict(entity).get("targetname") for entity in inspection.entities}
    for entity in inspection.entities:
        props = dict(entity)
        if props.get("classname", "").endswith("_refinery") and props.get("target") not in targetnames:
            errors.append(RuntimeDiagnostic("invalid_keyvalue", f"refinery target {props.get('target', '')!r} does not resolve"))
    return tuple(errors)
