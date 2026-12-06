"""Cross-platform post-compile automated cubemap baking via the Empires DX9 client.

Source Engine Constraint
------------------------
Source Engine has **no headless CLI tool** for ``buildcubemaps``.  Real scene reflection
cubemaps can only be rendered by launching a live Direct3D 9 Empires client (``hl2.exe``),
which loads ``maps/<mapname>.bsp``, renders each ``env_cubemap`` sample for HDR and LDR, and
packs the resulting ``c<x>_<y>_<z>.vtf`` / ``.hdr.vtf`` textures back into the BSP pakfile.

Workflow
--------
1. :func:`plan_cubemap_build` validates the map name, Empires game directory, deployed BSP
   header, display availability (X11/Wayland or headless ``gamescope`` on Linux), and client
   launcher (Windows direct ``hl2.exe``, Linux Proton/Wine/native, or Steam CLI fallback).
2. It generates a clean two-pass HDR (``mat_hdr_level 2``) then LDR (``mat_hdr_level 0``)
   execution plan with temporary ``cfg/_mapire_buildcubemaps_*.cfg`` scripts and shell-free
   command argument lists.
3. :func:`run_cubemap_build` runs each pass with timeout and cooperative cancellation via
   :func:`source.compiler.process_runner.run_cancellable_process` (or an injected test runner),
   always cleans up temporary ``cfg/`` scripts in a ``finally`` block, and reports packed HDR
   and LDR cubemap counts from the resulting BSP.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import os
from pathlib import Path
import platform as _platform
import re
import shutil
import tempfile
from threading import Event
from time import monotonic
from typing import Callable, Mapping
import zipfile

from ..cubemaps import inspect_bsp_packed_cubemaps, read_bsp_cubemap_origins
from ..game_paths import is_empires_game_dir, steam_library_paths
from .fs_utils import atomic_replace, safe_unlink
from .game_launch import EMPIRES_STEAM_APP_ID, validate_bsp_file
from .process_runner import ProcessOutcome, run_cancellable_process

MAP_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")
DEFAULT_CUBEMAP_WINDOW_SIZE: tuple[int, int] = (640, 480)
DEFAULT_CUBEMAP_PASS_TIMEOUT_SECONDS: float = 180.0
TEMP_SCRIPT_PREFIX = "_mapire_buildcubemaps_"


class CubemapBuildMode(str, Enum):
    """Resolved client execution mechanism for automated ``buildcubemaps``."""

    WINDOWS_DIRECT = "windows_direct"
    PROTON = "proton"
    WINE = "wine"
    NATIVE_LINUX = "native_linux"
    STEAM_CLI = "steam_cli"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class CubemapBakePass:
    """One supervised Empires client pass (HDR or LDR) and its temporary ``cfg/`` script."""

    label: str
    hdr_level: int
    script_stem: str
    script_path: Path
    script_content: str
    command: tuple[str, ...]
    working_directory: Path | None
    env_overrides: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "hdr_level": self.hdr_level,
            "script_stem": self.script_stem,
            "script_path": str(self.script_path),
            "command": list(self.command),
            "working_directory": None if self.working_directory is None else str(self.working_directory),
            "env_overrides": dict(self.env_overrides),
        }


@dataclass(frozen=True)
class CubemapBuildPlan:
    """Immutable, inspectable plan for baking HDR and/or LDR cubemaps via Empires."""

    mode: CubemapBuildMode
    map_name: str
    game_dir: Path | None
    bsp_path: Path | None
    passes: tuple[CubemapBakePass, ...]
    timeout_seconds: float
    window_size: tuple[int, int]
    bsp_cubemap_count: int = 0
    uses_gamescope: bool = False
    display_text: str = ""
    diagnostic_code: str | None = None
    diagnostic_message: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return self.mode is not CubemapBuildMode.UNAVAILABLE and bool(self.passes)

    def to_dict(self) -> dict[str, object]:
        return {
            "available": self.available,
            "mode": self.mode.value,
            "map_name": self.map_name,
            "game_dir": None if self.game_dir is None else str(self.game_dir),
            "bsp_path": None if self.bsp_path is None else str(self.bsp_path),
            "passes": [item.to_dict() for item in self.passes],
            "timeout_seconds": self.timeout_seconds,
            "window_size": list(self.window_size),
            "bsp_cubemap_count": self.bsp_cubemap_count,
            "uses_gamescope": self.uses_gamescope,
            "display_text": self.display_text,
            "diagnostic_code": self.diagnostic_code,
            "diagnostic_message": self.diagnostic_message,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class CubemapPassResult:
    """Captured outcome of one HDR or LDR cubemap bake pass."""

    label: str
    hdr_level: int
    returncode: int | None
    timed_out: bool = False
    cancelled: bool = False
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0
    script_cleaned: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "hdr_level": self.hdr_level,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "duration_seconds": self.duration_seconds,
            "script_cleaned": self.script_cleaned,
        }


@dataclass(frozen=True)
class CubemapBuildResult:
    """Structured outcome of running :func:`run_cubemap_build`."""

    success: bool
    plan: CubemapBuildPlan
    pass_results: tuple[CubemapPassResult, ...] = ()
    dry_run: bool = False
    cancelled: bool = False
    timed_out: bool = False
    hdr_cubemaps_packed: int = 0
    ldr_cubemaps_packed: int = 0
    scripts_cleaned: bool = True
    duration_seconds: float = 0.0
    diagnostic_code: str | None = None
    diagnostic_message: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "success": self.success,
            "dry_run": self.dry_run,
            "cancelled": self.cancelled,
            "timed_out": self.timed_out,
            "hdr_cubemaps_packed": self.hdr_cubemaps_packed,
            "ldr_cubemaps_packed": self.ldr_cubemaps_packed,
            "scripts_cleaned": self.scripts_cleaned,
            "duration_seconds": self.duration_seconds,
            "diagnostic_code": self.diagnostic_code,
            "diagnostic_message": self.diagnostic_message,
            "plan": self.plan.to_dict(),
            "pass_results": [item.to_dict() for item in self.pass_results],
        }


def _is_windows_host(host_platform: str) -> bool:
    normalized = host_platform.strip().casefold()
    return normalized in {"windows", "win32", "cygwin", "msys"} or normalized.startswith("win")


def _executable_exists(executable: str | Path | None) -> str | None:
    if not executable:
        return None
    text = os.fspath(executable)
    if not text:
        return None
    if os.path.isabs(text) or os.sep in text or (os.altsep and os.altsep in text):
        return text if Path(text).is_file() else None
    return shutil.which(text)


def _resolve_tool(explicit: str | Path | None, auto_names: tuple[str, ...]) -> str | None:
    """Resolve an executable where ``""`` explicitly disables auto-discovery (useful in tests)."""

    if explicit is not None:
        return _executable_exists(explicit)
    for name in auto_names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _find_windows_steam_exe() -> Path | None:
    which = shutil.which("steam.exe") or shutil.which("steam")
    if which:
        return Path(which)
    for root in steam_library_paths():
        candidate = root / "steam.exe"
        if candidate.is_file():
            return candidate
    return None


def _discover_proton_executable(game_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    """Locate a Linux Proton runner, Empires compatdata directory, and Steam client root."""

    libraries = steam_library_paths()
    # Infer library containing Empires when game_dir sits under <lib>/steamapps/common/Empires/empires.
    inferred_steamapps = game_dir.parent.parent.parent
    if inferred_steamapps.name == "steamapps":
        inferred_lib = inferred_steamapps.parent
        if inferred_lib not in libraries:
            libraries = [inferred_lib, *libraries]

    proton_candidates: list[Path] = []
    steam_client_root: Path | None = None
    compat_data: Path | None = None

    for library in libraries:
        if steam_client_root is None and (library / "steamapps").is_dir():
            steam_client_root = library
        compat_candidate = library / "steamapps" / "compatdata" / EMPIRES_STEAM_APP_ID
        if compat_data is None and compat_candidate.is_dir():
            compat_data = compat_candidate
        common_dir = library / "steamapps" / "common"
        if common_dir.is_dir():
            for child in sorted(common_dir.iterdir(), reverse=True):
                if child.is_dir() and child.name.lower().startswith("proton"):
                    runner = child / "proton"
                    if runner.is_file():
                        proton_candidates.append(runner)
        compat_tools = library / "compatibilitytools.d"
        if compat_tools.is_dir():
            for child in sorted(compat_tools.iterdir(), reverse=True):
                runner = child / "proton"
                if runner.is_file():
                    proton_candidates.append(runner)

    if not proton_candidates:
        return None, compat_data, steam_client_root
    # Prefer Proton Experimental or highest sorted version deterministically.
    proton_candidates.sort(
        key=lambda p: (0 if "experimental" in p.parent.name.lower() else 1, p.parent.name.lower()),
    )
    if compat_data is None and inferred_steamapps.name == "steamapps":
        compat_data = inferred_steamapps / "compatdata" / EMPIRES_STEAM_APP_ID
    return proton_candidates[0], compat_data, steam_client_root


def _unavailable(
    map_name: str,
    code: str,
    message: str,
    *,
    game_dir: Path | None = None,
    bsp_path: Path | None = None,
    timeout_seconds: float = DEFAULT_CUBEMAP_PASS_TIMEOUT_SECONDS,
    window_size: tuple[int, int] = DEFAULT_CUBEMAP_WINDOW_SIZE,
) -> CubemapBuildPlan:
    return CubemapBuildPlan(
        mode=CubemapBuildMode.UNAVAILABLE,
        map_name=map_name,
        game_dir=game_dir,
        bsp_path=bsp_path,
        passes=(),
        timeout_seconds=timeout_seconds,
        window_size=window_size,
        display_text=f"Unavailable — {message}",
        diagnostic_code=code,
        diagnostic_message=message,
    )


def _render_bake_script(map_name: str, *, label: str, hdr_level: int) -> str:
    """Return a clean Source console script that loads *map_name*, bakes cubemaps, and exits."""

    return (
        f"// Temporary Mapire automated cubemap bake script ({label.upper()}, mat_hdr_level {hdr_level})\n"
        "// Automatically removed by Mapire after cubemap baking completes.\n"
        "sv_lan 1\n"
        "sv_cheats 1\n"
        "mat_specular 0\n"
        f"mat_hdr_level {hdr_level}\n"
        f"map {map_name}\n"
        "buildcubemaps\n"
        "quit\n"
    )


def plan_cubemap_build(
    game_dir: str | Path | None,
    map_name: str,
    *,
    deployed_bsp_path: str | Path | None = None,
    include_hdr: bool = True,
    include_ldr: bool = True,
    timeout_seconds: float = DEFAULT_CUBEMAP_PASS_TIMEOUT_SECONDS,
    window_size: tuple[int, int] = DEFAULT_CUBEMAP_WINDOW_SIZE,
    host_platform: str | None = None,
    env: Mapping[str, str] | None = None,
    client_executable: str | Path | None = None,
    proton_executable: str | Path | None = None,
    proton_compat_data_path: str | Path | None = None,
    steam_client_install_path: str | Path | None = None,
    wine_executable: str | Path | None = None,
    steam_executable: str | Path | None = None,
    gamescope_executable: str | Path | None = None,
) -> CubemapBuildPlan:
    """Validate prerequisites and construct a cross-platform HDR/LDR cubemap baking plan.

    Does not touch the filesystem or spawn any process.
    """

    cleaned_name = str(map_name or "").strip().lower()
    win_w, win_h = int(window_size[0]), int(window_size[1])
    if win_w < 320 or win_h < 240:
        return _unavailable(
            cleaned_name,
            "invalid_window_size",
            f"Cubemap bake window size must be at least 320x240, got {win_w}x{win_h}.",
            timeout_seconds=float(timeout_seconds),
            window_size=(win_w, win_h),
        )
    if not math.isfinite(float(timeout_seconds)) or float(timeout_seconds) <= 0.0:
        return _unavailable(
            cleaned_name,
            "invalid_timeout",
            "Cubemap build timeout must be finite and greater than zero.",
            window_size=(win_w, win_h),
        )
    timeout = float(timeout_seconds)

    if not cleaned_name or not MAP_NAME_PATTERN.match(cleaned_name):
        return _unavailable(
            cleaned_name,
            "invalid_map_name",
            "Map name must contain only lowercase ASCII letters, digits, and underscores.",
            timeout_seconds=timeout,
            window_size=(win_w, win_h),
        )
    if not include_hdr and not include_ldr:
        return _unavailable(
            cleaned_name,
            "no_passes_selected",
            "Enable at least one cubemap pass (HDR or LDR).",
            timeout_seconds=timeout,
            window_size=(win_w, win_h),
        )

    if not game_dir or not is_empires_game_dir(game_dir):
        return _unavailable(
            cleaned_name,
            "game_dir_invalid",
            "Empires game directory (containing gameinfo.txt) is not configured or missing.",
            timeout_seconds=timeout,
            window_size=(win_w, win_h),
        )
    game_path = Path(game_dir)
    expected_deployed = game_path / "maps" / f"{cleaned_name}.bsp"
    target_bsp = Path(deployed_bsp_path) if deployed_bsp_path is not None else expected_deployed

    ok, diag_code, diag_msg = validate_bsp_file(target_bsp)
    if not ok:
        return _unavailable(
            cleaned_name,
            diag_code,
            diag_msg,
            game_dir=game_path,
            bsp_path=target_bsp,
            timeout_seconds=timeout,
            window_size=(win_w, win_h),
        )
    if not expected_deployed.is_file():
        return _unavailable(
            cleaned_name,
            "bsp_not_deployed",
            f"Map BSP must be deployed into Empires maps directory ({expected_deployed}) before running buildcubemaps.",
            game_dir=game_path,
            bsp_path=expected_deployed,
            timeout_seconds=timeout,
            window_size=(win_w, win_h),
        )
    ok_dep, dep_code, dep_msg = validate_bsp_file(expected_deployed)
    if not ok_dep:
        return _unavailable(
            cleaned_name,
            dep_code,
            dep_msg,
            game_dir=game_path,
            bsp_path=expected_deployed,
            timeout_seconds=timeout,
            window_size=(win_w, win_h),
        )

    warnings: list[str] = []
    bsp_cubemap_count = 0
    try:
        bsp_cubemap_count = len(read_bsp_cubemap_origins(expected_deployed))
    except (OSError, ValueError):
        bsp_cubemap_count = 0
    if bsp_cubemap_count == 0:
        warnings.append(
            "Compiled BSP has 0 env_cubemap samples in LUMP_CUBEMAPS; only cubemapdefault will be updated."
        )

    platform_name = host_platform if host_platform is not None else _platform.system()
    active_env = os.environ if env is None else env
    empires_root = game_path.parent
    game_mod_name = game_path.name or "empires"

    pass_specs: list[tuple[str, int]] = []
    if include_hdr:
        pass_specs.append(("hdr", 2))
    if include_ldr:
        pass_specs.append(("ldr", 0))

    common_cli_args = (
        "-novid",
        "-sw",
        "-w",
        str(win_w),
        "-h",
        str(win_h),
        "-nojoy",
        "-nocrashdialog",
        "-insecure",
        "+sv_lan",
        "1",
        "+maxplayers",
        "1",
        "+mat_specular",
        "0",
    )

    mode = CubemapBuildMode.UNAVAILABLE
    prefix_cmd: tuple[str, ...] = ()
    working_dir: Path | None = None
    env_overrides: tuple[tuple[str, str], ...] = ()
    uses_gamescope = False
    display_label = ""

    if _is_windows_host(platform_name):
        hl2 = Path(client_executable) if client_executable is not None else (empires_root / "hl2.exe")
        if hl2.is_file():
            mode = CubemapBuildMode.WINDOWS_DIRECT
            prefix_cmd = (os.fspath(hl2), "-game", game_mod_name)
            working_dir = hl2.parent
            env_overrides = (
                ("SteamAppId", EMPIRES_STEAM_APP_ID),
                ("SteamGameId", EMPIRES_STEAM_APP_ID),
            )
            display_label = f"Windows DX9 ({hl2.name})"
        else:
            steam_cmd = _executable_exists(steam_executable)
            if steam_cmd is None and steam_executable is None:
                found_steam = _find_windows_steam_exe()
                steam_cmd = os.fspath(found_steam) if found_steam is not None else None
            if steam_cmd:
                mode = CubemapBuildMode.STEAM_CLI
                prefix_cmd = (steam_cmd, "-applaunch", EMPIRES_STEAM_APP_ID)
                working_dir = empires_root
                warnings.append(
                    "Using Steam CLI fallback: Steam may hand off asynchronously if already running; direct hl2.exe is preferred."
                )
                display_label = f"Windows Steam (App {EMPIRES_STEAM_APP_ID})"
            else:
                return _unavailable(
                    cleaned_name,
                    "empires_executable_missing",
                    (
                        f"Could not locate hl2.exe in {empires_root} or Steam to run DX9 buildcubemaps. "
                        "Source Engine requires a live DX9 Empires client to render scene cubemaps."
                    ),
                    game_dir=game_path,
                    bsp_path=expected_deployed,
                    timeout_seconds=timeout,
                    window_size=(win_w, win_h),
                )
    else:
        has_display = bool(
            str(active_env.get("DISPLAY") or "").strip()
            or str(active_env.get("WAYLAND_DISPLAY") or "").strip()
        )
        gamescope_cmd: str | None = None
        if not has_display:
            gamescope_cmd = _resolve_tool(gamescope_executable, ("gamescope",))
            if not gamescope_cmd:
                return _unavailable(
                    cleaned_name,
                    "display_unavailable",
                    (
                        "No active X11/Wayland display (DISPLAY/WAYLAND_DISPLAY) and no gamescope found. "
                        "Source Engine has no headless CLI for buildcubemaps and requires a DX9 Empires client "
                        "with a graphical display or gamescope."
                    ),
                    game_dir=game_path,
                    bsp_path=expected_deployed,
                    timeout_seconds=timeout,
                    window_size=(win_w, win_h),
                )
            uses_gamescope = True

        hl2_exe = Path(client_executable) if client_executable is not None else (empires_root / "hl2.exe")

        # 1. Proton + hl2.exe (preferred on Linux/Steam Deck).
        proton_cmd: str | None = None
        discovered_compat: Path | None = None
        discovered_steam_root: Path | None = None
        if proton_executable is not None:
            proton_cmd = _executable_exists(proton_executable)
        else:
            found_proton, discovered_compat, discovered_steam_root = _discover_proton_executable(game_path)
            proton_cmd = os.fspath(found_proton) if found_proton is not None else None

        if proton_cmd and hl2_exe.is_file():
            compat_path = (
                Path(proton_compat_data_path)
                if proton_compat_data_path is not None
                else (discovered_compat or (empires_root.parent.parent / "compatdata" / EMPIRES_STEAM_APP_ID))
            )
            steam_root = (
                Path(steam_client_install_path)
                if steam_client_install_path is not None
                else (discovered_steam_root or empires_root.parent.parent.parent)
            )
            mode = CubemapBuildMode.PROTON
            prefix_cmd = (proton_cmd, "run", os.fspath(hl2_exe), "-game", game_mod_name)
            working_dir = hl2_exe.parent
            env_overrides = (
                ("STEAM_COMPAT_DATA_PATH", os.fspath(compat_path)),
                ("STEAM_COMPAT_CLIENT_INSTALL_PATH", os.fspath(steam_root)),
                ("SteamAppId", EMPIRES_STEAM_APP_ID),
                ("SteamGameId", EMPIRES_STEAM_APP_ID),
            )
            display_label = f"Linux Proton ({Path(proton_cmd).parent.name})"
        else:
            # 2. Wine + hl2.exe
            wine_cmd = _resolve_tool(wine_executable, ("wine", "wine64"))
            if wine_cmd and hl2_exe.is_file():
                mode = CubemapBuildMode.WINE
                prefix_cmd = (wine_cmd, os.fspath(hl2_exe), "-game", game_mod_name)
                working_dir = hl2_exe.parent
                wine_env: list[tuple[str, str]] = [
                    ("SteamAppId", EMPIRES_STEAM_APP_ID),
                    ("SteamGameId", EMPIRES_STEAM_APP_ID),
                ]
                if "WINEDLLOVERRIDES" not in active_env:
                    wine_env.append(("WINEDLLOVERRIDES", "d3d9=b;mscoree,mshtml="))
                env_overrides = tuple(wine_env)
                display_label = f"Linux Wine ({Path(wine_cmd).name})"
            else:
                # 3. Native Linux launcher if installed
                native_candidates = (
                    (Path(client_executable),)
                    if client_executable is not None
                    else (empires_root / "hl2.sh", empires_root / "hl2_linux")
                )
                for native_bin in native_candidates:
                    if native_bin.is_file() and native_bin.suffix.casefold() != ".exe":
                        mode = CubemapBuildMode.NATIVE_LINUX
                        prefix_cmd = (os.fspath(native_bin), "-game", game_mod_name)
                        working_dir = native_bin.parent
                        env_overrides = (
                            ("SteamAppId", EMPIRES_STEAM_APP_ID),
                            ("SteamGameId", EMPIRES_STEAM_APP_ID),
                        )
                        display_label = f"Native Linux ({native_bin.name})"
                        break
                if mode is CubemapBuildMode.UNAVAILABLE:
                    # 4. Steam CLI fallback
                    steam_cmd = _resolve_tool(steam_executable, ("steam",))
                    if steam_cmd:
                        mode = CubemapBuildMode.STEAM_CLI
                        prefix_cmd = (steam_cmd, "-applaunch", EMPIRES_STEAM_APP_ID)
                        working_dir = empires_root
                        warnings.append(
                            "Using Steam CLI fallback: Steam may hand off asynchronously; Proton or Wine is preferred for supervised cubemap baking."
                        )
                        display_label = f"Linux Steam (App {EMPIRES_STEAM_APP_ID})"
                    else:
                        return _unavailable(
                            cleaned_name,
                            "empires_launcher_unavailable",
                            (
                                "No Proton, Wine, native Empires binary, or Steam client was found to run DX9 buildcubemaps. "
                                "Install Proton/Wine or Steam with Empires to bake real scene cubemaps."
                            ),
                            game_dir=game_path,
                            bsp_path=expected_deployed,
                            timeout_seconds=timeout,
                            window_size=(win_w, win_h),
                        )

        if uses_gamescope and gamescope_cmd:
            prefix_cmd = (
                gamescope_cmd,
                "--backend",
                "headless",
                "-W",
                str(win_w),
                "-H",
                str(win_h),
                "-w",
                str(win_w),
                "-h",
                str(win_h),
                "--",
                *prefix_cmd,
            )
            display_label = f"{display_label} + gamescope"

    passes: list[CubemapBakePass] = []
    for label, hdr_level in pass_specs:
        script_stem = f"{TEMP_SCRIPT_PREFIX}{cleaned_name}_{label}"
        script_path = game_path / "cfg" / f"{script_stem}.cfg"
        script_content = _render_bake_script(cleaned_name, label=label, hdr_level=hdr_level)
        command = (
            *prefix_cmd,
            *common_cli_args,
            "+mat_hdr_level",
            str(hdr_level),
            "+exec",
            script_stem,
        )
        passes.append(
            CubemapBakePass(
                label=label,
                hdr_level=hdr_level,
                script_stem=script_stem,
                script_path=script_path,
                script_content=script_content,
                command=command,
                working_directory=working_dir,
                env_overrides=env_overrides,
            )
        )

    pass_labels = "+".join(item.label.upper() for item in passes)
    return CubemapBuildPlan(
        mode=mode,
        map_name=cleaned_name,
        game_dir=game_path,
        bsp_path=expected_deployed,
        passes=tuple(passes),
        timeout_seconds=timeout,
        window_size=(win_w, win_h),
        bsp_cubemap_count=bsp_cubemap_count,
        uses_gamescope=uses_gamescope,
        display_text=f"{display_label} — {pass_labels} buildcubemaps ({cleaned_name})",
        warnings=tuple(warnings),
    )


def _write_temp_script(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = content.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temp_path, path)
    except BaseException:
        safe_unlink(temp_path, ignore_errors=True)
        raise


def _count_packed_cubemaps(bsp_path: Path | None, map_name: str) -> tuple[int, int]:
    if bsp_path is None or not bsp_path.is_file():
        return 0, 0
    try:
        hdr, ldr = inspect_bsp_packed_cubemaps(bsp_path, map_name=map_name)
    except (OSError, ValueError, zipfile.BadZipFile):
        return 0, 0
    return len(hdr), len(ldr)


def run_cubemap_build(
    plan: CubemapBuildPlan,
    *,
    dry_run: bool = False,
    cancel_event: Event | None = None,
    process_runner: Callable[..., ProcessOutcome] | None = None,
) -> CubemapBuildResult:
    """Execute a validated :class:`CubemapBuildPlan` with timeout, cancellation, and cleanup.

    When *dry_run* is ``True``, no temporary ``cfg/`` scripts are written and no subprocesses are
    started.  Pass *process_runner* in tests to simulate client execution without launching Empires.
    """

    started = monotonic()
    if not plan.available:
        return CubemapBuildResult(
            success=False,
            plan=plan,
            dry_run=dry_run,
            scripts_cleaned=True,
            duration_seconds=monotonic() - started,
            diagnostic_code=plan.diagnostic_code or "cubemap_build_unavailable",
            diagnostic_message=plan.diagnostic_message or "Cubemap build plan is unavailable.",
        )

    if dry_run:
        hdr_count, ldr_count = _count_packed_cubemaps(plan.bsp_path, plan.map_name)
        return CubemapBuildResult(
            success=True,
            plan=plan,
            pass_results=(),
            dry_run=True,
            hdr_cubemaps_packed=hdr_count,
            ldr_cubemaps_packed=ldr_count,
            scripts_cleaned=True,
            duration_seconds=monotonic() - started,
        )

    runner = process_runner if process_runner is not None else run_cancellable_process
    cancel = cancel_event if cancel_event is not None else Event()
    results: list[CubemapPassResult] = []
    all_cleaned = True

    def _fail(
        code: str,
        message: str,
        *,
        cancelled: bool = False,
        timed_out: bool = False,
    ) -> CubemapBuildResult:
        hdr_count, ldr_count = _count_packed_cubemaps(plan.bsp_path, plan.map_name)
        return CubemapBuildResult(
            success=False,
            plan=plan,
            pass_results=tuple(results),
            cancelled=cancelled,
            timed_out=timed_out,
            hdr_cubemaps_packed=hdr_count,
            ldr_cubemaps_packed=ldr_count,
            scripts_cleaned=all_cleaned,
            duration_seconds=monotonic() - started,
            diagnostic_code=code,
            diagnostic_message=message,
        )

    for bake_pass in plan.passes:
        if cancel.is_set():
            return _fail(
                "cubemap_build_cancelled",
                "Cubemap build cancelled before starting next pass.",
                cancelled=True,
            )

        pass_started = monotonic()
        try:
            _write_temp_script(bake_pass.script_path, bake_pass.script_content)
        except OSError as error:
            return _fail(
                "temp_script_write_failed",
                f"Could not write temporary cubemap cfg script {bake_pass.script_path}: {error}",
            )

        run_env = os.environ.copy()
        for key, value in bake_pass.env_overrides:
            run_env[key] = value
        cwd = bake_pass.working_directory or plan.game_dir or Path.cwd()

        outcome: ProcessOutcome | None = None
        launch_error: str | None = None
        try:
            outcome = runner(
                bake_pass.command,
                cwd=cwd,
                env=run_env,
                timeout_seconds=plan.timeout_seconds,
                cancel_event=cancel,
            )
        except OSError as error:
            launch_error = str(error)
        finally:
            cleaned = safe_unlink(bake_pass.script_path, ignore_errors=True)
            all_cleaned = all_cleaned and cleaned

        pass_duration = monotonic() - pass_started
        if launch_error is not None or outcome is None:
            results.append(
                CubemapPassResult(
                    label=bake_pass.label,
                    hdr_level=bake_pass.hdr_level,
                    returncode=None,
                    stderr=launch_error or "",
                    duration_seconds=pass_duration,
                    script_cleaned=cleaned,
                )
            )
            return _fail(
                "cubemap_build_launch_failed",
                f"Could not launch Empires for {bake_pass.label.upper()} cubemaps: {launch_error}",
            )

        results.append(
            CubemapPassResult(
                label=bake_pass.label,
                hdr_level=bake_pass.hdr_level,
                returncode=outcome.returncode,
                timed_out=outcome.timed_out,
                cancelled=outcome.cancelled,
                stdout=outcome.stdout,
                stderr=outcome.stderr,
                duration_seconds=pass_duration,
                script_cleaned=cleaned,
            )
        )

        if outcome.cancelled:
            return _fail(
                "cubemap_build_cancelled",
                f"Cubemap build cancelled during {bake_pass.label.upper()} pass.",
                cancelled=True,
            )
        if outcome.timed_out:
            return _fail(
                "cubemap_build_timeout",
                (
                    f"Empires timed out after {plan.timeout_seconds:.0f}s during "
                    f"{bake_pass.label.upper()} cubemap bake and was terminated."
                ),
                timed_out=True,
            )
        if outcome.returncode not in (0, None):
            return _fail(
                "cubemap_build_nonzero_exit",
                f"Empires exited with code {outcome.returncode} during {bake_pass.label.upper()} cubemap bake.",
            )

    hdr_count, ldr_count = _count_packed_cubemaps(plan.bsp_path, plan.map_name)
    return CubemapBuildResult(
        success=True,
        plan=plan,
        pass_results=tuple(results),
        hdr_cubemaps_packed=hdr_count,
        ldr_cubemaps_packed=ldr_count,
        scripts_cleaned=all_cleaned,
        duration_seconds=monotonic() - started,
    )


__all__ = [
    "CubemapBakePass",
    "CubemapBuildMode",
    "CubemapBuildPlan",
    "CubemapBuildResult",
    "CubemapPassResult",
    "DEFAULT_CUBEMAP_PASS_TIMEOUT_SECONDS",
    "DEFAULT_CUBEMAP_WINDOW_SIZE",
    "TEMP_SCRIPT_PREFIX",
    "plan_cubemap_build",
    "run_cubemap_build",
]
