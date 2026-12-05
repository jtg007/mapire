"""Cross-platform (Windows & Linux) safe 1-click launcher for Empires maps.

Validates the map name and compiled/deployed ``.bsp`` header before constructing a
shell-free launch plan.  Never mutates game files and never uses ``shell=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import platform as _platform
import re
import shutil
import subprocess
import sys
from typing import Any, Callable

from ..game_paths import is_empires_game_dir, steam_library_paths

EMPIRES_STEAM_APP_ID = "17740"
BSP_HEADER_MAGIC = b"VBSP"
MAP_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")


class GameLaunchMode(str, Enum):
    """Resolved execution mechanism for launching Empires directly into a map."""

    WINDOWS_DIRECT = "windows_direct"
    STEAM_CLI = "steam_cli"
    STEAM_URI = "steam_uri"
    NATIVE_LINUX = "native_linux"
    WINE = "wine"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class GameLaunchPlan:
    """Immutable, inspectable launch plan for opening a compiled map in Empires."""

    mode: GameLaunchMode
    command: tuple[str, ...]
    working_directory: Path | None
    env_overrides: tuple[tuple[str, str], ...]
    map_name: str
    bsp_path: Path | None
    display_text: str
    diagnostic_code: str | None = None
    diagnostic_message: str | None = None

    @property
    def available(self) -> bool:
        return self.mode is not GameLaunchMode.UNAVAILABLE


@dataclass(frozen=True)
class GameLaunchResult:
    """Structured outcome of launching Empires in a detached background process."""

    launched: bool
    plan: GameLaunchPlan
    pid: int | None = None
    error_message: str | None = None


def _is_windows_host(host_platform: str) -> bool:
    normalized = host_platform.strip().casefold()
    return normalized in {"windows", "win32", "cygwin", "msys"} or normalized.startswith("win")


def _unavailable(
    map_name: str,
    code: str,
    message: str,
    *,
    bsp_path: Path | None = None,
) -> GameLaunchPlan:
    return GameLaunchPlan(
        mode=GameLaunchMode.UNAVAILABLE,
        command=(),
        working_directory=None,
        env_overrides=(),
        map_name=map_name,
        bsp_path=bsp_path,
        display_text=f"Unavailable — {message}",
        diagnostic_code=code,
        diagnostic_message=message,
    )


def validate_bsp_file(path: Path) -> tuple[bool, str, str]:
    """Verify ``path`` exists, is non-empty, and begins with the Source ``VBSP`` magic."""

    candidate = Path(path)
    if not candidate.is_file():
        return False, "bsp_missing", f"Compiled BSP does not exist: {candidate}"
    try:
        size = candidate.stat().st_size
        if size < 16:
            return False, "bsp_empty", f"Compiled BSP is empty or truncated: {candidate}"
        with candidate.open("rb") as stream:
            magic = stream.read(4)
    except OSError as error:
        return False, "bsp_unreadable", f"Could not read BSP {candidate}: {error}"
    if magic != BSP_HEADER_MAGIC:
        return False, "bsp_invalid_header", f"File is not a valid Source VBSP map: {candidate}"
    return True, "ok", ""


def _find_windows_steam_exe() -> Path | None:
    which = shutil.which("steam.exe") or shutil.which("steam")
    if which:
        return Path(which)
    for root in steam_library_paths():
        candidate = root / "steam.exe"
        if candidate.is_file():
            return candidate
    return None


def _executable_exists(executable: str | Path | None) -> str | None:
    if not executable:
        return None
    text = os.fspath(executable)
    if not text:
        return None
    if os.path.isabs(text) or os.sep in text or (os.altsep and os.altsep in text):
        return text if Path(text).is_file() else None
    return shutil.which(text)


def resolve_empires_launch_plan(
    game_dir: str | Path | None,
    map_name: str,
    *,
    deployed_bsp_path: str | Path | None = None,
    host_platform: str | None = None,
    client_executable: str | Path | None = None,
    steam_executable: str | Path | None = None,
    xdg_open_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
) -> GameLaunchPlan:
    """Validate map + BSP and build a cross-platform shell-free launch plan for Empires."""

    cleaned_name = str(map_name or "").strip().lower()
    if not cleaned_name or not MAP_NAME_PATTERN.match(cleaned_name):
        return _unavailable(
            cleaned_name,
            "invalid_map_name",
            "Map name must contain only lowercase ASCII letters, digits, and underscores.",
        )

    if not game_dir or not is_empires_game_dir(game_dir):
        return _unavailable(
            cleaned_name,
            "game_dir_invalid",
            "Empires game directory (containing gameinfo.txt) is not configured or missing.",
        )
    game_path = Path(game_dir)
    maps_dir = game_path / "maps"
    expected_deployed = maps_dir / f"{cleaned_name}.bsp"
    target_bsp = Path(deployed_bsp_path) if deployed_bsp_path is not None else expected_deployed

    ok, diag_code, diag_msg = validate_bsp_file(target_bsp)
    if not ok:
        return _unavailable(cleaned_name, diag_code, diag_msg, bsp_path=target_bsp)
    if not expected_deployed.is_file():
        return _unavailable(
            cleaned_name,
            "bsp_not_deployed",
            f"Map BSP is not installed in Empires maps directory ({expected_deployed}). Compile the map first.",
            bsp_path=expected_deployed,
        )
    ok_dep, dep_code, dep_msg = validate_bsp_file(expected_deployed)
    if not ok_dep:
        return _unavailable(cleaned_name, dep_code, dep_msg, bsp_path=expected_deployed)

    platform_name = host_platform if host_platform is not None else _platform.system()
    empires_root = game_path.parent
    game_mod_name = game_path.name or "empires"
    map_args = ("-console", "-novid", "+map", cleaned_name)
    direct_map_args = ("-hijack", "-console", "-novid", "+map", cleaned_name)

    if _is_windows_host(platform_name):
        hl2 = Path(client_executable) if client_executable is not None else (empires_root / "hl2.exe")
        if hl2.is_file():
            return GameLaunchPlan(
                mode=GameLaunchMode.WINDOWS_DIRECT,
                command=(os.fspath(hl2), "-game", game_mod_name, *direct_map_args),
                working_directory=hl2.parent,
                env_overrides=(
                    ("SteamAppId", EMPIRES_STEAM_APP_ID),
                    ("SteamGameId", EMPIRES_STEAM_APP_ID),
                ),
                map_name=cleaned_name,
                bsp_path=expected_deployed,
                display_text=f"Windows direct — {hl2.name} +map {cleaned_name}",
            )
        steam_cmd = _executable_exists(steam_executable)
        if steam_cmd is None and steam_executable is None:
            found_steam = _find_windows_steam_exe()
            steam_cmd = os.fspath(found_steam) if found_steam is not None else None
        if steam_cmd:
            return GameLaunchPlan(
                mode=GameLaunchMode.STEAM_CLI,
                command=(steam_cmd, "-applaunch", EMPIRES_STEAM_APP_ID, *map_args),
                working_directory=empires_root,
                env_overrides=(),
                map_name=cleaned_name,
                bsp_path=expected_deployed,
                display_text=f"Steam — App {EMPIRES_STEAM_APP_ID} +map {cleaned_name}",
            )
        return _unavailable(
            cleaned_name,
            "empires_executable_missing",
            f"Could not locate hl2.exe in {empires_root} or Steam to launch Empires.",
            bsp_path=expected_deployed,
        )

    # Linux / POSIX host: prefer Steam CLI (uses user's configured Proton/runtime cleanly).
    steam_cmd = _executable_exists(steam_executable) if steam_executable is not None else shutil.which("steam")
    if steam_cmd:
        return GameLaunchPlan(
            mode=GameLaunchMode.STEAM_CLI,
            command=(steam_cmd, "-applaunch", EMPIRES_STEAM_APP_ID, *map_args),
            working_directory=empires_root,
            env_overrides=(),
            map_name=cleaned_name,
            bsp_path=expected_deployed,
            display_text=f"Steam (Linux/Proton) — +map {cleaned_name}",
        )

    # Native Linux launcher script/binary if installed.
    native_candidates = (
        (Path(client_executable),)
        if client_executable is not None
        else (empires_root / "hl2.sh", empires_root / "hl2_linux")
    )
    for native_bin in native_candidates:
        if native_bin.is_file() and native_bin.suffix.casefold() != ".exe":
            return GameLaunchPlan(
                mode=GameLaunchMode.NATIVE_LINUX,
                command=(os.fspath(native_bin), "-game", game_mod_name, *direct_map_args),
                working_directory=native_bin.parent,
                env_overrides=(
                    ("SteamAppId", EMPIRES_STEAM_APP_ID),
                    ("SteamGameId", EMPIRES_STEAM_APP_ID),
                ),
                map_name=cleaned_name,
                bsp_path=expected_deployed,
                display_text=f"Native Linux — {native_bin.name} +map {cleaned_name}",
            )

    # Fallback: Steam URI via xdg-open (desktop Steam/Flatpak Steam handler).
    xdg_cmd = _executable_exists(xdg_open_executable) if xdg_open_executable is not None else shutil.which("xdg-open")
    if xdg_cmd:
        uri = f"steam://rungameid/{EMPIRES_STEAM_APP_ID}//-console%20-novid%20+map%20{cleaned_name}"
        return GameLaunchPlan(
            mode=GameLaunchMode.STEAM_URI,
            command=(xdg_cmd, uri),
            working_directory=empires_root,
            env_overrides=(),
            map_name=cleaned_name,
            bsp_path=expected_deployed,
            display_text=f"Steam URI — +map {cleaned_name}",
        )

    # Last fallback on Linux: Wine + hl2.exe.
    hl2_exe = Path(client_executable) if client_executable is not None else (empires_root / "hl2.exe")
    wine_cmd = (
        _executable_exists(wine_executable)
        if wine_executable is not None
        else (shutil.which("wine") or shutil.which("wine64"))
    )
    if wine_cmd and hl2_exe.is_file():
        return GameLaunchPlan(
            mode=GameLaunchMode.WINE,
            command=(wine_cmd, os.fspath(hl2_exe), "-game", game_mod_name, *direct_map_args),
            working_directory=hl2_exe.parent,
            env_overrides=(
                ("SteamAppId", EMPIRES_STEAM_APP_ID),
                ("SteamGameId", EMPIRES_STEAM_APP_ID),
            ),
            map_name=cleaned_name,
            bsp_path=expected_deployed,
            display_text=f"Wine — {hl2_exe.name} +map {cleaned_name}",
        )

    return _unavailable(
        cleaned_name,
        "empires_launcher_unavailable",
        "No Steam, xdg-open, native Empires binary, or Wine launcher found to start Empires.",
        bsp_path=expected_deployed,
    )


def launch_map_in_empires(
    plan: GameLaunchPlan,
    *,
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> GameLaunchResult:
    """Spawn Empires detached from Mapire using a validated ``GameLaunchPlan``."""

    if not plan.available or not plan.command:
        return GameLaunchResult(
            launched=False,
            plan=plan,
            error_message=plan.diagnostic_message or "Empires launch plan is unavailable.",
        )

    env = os.environ.copy()
    for key, value in plan.env_overrides:
        env[key] = value

    kwargs: dict[str, Any] = {
        "cwd": os.fspath(plan.working_directory) if plan.working_directory is not None else None,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "shell": False,
    }
    if sys.platform == "win32":
        detached = getattr(subprocess, "DETACHED_PROCESS", 0)
        new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if detached or new_group:
            kwargs["creationflags"] = detached | new_group
    else:
        kwargs["start_new_session"] = True

    try:
        process = popen_fn(list(plan.command), **kwargs)
    except OSError as error:
        return GameLaunchResult(
            launched=False,
            plan=plan,
            error_message=f"Could not start Empires: {error}",
        )
    pid = getattr(process, "pid", None)
    return GameLaunchResult(
        launched=True,
        plan=plan,
        pid=int(pid) if isinstance(pid, int) else None,
    )


__all__ = [
    "BSP_HEADER_MAGIC",
    "EMPIRES_STEAM_APP_ID",
    "GameLaunchMode",
    "GameLaunchPlan",
    "GameLaunchResult",
    "launch_map_in_empires",
    "resolve_empires_launch_plan",
    "validate_bsp_file",
]
