"""Locate the local Empires client game directory (``…/Empires/empires``) without hard-coded user paths (D-144).

Order: explicit environment variable ``TG_EMPIRES_GAME_DIR``, then every Steam library listed in
``steamapps/libraryfolders.vdf`` of the usual Linux/Windows Steam roots.  A directory counts only if it
contains ``gameinfo.txt``.  Read-only; nothing is written.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys

ENV_VAR = "TG_EMPIRES_GAME_DIR"
_RELATIVE = Path("steamapps/common/Empires/empires")
_PATH_LINE = re.compile(r'"path"\s+"([^"]+)"')


def is_empires_game_dir(path: str | Path | None) -> bool:
    return bool(path) and (Path(path) / "gameinfo.txt").is_file()


def _windows_steam_roots() -> list[Path]:
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []
    found: list[Path] = []
    queries = (
        (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Valve\Steam", "InstallPath"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Valve\Steam", "InstallPath"),
    )
    for hive, subkey, value_name in queries:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, value_name)
        except OSError:
            continue
        if isinstance(value, str) and value.strip():
            found.append(Path(value.strip()))
    return found


def _steam_roots() -> list[Path]:
    home = Path.home()
    roots = [
        home / ".local/share/Steam",
        home / ".steam/steam",
        home / ".steam/root",
        home / ".var/app/com.valvesoftware.Steam/data/Steam",
        home / "Library/Application Support/Steam",
    ]
    roots.extend(_windows_steam_roots())
    for variable in ("PROGRAMFILES(X86)", "PROGRAMFILES"):
        if os.environ.get(variable):
            roots.append(Path(os.environ[variable]) / "Steam")
    return roots


def steam_library_paths(roots: list[Path] | None = None) -> list[Path]:
    libraries: list[Path] = []
    seen_keys: set[str] = set()
    for root in roots if roots is not None else _steam_roots():
        manifest = root / "steamapps" / "libraryfolders.vdf"
        candidates = [root]
        try:
            text = manifest.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass  # The root can still contain Empires even when its manifest is unavailable.
        else:
            candidates.extend(Path(match.replace("\\\\", "/")) for match in _PATH_LINE.findall(text))
        for candidate in candidates:
            key = os.path.normcase(os.path.normpath(os.fspath(candidate)))
            if key not in seen_keys:
                seen_keys.add(key)
                libraries.append(candidate)
    return libraries


def find_empires_game_dir(roots: list[Path] | None = None) -> Path | None:
    explicit = os.environ.get(ENV_VAR)
    if explicit and is_empires_game_dir(explicit):
        return Path(explicit)
    for library in steam_library_paths(roots):
        candidate = library / _RELATIVE
        if is_empires_game_dir(candidate):
            return candidate
    return None


def _bin_dirs_for_game(game_dir: str | Path | None) -> tuple[Path, ...]:
    if not game_dir:
        return ()
    base = Path(game_dir)
    # Standard Empires layout: <Empires>/bin next to <Empires>/empires (gameinfo.txt).
    # Fallback: <game_dir>/bin.
    candidates = (base.parent / "bin", base / "bin")
    unique: list[Path] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return tuple(unique)


def _find_tool_in_dir(directory: Path, stem: str, *, prefer_exe: bool = True) -> Path | None:
    names = (f"{stem}.exe", stem) if prefer_exe else (stem, f"{stem}.exe")
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def find_vbsp_executable(game_dir: str | Path | None) -> Path | None:
    """Locate ``vbsp.exe`` (or ``vbsp``) in the Empires ``bin`` directory for ``game_dir``."""

    for bin_dir in _bin_dirs_for_game(game_dir):
        found = _find_tool_in_dir(bin_dir, "vbsp", prefer_exe=True)
        if found is not None:
            return found
    return None


def find_lighting_executables(
    compiler_path: str | Path,
    game_dir: str | Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate ``vvis`` and ``vrad`` beside ``compiler_path``, falling back to the Empires ``bin`` folder."""

    compiler = Path(compiler_path)
    prefer_exe = compiler.suffix.casefold() == ".exe"
    search_dirs: list[Path] = [compiler.parent]
    for bin_dir in _bin_dirs_for_game(game_dir):
        if bin_dir not in search_dirs:
            search_dirs.append(bin_dir)
    vvis: Path | None = None
    vrad: Path | None = None
    for directory in search_dirs:
        if vvis is None:
            vvis = _find_tool_in_dir(directory, "vvis", prefer_exe=prefer_exe)
        if vrad is None:
            vrad = _find_tool_in_dir(directory, "vrad", prefer_exe=prefer_exe)
        if vvis is not None and vrad is not None:
            break
    return vvis, vrad


__all__ = [
    "ENV_VAR",
    "find_empires_game_dir",
    "find_lighting_executables",
    "find_vbsp_executable",
    "is_empires_game_dir",
    "steam_library_paths",
]
