"""Cross-platform per-user configuration and cache directories.

Pure-Python (stdlib only) so ``core/`` stays free of Qt and Source Engine
dependencies.  On Linux/macOS this preserves the existing ``~/.config`` and
``~/.cache`` (respecting ``XDG_CONFIG_HOME`` / ``XDG_CACHE_HOME``) locations;
on Windows it uses ``%APPDATA%\\Mapire`` and ``%LOCALAPPDATA%\\Mapire\\Cache``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

_WINDOWS_APP_DIR = "Mapire"


def user_config_dir(
    posix_app_name: str = "terrain_generator",
    *,
    platform: str | None = None,
    environ: dict[str, str] | os._Environ[str] | None = None,
    home: Path | None = None,
) -> Path:
    """Return the per-user configuration directory for Mapire."""

    target_platform = sys.platform if platform is None else platform
    env = os.environ if environ is None else environ
    user_home = Path.home() if home is None else home

    if target_platform == "win32":
        appdata = env.get("APPDATA", "").strip()
        base = Path(appdata) if appdata else user_home / "AppData" / "Roaming"
        return base / _WINDOWS_APP_DIR

    xdg = env.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else user_home / ".config"
    return base / posix_app_name


def user_cache_dir(
    posix_app_name: str = "terrain_generator",
    *,
    platform: str | None = None,
    environ: dict[str, str] | os._Environ[str] | None = None,
    home: Path | None = None,
) -> Path:
    """Return the per-user cache directory for Mapire."""

    target_platform = sys.platform if platform is None else platform
    env = os.environ if environ is None else environ
    user_home = Path.home() if home is None else home

    if target_platform == "win32":
        local_appdata = env.get("LOCALAPPDATA", "").strip()
        base = Path(local_appdata) if local_appdata else user_home / "AppData" / "Local"
        return base / _WINDOWS_APP_DIR / "Cache"

    xdg = env.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else user_home / ".cache"
    return base / posix_app_name


__all__ = [
    "user_cache_dir",
    "user_config_dir",
]
