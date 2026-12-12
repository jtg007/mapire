"""Cross-platform (Windows & Linux) safe 1-click launcher for Empires maps.

Validates the map name and compiled/deployed ``.bsp`` header before constructing a
shell-free launch plan.  Never mutates game files and never uses ``shell=True``.

On both Windows and Linux, Steam (``steam.exe -applaunch 17740 ...`` or Steam URI)
is preferred by default so Steam launch options and saved Empires video settings
(display mode, resolution, DX level) apply cleanly rather than launching direct
``hl2.exe`` at 640x480 fullscreen.  Direct ``hl2.exe`` remains available as an
explicit opt-in (``GameLaunchOptions(prefer_steam=False)``) or automatic fallback
when Steam is unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import platform as _platform
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Callable
from urllib.parse import quote

from ..game_paths import is_empires_game_dir, steam_library_paths
from .fs_utils import clean_host_subprocess_env

EMPIRES_STEAM_APP_ID = "17740"
EMPIRES_STEAM_GAME_ARG = "./empires"
EMPIRES_STEAM_DEFAULT_FLAGS: tuple[str, ...] = (
    "-steam",
    "-nobreakpad",
    "-forceallmips",
    "+r_hunkalloclightmaps",
    "0",
)
BSP_HEADER_MAGIC = b"VBSP"
MAP_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")

DISPLAY_MODE_STEAM_DEFAULT = "steam_default"
DISPLAY_MODE_WINDOWED = "windowed"
DISPLAY_MODE_BORDERLESS = "borderless"
DISPLAY_MODE_FULLSCREEN = "fullscreen"
VALID_DISPLAY_MODES: tuple[str, ...] = (
    DISPLAY_MODE_STEAM_DEFAULT,
    DISPLAY_MODE_WINDOWED,
    DISPLAY_MODE_BORDERLESS,
    DISPLAY_MODE_FULLSCREEN,
)

MIN_LAUNCH_RESOLUTION = 320
MAX_LAUNCH_RESOLUTION = 16384
_FORBIDDEN_EXTRA_ARG_CHARS: frozenset[str] = frozenset("\x00\r\n;|&`$><(){}")


class GameLaunchMode(str, Enum):
    """Resolved execution mechanism for launching Empires directly into a map."""

    WINDOWS_DIRECT = "windows_direct"
    STEAM_CLI = "steam_cli"
    STEAM_URI = "steam_uri"
    NATIVE_LINUX = "native_linux"
    WINE = "wine"
    UNAVAILABLE = "unavailable"


def parse_extra_launch_args(raw: str) -> tuple[str, ...]:
    """Safely parse user extra launch flags using ``shlex.split`` with strict sanitization.

    Rejects NUL bytes, newlines, shell metacharacters, and unmatched quotes so
    arguments are always safe to pass to shell-free ``subprocess.Popen`` or Steam URIs.
    """

    if not isinstance(raw, str):
        raise ValueError("Extra launch arguments must be a string.")
    for ch in raw:
        if ch in _FORBIDDEN_EXTRA_ARG_CHARS:
            raise ValueError(f"Disallowed character {ch!r} in extra launch arguments.")
    text = raw.strip()
    if not text:
        return ()
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError as error:
        raise ValueError(f"Invalid extra launch arguments syntax: {error}") from error
    cleaned: list[str] = []
    for token in tokens:
        if not token or any(ch in _FORBIDDEN_EXTRA_ARG_CHARS for ch in token):
            raise ValueError(f"Disallowed token {token!r} in extra launch arguments.")
        cleaned.append(token)
    return tuple(cleaned)


def validate_extra_launch_args(raw: str) -> tuple[bool, str]:
    """Return ``(True, "")`` when ``raw`` is valid, or ``(False, message)`` otherwise."""

    try:
        parse_extra_launch_args(raw)
    except ValueError as error:
        return False, str(error)
    return True, ""


def _coerce_optional_resolution(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if MIN_LAUNCH_RESOLUTION <= parsed <= MAX_LAUNCH_RESOLUTION:
        return parsed
    return None


def _coerce_bool(value: Any, *, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    return default


@dataclass(frozen=True)
class GameLaunchOptions:
    """Serializable launch preferences for opening compiled maps in Empires."""

    display_mode: str = DISPLAY_MODE_STEAM_DEFAULT
    width: int | None = None
    height: int | None = None
    extra_args: str = ""
    prefer_steam: bool = True

    def __post_init__(self) -> None:
        mode = str(self.display_mode or DISPLAY_MODE_STEAM_DEFAULT).strip().lower()
        if mode not in VALID_DISPLAY_MODES:
            raise ValueError(
                f"display_mode must be one of {', '.join(VALID_DISPLAY_MODES)}; got {self.display_mode!r}"
            )
        object.__setattr__(self, "display_mode", mode)

        for field_name in ("width", "height"):
            raw_dim = getattr(self, field_name)
            if raw_dim is None:
                continue
            if isinstance(raw_dim, bool) or not isinstance(raw_dim, int):
                raise ValueError(f"{field_name} must be an integer or None; got {raw_dim!r}")
            if not (MIN_LAUNCH_RESOLUTION <= raw_dim <= MAX_LAUNCH_RESOLUTION):
                raise ValueError(
                    f"{field_name} must be between {MIN_LAUNCH_RESOLUTION} and {MAX_LAUNCH_RESOLUTION}; got {raw_dim}"
                )

        if not isinstance(self.extra_args, str):
            raise ValueError("extra_args must be a string")
        object.__setattr__(self, "extra_args", self.extra_args.strip())
        object.__setattr__(self, "prefer_steam", bool(self.prefer_steam))

    def parsed_extra_args(self) -> tuple[str, ...]:
        """Return sanitized CLI tokens parsed from ``extra_args``."""

        return parse_extra_launch_args(self.extra_args)

    def to_cli_args(self) -> tuple[str, ...]:
        """Return Source Engine command-line arguments corresponding to these options."""

        args: list[str] = []
        if self.display_mode == DISPLAY_MODE_WINDOWED:
            args.append("-windowed")
        elif self.display_mode == DISPLAY_MODE_BORDERLESS:
            args.extend(("-windowed", "-noborder"))
        elif self.display_mode == DISPLAY_MODE_FULLSCREEN:
            args.append("-fullscreen")
        if self.width is not None and self.height is not None:
            args.extend(("-w", str(self.width), "-h", str(self.height)))
        args.extend(self.parsed_extra_args())
        return tuple(args)

    def to_dict(self) -> dict[str, Any]:
        """Serialize options to a JSON-safe dictionary."""

        return {
            "display_mode": self.display_mode,
            "width": self.width,
            "height": self.height,
            "extra_args": self.extra_args,
            "prefer_steam": self.prefer_steam,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> GameLaunchOptions:
        """Deserialize options from a persisted mapping, falling back safely on bad values."""

        if not isinstance(data, Mapping):
            return cls()
        raw_mode = str(data.get("display_mode", DISPLAY_MODE_STEAM_DEFAULT) or "").strip().lower()
        mode = raw_mode if raw_mode in VALID_DISPLAY_MODES else DISPLAY_MODE_STEAM_DEFAULT
        width = _coerce_optional_resolution(data.get("width"))
        height = _coerce_optional_resolution(data.get("height"))
        raw_extra = data.get("extra_args", "")
        extra = raw_extra.strip() if isinstance(raw_extra, str) else ""
        if extra and not validate_extra_launch_args(extra)[0]:
            extra = ""
        prefer_steam = _coerce_bool(data.get("prefer_steam", True), default=True)
        return cls(
            display_mode=mode,
            width=width,
            height=height,
            extra_args=extra,
            prefer_steam=prefer_steam,
        )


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


def _windows_registry_steam_candidates() -> list[Path]:
    if sys.platform != "win32":
        return []
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return []
    candidates: list[Path] = []
    queries = (
        (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamExe", False),
        (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath", True),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath", True),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath", True),
    )
    for hive, subkey, value_name, append_exe in queries:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, value_name)
        except OSError:
            continue
        if isinstance(value, str) and value.strip():
            path = Path(value.strip())
            candidates.append(path / "steam.exe" if append_exe else path)
    return candidates


def _windows_steam_uri_registered() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"steam\shell\open\command"):
            return True
    except (ImportError, OSError):
        return False


def _find_windows_steam_exe(game_path: Path | None = None) -> Path | None:
    # Only match Windows steam.exe (never POSIX /usr/bin/steam when simulating Windows on Linux).
    which = shutil.which("steam.exe")
    if which:
        return Path(which)

    candidates: list[Path] = []
    if game_path is not None:
        # <Steam>/steamapps/common/Empires/empires -> check ancestor containing steamapps
        for parent in game_path.parents:
            if (parent / "steamapps").is_dir():
                candidates.append(parent / "steam.exe")
                break
    candidates.extend(_windows_registry_steam_candidates())
    for root in steam_library_paths():
        candidates.append(root / "steam.exe")
    if sys.platform == "win32":
        for env_key in ("ProgramFiles(x86)", "ProgramFiles"):
            base = os.environ.get(env_key)
            if base:
                candidates.append(Path(base) / "Steam" / "steam.exe")

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_windows_uri_handler() -> Path | None:
    if sys.platform != "win32" or not _windows_steam_uri_registered():
        return None
    sys_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
    if sys_root:
        candidate = Path(sys_root) / "System32" / "rundll32.exe"
        if candidate.is_file():
            return candidate
    found = shutil.which("rundll32.exe")
    return Path(found) if found else None


def _executable_exists(executable: str | Path | None) -> str | None:
    if not executable:
        return None
    text = os.fspath(executable)
    if not text:
        return None
    if os.path.isabs(text) or os.sep in text or (os.altsep and os.altsep in text):
        return text if Path(text).is_file() else None
    return shutil.which(text)


def _find_linux_steam_command() -> tuple[str, ...] | None:
    """Locate the native or Flatpak Steam launcher on Linux (including /usr/games/steam on Mint/Debian)."""

    found = shutil.which("steam")
    if found:
        return (found,)
    for candidate in (Path("/usr/games/steam"), Path("/usr/bin/steam"), Path("/usr/local/bin/steam")):
        if candidate.is_file():
            return (os.fspath(candidate),)
    flatpak = shutil.which("flatpak")
    if flatpak:
        for app_dir in (
            Path("/var/lib/flatpak/app/com.valvesoftware.Steam"),
            Path.home() / ".local" / "share" / "flatpak" / "app" / "com.valvesoftware.Steam",
        ):
            if app_dir.is_dir():
                return (flatpak, "run", "com.valvesoftware.Steam")
    return None


def _direct_game_arg(game_path: Path) -> str:
    """Return Steam's exact ``-game`` argument so Source reads Steam's saved video settings.

    Steam launches Empires (AppID 17740) with ``-game ./empires``, which stores
    ``ScreenWidth`` / ``ScreenHeight`` / ``ScreenWindowed`` / HDR settings under
    ``HKCU\\Software\\Valve\\Source\\./empires\\Settings``.  Passing bare ``empires``
    causes Source Engine to read an empty registry key and fall back to 640x480.
    """

    mod_name = game_path.name or "empires"
    if mod_name.casefold() == "empires":
        return EMPIRES_STEAM_GAME_ARG
    return mod_name


def _build_direct_empires_args(cleaned_name: str, option_args: tuple[str, ...]) -> tuple[str, ...]:
    """Build direct ``hl2`` arguments matching Steam's official Empires launch flags."""

    lower_opt = {arg.lower() for arg in option_args}
    steam_defaults: list[str] = []
    idx = 0
    while idx < len(EMPIRES_STEAM_DEFAULT_FLAGS):
        token = EMPIRES_STEAM_DEFAULT_FLAGS[idx]
        if token.startswith("+") and idx + 1 < len(EMPIRES_STEAM_DEFAULT_FLAGS):
            if token.lower() not in lower_opt:
                steam_defaults.extend((token, EMPIRES_STEAM_DEFAULT_FLAGS[idx + 1]))
            idx += 2
            continue
        if token.lower() not in lower_opt:
            steam_defaults.append(token)
        idx += 1
    return (*steam_defaults, "-hijack", *_build_map_args(cleaned_name, option_args))


def _build_steam_uri(args: Sequence[str]) -> str:
    encoded = "%20".join(quote(arg, safe="+-._:/") for arg in args)
    return f"steam://rungameid/{EMPIRES_STEAM_APP_ID}//{encoded}"


def _build_map_args(cleaned_name: str, option_args: tuple[str, ...]) -> tuple[str, ...]:
    lower_opt = {arg.lower() for arg in option_args}
    base_flags = tuple(flag for flag in ("-console", "-novid") if flag not in lower_opt)
    return (*base_flags, *option_args, "+map", cleaned_name)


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
    uri_handler_executable: str | Path | None = None,
    options: GameLaunchOptions | None = None,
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

    opts = options if options is not None else GameLaunchOptions()
    try:
        option_args = opts.to_cli_args()
    except ValueError as error:
        return _unavailable(cleaned_name, "invalid_launch_options", str(error), bsp_path=expected_deployed)

    platform_name = host_platform if host_platform is not None else _platform.system()
    empires_root = game_path.parent
    game_mod_arg = _direct_game_arg(game_path)
    map_args = _build_map_args(cleaned_name, option_args)
    direct_map_args = _build_direct_empires_args(cleaned_name, option_args)

    if _is_windows_host(platform_name):
        def _win_steam_cli() -> GameLaunchPlan | None:
            steam_cmd = _executable_exists(steam_executable) if steam_executable is not None else None
            if steam_cmd is None and steam_executable is None:
                found_steam = _find_windows_steam_exe(game_path)
                steam_cmd = os.fspath(found_steam) if found_steam is not None else None
            if not steam_cmd:
                return None
            return GameLaunchPlan(
                mode=GameLaunchMode.STEAM_CLI,
                command=(steam_cmd, "-applaunch", EMPIRES_STEAM_APP_ID, *map_args),
                working_directory=empires_root,
                env_overrides=(),
                map_name=cleaned_name,
                bsp_path=expected_deployed,
                display_text=f"Steam — App {EMPIRES_STEAM_APP_ID} +map {cleaned_name}",
            )

        def _win_steam_uri() -> GameLaunchPlan | None:
            handler = (
                _executable_exists(uri_handler_executable)
                if uri_handler_executable is not None
                else (os.fspath(found) if (found := _find_windows_uri_handler()) is not None else None)
            )
            if not handler:
                return None
            uri = _build_steam_uri(map_args)
            if Path(handler).name.casefold() == "rundll32.exe":
                cmd: tuple[str, ...] = (handler, "url.dll,FileProtocolHandler", uri)
            else:
                cmd = (handler, uri)
            return GameLaunchPlan(
                mode=GameLaunchMode.STEAM_URI,
                command=cmd,
                working_directory=empires_root,
                env_overrides=(),
                map_name=cleaned_name,
                bsp_path=expected_deployed,
                display_text=f"Steam URI — +map {cleaned_name}",
            )

        def _win_direct() -> GameLaunchPlan | None:
            hl2 = Path(client_executable) if client_executable is not None else (empires_root / "hl2.exe")
            if not hl2.is_file():
                return None
            return GameLaunchPlan(
                mode=GameLaunchMode.WINDOWS_DIRECT,
                command=(os.fspath(hl2), "-game", game_mod_arg, *direct_map_args),
                working_directory=hl2.parent,
                env_overrides=(
                    ("SteamAppId", EMPIRES_STEAM_APP_ID),
                    ("SteamGameId", EMPIRES_STEAM_APP_ID),
                ),
                map_name=cleaned_name,
                bsp_path=expected_deployed,
                display_text=f"Windows direct — {hl2.name} +map {cleaned_name}",
            )

        order = (
            (_win_steam_cli, _win_steam_uri, _win_direct)
            if opts.prefer_steam
            else (_win_direct, _win_steam_cli, _win_steam_uri)
        )
        for builder in order:
            plan = builder()
            if plan is not None:
                return plan
        return _unavailable(
            cleaned_name,
            "empires_executable_missing",
            f"Could not locate Steam or hl2.exe in {empires_root} to launch Empires.",
            bsp_path=expected_deployed,
        )

    # Linux / POSIX host: build candidate providers ordered by prefer_steam.
    def _linux_steam_cli() -> GameLaunchPlan | None:
        if steam_executable is not None:
            resolved = _executable_exists(steam_executable)
            steam_prefix: tuple[str, ...] | None = (resolved,) if resolved else None
        else:
            steam_prefix = _find_linux_steam_command()
        if not steam_prefix:
            return None
        return GameLaunchPlan(
            mode=GameLaunchMode.STEAM_CLI,
            command=(*steam_prefix, "-applaunch", EMPIRES_STEAM_APP_ID, *map_args),
            working_directory=empires_root,
            env_overrides=(),
            map_name=cleaned_name,
            bsp_path=expected_deployed,
            display_text=f"Steam (Linux/Proton) — +map {cleaned_name}",
        )

    def _linux_native() -> GameLaunchPlan | None:
        native_candidates = (
            (Path(client_executable),)
            if client_executable is not None
            else (empires_root / "hl2.sh", empires_root / "hl2_linux")
        )
        for native_bin in native_candidates:
            if native_bin.is_file() and native_bin.suffix.casefold() != ".exe":
                return GameLaunchPlan(
                    mode=GameLaunchMode.NATIVE_LINUX,
                    command=(os.fspath(native_bin), "-game", game_mod_arg, *direct_map_args),
                    working_directory=native_bin.parent,
                    env_overrides=(
                        ("SteamAppId", EMPIRES_STEAM_APP_ID),
                        ("SteamGameId", EMPIRES_STEAM_APP_ID),
                    ),
                    map_name=cleaned_name,
                    bsp_path=expected_deployed,
                    display_text=f"Native Linux — {native_bin.name} +map {cleaned_name}",
                )
        return None

    def _linux_steam_uri() -> GameLaunchPlan | None:
        xdg_cmd = _executable_exists(xdg_open_executable) if xdg_open_executable is not None else shutil.which("xdg-open")
        if not xdg_cmd:
            return None
        uri = _build_steam_uri(map_args)
        return GameLaunchPlan(
            mode=GameLaunchMode.STEAM_URI,
            command=(xdg_cmd, uri),
            working_directory=empires_root,
            env_overrides=(),
            map_name=cleaned_name,
            bsp_path=expected_deployed,
            display_text=f"Steam URI — +map {cleaned_name}",
        )

    def _linux_wine() -> GameLaunchPlan | None:
        hl2_exe = Path(client_executable) if client_executable is not None else (empires_root / "hl2.exe")
        wine_cmd = (
            _executable_exists(wine_executable)
            if wine_executable is not None
            else (shutil.which("wine") or shutil.which("wine64"))
        )
        if not (wine_cmd and hl2_exe.is_file()):
            return None
        return GameLaunchPlan(
            mode=GameLaunchMode.WINE,
            command=(wine_cmd, os.fspath(hl2_exe), "-game", game_mod_arg, *direct_map_args),
            working_directory=hl2_exe.parent,
            env_overrides=(
                ("SteamAppId", EMPIRES_STEAM_APP_ID),
                ("SteamGameId", EMPIRES_STEAM_APP_ID),
            ),
            map_name=cleaned_name,
            bsp_path=expected_deployed,
            display_text=f"Wine — {hl2_exe.name} +map {cleaned_name}",
        )

    linux_order = (
        (_linux_steam_cli, _linux_steam_uri, _linux_native, _linux_wine)
        if opts.prefer_steam
        else (_linux_native, _linux_wine, _linux_steam_cli, _linux_steam_uri)
    )
    for builder in linux_order:
        plan = builder()
        if plan is not None:
            return plan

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

    env = clean_host_subprocess_env()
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


plan_empires_launch = resolve_empires_launch_plan


def launch_empires_map(
    plan_or_game_dir: GameLaunchPlan | str | Path | None,
    map_name: str | None = None,
    *,
    options: GameLaunchOptions | None = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    **plan_kwargs: Any,
) -> GameLaunchResult:
    """Launch either a pre-built ``GameLaunchPlan`` or resolve ``(game_dir, map_name, options=...)`` and launch."""

    if isinstance(plan_or_game_dir, GameLaunchPlan):
        return launch_map_in_empires(plan_or_game_dir, popen_fn=popen_fn)
    plan = resolve_empires_launch_plan(
        plan_or_game_dir,
        map_name or "",
        options=options,
        **plan_kwargs,
    )
    return launch_map_in_empires(plan, popen_fn=popen_fn)


__all__ = [
    "BSP_HEADER_MAGIC",
    "DISPLAY_MODE_BORDERLESS",
    "DISPLAY_MODE_FULLSCREEN",
    "DISPLAY_MODE_STEAM_DEFAULT",
    "DISPLAY_MODE_WINDOWED",
    "EMPIRES_STEAM_APP_ID",
    "EMPIRES_STEAM_DEFAULT_FLAGS",
    "EMPIRES_STEAM_GAME_ARG",
    "GameLaunchMode",
    "GameLaunchOptions",
    "GameLaunchPlan",
    "GameLaunchResult",
    "MAX_LAUNCH_RESOLUTION",
    "MIN_LAUNCH_RESOLUTION",
    "VALID_DISPLAY_MODES",
    "launch_empires_map",
    "launch_map_in_empires",
    "parse_extra_launch_args",
    "plan_empires_launch",
    "resolve_empires_launch_plan",
    "validate_bsp_file",
    "validate_extra_launch_args",
]
