"""Empires map configuration (``cfg/maps/<mapname>.cfg``) templates, validation, and atomic I/O.

Source Engine / Empires servers automatically execute ``cfg/maps/<mapname>.cfg`` when loading
``<mapname>.bsp``.  This module provides:

- Documented catalog of common Empires map-level ConVars and reusable presets.
- Safe UTF-8 / LF normalization, size/control-character validation, and map-name sanitization.
- Atomic, lock-retry-safe writing (and optional cleanup when blank) via ``write_map_config`` and
  ``deploy_map_config``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile

from core.project_state import MAX_MAP_CONFIG_CHARS

from .compiler.fs_utils import atomic_replace, safe_unlink

MAP_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")
_UNSAFE_MAP_CHARS = re.compile(r"[^a-z0-9_]+")
DEFAULT_FALLBACK_MAP_NAME = "mapire_map"


@dataclass(frozen=True)
class MapConfigCvar:
    """Metadata and default snippet for one documented Empires map ConVar."""

    name: str
    default_value: str
    description: str
    category: str = "gameplay"

    @property
    def command_line(self) -> str:
        return f"{self.name} {self.default_value}"


@dataclass(frozen=True)
class MapConfigPreset:
    """Named preset snippet for common Empires map config setups."""

    preset_id: str
    label: str
    description: str
    cvars: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class MapConfigDeployResult:
    """Paths written by :func:`deploy_map_config` across game and local output roots."""

    map_name: str
    game_cfg_path: Path | None = None
    local_cfg_path: Path | None = None

    @property
    def written(self) -> bool:
        return self.game_cfg_path is not None or self.local_cfg_path is not None

    @property
    def primary_path(self) -> Path | None:
        return self.game_cfg_path or self.local_cfg_path


COMMON_EMPIRES_CVARS: tuple[MapConfigCvar, ...] = (
    MapConfigCvar(
        name="ef_baseswap",
        default_value="0",
        description="Swap Brenodi Empire and Northern Faction starting bases on Empires Framework servers (0 = off, 1 = on).",
        category="spawns",
    ),
    MapConfigCvar(
        name="emp_sv_refinery_multiplier",
        default_value="1.0",
        description="Global refinery resource income multiplier (1.0 = standard rate).",
        category="economy",
    ),
    MapConfigCvar(
        name="emp_sv_reinforcement_multiplier_be",
        default_value="1.0",
        description="Brenodi Empire starting reinforcement ticket multiplier (1.0 = standard).",
        category="tickets",
    ),
    MapConfigCvar(
        name="emp_sv_reinforcement_multiplier_nf",
        default_value="1.0",
        description="Northern Faction starting reinforcement ticket multiplier (1.0 = standard).",
        category="tickets",
    ),
    MapConfigCvar(
        name="emp_sv_resource_multiplier_be",
        default_value="1.0",
        description="Brenodi Empire resource pool / income multiplier (1.0 = standard).",
        category="economy",
    ),
    MapConfigCvar(
        name="emp_sv_resource_multiplier_nf",
        default_value="1.0",
        description="Northern Faction resource pool / income multiplier (1.0 = standard).",
        category="economy",
    ),
    MapConfigCvar(
        name="emp_sv_vote_commander_time",
        default_value="90",
        description="Duration in seconds for the pre-match commander election vote.",
        category="match",
    ),
)

_CVARS_BY_NAME: dict[str, MapConfigCvar] = {cvar.name: cvar for cvar in COMMON_EMPIRES_CVARS}

MAP_CONFIG_PRESETS: tuple[MapConfigPreset, ...] = (
    MapConfigPreset(
        preset_id="standard",
        label="Empires Standard Template",
        description="All common Empires map ConVars initialized to standard 1.0 / default values.",
        cvars=tuple((cvar.name, cvar.default_value) for cvar in COMMON_EMPIRES_CVARS),
    ),
    MapConfigPreset(
        preset_id="fast_economy",
        label="Fast Economy (1.5x Refineries)",
        description="Higher refinery and team resource multipliers for faster vehicle pacing.",
        cvars=(
            ("ef_baseswap", "0"),
            ("emp_sv_refinery_multiplier", "1.5"),
            ("emp_sv_resource_multiplier_be", "1.25"),
            ("emp_sv_resource_multiplier_nf", "1.25"),
            ("emp_sv_vote_commander_time", "75"),
        ),
    ),
    MapConfigPreset(
        preset_id="fixed_spawns",
        label="Fixed Spawns (No Base Swap)",
        description="Disables automatic BE/NF base swapping for asymmetric maps.",
        cvars=(("ef_baseswap", "0"),),
    ),
    MapConfigPreset(
        preset_id="quick_commander",
        label="Quick Commander Vote (45s)",
        description="Shortens the pre-round commander vote timer to 45 seconds.",
        cvars=(("emp_sv_vote_commander_time", "45"),),
    ),
)

_PRESETS_BY_ID: dict[str, MapConfigPreset] = {preset.preset_id: preset for preset in MAP_CONFIG_PRESETS}


def sanitize_map_name(raw_name: str | Path | None, *, fallback: str = DEFAULT_FALLBACK_MAP_NAME) -> str:
    """Normalize any display or VMF map stem into a Source-safe lowercase ``[a-z0-9_]+`` name."""

    cleaned = _UNSAFE_MAP_CHARS.sub("_", str(raw_name or "").strip().lower()).strip("_")
    return cleaned or fallback


def _resolve_safe_map_name(map_name: str, *, strict: bool = False) -> str:
    """Validate and sanitize *map_name* for filesystem writing, rejecting path traversal."""

    if not isinstance(map_name, str) or not map_name.strip():
        raise ValueError("map_name must be a non-empty string")
    raw = map_name.strip()
    if "/" in raw or "\\" in raw or ".." in raw or "\0" in raw:
        raise ValueError(f"map_name must not contain path separators or traversal: {map_name!r}")
    if strict:
        if not MAP_NAME_PATTERN.match(raw):
            raise ValueError(f"map_name must match ^[a-z0-9_]+$: {map_name!r}")
        return raw
    cleaned = _UNSAFE_MAP_CHARS.sub("_", raw.lower()).strip("_")
    if not cleaned:
        raise ValueError(f"map_name contains no valid Source identifier characters: {map_name!r}")
    return cleaned


def map_config_relative_path(map_name: str) -> Path:
    """Return the relative game path ``cfg/maps/<sanitized_map_name>.cfg``."""

    return Path("cfg") / "maps" / f"{sanitize_map_name(map_name)}.cfg"


def is_map_config_blank(config_text: str) -> bool:
    """Return True when *config_text* is empty or contains only whitespace."""

    return not isinstance(config_text, str) or not config_text.strip()


def validate_map_config_text(config_text: str) -> tuple[str, ...]:
    """Return validation error messages for *config_text* (empty tuple when valid)."""

    if not isinstance(config_text, str):
        return ("Map config text must be a string.",)
    errors: list[str] = []
    if "\0" in config_text:
        errors.append("Map config text must not contain NUL bytes.")
    if len(config_text) > MAX_MAP_CONFIG_CHARS:
        errors.append(f"Map config text exceeds the maximum length of {MAX_MAP_CONFIG_CHARS} characters.")
    try:
        config_text.encode("utf-8")
    except UnicodeEncodeError:
        errors.append("Map config text must be valid UTF-8.")
    bad_ctrl = [ch for ch in config_text if ord(ch) < 32 and ch not in ("\n", "\r", "\t")]
    if bad_ctrl:
        errors.append("Map config text contains unsupported control characters.")
    return tuple(errors)


def normalize_map_config_text(
    config_text: str,
    *,
    ensure_trailing_newline: bool = True,
) -> str:
    """Validate *config_text* and normalize line endings to UTF-8 ``\\n``.

    Returns ``""`` when *config_text* is blank/whitespace-only.
    Raises ``TypeError`` if *config_text* is not a ``str`` or ``ValueError`` if invalid.
    """

    if not isinstance(config_text, str):
        raise TypeError("config_text must be a str")
    errors = validate_map_config_text(config_text)
    if errors:
        raise ValueError("; ".join(errors))
    normalized = config_text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return ""
    if ensure_trailing_newline and not normalized.endswith("\n"):
        normalized += "\n"
    return normalized


def format_cvar_snippet(
    cvar_name: str,
    value: str | None = None,
    *,
    include_comment: bool = True,
    commented: bool = False,
) -> str:
    """Format one documented Empires ConVar line (with optional ``//`` description comment)."""

    key = str(cvar_name or "").strip()
    if not key:
        raise ValueError("cvar_name must be non-empty")
    meta = _CVARS_BY_NAME.get(key)
    resolved_value = (meta.default_value if meta is not None else "1") if value is None else str(value).strip()
    prefix = "// " if commented else ""
    line = f"{prefix}{key} {resolved_value}".rstrip()
    if include_comment and meta is not None:
        return f"// {meta.description}\n{line}"
    return line


def default_map_config_template(map_name: str = "", *, commented: bool = False) -> str:
    """Generate a documented Empires ``cfg/maps/<mapname>.cfg`` template with common ConVars."""

    clean = sanitize_map_name(map_name) if str(map_name or "").strip() else "<mapname>"
    lines: list[str] = [
        f"// Empires map configuration for {clean}",
        f"// Auto-executed by the server from cfg/maps/{clean}.cfg",
        "",
    ]
    for index, cvar in enumerate(COMMON_EMPIRES_CVARS):
        if index > 0:
            lines.append("")
        lines.append(format_cvar_snippet(cvar.name, cvar.default_value, include_comment=True, commented=commented))
    return "\n".join(lines) + "\n"


def render_map_config_preset(preset_id: str, map_name: str = "") -> str:
    """Render one named preset from :data:`MAP_CONFIG_PRESETS` as a ready-to-write config string."""

    preset = _PRESETS_BY_ID.get(str(preset_id).strip())
    if preset is None:
        available = ", ".join(p.preset_id for p in MAP_CONFIG_PRESETS)
        raise KeyError(f"unknown map config preset {preset_id!r}; expected one of: {available}")
    if preset.preset_id == "standard":
        return default_map_config_template(map_name)
    clean = sanitize_map_name(map_name) if str(map_name or "").strip() else "<mapname>"
    lines: list[str] = [
        f"// Empires map configuration for {clean} ({preset.label})",
        f"// {preset.description}",
        "",
    ]
    for index, (cvar_name, cvar_value) in enumerate(preset.cvars):
        if index > 0:
            lines.append("")
        lines.append(format_cvar_snippet(cvar_name, cvar_value, include_comment=True))
    return "\n".join(lines) + "\n"


def write_map_config(
    map_name: str,
    config_text: str,
    output_root: Path | str,
    *,
    remove_if_blank: bool = False,
    overwrite: bool = True,
    strict_map_name: bool = False,
) -> Path | None:
    """Atomically write ``<output_root>/cfg/maps/<mapname>.cfg`` in UTF-8 with LF line endings.

    When *config_text* is empty or whitespace-only:
    - If *remove_if_blank* is ``True``, any existing ``.cfg`` file at the target path is removed.
    - Otherwise nothing is created or modified, and ``None`` is returned.

    When *overwrite* is ``False`` and a file with different bytes already exists at the target
    path, ``FileExistsError`` is raised without modifying the target.
    """

    clean_name = _resolve_safe_map_name(map_name, strict=strict_map_name)
    normalized = normalize_map_config_text(config_text, ensure_trailing_newline=True)

    root = Path(output_root)
    cfg_dir = root / "cfg" / "maps"
    target = cfg_dir / f"{clean_name}.cfg"

    if not normalized:
        if remove_if_blank and target.is_file():
            safe_unlink(target, ignore_errors=False)
        return None

    payload = normalized.encode("utf-8")
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise FileExistsError(f"map config target exists and is not a regular file: {target}")
    if target.exists():
        existing = target.read_bytes()
        if existing == payload:
            return target
        if not overwrite:
            raise FileExistsError(f"map config already exists with different content: {target}")

    cfg_dir.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=cfg_dir)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temp_path, target)
    except BaseException:
        safe_unlink(temp_path, ignore_errors=True)
        raise
    return target


def _same_directory(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


def deploy_map_config(
    map_name: str,
    config_text: str,
    *,
    game_dir: Path | str | None = None,
    local_output_root: Path | str | None = None,
    remove_if_blank: bool = False,
    overwrite: bool = True,
    strict_map_name: bool = False,
) -> MapConfigDeployResult:
    """Write ``cfg/maps/<mapname>.cfg`` to the Empires game directory and/or local output root.

    If *game_dir* and *local_output_root* resolve to the same directory, the file is written once
    and returned as ``game_cfg_path`` (with ``local_cfg_path=None``).
    """

    clean_name = _resolve_safe_map_name(map_name, strict=strict_map_name)
    game_path = Path(game_dir) if game_dir is not None else None
    local_path = Path(local_output_root) if local_output_root is not None else None

    game_cfg: Path | None = None
    local_cfg: Path | None = None
    if game_path is not None:
        game_cfg = write_map_config(
            clean_name,
            config_text,
            game_path,
            remove_if_blank=remove_if_blank,
            overwrite=overwrite,
            strict_map_name=True,
        )
    if local_path is not None and (game_path is None or not _same_directory(game_path, local_path)):
        local_cfg = write_map_config(
            clean_name,
            config_text,
            local_path,
            remove_if_blank=remove_if_blank,
            overwrite=overwrite,
            strict_map_name=True,
        )
    return MapConfigDeployResult(
        map_name=clean_name,
        game_cfg_path=game_cfg,
        local_cfg_path=local_cfg,
    )


__all__ = [
    "COMMON_EMPIRES_CVARS",
    "DEFAULT_FALLBACK_MAP_NAME",
    "MAP_CONFIG_PRESETS",
    "MAP_NAME_PATTERN",
    "MapConfigCvar",
    "MapConfigDeployResult",
    "MapConfigPreset",
    "default_map_config_template",
    "deploy_map_config",
    "format_cvar_snippet",
    "is_map_config_blank",
    "map_config_relative_path",
    "normalize_map_config_text",
    "render_map_config_preset",
    "sanitize_map_name",
    "validate_map_config_text",
    "write_map_config",
]
