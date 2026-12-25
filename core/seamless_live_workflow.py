"""Pure-core helpers for seamless ``procedural -> vmf_overlay`` auto-promotion (Mapire 3.1).

Centralizes deterministic ``saves/<map_stem>/<map_stem>.vmf`` path resolution,
VMF-only batch operation detection, 1-line promotion hints, and blank-project
export-readiness preparation so live GUI and headless MCP share one source of truth.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .layout import Base, Faction, SymmetryMode
from .project_state import DEFAULT_EXPORT_Z_OFFSET_HU, ProjectState
from .skybox_settings import SkyboxSettings
from .terrain_settings import TerrainSettings, TerrainStyle, WallShape
from .validation import ensure_valid

SAVES_DIR_ENV_VAR: str = "MAPIRE_SAVES_DIR"
DEFAULT_PROMOTE_MAP_SIZE_HU: float = 24576.0
DEFAULT_PROMOTE_MAP_STEM: str = "emp_untitled_map"
CLEAN_CANVAS_GEOLOGY_PROFILE: str = "clean_canvas"
CLEAN_CANVAS_DEFAULT_BASE_Z_HU: float = 0.0
_CLEAN_CANVAS_ALIASES: frozenset[str] = frozenset({"clean_canvas", "clean", "blank_canvas"})
LOAD_OR_GENERATE_MODES: tuple[str, ...] = ("open", "generate", "promote", "clean_canvas", "blank_vmf")


def normalize_load_or_generate_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize optional ``mode`` enum on ``mapire_load_or_generate`` while preserving legacy boolean aliases."""
    out = dict(params)
    raw_mode = out.pop("mode", None)
    if raw_mode is None or str(raw_mode).strip() == "":
        return out
    key = str(raw_mode).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in LOAD_OR_GENERATE_MODES:
        raise ValueError(
            f"Unsupported mode {raw_mode!r}; expected one of {', '.join(repr(m) for m in LOAD_OR_GENERATE_MODES)}."
        )
    if key == "blank_vmf":
        out["blank_vmf"] = True
        out["clean_canvas"] = False
        out["promote_current"] = False
    elif key == "clean_canvas":
        out["clean_canvas"] = True
        out["blank_vmf"] = False
        out["promote_current"] = False
    elif key == "promote":
        out["promote_current"] = True
        out["blank_vmf"] = False
        out["clean_canvas"] = False
    elif key == "open":
        if not out.get("project_path"):
            raise ValueError("project_path is required when mode='open'.")
        out["blank_vmf"] = False
        out["clean_canvas"] = False
    elif key == "generate":
        out["blank_vmf"] = False
        out["clean_canvas"] = False
        out["promote_current"] = False
    return out

# Batch operations that require an active ``vmf_overlay`` backend (unsupported in ``procedural``).
VMF_ONLY_BATCH_OPS: frozenset[str] = frozenset(
    {
        "place_entity",
        "add_entity",
        "set_keyvalues",
        "set_kv",
        "add_entity_io",
        "set_entity_io",
        "thaw_base_vmf_solid",
        "reset_thawed_solid_to_base",
        "place_vis_helper",
        "add_vis_helper",
        "delete_vis_helper",
        "paint_displacement_material",
    }
)

_ENTITY_KIND_MUTATION_OPS: frozenset[str] = frozenset({"move", "rotate", "transform", "delete"})
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "con", "prn", "aux", "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_SAFE_STEM_RE = re.compile(r"[^a-z0-9_-]+")


def normalize_target_mode(raw: Any, *, default: str = "vmf_overlay") -> str:
    """Normalize ``target_mode`` to ``'vmf_overlay'`` or ``'procedural'``."""
    if raw is None or str(raw).strip() == "":
        return default
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("vmf", "vmf_overlay", "overlay", "live", "auto"):
        return "vmf_overlay"
    if key in ("procedural", "proc", "heightfield"):
        return "procedural"
    raise ValueError(f"Unsupported target_mode {raw!r}; expected 'vmf_overlay' or 'procedural'.")


def sanitize_promote_map_stem(raw_name: str | None) -> str:
    """Return a deterministic, cross-platform (Windows & Linux) safe map stem."""
    text = str(raw_name or "").strip().lower()
    if text.endswith(".vmf"):
        text = text[:-4]
    elif text.endswith(".mapire.json"):
        text = text[:-12]
    elif text.endswith(".json"):
        text = text[:-5]
    cleaned = _SAFE_STEM_RE.sub("_", text).strip("._-")
    if not cleaned:
        cleaned = DEFAULT_PROMOTE_MAP_STEM
    if cleaned in _WINDOWS_RESERVED_STEMS:
        cleaned = f"emp_{cleaned}"
    return cleaned[:64]


def resolve_promote_vmf_path(
    map_name: str | None,
    *,
    export_vmf_path: str | Path | None = None,
    saves_root: str | Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Resolve deterministic ``saves/<map_stem>/<map_stem>.vmf`` (or explicit ``export_vmf_path``)."""
    base_root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
    if export_vmf_path is not None and str(export_vmf_path).strip():
        raw = Path(str(export_vmf_path).strip()).expanduser()
        target = raw.resolve() if raw.is_absolute() else (base_root / raw).resolve()
        if target.suffix.lower() != ".vmf":
            target = target.with_suffix(".vmf")
        return target

    stem = sanitize_promote_map_stem(map_name)
    if saves_root is not None and str(saves_root).strip():
        s_raw = Path(str(saves_root).strip()).expanduser()
        root_dir = s_raw.resolve() if s_raw.is_absolute() else (base_root / s_raw).resolve()
    else:
        env_dir = os.environ.get(SAVES_DIR_ENV_VAR, "").strip()
        if env_dir:
            e_raw = Path(env_dir).expanduser()
            root_dir = e_raw.resolve() if e_raw.is_absolute() else (base_root / e_raw).resolve()
        else:
            root_dir = base_root / "saves"
    return (root_dir / stem / f"{stem}.vmf").resolve()


def find_vmf_only_batch_ops(operations: Sequence[Mapping[str, Any]]) -> list[tuple[int, str]]:
    """Return ``[(step_index, op_name), ...]`` for batch steps requiring ``vmf_overlay`` mode."""
    found: list[tuple[int, str]] = []
    for idx, raw_op in enumerate(operations):
        if not isinstance(raw_op, Mapping):
            continue
        op = str(raw_op.get("op") or raw_op.get("type") or "").strip().lower()
        if not op:
            continue
        if op in VMF_ONLY_BATCH_OPS:
            found.append((idx, op))
            continue
        if op in _ENTITY_KIND_MUTATION_OPS:
            rkind = str(raw_op.get("kind") or "").strip().lower()
            if rkind == "entity":
                found.append((idx, op))
    return found


def format_vmf_overlay_required_hint(op: str) -> str:
    """Return a concise 1-line actionable hint when ``auto_promote_vmf`` is disabled."""
    return (
        f"Operation {op!r} requires vmf_overlay mode — call "
        "mapire_load_or_generate(promote_current=True, target_mode='vmf_overlay') first "
        "(or pass auto_promote_vmf=True)."
    )


def prepare_procedural_state_for_promote(
    state: ProjectState,
    *,
    map_name: str | None = None,
) -> tuple[ProjectState, bool]:
    """Ensure a procedural ``ProjectState`` (including blank ``New`` state) is starter-VMF exportable.

    Returns ``(prepared_state, modified)``. Already-populated projects with both faction bases
    and positive map dimensions are returned untouched (preserving ``Preview = Export`` 1:1).
    """
    updates: dict[str, Any] = {}
    eff_w = float(state.map_width_hu) if float(state.map_width_hu) >= 2048.0 else DEFAULT_PROMOTE_MAP_SIZE_HU
    eff_h = float(state.map_height_hu) if float(state.map_height_hu) >= 2048.0 else DEFAULT_PROMOTE_MAP_SIZE_HU
    if eff_w != float(state.map_width_hu):
        updates["map_width_hu"] = eff_w
    if eff_h != float(state.map_height_hu):
        updates["map_height_hu"] = eff_h

    eff_name = str(map_name).strip() if (map_name and str(map_name).strip()) else state.map_name.strip()
    if not eff_name:
        eff_name = DEFAULT_PROMOTE_MAP_STEM
    if eff_name != state.map_name:
        updates["map_name"] = eff_name

    base_r = min(1350.0, min(eff_w, eff_h) * 0.08)
    if state.be_base is None:
        updates["be_base"] = Base(Faction.BE, -eff_w * 0.36, 0.0, radius_hu=base_r)
    if state.nf_base is None:
        updates["nf_base"] = Base(Faction.NF, eff_w * 0.36, 0.0, radius_hu=base_r)
    if not updates:
        return state, False
    if "map_width_hu" in updates or "map_height_hu" in updates or "be_base" in updates or "nf_base" in updates:
        updates["terrain_result"] = None
    if state.export_z_offset_hu is None:
        updates["export_z_offset_hu"] = DEFAULT_EXPORT_Z_OFFSET_HU
    return ensure_valid(replace(state, **updates)), True


def is_clean_canvas_profile(raw: str | None) -> bool:
    """Return True when ``raw`` selects the bare hand-build ``clean_canvas`` terrain profile."""
    if raw is None:
        return False
    return str(raw).strip().lower().replace("-", "_").replace(" ", "_") in _CLEAN_CANVAS_ALIASES


def build_clean_canvas_state(
    *,
    seed: int = 42,
    width_hu: float = DEFAULT_PROMOTE_MAP_SIZE_HU,
    height_hu: float = DEFAULT_PROMOTE_MAP_SIZE_HU,
    base_z_hu: float = CLEAN_CANVAS_DEFAULT_BASE_Z_HU,
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
    map_name: str | None = None,
    style: TerrainStyle = TerrainStyle.MOUNTAIN_FORTRESS,
    atmosphere: str | None = None,
) -> ProjectState:
    """Build a clean, flat hand-build ``ProjectState`` (1,024 Power-3 displacements, 0 auto-dressing).

    Defaults to ``TerrainStyle.MOUNTAIN_FORTRESS`` + ``alpine_moon_env`` full-moon cloud-sea 3D
    skybox atmosphere, symmetric BE/NF spawn anchors, 0 auto-trees, 0 auto-roads, and 0 random props.
    """
    w = max(2048.0, float(width_hu))
    h = max(2048.0, float(height_hu))
    base_r = min(1350.0, min(w, h) * 0.065)
    be = Base(Faction.BE, -w * 0.36, 0.0, radius_hu=base_r)
    nf = Base(Faction.NF, w * 0.36, 0.0, radius_hu=base_r)

    eff_style = style
    sky_cfg: SkyboxSettings | None = None
    atm_raw = str(atmosphere or "").strip()
    atm_key = atm_raw.lower().replace("-", "_").replace(" ", "_")
    if atm_key in ("alpine_moon_env", "alpine_moon", "moon_cloud_sea"):
        eff_style = TerrainStyle.MOUNTAIN_FORTRESS
        sky_cfg = None
    elif atm_raw and atm_key not in ("default", "auto"):
        sky_cfg = SkyboxSettings(panorama_path="", panorama_sha256="", skyname=atm_raw)

    ts = TerrainSettings(
        style=eff_style,
        geology_profile=CLEAN_CANVAS_GEOLOGY_PROFILE,
        wall_shape=WallShape.CLIFF,
        terrain_height_hu=float(base_z_hu),
        base_pad_radius_hu=base_r,
        resource_pad_radius_hu=512.0,
        ground_patch_strength=0.0,
        cover_density=0.0,
        tree_amount=0.0,
        rock_amount=0.0,
        bush_amount=0.0,
        field_tree_amount=0.0,
    )
    return ensure_valid(
        ProjectState(
            map_name=str(map_name).strip() if (map_name and str(map_name).strip()) else f"emp_clean_canvas_s{int(seed)}",
            seed=int(seed),
            map_width_hu=w,
            map_height_hu=h,
            be_base=be,
            nf_base=nf,
            resources=(),
            routes=(),
            symmetry_mode=symmetry_mode,
            terrain_settings=ts,
            skybox=sky_cfg,
            export_disp_power=3,
            export_z_offset_hu=DEFAULT_EXPORT_Z_OFFSET_HU,
            skybox_3d_enabled=True,
        )
    )


__all__ = [
    "CLEAN_CANVAS_DEFAULT_BASE_Z_HU",
    "CLEAN_CANVAS_GEOLOGY_PROFILE",
    "DEFAULT_PROMOTE_MAP_SIZE_HU",
    "DEFAULT_PROMOTE_MAP_STEM",
    "LOAD_OR_GENERATE_MODES",
    "SAVES_DIR_ENV_VAR",
    "VMF_ONLY_BATCH_OPS",
    "build_clean_canvas_state",
    "find_vmf_only_batch_ops",
    "format_vmf_overlay_required_hint",
    "is_clean_canvas_profile",
    "normalize_load_or_generate_params",
    "normalize_target_mode",
    "prepare_procedural_state_for_promote",
    "resolve_promote_vmf_path",
    "sanitize_promote_map_stem",
]
