"""Pure-core roof-aware outdoor weather generator (``func_precipitation``, Etappe 4a.1).

Deterministically scans a playable region (full map bounds, active VMF cordon box,
or explicit XY AABB clamped to ``±16288 HU``) using ``raycast_bvh_batch`` over the
unified ``SurfaceQuery``/BVH layer (bit-identical under ``MAPIRE_BACKEND=native``
and ``python``) for both Procedural and VMF-Overlay workflows.

Key guarantees:
- Strictly ignores ``nonsolid`` volumes (``trigger_*``, ``func_precipitation``,
  ``func_viscluster``, clip/zone helpers, and ``toolsskybox`` lids) while respecting
  terrain/displacements, ``worldspawn``/``func_detail`` brushes, solid
  ``ConvexBrush`` architecture, structures, and solid ``.mprefab``/``prop_static``
  roofs.
- Conservative multi-point sampling per cell + multi-pass downward cavity peeling:
  cells covering an interior cavity (bunker, hangar, avalanche gallery, bridge) lift
  ``bottom_z`` strictly above ``z_top + roof_clearance_hu`` so precipitation lands
  realistically on top of roofs with **0 particles inside interiors**.
- Commander-camera ceiling cap (``ceiling_z_hu``): caps top of weather volumes and
  omits cells where mountain peaks protrude above ``ceiling_z_hu - min_volume_height_hu``.
- Greedy deterministic 2D maximal-rectangle merge into a minimal count of
  non-overlapping ``tools/toolstrigger`` ``ConvexBrush`` boxes bundled into ONE
  single edict-saving ``func_precipitation`` ``BrushEntityRecord`` with idempotent
  tag-based refresh/clear in 1 Undo step.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .brush_entities import (
    BrushEntityRecord,
    brush_entities_map,
    effective_brush_physics_class,
    next_brush_entity_id,
    prune_orphaned_brush_entities,
)
from .convex_brush import (
    CONVEX_BRUSH_SAFE_COORD_LIMIT_HU,
    ConvexBrush,
    build_convex_brushes_collision_mesh,
    next_convex_brush_id,
)
from .convex_brush_builders import make_box_brush
from .convex_brush_uv import TOOL_TRIGGER, material_basename
from .mprefab_geometry import collect_mprefab_playtest_obbs, collect_vmf_mprefab_playtest_obbs
from .scene.bvh import TriangleBVH
from .scene.bvh_native import raycast_bvh_batch
from .scene.interfaces import SceneBounds, TriangleMeshData
from .scene.vmf_collision_ghost import collect_vmf_solid_prop_playtest_obbs
from .scene.vmf_structures import build_vmf_structure_geometry, extract_vmf_structures
from .structures import StructurePrism, build_structure_geometry

if TYPE_CHECKING:
    from .project_state import ProjectState
    from .scene.overlay import VmfOverlayDocument
    from .scene.vmf_backend import VmfOverlaySceneBackend
    from .terrain.results import TerrainResult

WEATHER_GENERATOR_TAG_KEY: str = "_mapire_generator"
WEATHER_GENERATOR_TAG_VALUE: str = "outdoor_weather_v1"
WEATHER_DEFAULT_TARGETNAME: str = "mapire_outdoor_weather"
WEATHER_BRUSH_LABEL: str = "Outdoor Weather"

WEATHER_GRID_HU: int = 16
DEFAULT_WEATHER_CELL_SIZE_HU: int = 128
MIN_WEATHER_CELL_SIZE_HU: int = 32
MAX_WEATHER_CELL_SIZE_HU: int = 1024
MAX_MERGED_BRUSH_SPAN_HU: float = 8192.0
_MAX_PEEL_PASSES: int = 6
_PEEL_STEP_HU: float = 1.0
_SURFACE_DEDUPE_HU: float = 0.5
_GRID_EPS_HU: float = 1e-3

_IGNORED_ROOF_TOOL_BASENAMES: frozenset[str] = frozenset((
    "toolsskybox", "toolsskybox2d", "toolstrigger", "toolsclip", "toolsplayerclip",
    "toolsinvisible", "toolsinvisibleladder", "toolshint", "toolsskip",
    "toolsareaportal", "toolsoccluder", "toolsfog", "toolsblocklight", "toolsblockbullets", "toolsblack",
))

# Canonical Source 2013 / Empires func_precipitation preciptype choices
WEATHER_PRECIP_CHOICES: tuple[tuple[str, str, str, int], ...] = (
    ("0", "Rain", "180 200 220", 65),
    ("1", "Snow", "225 235 248", 60),
    ("2", "Ash", "165 158 150", 45),
    ("3", "Snowfall", "232 242 252", 70),
    ("4", "Particle Rain", "180 200 220", 65),
    ("5", "Particle Snow", "225 235 248", 60),
)

_PRECIP_ALIAS_MAP: dict[str, tuple[str, str, str, int]] = {}
for _code, _label, _color, _dens in WEATHER_PRECIP_CHOICES:
    _PRECIP_ALIAS_MAP[_code] = (_code, _label, _color, _dens)
    _PRECIP_ALIAS_MAP[_label.lower()] = (_code, _label, _color, _dens)
    _PRECIP_ALIAS_MAP[_label.lower().replace(" ", "_")] = (_code, _label, _color, _dens)


def normalize_precip_type(raw: str | int | None) -> tuple[str, str, str, int]:
    """Normalize *raw* precipitation type to ``(code, label, default_rgb, default_density)``."""
    token = str(raw if raw is not None else "snow").strip().lower().replace("-", "_")
    entry = _PRECIP_ALIAS_MAP.get(token)
    if entry is None:
        valid = ", ".join(f"{c}={lbl}" for c, lbl, _, _ in WEATHER_PRECIP_CHOICES)
        raise ValueError(f"Unsupported preciptype {raw!r}; expected one of: {valid}")
    return entry


def _snap_to_16(val: float) -> float:
    return float(round(float(val) / WEATHER_GRID_HU) * WEATHER_GRID_HU)


def _ceil_to_grid(val: float, step: float) -> float:
    s = max(float(WEATHER_GRID_HU), float(step))
    return float(math.ceil((float(val) - _GRID_EPS_HU) / s) * s)


def _floor_to_grid(val: float, step: float) -> float:
    s = max(float(WEATHER_GRID_HU), float(step))
    return float(math.floor((float(val) + _GRID_EPS_HU) / s) * s)


def _clamp_coord(val: float) -> float:
    lim = float(CONVEX_BRUSH_SAFE_COORD_LIMIT_HU)
    return max(-lim, min(lim, float(val)))


def _snap_cell_size(cell_size_hu: int | float) -> int:
    raw = max(MIN_WEATHER_CELL_SIZE_HU, min(MAX_WEATHER_CELL_SIZE_HU, int(round(float(cell_size_hu)))))
    return max(MIN_WEATHER_CELL_SIZE_HU, int(round(raw / WEATHER_GRID_HU) * WEATHER_GRID_HU))


def _snap_z_bucket(z_bucket_hu: float) -> float:
    raw = max(float(WEATHER_GRID_HU), min(256.0, float(z_bucket_hu)))
    return float(max(WEATHER_GRID_HU, int(round(raw / WEATHER_GRID_HU) * WEATHER_GRID_HU)))


@dataclass(frozen=True)
class OutdoorWeatherConfig:
    """Deterministic configuration for roof-aware ``func_precipitation`` generation."""

    preciptype: str = "snow"
    density: int = 60
    rendercolor: str = ""
    ceiling_z_hu: float | None = None
    cell_size_hu: int = DEFAULT_WEATHER_CELL_SIZE_HU
    bounds_xy: tuple[float, float, float, float] | None = None
    roof_clearance_hu: float = 16.0
    ground_embed_hu: float = 32.0
    cavity_threshold_hu: float = 48.0
    z_bucket_hu: float = 32.0
    min_volume_height_hu: float = 64.0
    targetname: str = WEATHER_DEFAULT_TARGETNAME

    def normalized(self) -> "OutdoorWeatherConfig":
        code, _lbl, def_rgb, _def_dens = normalize_precip_type(self.preciptype)
        dens = max(1, min(100, int(round(float(self.density)))))
        rgb = str(self.rendercolor or "").strip() or def_rgb
        cell = _snap_cell_size(self.cell_size_hu)
        z_buck = _snap_z_bucket(self.z_bucket_hu)
        roof_clr = max(4.0, min(256.0, float(self.roof_clearance_hu)))
        gnd_emb = max(0.0, min(256.0, float(self.ground_embed_hu)))
        cav_thr = max(16.0, min(512.0, float(self.cavity_threshold_hu)))
        min_h = max(float(WEATHER_GRID_HU), min(1024.0, float(self.min_volume_height_hu)))
        ceil_z = None if self.ceiling_z_hu is None else _clamp_coord(_snap_to_16(float(self.ceiling_z_hu)))
        bxy = None
        if self.bounds_xy is not None:
            x0, y0, x1, y1 = (float(v) for v in self.bounds_xy)
            if x0 > x1:
                x0, x1 = x1, x0
            if y0 > y1:
                y0, y1 = y1, y0
            bxy = (_clamp_coord(x0), _clamp_coord(y0), _clamp_coord(x1), _clamp_coord(y1))
        tname = str(self.targetname or WEATHER_DEFAULT_TARGETNAME).strip() or WEATHER_DEFAULT_TARGETNAME
        return OutdoorWeatherConfig(
            preciptype=code, density=dens, rendercolor=rgb, ceiling_z_hu=ceil_z,
            cell_size_hu=cell, bounds_xy=bxy, roof_clearance_hu=roof_clr,
            ground_embed_hu=gnd_emb, cavity_threshold_hu=cav_thr,
            z_bucket_hu=z_buck, min_volume_height_hu=min_h, targetname=tname,
        )


@dataclass(frozen=True)
class OutdoorWeatherResult:
    """Complete deterministic output of one roof-aware weather generation pass."""

    entity: BrushEntityRecord | None
    brushes: tuple[ConvexBrush, ...]
    next_brushes: tuple[ConvexBrush, ...]
    next_brush_entities: tuple[BrushEntityRecord, ...]
    replaced_previous_solids: int
    scanned_cells: int
    active_cells: int
    roofed_cells: int
    skipped_peak_cells: int
    solid_count: int
    ceiling_z_hu: float
    cell_size_hu: int
    bounds_xy: tuple[float, float, float, float]
    preciptype: str
    preciptype_name: str
    density: int

    @property
    def brush_entity_id(self) -> str | None:
        return self.entity.brush_entity_id if self.entity is not None else None

    @property
    def replaced_previous(self) -> bool:
        return self.replaced_previous_solids > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "brush_entity_id": self.brush_entity_id,
            "preciptype": self.preciptype_name.lower(),
            "preciptype_code": self.preciptype,
            "density": int(self.density),
            "ceiling_z_hu": round(float(self.ceiling_z_hu), 2),
            "cell_size_hu": int(self.cell_size_hu),
            "bounds_xy": [round(float(v), 2) for v in self.bounds_xy],
            "solid_count": int(self.solid_count),
            "solid_brush_ids": [b.brush_id for b in self.brushes],
            "scanned_cells": int(self.scanned_cells),
            "active_cells": int(self.active_cells),
            "roofed_cells": int(self.roofed_cells),
            "skipped_peak_cells": int(self.skipped_peak_cells),
            "replaced_previous": self.replaced_previous,
            "replaced_previous_solids": int(self.replaced_previous_solids),
        }


# ------------------------------------------------------------------ Idempotent Entity Helpers


def is_generated_weather_entity(record: BrushEntityRecord) -> bool:
    """Return True if *record* is the Mapire-managed ``func_precipitation`` ensemble."""
    return (
        record.classname == "func_precipitation"
        and record.get_property(WEATHER_GENERATOR_TAG_KEY, "") == WEATHER_GENERATOR_TAG_VALUE
    )


def find_generated_weather_entity(
    brush_entities: Sequence[BrushEntityRecord],
) -> BrushEntityRecord | None:
    """Find the active Mapire-generated outdoor weather ``BrushEntityRecord``, if any."""
    for rec in brush_entities:
        if is_generated_weather_entity(rec):
            return rec
    return None


def clear_outdoor_weather_collections(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...], int]:
    """Strip any Mapire-generated weather entity and all of its member brushes."""
    weather_ids = {rec.brush_entity_id for rec in brush_entities if is_generated_weather_entity(rec)}
    if not weather_ids:
        return tuple(brushes), tuple(brush_entities), 0
    kept_brushes = tuple(br for br in brushes if br.brush_entity_id not in weather_ids)
    removed_solids = len(brushes) - len(kept_brushes)
    kept_entities = prune_orphaned_brush_entities(
        kept_brushes,
        tuple(rec for rec in brush_entities if rec.brush_entity_id not in weather_ids),
    )
    return kept_brushes, kept_entities, removed_solids


def clear_outdoor_weather_for_vmf(overlay: VmfOverlayDocument) -> tuple[VmfOverlayDocument, int]:
    """Return ``(updated_overlay, removed_solid_count)`` with generated weather removed."""
    nb, ne, removed = clear_outdoor_weather_collections(overlay.convex_brushes, overlay.brush_entities)
    if removed == 0 and len(ne) == len(overlay.brush_entities):
        return overlay, 0
    return overlay.with_brushes_and_entities(nb, ne), removed


def clear_outdoor_weather_for_procedural(state: ProjectState) -> tuple[ProjectState, int]:
    """Return ``(updated_state, removed_solid_count)`` with generated weather removed."""
    nb, ne, removed = clear_outdoor_weather_collections(state.convex_brushes, state.brush_entities)
    if removed == 0 and len(ne) == len(state.brush_entities):
        return state, 0
    return replace(state, convex_brushes=nb, brush_entities=ne), removed


# ------------------------------------------------------------------ Solid Roof Mesh Builders


_HEX_TRI_INDICES: tuple[tuple[int, int, int], ...] = (
    # Bottom face (normal -Z): corners 0..3 are CCW from +Z -> CW from +Z = outward -Z
    (0, 3, 2), (0, 2, 1),
    # Top face (normal +Z): corners 4..7 are CCW from +Z
    (4, 5, 6), (4, 6, 7),
    # Side faces (outward CCW)
    (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6),
    (3, 0, 4), (3, 4, 7),
)


def _prisms_to_mesh_parts(prisms: Sequence[StructurePrism]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    v_parts, i_parts = [], []
    tri_tmpl = np.asarray(_HEX_TRI_INDICES, dtype=np.int32)
    for prism in prisms:
        if len(prism.corners) != 8:
            continue
        pts = np.asarray(prism.corners, dtype=np.float32)
        if np.all(np.isfinite(pts)):
            v_parts.append(pts)
            i_parts.append(tri_tmpl)
    return v_parts, i_parts


def _obbs_to_mesh_parts(
    obbs: Sequence[tuple[float, float, float, float, float, float, float, float]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Convert ``PlaytestSolidObb`` tuples ``(cx, cy, cos_t, sin_t, hx, hy, z0, z1)`` to outward triangles."""
    v_parts, i_parts = [], []
    tri_tmpl = np.asarray(_HEX_TRI_INDICES, dtype=np.int32)
    for cx, cy, cos_t, sin_t, hx, hy, z0, z1 in obbs:
        if hx <= 1e-2 or hy <= 1e-2 or z1 - z0 <= 1e-2:
            continue
        ux, uy = float(cos_t) * float(hx), float(sin_t) * float(hx)
        vx, vy = -float(sin_t) * float(hy), float(cos_t) * float(hy)
        c0, c1, c2, c3 = (cx - ux - vx, cy - uy - vy), (cx + ux - vx, cy + uy - vy), (cx + ux + vx, cy + uy + vy), (cx - ux + vx, cy - uy + vy)
        pts = np.array(
            [(*c0, z0), (*c1, z0), (*c2, z0), (*c3, z0), (*c0, z1), (*c1, z1), (*c2, z1), (*c3, z1)],
            dtype=np.float32,
        )
        if np.all(np.isfinite(pts)):
            v_parts.append(pts)
            i_parts.append(tri_tmpl)
    return v_parts, i_parts


def _filter_solid_roof_brushes(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
) -> tuple[ConvexBrush, ...]:
    """Keep only solid architectural brushes (strictly excluding nonsolid/skybox/clip/weather)."""
    ent_map = brush_entities_map(brush_entities)
    out: list[ConvexBrush] = []
    for br in brushes:
        if effective_brush_physics_class(br, ent_map) != "solid":
            continue
        bases = {material_basename(f.material) for f in br.faces}
        if not bases or bases <= _IGNORED_ROOF_TOOL_BASENAMES:
            continue
        if "toolsskybox" in bases or "toolsskybox2d" in bases:
            continue
        out.append(br)
    return tuple(out)


def _merge_mesh_parts(
    base_mesh: TriangleMeshData | None,
    v_parts: Sequence[np.ndarray],
    i_parts: Sequence[np.ndarray],
) -> TriangleMeshData:
    verts_all: list[np.ndarray] = []
    idx_all: list[np.ndarray] = []
    v_offset = 0
    if base_mesh is not None and base_mesh.triangle_count > 0:
        verts_all.append(np.ascontiguousarray(base_mesh.vertices, dtype=np.float32))
        idx_all.append(np.ascontiguousarray(base_mesh.indices, dtype=np.int32))
        v_offset = int(base_mesh.vertices.shape[0])
    for vp, ip in zip(v_parts, i_parts):
        verts_all.append(vp)
        idx_all.append(ip + v_offset)
        v_offset += int(vp.shape[0])
    if not idx_all:
        return TriangleMeshData(
            vertices=np.zeros((0, 3), dtype=np.float32), indices=np.zeros((0, 3), dtype=np.int32),
            surface_kinds=np.zeros((0,), dtype=np.uint8), source_ids=np.zeros((0,), dtype=np.int32),
            face_colors=np.zeros((0, 3), dtype=np.float32),
        )
    verts = np.ascontiguousarray(np.vstack(verts_all), dtype=np.float32)
    indices = np.ascontiguousarray(np.vstack(idx_all), dtype=np.int32)
    n_tris = int(indices.shape[0])
    return TriangleMeshData(
        vertices=verts, indices=indices,
        surface_kinds=np.full((n_tris,), TriangleMeshData.KIND_WORLD_BRUSH, dtype=np.uint8),
        source_ids=np.full((n_tris,), -1, dtype=np.int32),
        face_colors=np.zeros((n_tris, 3), dtype=np.float32),
    )


def _build_bvh_from_parts(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    prisms: Sequence[StructurePrism],
    obbs: Sequence[tuple[float, float, float, float, float, float, float, float]],
) -> TriangleBVH | None:
    solid_brushes = _filter_solid_roof_brushes(brushes, brush_entities)
    brush_mesh = (
        build_convex_brushes_collision_mesh(solid_brushes, physics_classes=("solid",), brush_entities=brush_entities)
        if solid_brushes else None
    )
    vp1, ip1 = _prisms_to_mesh_parts(prisms)
    vp2, ip2 = _obbs_to_mesh_parts(obbs)
    merged = _merge_mesh_parts(brush_mesh, [*vp1, *vp2], [*ip1, *ip2])
    return TriangleBVH(merged, leaf_size=16) if merged.triangle_count > 0 else None


# ------------------------------------------------------------------ Multi-Pass BVH Roof & Cavity Scan


def _batch_raycast_sub_bvhs(
    sub_bvhs: Sequence[TriangleBVH],
    origins: np.ndarray,
    directions: np.ndarray,
    max_dist: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast downward rays across *sub_bvhs* using ``raycast_bvh_batch`` with XY-bounds pre-cull."""
    n = int(origins.shape[0])
    best_t = np.full((n,), np.inf, dtype=np.float32)
    best_z = np.full((n,), np.nan, dtype=np.float32)
    best_nz = np.zeros((n,), dtype=np.float32)
    if n == 0 or not sub_bvhs:
        return best_t, best_z, best_nz

    ox, oy = origins[:, 0], origins[:, 1]
    for sb in sub_bvhs:
        if sb.triangle_count == 0:
            continue
        b = sb.bounds
        in_xy = (ox >= b.min_x - 1.0) & (ox <= b.max_x + 1.0) & (oy >= b.min_y - 1.0) & (oy <= b.max_y + 1.0)
        if not np.any(in_xy):
            continue
        if bool(np.all(in_xy)):
            t_arr, pos_arr, norm_arr, _sl, _k, _sid = raycast_bvh_batch(
                sb, origins, directions, max_dist, min_dist=1e-3, ignore_water=False
            )
            better = np.isfinite(t_arr) & (t_arr < best_t)
            if np.any(better):
                best_t[better], best_z[better], best_nz[better] = t_arr[better], pos_arr[better, 2], norm_arr[better, 2]
        else:
            idx = np.nonzero(in_xy)[0]
            t_sub, pos_sub, norm_sub, _sl, _k, _sid = raycast_bvh_batch(
                sb, origins[idx], directions[idx], max_dist, min_dist=1e-3, ignore_water=False
            )
            better = np.isfinite(t_sub) & (t_sub < best_t[idx])
            if np.any(better):
                hit_idx = idx[better]
                best_t[hit_idx], best_z[hit_idx], best_nz[hit_idx] = t_sub[better], pos_sub[better, 2], norm_sub[better, 2]

    return best_t, best_z, best_nz


def _scan_points_roof_and_cavity(
    sample_xy: np.ndarray,
    sub_bvhs: Sequence[TriangleBVH],
    *,
    ray_top_z: float,
    ray_bottom_z: float,
    cavity_threshold_hu: float,
    terrain_z: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Peel downward solid layers at *sample_xy* and return ``(has_hit, z_top, has_cavity)``."""
    n = int(sample_xy.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=bool), np.full((0,), np.nan, dtype=np.float64), np.zeros((0,), dtype=bool)

    max_dist = max(256.0, float(ray_top_z) - float(ray_bottom_z) + 256.0)
    down_dir = np.zeros((n, 3), dtype=np.float32)
    down_dir[:, 2] = -1.0

    max_layers = _MAX_PEEL_PASSES + (1 if terrain_z is not None else 0)
    hit_z_layers = np.full((n, max_layers), np.nan, dtype=np.float64)
    hit_nz_layers = np.zeros((n, max_layers), dtype=np.float64)
    hit_counts = np.zeros((n,), dtype=np.int32)
    cur_z = np.full((n,), float(ray_top_z), dtype=np.float32)
    active = np.ones((n,), dtype=bool) if sub_bvhs else np.zeros((n,), dtype=bool)

    for _pass_idx in range(_MAX_PEEL_PASSES):
        act_idx = np.nonzero(active)[0]
        if act_idx.size == 0:
            break
        origins = np.column_stack((sample_xy[act_idx, 0], sample_xy[act_idx, 1], cur_z[act_idx])).astype(np.float32)
        rem_dist = max(64.0, min(max_dist, float(np.max(cur_z[act_idx])) - float(ray_bottom_z) + 64.0))
        t_arr, z_arr, nz_arr = _batch_raycast_sub_bvhs(sub_bvhs, origins, down_dir[: act_idx.size], rem_dist)
        got = np.isfinite(t_arr) & np.isfinite(z_arr)
        if np.any(~got):
            active[act_idx[~got]] = False
        if not np.any(got):
            break
        hit_global = act_idx[got]
        z_q = np.round(z_arr[got].astype(np.float64), 2)
        slot = hit_counts[hit_global]
        hit_z_layers[hit_global, slot] = z_q
        hit_nz_layers[hit_global, slot] = nz_arr[got].astype(np.float64)
        hit_counts[hit_global] = slot + 1
        next_z = (z_q - _PEEL_STEP_HU).astype(np.float32)
        cur_z[hit_global] = next_z
        if np.any(next_z <= float(ray_bottom_z)):
            active[hit_global[next_z <= float(ray_bottom_z)]] = False

    if terrain_z is not None:
        tz = np.round(np.asarray(terrain_z, dtype=np.float64), 2)
        t_idx = np.nonzero(np.isfinite(tz))[0]
        if t_idx.size > 0:
            slot = hit_counts[t_idx]
            hit_z_layers[t_idx, slot] = tz[t_idx]
            hit_nz_layers[t_idx, slot] = 1.0
            hit_counts[t_idx] = slot + 1

    has_hit = hit_counts > 0
    z_top = np.full((n,), np.nan, dtype=np.float64)
    has_cavity = np.zeros((n,), dtype=bool)
    cav_thr = float(cavity_threshold_hu)
    single_mask = hit_counts == 1
    if np.any(single_mask):
        z_top[single_mask] = hit_z_layers[single_mask, 0]

    for i in np.nonzero(hit_counts >= 2)[0].tolist():
        cnt = int(hit_counts[i])
        zs, nzs = hit_z_layers[i, :cnt], hit_nz_layers[i, :cnt]
        order = np.lexsort((-nzs, -zs))
        sz, snz = zs[order], nzs[order]
        z_top[i] = float(sz[0])
        prev_z, prev_nz, cavity = float(sz[0]), float(snz[0]), False
        for k in range(1, cnt):
            cur_zk, cur_nzk = float(sz[k]), float(snz[k])
            gap = prev_z - cur_zk
            if gap <= _SURFACE_DEDUPE_HU and (prev_nz * cur_nzk > 0.0):
                continue
            if gap > cav_thr and (prev_nz < -0.1 or (prev_nz > 0.1 and cur_nzk > 0.1)):
                cavity = True
                break
            prev_z, prev_nz = cur_zk, cur_nzk
        has_cavity[i] = cavity
    return has_hit, z_top, has_cavity


# ------------------------------------------------------------------ 2D Maximal-Rectangle Merge


def _merge_bucket_grid_to_rects(
    bucket_grid: np.ndarray,
    *,
    cell_size_hu: int,
    empty_sentinel: int = -999999,
) -> list[tuple[int, int, int, int, int]]:
    """Deterministically partition *bucket_grid* ``(ny, nx)`` into minimal non-overlapping rectangles.

    Returns ``[(c0, r0, c1, r1, bottom_z_int), ...]`` where ``[c0, c1) x [r0, r1)``
    are cell index intervals and ``bottom_z_int`` is the quantized bottom elevation (HU).
    """
    ny, nx = bucket_grid.shape
    max_cells = max(1, int(MAX_MERGED_BRUSH_SPAN_HU // max(1, cell_size_hu)))
    visited = bucket_grid == empty_sentinel
    rects: list[tuple[int, int, int, int, int]] = []

    for r in range(ny):
        for c in range(nx):
            if visited[r, c]:
                continue
            val = int(bucket_grid[r, c])

            # Candidate A: expand right first, then down.
            w1 = 1
            c_lim = min(nx, c + max_cells)
            while c + w1 < c_lim and not visited[r, c + w1] and int(bucket_grid[r, c + w1]) == val:
                w1 += 1
            h1 = 1
            r_lim = min(ny, r + max_cells)
            while r + h1 < r_lim:
                row_slice = bucket_grid[r + h1, c : c + w1]
                vis_slice = visited[r + h1, c : c + w1]
                if bool(np.any(vis_slice)) or not bool(np.all(row_slice == val)):
                    break
                h1 += 1

            # Candidate B: expand down first, then right.
            h2 = 1
            while r + h2 < r_lim and not visited[r + h2, c] and int(bucket_grid[r + h2, c]) == val:
                h2 += 1
            w2 = 1
            while c + w2 < c_lim:
                col_slice = bucket_grid[r : r + h2, c + w2]
                vis_slice = visited[r : r + h2, c + w2]
                if bool(np.any(vis_slice)) or not bool(np.all(col_slice == val)):
                    break
                w2 += 1

            if w2 * h2 > w1 * h1:
                w, h = w2, h2
            else:
                w, h = w1, h1

            visited[r : r + h, c : c + w] = True
            rects.append((c, r, c + w, r + h, val))

    return rects


# ------------------------------------------------------------------ Shared Core Generator


def _compute_grid_bounds(
    bounds_xy: tuple[float, float, float, float],
    cell_size_hu: int,
) -> tuple[float, float, int, int, tuple[float, float, float, float]]:
    x0, y0, x1, y1 = bounds_xy
    cs = float(cell_size_hu)
    gx0 = _clamp_coord(math.floor((x0 + _GRID_EPS_HU) / WEATHER_GRID_HU) * WEATHER_GRID_HU)
    gy0 = _clamp_coord(math.floor((y0 + _GRID_EPS_HU) / WEATHER_GRID_HU) * WEATHER_GRID_HU)
    gx1 = _clamp_coord(math.ceil((x1 - _GRID_EPS_HU) / WEATHER_GRID_HU) * WEATHER_GRID_HU)
    gy1 = _clamp_coord(math.ceil((y1 - _GRID_EPS_HU) / WEATHER_GRID_HU) * WEATHER_GRID_HU)
    nx = max(1, int(math.ceil((gx1 - gx0) / cs)))
    ny = max(1, int(math.ceil((gy1 - gy0) / cs)))
    # Clamp outer edge to safe Hammer limit so the last cell never exceeds ±16288 HU.
    eff_x1 = min(float(CONVEX_BRUSH_SAFE_COORD_LIMIT_HU), gx0 + nx * cs)
    eff_y1 = min(float(CONVEX_BRUSH_SAFE_COORD_LIMIT_HU), gy0 + ny * cs)
    nx = max(1, int(math.floor((eff_x1 - gx0 + _GRID_EPS_HU) / cs)))
    ny = max(1, int(math.floor((eff_y1 - gy0 + _GRID_EPS_HU) / cs)))
    eff_x1 = gx0 + nx * cs
    eff_y1 = gy0 + ny * cs
    return gx0, gy0, nx, ny, (gx0, gy0, eff_x1, eff_y1)


def _generate_weather_core(
    *,
    raw_bounds_xy: tuple[float, float, float, float],
    scan_z_min: float,
    scan_z_max: float,
    skybox_ceiling_cap_z: float | None,
    sub_bvhs: Sequence[TriangleBVH],
    existing_brushes: Sequence[ConvexBrush],
    existing_entities: Sequence[BrushEntityRecord],
    config: OutdoorWeatherConfig,
    terrain_sampler_fn: Any | None = None,
) -> OutdoorWeatherResult:
    cfg = config.normalized()
    code, label, _def_rgb, _def_dens = normalize_precip_type(cfg.preciptype)
    cs = cfg.cell_size_hu

    gx0, gy0, nx, ny, eff_bounds_xy = _compute_grid_bounds(raw_bounds_xy, cs)
    n_cells = nx * ny

    # 9-point strictly-interior sampling per cell (3x3 inset) so zero rays graze 16-HU wall planes
    # and zero roof eaves or narrow avalanche gallery edges are ever clipped.
    inset = min(2.0, float(cs) * 0.0625)
    offsets_1d = np.array([inset, 0.5 * float(cs), float(cs) - inset], dtype=np.float64)
    ox_9, oy_9 = np.meshgrid(offsets_1d, offsets_1d)
    ox_9 = ox_9.reshape(-1)  # (9,)
    oy_9 = oy_9.reshape(-1)  # (9,)

    cell_x0 = gx0 + np.arange(nx, dtype=np.float64) * float(cs)
    cell_y0 = gy0 + np.arange(ny, dtype=np.float64) * float(cs)
    grid_x0, grid_y0 = np.meshgrid(cell_x0, cell_y0)  # (ny, nx)
    sx = (grid_x0[:, :, None] + ox_9[None, None, :]).reshape(-1)
    sy = (grid_y0[:, :, None] + oy_9[None, None, :]).reshape(-1)
    sample_xy = np.column_stack((sx, sy)).astype(np.float32)

    terrain_z: np.ndarray | None = None
    if terrain_sampler_fn is not None:
        terrain_z = np.asarray(terrain_sampler_fn(sx, sy), dtype=np.float64)

    has_hit, z_top_pts, has_cav_pts = _scan_points_roof_and_cavity(
        sample_xy,
        sub_bvhs,
        ray_top_z=float(scan_z_max) + 256.0,
        ray_bottom_z=float(scan_z_min) - 256.0,
        cavity_threshold_hu=cfg.cavity_threshold_hu,
        terrain_z=terrain_z,
    )

    hit_c = has_hit.reshape(ny, nx, 9)
    z_c = z_top_pts.reshape(ny, nx, 9)
    cav_c = has_cav_pts.reshape(ny, nx, 9)

    any_hit = np.any(hit_c, axis=2)
    cell_has_cavity = np.any(hit_c & cav_c, axis=2)

    # Compute per-cell max & min valid Z safely without NaN warnings.
    z_for_max = np.where(hit_c, z_c, -np.inf)
    z_for_min = np.where(hit_c, z_c, np.inf)
    cell_z_max = np.max(z_for_max, axis=2)
    cell_z_min = np.min(z_for_min, axis=2)

    # Resolve Commander-camera ceiling cap when omitted.
    if cfg.ceiling_z_hu is not None:
        ceiling_z = float(cfg.ceiling_z_hu)
        if skybox_ceiling_cap_z is not None and ceiling_z > skybox_ceiling_cap_z:
            ceiling_z = _floor_to_grid(skybox_ceiling_cap_z, float(WEATHER_GRID_HU))
    else:
        valid_zs = cell_z_min[any_hit & np.isfinite(cell_z_min)]
        ref_z = float(np.percentile(valid_zs, 75)) if valid_zs.size > 0 else float(scan_z_min)
        auto_ceil = _ceil_to_grid(ref_z + 1024.0, float(WEATHER_GRID_HU))
        if skybox_ceiling_cap_z is not None:
            auto_ceil = min(auto_ceil, _floor_to_grid(skybox_ceiling_cap_z, float(WEATHER_GRID_HU)))
        ceiling_z = _clamp_coord(_snap_to_16(auto_ceil))

    empty_sentinel = -999999
    bucket_grid = np.full((ny, nx), empty_sentinel, dtype=np.int32)
    active_cells = 0
    roofed_cells = 0
    skipped_peak_cells = 0

    for r in range(ny):
        for c in range(nx):
            if not bool(any_hit[r, c]):
                continue
            is_roofed = bool(cell_has_cavity[r, c])
            z_hi = float(cell_z_max[r, c])
            z_lo = float(cell_z_min[r, c])
            if is_roofed:
                bottom_z = _ceil_to_grid(z_hi + cfg.roof_clearance_hu, cfg.z_bucket_hu)
                ref_surface_z = z_hi
            else:
                bottom_z = _floor_to_grid(z_lo - cfg.ground_embed_hu, cfg.z_bucket_hu)
                ref_surface_z = z_lo
            bottom_z = _clamp_coord(bottom_z)

            # Omit mountain peaks or tall structures protruding above ceiling - min_volume_height.
            if (ceiling_z - ref_surface_z) < cfg.min_volume_height_hu or (ceiling_z - bottom_z) < cfg.min_volume_height_hu:
                skipped_peak_cells += 1
                continue
            bucket_grid[r, c] = int(round(bottom_z))
            active_cells += 1
            if is_roofed:
                roofed_cells += 1

    rects = _merge_bucket_grid_to_rects(bucket_grid, cell_size_hu=cs, empty_sentinel=empty_sentinel)

    # Idempotent replacement: reuse existing weather entity ID if present so references stay stable.
    prev_entity = find_generated_weather_entity(existing_entities)
    base_brushes, base_entities, replaced_solids = clear_outdoor_weather_collections(
        existing_brushes, existing_entities
    )

    def _finish(
        entity: BrushEntityRecord | None,
        created: tuple[ConvexBrush, ...],
        nxt_b: tuple[ConvexBrush, ...],
        nxt_e: tuple[BrushEntityRecord, ...],
    ) -> OutdoorWeatherResult:
        return OutdoorWeatherResult(
            entity=entity, brushes=created, next_brushes=nxt_b, next_brush_entities=nxt_e,
            replaced_previous_solids=replaced_solids, scanned_cells=n_cells,
            active_cells=active_cells, roofed_cells=roofed_cells,
            skipped_peak_cells=skipped_peak_cells, solid_count=len(created),
            ceiling_z_hu=ceiling_z, cell_size_hu=cs, bounds_xy=eff_bounds_xy,
            preciptype=code, preciptype_name=label, density=cfg.density,
        )

    if not rects:
        return _finish(None, (), base_brushes, base_entities)

    ent_id = prev_entity.brush_entity_id if prev_entity is not None else next_brush_entity_id(base_entities)
    weather_entity = BrushEntityRecord(
        brush_entity_id=ent_id,
        classname="func_precipitation",
        properties=(
            (WEATHER_GENERATOR_TAG_KEY, WEATHER_GENERATOR_TAG_VALUE),
            ("_mapire_weather_ceiling_z", str(int(round(ceiling_z)))),
            ("_mapire_weather_cell_size", str(int(cs))),
            ("preciptype", code),
            ("renderamt", str(cfg.density)),
            ("rendercolor", cfg.rendercolor),
            ("targetname", cfg.targetname),
        ),
    )

    pool: list[ConvexBrush] = list(base_brushes)
    new_brushes: list[ConvexBrush] = []
    for c0, r0, c1, r1, bot_z in rects:
        bx0 = _clamp_coord(_snap_to_16(gx0 + c0 * float(cs)))
        bx1 = _clamp_coord(_snap_to_16(gx0 + c1 * float(cs)))
        by0 = _clamp_coord(_snap_to_16(gy0 + r0 * float(cs)))
        by1 = _clamp_coord(_snap_to_16(gy0 + r1 * float(cs)))
        bz0 = _clamp_coord(_snap_to_16(float(bot_z)))
        bz1 = _clamp_coord(_snap_to_16(ceiling_z))
        if (bx1 - bx0) < float(WEATHER_GRID_HU) or (by1 - by0) < float(WEATHER_GRID_HU) or (bz1 - bz0) < float(WEATHER_GRID_HU):
            continue
        br = replace(
            make_box_brush(
                next_convex_brush_id(pool),
                (bx0, by0, bz0),
                (bx1, by1, bz1),
                material=TOOL_TRIGGER,
                target_class="func_detail",
                auto_nodraw_hidden=False,
                label=WEATHER_BRUSH_LABEL,
                group_id=ent_id,
            ),
            brush_entity_id=ent_id,
        )
        pool.append(br)
        new_brushes.append(br)

    if not new_brushes:
        return _finish(None, (), base_brushes, base_entities)

    next_entities = tuple(sorted((*base_entities, weather_entity), key=lambda e: e.brush_entity_id))
    return _finish(weather_entity, tuple(new_brushes), tuple(pool), next_entities)


# ------------------------------------------------------------------ Public Workflow Entrypoints


def _detect_vmf_skybox_ceiling_cap(
    backend: VmfOverlaySceneBackend,
    bounds: SceneBounds,
    doc: VmfOverlayDocument | None = None,
) -> float | None:
    """Detect upper ``toolsskybox`` lid or enabled cordon top so weather never pokes into void."""
    caps: list[float] = []
    cordon = (doc if doc is not None else backend.overlay).cordon
    if cordon is not None and cordon.enabled:
        caps.append(float(cordon.max_xyz[2]) - 16.0)
    map_w = max(1.0, bounds.width_hu)
    map_h = max(1.0, bounds.height_hu)
    for vol in backend.base_data.inspection_volumes:
        if vol.category != "skybox":
            continue
        vw = float(vol.bounds_max[0]) - float(vol.bounds_min[0])
        vh = float(vol.bounds_max[1]) - float(vol.bounds_min[1])
        # Only horizontal ceiling lids spanning most of the playable map (not vertical border walls).
        if vw >= 0.45 * map_w and vh >= 0.45 * map_h and float(vol.bounds_min[2]) > bounds.min_z + 128.0:
            caps.append(float(vol.bounds_min[2]) - 16.0)
    return min(caps) if caps else None


def generate_outdoor_weather_for_vmf(
    backend: VmfOverlaySceneBackend,
    config: OutdoorWeatherConfig | None = None,
    *,
    overlay: VmfOverlayDocument | None = None,
) -> OutdoorWeatherResult:
    """Generate a single roof-aware ``func_precipitation`` ensemble for a VMF-Overlay scene."""
    cfg = (config or OutdoorWeatherConfig()).normalized()
    doc = overlay if overlay is not None else backend.overlay
    b = backend.surface.bounds

    if cfg.bounds_xy is not None:
        raw_xy = cfg.bounds_xy
    elif doc.cordon is not None and doc.cordon.enabled:
        raw_xy = (
            float(doc.cordon.min_xyz[0]),
            float(doc.cordon.min_xyz[1]),
            float(doc.cordon.max_xyz[0]),
            float(doc.cordon.max_xyz[1]),
        )
    else:
        raw_xy = (float(b.min_x), float(b.min_y), float(b.max_x), float(b.max_y))

    # Collect existing base BVHs (static world/detail + displacements), excluding overlay brush_bvh
    # so we can rebuild overlay brushes with strict toolsskybox/clip/weather filtering.
    sub_bvhs: list[TriangleBVH] = []
    surf_bvh = backend.surface.bvh
    if hasattr(surf_bvh, "static_bvh"):
        for sb in (surf_bvh.static_bvh, surf_bvh.displacement_bvh):
            if sb is not None and sb.triangle_count > 0:
                sub_bvhs.append(sb)
    elif getattr(surf_bvh, "triangle_count", 0) > 0:
        sub_bvhs.append(surf_bvh)

    prisms: list[StructurePrism] = []
    for st in extract_vmf_structures(doc):
        prisms.extend(build_vmf_structure_geometry(st).prisms)

    mp_obbs, _mp_clips = collect_vmf_mprefab_playtest_obbs(doc.mprefab_instances())
    prop_obbs = collect_vmf_solid_prop_playtest_obbs(backend)

    extra_bvh = _build_bvh_from_parts(doc.convex_brushes, doc.brush_entities, prisms, (*mp_obbs, *prop_obbs))
    if extra_bvh is not None:
        sub_bvhs.append(extra_bvh)

    scan_z_min, scan_z_max = float(b.min_z), float(b.max_z)
    for sb in sub_bvhs:
        scan_z_min = min(scan_z_min, float(sb.bounds.min_z))
        scan_z_max = max(scan_z_max, float(sb.bounds.max_z))

    return _generate_weather_core(
        raw_bounds_xy=raw_xy, scan_z_min=scan_z_min, scan_z_max=scan_z_max,
        skybox_ceiling_cap_z=_detect_vmf_skybox_ceiling_cap(backend, b, doc),
        sub_bvhs=sub_bvhs, existing_brushes=doc.convex_brushes, existing_entities=doc.brush_entities,
        config=cfg, terrain_sampler_fn=None,
    )


def generate_outdoor_weather_for_procedural(
    state: ProjectState,
    terrain: TerrainResult,
    config: OutdoorWeatherConfig | None = None,
) -> OutdoorWeatherResult:
    """Generate a single roof-aware ``func_precipitation`` ensemble for a Procedural scene."""
    cfg = (config or OutdoorWeatherConfig()).normalized()
    hf = terrain.heightfield
    raw_xy = cfg.bounds_xy if cfg.bounds_xy is not None else (
        float(hf.min_x_hu), float(hf.min_y_hu), float(hf.max_x_hu), float(hf.max_y_hu)
    )
    prisms: list[StructurePrism] = []
    for st in state.structures:
        prisms.extend(build_structure_geometry(st, hf, water_level_hu=terrain.water_level_hu).prisms)

    mp_obbs, _mp_clips = collect_mprefab_playtest_obbs(state.mprefab_definitions, state.mprefab_instances, hf.sample_world)
    extra_bvh = _build_bvh_from_parts(state.convex_brushes, state.brush_entities, prisms, mp_obbs)
    sub_bvhs: list[TriangleBVH] = [extra_bvh] if extra_bvh is not None else []

    z_min, z_max = float(np.min(hf.values)), float(np.max(hf.values))
    if terrain.water_level_hu is not None:
        z_max = max(z_max, float(terrain.water_level_hu))
    if extra_bvh is not None:
        z_min = min(z_min, float(extra_bvh.bounds.min_z))
        z_max = max(z_max, float(extra_bvh.bounds.max_z))

    water_z = float(terrain.water_level_hu) if terrain.water_level_hu is not None else None
    min_x, min_y, world_w, world_h = float(hf.min_x_hu), float(hf.min_y_hu), float(hf.world_width_hu), float(hf.world_height_hu)

    def _sample_procedural_ground(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        vals = hf.values
        rows, cols = vals.shape
        u = np.clip((xs - min_x) / world_w, 0.0, 1.0) * (cols - 1)
        v = np.clip((ys - min_y) / world_h, 0.0, 1.0) * (rows - 1)
        c0 = np.minimum(np.floor(u).astype(np.int32), cols - 2)
        r0 = np.minimum(np.floor(v).astype(np.int32), rows - 2)
        fu, fv = u - c0, v - r0
        out_z = (
            vals[r0, c0] * (1.0 - fu) * (1.0 - fv) + vals[r0, c0 + 1] * fu * (1.0 - fv)
            + vals[r0 + 1, c0] * (1.0 - fu) * fv + vals[r0 + 1, c0 + 1] * fu * fv
        )
        return np.maximum(out_z, water_z) if water_z is not None else out_z

    return _generate_weather_core(
        raw_bounds_xy=raw_xy, scan_z_min=z_min, scan_z_max=z_max, skybox_ceiling_cap_z=None,
        sub_bvhs=sub_bvhs, existing_brushes=state.convex_brushes, existing_entities=state.brush_entities,
        config=cfg, terrain_sampler_fn=_sample_procedural_ground,
    )


__all__ = [
    "DEFAULT_WEATHER_CELL_SIZE_HU",
    "MAX_WEATHER_CELL_SIZE_HU",
    "MIN_WEATHER_CELL_SIZE_HU",
    "OutdoorWeatherConfig",
    "OutdoorWeatherResult",
    "WEATHER_BRUSH_LABEL",
    "WEATHER_DEFAULT_TARGETNAME",
    "WEATHER_GENERATOR_TAG_KEY",
    "WEATHER_GENERATOR_TAG_VALUE",
    "WEATHER_PRECIP_CHOICES",
    "clear_outdoor_weather_collections",
    "clear_outdoor_weather_for_procedural",
    "clear_outdoor_weather_for_vmf",
    "find_generated_weather_entity",
    "generate_outdoor_weather_for_procedural",
    "generate_outdoor_weather_for_vmf",
    "is_generated_weather_entity",
    "normalize_precip_type",
]
