"""Pure-core roof-aware ``env_cubemap``/``env_soundscape`` placement & adaptive brush ``lightmapscale`` optimizer.

Reuses Mapire's BVH roof/sky raycaster (:mod:`core.weather_volumes`), ``AUTO_CUBEMAP_MARKER_KEY``
(:mod:`core.scene.vmf_vis_helpers`), VBSP 126-luxel safety clamping (:mod:`core.convex_brush_uv` &
:mod:`core.scene.vmf_lightmap_opt`), and 180-degree symmetry helpers across BOTH VMF-Overlay and
Procedural scenes in a single atomic ``1× Ctrl+Z`` transaction.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .brush_entities import BrushEntityRecord, brush_entities_map, effective_brush_physics_class
from .convex_brush import CONVEX_BRUSH_SAFE_COORD_LIMIT_HU, ConvexBrush
from .layout import Point2D, SymmetryMode
from .mprefab_geometry import collect_mprefab_playtest_obbs, collect_vmf_mprefab_playtest_obbs
from .project_state import ProjectState
from .scene.bvh import TriangleBVH
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .scene.vmf_collision_ghost import collect_vmf_solid_prop_playtest_obbs
from .scene.vmf_structures import build_vmf_structure_geometry, extract_vmf_structures
from .scene.vmf_symmetry import mirror_point_and_yaw
from .scene.vmf_vis_helpers import AUTO_CUBEMAP_MARKER_KEY
from .structures import StructurePrism, build_structure_geometry
from .symmetry import symmetric_point
from .terrain.generator import TerrainResult
from .weather_volumes import (
    _batch_raycast_sub_bvhs,
    _build_bvh_from_parts,
    _detect_vmf_skybox_ceiling_cap,
)

DEFAULT_INDOOR_SOUNDSCAPE: str = "coast.bridge_concrete_room"
DEFAULT_OUTDOOR_SOUNDSCAPE: str = "coast.cliffside"
AUTO_ATMOSPHERE_MARKER_KEY: str = "_mapire_auto_atmosphere"
AUTO_SOUNDSCAPE_MARKER_KEY: str = "_mapire_auto_soundscape"
VISOR_HEIGHT_HU: float = 64.0


@dataclass(frozen=True)
class AtmosphereNodesConfig:
    """Deterministic configuration for ``auto_place_atmosphere_nodes``."""

    scan_cell_hu: float = 256.0
    roof_probe_max_z_hu: float = 512.0
    visor_height_hu: float = VISOR_HEIGHT_HU
    cubemap_size: int = 0
    min_cubemap_spacing_hu: float = 512.0
    min_indoor_cubemap_spacing_hu: float = 320.0
    min_soundscape_spacing_hu: float = 512.0
    indoor_soundscape: str = DEFAULT_INDOOR_SOUNDSCAPE
    outdoor_soundscape: str = DEFAULT_OUTDOOR_SOUNDSCAPE
    indoor_soundscape_radius_hu: int = 256
    outdoor_soundscape_radius_hu: int = 512
    max_cubemaps: int = 48
    max_soundscape_pairs: int = 24
    place_cubemaps: bool = True
    place_soundscapes: bool = True
    replace_previous_auto: bool = False
    mirror_180: bool = False
    bounds_xy: tuple[float, float, float, float] | None = None
    anchor_points_hu: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class AtmosphereNodesResult:
    """Deterministic outcome of ``auto_place_atmosphere_nodes``."""

    added_entities: tuple[AddedEntity, ...]
    next_added_entities: tuple[AddedEntity, ...]
    cubemaps_created: int
    indoor_cubemaps_created: int
    outdoor_cubemaps_created: int
    cubemaps_skipped_dedup: int
    soundscapes_created: int
    indoor_soundscapes_created: int
    outdoor_soundscapes_created: int
    soundscape_pairs_created: int
    removed_previous_auto: int
    roofed_samples: int
    outdoor_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_ids": [e.entity_id for e in self.added_entities],
            "cubemaps_created": self.cubemaps_created,
            "indoor_cubemaps_created": self.indoor_cubemaps_created,
            "outdoor_cubemaps_created": self.outdoor_cubemaps_created,
            "cubemaps_skipped_dedup": self.cubemaps_skipped_dedup,
            "soundscapes_created": self.soundscapes_created,
            "indoor_soundscapes_created": self.indoor_soundscapes_created,
            "outdoor_soundscapes_created": self.outdoor_soundscapes_created,
            "soundscape_pairs_created": self.soundscape_pairs_created,
            "removed_previous_auto": self.removed_previous_auto,
            "roofed_samples": self.roofed_samples,
            "outdoor_samples": self.outdoor_samples,
        }


# --------------------------------------------------------------------------- Shared Scene BVH & Ground Helpers


def _build_vmf_scene_bvhs(
    backend: Any,
    doc: VmfOverlayDocument,
) -> tuple[list[TriangleBVH], float, float, float | None]:
    b = backend.surface.bounds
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
    mp_obbs, _ = collect_vmf_mprefab_playtest_obbs(doc.mprefab_instances())
    prop_obbs = collect_vmf_solid_prop_playtest_obbs(backend)
    extra = _build_bvh_from_parts(doc.convex_brushes, doc.brush_entities, prisms, (*mp_obbs, *prop_obbs))
    if extra is not None:
        sub_bvhs.append(extra)
    z_min, z_max = float(b.min_z), float(b.max_z)
    for sb in sub_bvhs:
        z_min = min(z_min, float(sb.bounds.min_z))
        z_max = max(z_max, float(sb.bounds.max_z))
    sky_cap = _detect_vmf_skybox_ceiling_cap(backend, b, doc)
    return sub_bvhs, z_min, z_max, sky_cap


def _build_procedural_scene_bvhs(
    state: ProjectState,
    terrain: TerrainResult | None,
) -> tuple[list[TriangleBVH], float, float, Any]:
    hf = terrain.heightfield if terrain is not None else None
    prisms: list[StructurePrism] = []
    if hf is not None:
        for st in state.structures:
            prisms.extend(build_structure_geometry(st, hf, water_level_hu=terrain.water_level_hu).prisms)
        mp_obbs, _ = collect_mprefab_playtest_obbs(state.mprefab_definitions, state.mprefab_instances, hf.sample_world)
    else:
        mp_obbs = ()
    extra = _build_bvh_from_parts(state.convex_brushes, state.brush_entities, prisms, mp_obbs)
    sub_bvhs: list[TriangleBVH] = [extra] if extra is not None else []
    z_min = float(np.min(hf.values)) if hf is not None else -512.0
    z_max = float(np.max(hf.values)) if hf is not None else 1024.0
    if extra is not None:
        z_min = min(z_min, float(extra.bounds.min_z))
        z_max = max(z_max, float(extra.bounds.max_z))

    def _sample_ground(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        if hf is None:
            return np.zeros((xs.shape[0],), dtype=np.float64)
        vals = hf.values
        rows, cols = vals.shape
        u = np.clip((xs - float(hf.min_x_hu)) / max(1.0, float(hf.world_width_hu)), 0.0, 1.0) * (cols - 1)
        v = np.clip((ys - float(hf.min_y_hu)) / max(1.0, float(hf.world_height_hu)), 0.0, 1.0) * (rows - 1)
        c0 = np.minimum(np.floor(u).astype(np.int32), cols - 2)
        r0 = np.minimum(np.floor(v).astype(np.int32), rows - 2)
        fu, fv = u - c0, v - r0
        out = (
            vals[r0, c0] * (1.0 - fu) * (1.0 - fv) + vals[r0, c0 + 1] * fu * (1.0 - fv)
            + vals[r0 + 1, c0] * (1.0 - fu) * fv + vals[r0 + 1, c0 + 1] * fu * fv
        )
        if terrain is not None and terrain.water_level_hu is not None:
            return np.maximum(out, float(terrain.water_level_hu))
        return out

    return sub_bvhs, z_min, z_max, (_sample_ground if hf is not None else None)


def _probe_roof_and_floor_batch(
    pts_xy: np.ndarray,
    sub_bvhs: Sequence[TriangleBVH],
    *,
    scan_z_min: float,
    scan_z_max: float,
    roof_probe_max_z_hu: float,
    terrain_sampler_fn: Any | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Peel downward solid layers to classify ``(valid, is_indoor, floor_z, ceiling_z)`` for ANY roof thickness."""
    n = int(pts_xy.shape[0])
    if n == 0:
        empty_b = np.zeros((0,), dtype=bool)
        empty_f = np.full((0,), np.nan, dtype=np.float64)
        return empty_b, empty_b, empty_f, empty_f

    tz = np.asarray(terrain_sampler_fn(pts_xy[:, 0], pts_xy[:, 1]), dtype=np.float64) if terrain_sampler_fn is not None else None
    ray_top_z = float(scan_z_max) + 256.0
    ray_bot_z = float(scan_z_min) - 256.0
    max_dist = max(256.0, ray_top_z - ray_bot_z + 256.0)
    down_dir = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (n, 1))

    max_passes = 6
    max_layers = max_passes + (1 if tz is not None else 0)
    hit_z = np.full((n, max_layers), np.nan, dtype=np.float64)
    hit_nz = np.zeros((n, max_layers), dtype=np.float64)
    hit_cnt = np.zeros((n,), dtype=np.int32)
    cur_z = np.full((n,), ray_top_z, dtype=np.float32)
    active = np.ones((n,), dtype=bool) if sub_bvhs else np.zeros((n,), dtype=bool)

    for _ in range(max_passes):
        act = np.nonzero(active)[0]
        if act.size == 0:
            break
        orig = np.column_stack((pts_xy[act, 0], pts_xy[act, 1], cur_z[act])).astype(np.float32)
        rem = max(64.0, min(max_dist, float(np.max(cur_z[act])) - ray_bot_z + 64.0))
        t_a, z_a, nz_a = _batch_raycast_sub_bvhs(sub_bvhs, orig, down_dir[: act.size], rem)
        got = np.isfinite(t_a) & np.isfinite(z_a)
        if np.any(~got):
            active[act[~got]] = False
        if not np.any(got):
            break
        hg = act[got]
        zq = np.round(z_a[got].astype(np.float64), 2)
        sl = hit_cnt[hg]
        hit_z[hg, sl] = zq
        hit_nz[hg, sl] = nz_a[got].astype(np.float64)
        hit_cnt[hg] = sl + 1
        nxt_z = (zq - 2.0).astype(np.float32)
        cur_z[hg] = nxt_z
        active[hg[nxt_z <= ray_bot_z]] = False

    if tz is not None:
        t_ok = np.nonzero(np.isfinite(tz))[0]
        if t_ok.size > 0:
            sl = hit_cnt[t_ok]
            hit_z[t_ok, sl] = np.round(tz[t_ok], 2)
            hit_nz[t_ok, sl] = 1.0
            hit_cnt[t_ok] = sl + 1

    valid = hit_cnt > 0
    is_indoor = np.zeros((n,), dtype=bool)
    floor_z = np.full((n,), np.nan, dtype=np.float64)
    ceiling_z = np.full((n,), np.nan, dtype=np.float64)

    for i in np.nonzero(valid)[0].tolist():
        cnt = int(hit_cnt[i])
        zs, nzs = hit_z[i, :cnt], hit_nz[i, :cnt]
        order = np.lexsort((-nzs, -zs))
        sz, snz = zs[order], nzs[order]
        floor_z[i] = float(sz[0])
        # Find the highest walkable air cavity: ceiling underside (nz < -0.1) above floor top (nz > +0.1).
        prev_z, prev_nz = float(sz[0]), float(snz[0])
        for k in range(1, cnt):
            cz, cnz = float(sz[k]), float(snz[k])
            gap = prev_z - cz
            if gap <= 1.0 and (prev_nz * cnz > 0.0):
                continue
            if prev_nz < -0.1 and cnz > 0.1 and 72.0 <= gap <= float(roof_probe_max_z_hu):
                is_indoor[i] = True
                ceiling_z[i] = prev_z
                floor_z[i] = cz
                break
            prev_z, prev_nz = cz, cnz
    return valid & np.isfinite(floor_z), is_indoor, floor_z, ceiling_z


def _clamp_safe_origin(x: float, y: float, z: float, sky_cap_z: float | None) -> tuple[float, float, float]:
    lim = CONVEX_BRUSH_SAFE_COORD_LIMIT_HU - 32.0
    cx = max(-lim, min(lim, float(x)))
    cy = max(-lim, min(lim, float(y)))
    cz = max(-lim, min(lim, float(z)))
    if sky_cap_z is not None:
        cz = min(cz, float(sky_cap_z) - 32.0)
    return (round(cx, 1), round(cy, 1), round(cz, 1))


def _is_auto_atmosphere_entity(ent: AddedEntity) -> bool:
    return any(
        k in (AUTO_ATMOSPHERE_MARKER_KEY, AUTO_CUBEMAP_MARKER_KEY, AUTO_SOUNDSCAPE_MARKER_KEY) and v == "1"
        for k, v in ent.keyvalues
    )


def _dist_3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# --------------------------------------------------------------------------- Core Atmosphere Nodes Planner


def _plan_atmosphere_nodes_core(
    *,
    existing_added: Sequence[AddedEntity],
    base_cubemaps: Sequence[tuple[float, float, float]],
    base_soundscapes: Sequence[tuple[tuple[float, float, float], str]],
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    landmarks_xy: Sequence[tuple[float, float, str]],
    sub_bvhs: Sequence[TriangleBVH],
    bounds_xy: tuple[float, float, float, float],
    scan_z_min: float,
    scan_z_max: float,
    sky_cap_z: float | None,
    terrain_sampler_fn: Any | None,
    config: AtmosphereNodesConfig,
    mirror_xy_fn: Any | None,
    next_id_fn: Any,
) -> AtmosphereNodesResult:
    cfg = config
    kept_added = list(existing_added)
    removed_prev = 0
    if cfg.replace_previous_auto:
        filtered = [e for e in kept_added if not _is_auto_atmosphere_entity(e)]
        removed_prev = len(kept_added) - len(filtered)
        kept_added = filtered

    # Collect existing cubemap and soundscape origins for strict deduplication (0 duplicates on repeat calls!).
    existing_cm: list[tuple[float, float, float]] = [tuple(p) for p in base_cubemaps]
    existing_ss_in: list[tuple[float, float, float]] = []
    existing_ss_out: list[tuple[float, float, float]] = []
    for pos, zone in base_soundscapes:
        (existing_ss_in if zone == "indoor" else existing_ss_out).append(pos)
    for ent in kept_added:
        cl = ent.classname.strip().lower()
        if cl == "env_cubemap":
            existing_cm.append(ent.origin)
        elif cl == "env_soundscape":
            kvl = {k.lower(): v for k, v in ent.keyvalues}
            is_in = kvl.get("_mapire_atmosphere_zone") == "indoor" or kvl.get("soundscape", "").lower() == cfg.indoor_soundscape.lower()
            (existing_ss_in if is_in else existing_ss_out).append(ent.origin)

    # Determine tight architectural scan region from solid brushes (plus caller bounds_xy if supplied).
    ent_map = brush_entities_map(brush_entities)
    arch_brushes = [b for b in brushes if effective_brush_physics_class(b, ent_map) == "solid"]
    cs = max(64.0, min(512.0, float(cfg.scan_cell_hu)))
    if cfg.bounds_xy is not None:
        sx0, sy0, sx1, sy1 = cfg.bounds_xy
    elif arch_brushes:
        sx0 = min(b.bounds_min[0] for b in arch_brushes) - cs * 1.5
        sy0 = min(b.bounds_min[1] for b in arch_brushes) - cs * 1.5
        sx1 = max(b.bounds_max[0] for b in arch_brushes) + cs * 1.5
        sy1 = max(b.bounds_max[1] for b in arch_brushes) + cs * 1.5
        sx0, sy0 = max(sx0, bounds_xy[0]), max(sy0, bounds_xy[2])
        sx1, sy1 = min(sx1, bounds_xy[1]), min(sy1, bounds_xy[3])
    else:
        sx0, sy0, sx1, sy1 = bounds_xy[0], bounds_xy[2], bounds_xy[1], bounds_xy[3]

    # Clamp grid resolution to keep scan strictly sub-50ms even on 24k maps.
    span_x, span_y = max(cs, sx1 - sx0), max(cs, sy1 - sy0)
    while (span_x / cs) * (span_y / cs) > 3600:
        cs *= 1.5
    nx = max(2, int(math.ceil(span_x / cs)))
    ny = max(2, int(math.ceil(span_y / cs)))
    gx = sx0 + (np.arange(nx, dtype=np.float64) + 0.5) * (span_x / nx)
    gy = sy0 + (np.arange(ny, dtype=np.float64) + 0.5) * (span_y / ny)
    mx, my = np.meshgrid(gx, gy)
    grid_xy = np.column_stack((mx.reshape(-1), my.reshape(-1)))

    g_valid, g_in, g_fl, g_ceil = _probe_roof_and_floor_batch(
        grid_xy, sub_bvhs, scan_z_min=scan_z_min, scan_z_max=scan_z_max,
        roof_probe_max_z_hu=cfg.roof_probe_max_z_hu, terrain_sampler_fn=terrain_sampler_fn,
    )
    g_valid_2d = g_valid.reshape(ny, nx)
    g_in_2d = g_in.reshape(ny, nx)
    g_fl_2d = g_fl.reshape(ny, nx)
    g_ceil_2d = g_ceil.reshape(ny, nx)
    roofed_samples = int(np.sum(g_valid_2d & g_in_2d))
    outdoor_samples = int(np.sum(g_valid_2d & (~g_in_2d)))

    def _eye_z(fl_z: float, ceil_z: float, indoor: bool) -> float:
        target = fl_z + float(cfg.visor_height_hu)
        if indoor and math.isfinite(ceil_z):
            return min(target, max(fl_z + 32.0, ceil_z - 16.0))
        return target

    # Gather cubemap candidates: (priority, x, y, z, is_indoor, label)
    cm_candidates: list[tuple[int, float, float, float, bool, str]] = []
    # Priority 0: Gate portals (func_door brush entity centers).
    for rec in brush_entities:
        if rec.classname.strip().lower() in ("func_door", "func_door_rotating"):
            members = [b for b in brushes if b.brush_entity_id == rec.brush_entity_id]
            if members:
                px = 0.5 * (min(b.bounds_min[0] for b in members) + max(b.bounds_max[0] for b in members))
                py = 0.5 * (min(b.bounds_min[1] for b in members) + max(b.bounds_max[1] for b in members))
                pv, pin, pfl, pceil = _probe_roof_and_floor_batch(
                    np.array([[px, py]], dtype=np.float64), sub_bvhs, scan_z_min=scan_z_min, scan_z_max=scan_z_max,
                    roof_probe_max_z_hu=cfg.roof_probe_max_z_hu, terrain_sampler_fn=terrain_sampler_fn,
                )
                if pv[0]:
                    cm_candidates.append((0, px, py, _eye_z(float(pfl[0]), float(pceil[0]), bool(pin[0])), bool(pin[0]), f"portal_{rec.brush_entity_id}"))

    # Priority 1: Roofed indoor grid cells (bunkers, avalanche galleries, tunnels).
    for r in range(ny):
        for c in range(nx):
            if g_valid_2d[r, c] and g_in_2d[r, c]:
                ez = _eye_z(float(g_fl_2d[r, c]), float(g_ceil_2d[r, c]), True)
                cm_candidates.append((1, float(gx[c]), float(gy[r]), ez, True, f"indoor_{r}_{c}"))

    # Priority 2: Explicit anchor_points_hu + scene landmarks (bases, cap points, resources, routes).
    extra_xy: list[tuple[float, float, str]] = [(float(p[0]), float(p[1]), f"anchor_{i}") for i, p in enumerate(cfg.anchor_points_hu)]
    extra_xy.extend((float(x), float(y), lbl) for x, y, lbl in landmarks_xy)
    if extra_xy:
        arr_xy = np.array([[x, y] for x, y, _ in extra_xy], dtype=np.float64)
        ev, ein, efl, eceil = _probe_roof_and_floor_batch(
            arr_xy, sub_bvhs, scan_z_min=scan_z_min, scan_z_max=scan_z_max,
            roof_probe_max_z_hu=cfg.roof_probe_max_z_hu, terrain_sampler_fn=terrain_sampler_fn,
        )
        for i, (x, y, lbl) in enumerate(extra_xy):
            if ev[i]:
                cm_candidates.append((2, x, y, _eye_z(float(efl[i]), float(eceil[i]), bool(ein[i])), bool(ein[i]), lbl))

    # Priority 3: Open outdoor transition nodes immediately outside roofed zones (within 1-2 cells
    # so portals/courtyards outside bunkers reflect sky cleanly without spamming open fields).
    outdoor_portal_added = 0
    for r in range(ny):
        for c in range(nx):
            if not (g_valid_2d[r, c] and not g_in_2d[r, c]):
                continue
            adj_in = any(
                0 <= r + dr < ny and 0 <= c + dc < nx and g_valid_2d[r + dr, c + dc] and g_in_2d[r + dr, c + dc]
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
            if adj_in:
                cm_candidates.append((3, float(gx[c]), float(gy[r]), float(g_fl_2d[r, c]) + float(cfg.visor_height_hu), False, f"outdoor_portal_{r}_{c}"))
                outdoor_portal_added += 1
    # Priority 4: Coarse exterior courtyard fallback when no landmarks or portal exteriors cover open sky.
    has_outdoor_cand = any(not item[4] for item in cm_candidates)
    if not has_outdoor_cand or outdoor_portal_added > 0:
        stride_r = max(1, int(round(max(float(cfg.min_cubemap_spacing_hu), 768.0) / max(1.0, span_y / ny))))
        stride_c = max(1, int(round(max(float(cfg.min_cubemap_spacing_hu), 768.0) / max(1.0, span_x / nx))))
        for r in range(0, ny, stride_r):
            for c in range(0, nx, stride_c):
                if g_valid_2d[r, c] and not g_in_2d[r, c]:
                    # Keep exterior fallback close to architectural footprint / roofed clusters (within 1024 HU).
                    near_arch = any(
                        b.bounds_min[0] - 1024.0 <= float(gx[c]) <= b.bounds_max[0] + 1024.0
                        and b.bounds_min[1] - 1024.0 <= float(gy[r]) <= b.bounds_max[1] + 1024.0
                        for b in arch_brushes
                    ) if arch_brushes else True
                    if near_arch:
                        cm_candidates.append((4, float(gx[c]), float(gy[r]), float(g_fl_2d[r, c]) + float(cfg.visor_height_hu), False, f"outdoor_yard_{r}_{c}"))

    cm_candidates.sort(key=lambda item: (item[0], round(item[1], 1), round(item[2], 1)))
    created: list[AddedEntity] = []
    cm_in_cnt, cm_out_cnt, cm_skip_dedup = 0, 0, 0
    used_ids = {e.entity_id for e in kept_added}

    def _alloc_id() -> str:
        eid = next_id_fn(used_ids)
        used_ids.add(eid)
        return eid

    def _try_add_cubemap(x: float, y: float, z: float, indoor: bool, label: str) -> bool:
        nonlocal cm_in_cnt, cm_out_cnt, cm_skip_dedup
        if len(existing_cm) >= int(cfg.max_cubemaps):
            return False
        orig = _clamp_safe_origin(x, y, z, sky_cap_z)
        min_d = float(cfg.min_indoor_cubemap_spacing_hu) if indoor else float(cfg.min_cubemap_spacing_hu)
        if any(_dist_3d(orig, ex) < min_d for ex in existing_cm):
            cm_skip_dedup += 1
            return False
        existing_cm.append(orig)
        ent = AddedEntity(
            entity_id=_alloc_id(),
            classname="env_cubemap",
            origin=orig,
            angles=(0.0, 0.0, 0.0),
            kind="cubemap",
            keyvalues=(
                ("cubemapsize", str(max(0, min(9, int(cfg.cubemap_size))))),
                (AUTO_CUBEMAP_MARKER_KEY, "1"),
                (AUTO_ATMOSPHERE_MARKER_KEY, "1"),
                ("_mapire_atmosphere_zone", "indoor" if indoor else "outdoor"),
                ("_mapire_cubemap_label", label),
            ),
        )
        created.append(ent)
        if indoor:
            cm_in_cnt += 1
        else:
            cm_out_cnt += 1
        return True

    if cfg.place_cubemaps:
        for _prio, x, y, z, indoor, lbl in cm_candidates:
            if _try_add_cubemap(x, y, z, indoor, lbl) and mirror_xy_fn is not None:
                mx_p, my_p = mirror_xy_fn(x, y)
                mv, min_b, mfl, mceil = _probe_roof_and_floor_batch(
                    np.array([[mx_p, my_p]], dtype=np.float64), sub_bvhs, scan_z_min=scan_z_min, scan_z_max=scan_z_max,
                    roof_probe_max_z_hu=cfg.roof_probe_max_z_hu, terrain_sampler_fn=terrain_sampler_fn,
                )
                mz = _eye_z(float(mfl[0]), float(mceil[0]), bool(min_b[0])) if mv[0] else z
                _try_add_cubemap(mx_p, my_p, mz, bool(min_b[0]) if mv[0] else indoor, f"{lbl}_m180")

    # Paired Indoor vs Outdoor env_soundscape placement across roof transitions!
    ss_in_cnt, ss_out_cnt, ss_pairs = 0, 0, 0
    if cfg.place_soundscapes:
        pair_candidates: list[tuple[tuple[float, float, float], tuple[float, float, float], str]] = []
        for r in range(ny):
            for c in range(nx):
                if not (g_valid_2d[r, c] and g_in_2d[r, c]):
                    continue
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < ny and 0 <= nc < nx and g_valid_2d[nr, nc] and not g_in_2d[nr, nc]:
                        in_pt = _clamp_safe_origin(float(gx[c]), float(gy[r]), _eye_z(float(g_fl_2d[r, c]), float(g_ceil_2d[r, c]), True), sky_cap_z)
                        out_pt = _clamp_safe_origin(float(gx[nc]), float(gy[nr]), float(g_fl_2d[nr, nc]) + float(cfg.visor_height_hu), sky_cap_z)
                        pair_candidates.append((in_pt, out_pt, f"transition_{r}_{c}"))
                        break

        def _can_place_soundscape(orig: tuple[float, float, float], indoor: bool) -> bool:
            pool = existing_ss_in if indoor else existing_ss_out
            return not any(_dist_3d(orig, ex) < float(cfg.min_soundscape_spacing_hu) for ex in pool)

        def _add_soundscape(orig: tuple[float, float, float], indoor: bool, label: str) -> None:
            nonlocal ss_in_cnt, ss_out_cnt
            (existing_ss_in if indoor else existing_ss_out).append(orig)
            ent = AddedEntity(
                entity_id=_alloc_id(),
                classname="env_soundscape",
                origin=orig,
                angles=(0.0, 0.0, 0.0),
                kind="entity",
                keyvalues=(
                    ("radius", str(int(cfg.indoor_soundscape_radius_hu if indoor else cfg.outdoor_soundscape_radius_hu))),
                    ("soundscape", str(cfg.indoor_soundscape if indoor else cfg.outdoor_soundscape)),
                    (AUTO_SOUNDSCAPE_MARKER_KEY, "1"),
                    (AUTO_ATMOSPHERE_MARKER_KEY, "1"),
                    ("_mapire_atmosphere_zone", "indoor" if indoor else "outdoor"),
                    ("_mapire_soundscape_label", label),
                ),
            )
            created.append(ent)
            if indoor:
                ss_in_cnt += 1
            else:
                ss_out_cnt += 1

        for in_pt, out_pt, lbl in pair_candidates:
            if ss_pairs >= int(cfg.max_soundscape_pairs):
                break
            if _can_place_soundscape(in_pt, True) and _can_place_soundscape(out_pt, False):
                _add_soundscape(in_pt, True, f"{lbl}_in")
                _add_soundscape(out_pt, False, f"{lbl}_out")
                ss_pairs += 1
                if mirror_xy_fn is not None and ss_pairs < int(cfg.max_soundscape_pairs):
                    mi_x, mi_y = mirror_xy_fn(in_pt[0], in_pt[1])
                    mo_x, mo_y = mirror_xy_fn(out_pt[0], out_pt[1])
                    m_pts = np.array([[mi_x, mi_y], [mo_x, mo_y]], dtype=np.float64)
                    mv, min_b, mfl, mceil = _probe_roof_and_floor_batch(
                        m_pts, sub_bvhs, scan_z_min=scan_z_min, scan_z_max=scan_z_max,
                        roof_probe_max_z_hu=cfg.roof_probe_max_z_hu, terrain_sampler_fn=terrain_sampler_fn,
                    )
                    mi_z = _eye_z(float(mfl[0]), float(mceil[0]), bool(min_b[0])) if mv[0] else in_pt[2]
                    mo_z = float(mfl[1]) + float(cfg.visor_height_hu) if mv[1] else out_pt[2]
                    m_in_pt = _clamp_safe_origin(mi_x, mi_y, mi_z, sky_cap_z)
                    m_out_pt = _clamp_safe_origin(mo_x, mo_y, mo_z, sky_cap_z)
                    if _can_place_soundscape(m_in_pt, True) and _can_place_soundscape(m_out_pt, False):
                        _add_soundscape(m_in_pt, True, f"{lbl}_in_m180")
                        _add_soundscape(m_out_pt, False, f"{lbl}_out_m180")
                        ss_pairs += 1

    return AtmosphereNodesResult(
        added_entities=tuple(created),
        next_added_entities=tuple((*kept_added, *created)),
        cubemaps_created=cm_in_cnt + cm_out_cnt,
        indoor_cubemaps_created=cm_in_cnt,
        outdoor_cubemaps_created=cm_out_cnt,
        cubemaps_skipped_dedup=cm_skip_dedup,
        soundscapes_created=ss_in_cnt + ss_out_cnt,
        indoor_soundscapes_created=ss_in_cnt,
        outdoor_soundscapes_created=ss_out_cnt,
        soundscape_pairs_created=ss_pairs,
        removed_previous_auto=removed_prev,
        roofed_samples=roofed_samples,
        outdoor_samples=outdoor_samples,
    )


# --------------------------------------------------------------------------- Public VMF & Procedural Entrypoints


def _next_entity_id_from_set(used: set[str], prefix: str = "ent") -> str:
    n = len(used) + 1
    while f"{prefix}_{n:04d}" in used:
        n += 1
    return f"{prefix}_{n:04d}"


def auto_place_atmosphere_nodes_for_vmf(
    backend: Any,
    doc: VmfOverlayDocument,
    config: AtmosphereNodesConfig | None = None,
    *,
    mirror_axis: Any | None = None,
) -> tuple[VmfOverlayDocument, AtmosphereNodesResult]:
    """Place roof-aware ``env_cubemap`` & paired indoor/outdoor ``env_soundscape`` nodes onto *doc*."""
    cfg = config or AtmosphereNodesConfig()
    b = backend.surface.bounds
    sub_bvhs, z_min, z_max, sky_cap = _build_vmf_scene_bvhs(backend, doc)

    base_cm: list[tuple[float, float, float]] = []
    base_ss: list[tuple[tuple[float, float, float], str]] = []
    landmarks: list[tuple[float, float, str]] = []
    for obj in backend.objects.active_objects():
        if obj.origin_layer == "overlay":
            continue
        cl = obj.classname.strip().lower()
        if cl == "env_cubemap":
            base_cm.append(obj.origin)
        elif cl == "env_soundscape":
            kvl = {k.lower(): v for k, v in (obj.kv or ())}
            z_tag = "indoor" if kvl.get("soundscape", "").lower() == cfg.indoor_soundscape.lower() else "outdoor"
            base_ss.append((obj.origin, z_tag))
        elif obj.kind in ("commander", "cap_point", "resource", "building"):
            landmarks.append((float(obj.origin[0]), float(obj.origin[1]), f"{obj.kind}_{obj.object_id}"))

    eff_axis = mirror_axis if mirror_axis is not None else getattr(backend, "mirror_axis", None)
    mirror_fn = None
    if cfg.mirror_180:
        if eff_axis is not None:
            mirror_fn = lambda x, y: mirror_point_and_yaw(x, y, 0.0, eff_axis)[:2]
        else:
            cx, cy = 0.5 * (float(b.min_x) + float(b.max_x)), 0.5 * (float(b.min_y) + float(b.max_y))
            mirror_fn = lambda x, y: (2.0 * cx - x, 2.0 * cy - y)

    res = _plan_atmosphere_nodes_core(
        existing_added=doc.added_entities,
        base_cubemaps=base_cm,
        base_soundscapes=base_ss,
        brushes=doc.convex_brushes,
        brush_entities=doc.brush_entities,
        landmarks_xy=landmarks,
        sub_bvhs=sub_bvhs,
        bounds_xy=(float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y)),
        scan_z_min=z_min,
        scan_z_max=z_max,
        sky_cap_z=sky_cap,
        terrain_sampler_fn=None,
        config=cfg,
        mirror_xy_fn=mirror_fn,
        next_id_fn=lambda used: _next_entity_id_from_set(used, "add"),
    )
    nxt_doc = replace(doc, added_entities=res.next_added_entities)
    return nxt_doc, res


def auto_place_atmosphere_nodes_for_procedural(
    state: ProjectState,
    terrain: TerrainResult | None,
    config: AtmosphereNodesConfig | None = None,
) -> tuple[ProjectState, AtmosphereNodesResult]:
    """Place roof-aware ``env_cubemap`` & paired indoor/outdoor ``env_soundscape`` nodes on *state*."""
    cfg = config or AtmosphereNodesConfig()
    sub_bvhs, z_min, z_max, ground_fn = _build_procedural_scene_bvhs(state, terrain)
    if terrain is not None:
        hf = terrain.heightfield
        bxy = (float(hf.min_x_hu), float(hf.max_x_hu), float(hf.min_y_hu), float(hf.max_y_hu))
    else:
        hw, hh = 0.5 * float(state.map_width_hu), 0.5 * float(state.map_height_hu)
        bxy = (-hw, hw, -hh, hh)

    landmarks: list[tuple[float, float, str]] = [
        *((float(bs.x), float(bs.y), f"base_{bs.faction.value.lower()}") for bs in state.bases),
        *((float(rp.x), float(rp.y), f"res_{rp.resource_id}") for rp in state.resources),
    ]
    mirror_fn = None
    if cfg.mirror_180 or state.symmetry_mode is SymmetryMode.POINT_180:
        mirror_fn = lambda x, y: (
            (pt.x, pt.y) if (pt := symmetric_point(Point2D(x, y), SymmetryMode.POINT_180)) is not None else (-x, -y)
        )

    existing_added = tuple(e for e in getattr(state, "added_entities", ()) if isinstance(e, AddedEntity))
    res = _plan_atmosphere_nodes_core(
        existing_added=existing_added,
        base_cubemaps=(),
        base_soundscapes=(),
        brushes=state.convex_brushes,
        brush_entities=state.brush_entities,
        landmarks_xy=landmarks,
        sub_bvhs=sub_bvhs,
        bounds_xy=bxy,
        scan_z_min=z_min,
        scan_z_max=z_max,
        sky_cap_z=None,
        terrain_sampler_fn=ground_fn,
        config=cfg,
        mirror_xy_fn=mirror_fn,
        next_id_fn=lambda used: _next_entity_id_from_set(used, "ent"),
    )
    return replace(state, added_entities=res.next_added_entities), res


__all__ = [
    "AUTO_ATMOSPHERE_MARKER_KEY",
    "AUTO_SOUNDSCAPE_MARKER_KEY",
    "AtmosphereNodesConfig",
    "AtmosphereNodesResult",
    "DEFAULT_INDOOR_SOUNDSCAPE",
    "DEFAULT_OUTDOOR_SOUNDSCAPE",
    "VISOR_HEIGHT_HU",
    "auto_place_atmosphere_nodes_for_procedural",
    "auto_place_atmosphere_nodes_for_vmf",
]
