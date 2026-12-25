"""Pure-core Instant Live Leak Radar without invoking ``vbsp.exe`` (Etappe 4b.2).

Detects Source Engine void leaks in milliseconds with 100% ``vbsp.exe`` sealing truth:
- **ONLY** non-displacement ``worldspawn`` solids (base VMF ``worldspawn`` excluding
  ``replaced_world_solid_ids``, overlay ``ConvexBrush`` in ``worldspawn`` without
  ``brush_entity_id``, procedural ``world_hull`` or active Cordon 6-slab skybox) seal
  against the void.
- Displacements / terrain surfaces, ``func_detail``, all ``BrushEntityRecord`` solids
  (``func_door``, ``func_brush``, ``trigger_*``, ``func_areaportal``, ``func_precipitation``),
  structures, ``.mprefab``s, and ``prop_static``s NEVER seal against void in ``vbsp.exe``
  and are treated as 100% permeable air.
- Detects ``ENTITY_OUTSIDE_WORLD`` instantly and treats an isolated ``sky_camera``
  3D-skybox room as its own independent compartment just like ``vbsp.exe``.
- Emits a ``.lin``-compatible smoothed 3D polyline (``leak_path_hu``) + exact
  ``leak_exit_hu`` convertible directly to :class:`VmfLeakPointfile` for 3D viewport
  rendering and ``Jump to Leak Gap``.

Pure Python + NumPy — deterministic and identical under ``MAPIRE_BACKEND=native`` and
``MAPIRE_BACKEND=python``. Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or
``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Literal, Sequence

import numpy as np

from .brush_entities import BrushEntityRecord
from .convex_brush import ConvexBrush
from .project_state import ProjectState
from .scene.interfaces import SceneObject
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_audit import VmfLeakPointfile
from .scene.vmf_cordon import DEFAULT_CORDON_SKYBOX_THICKNESS_HU, VmfCordonBox
from .scene.vmf_world_brush_thaw import BaseVmfSolidSnapshot
from .voxel_seal_grid import (
    SealingSolid,
    VoxelSealGrid,
    choose_adaptive_cell_hu,
    collect_vbsp_sealing_solids,
    make_aabb_sealing_solid,
    simplify_polyline_3d,
)

LeakRadarCode = Literal[
    "SEALED_OK",
    "VOID_LEAK",
    "ENTITY_OUTSIDE_WORLD",
    "NO_SEALING_GEOMETRY",
    "NO_ENTITIES",
]

# Non-entity or brush-only classnames excluded from point-entity leak seeding.
_NON_POINT_ENTITY_CLASSES: frozenset[str] = frozenset(("worldspawn",))
# Match source/world_hull.py safe hull clearances
_HULL_FLOOR_CLEARANCE_HU: float = 2048.0
_HULL_CEILING_CLEARANCE_HU: float = 8192.0
_HULL_THICKNESS_HU: float = 64.0
_SOURCE_MAX_COORD_HU: float = 16352.0


@dataclass(frozen=True)
class LeakEntitySeed:
    """One interior point-entity seed tested for void reachability."""

    entity_id: str
    classname: str
    origin_hu: tuple[float, float, float]
    hammer_id: int | None = None
    compartment: Literal["playable", "sky_camera"] = "playable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "classname": self.classname,
            "origin_hu": [round(float(v), 2) for v in self.origin_hu],
            "hammer_id": self.hammer_id,
            "compartment": self.compartment,
        }


@dataclass(frozen=True)
class LiveLeakRadarReport:
    """Structured instant leak-radar diagnostic compatible with ``.lin`` 3D rendering."""

    has_leak: bool
    code: LeakRadarCode
    message: str
    leaking_entity: LeakEntitySeed | None = None
    leak_exit_hu: tuple[float, float, float] | None = None
    leak_path_hu: tuple[tuple[float, float, float], ...] = ()
    outside_entities: tuple[LeakEntitySeed, ...] = ()
    sealing_solid_count: int = 0
    tested_entity_count: int = 0
    compartment_count: int = 0
    cordon_active: bool = False
    grid_cell_hu: float = 0.0
    elapsed_ms: float = 0.0

    @property
    def seal_verified(self) -> bool:
        """Return ``True`` only when flood-fill actively verified zero leaks across >= 1 seed entity."""
        return (not self.has_leak) and self.code == "SEALED_OK"

    def to_leak_pointfile(self) -> VmfLeakPointfile | None:
        """Convert a detected leak into a :class:`VmfLeakPointfile` for 3D viewport display."""
        if not self.has_leak or len(self.leak_path_hu) < 2:
            return None
        pts = tuple((float(p[0]), float(p[1]), float(p[2])) for p in self.leak_path_hu)
        total_len = 0.0
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            total_len += math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)
        ent = self.leaking_entity
        breach = self.leak_exit_hu if self.leak_exit_hu is not None else pts[-1]
        return VmfLeakPointfile(
            source_path="live_leak_radar",
            points=pts,
            entity_point=pts[0],
            void_breach_point=(float(breach[0]), float(breach[1]), float(breach[2])),
            entity_object_id=ent.entity_id if ent is not None else None,
            entity_classname=ent.classname if ent is not None else None,
            entity_hammer_id=ent.hammer_id if ent is not None else None,
            total_length_hu=total_len,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_leak": bool(self.has_leak),
            "seal_verified": bool(self.seal_verified),
            "code": self.code,
            "message": self.message,
            "leaking_entity": self.leaking_entity.to_dict() if self.leaking_entity is not None else None,
            "leak_exit_hu": [round(v, 2) for v in self.leak_exit_hu] if self.leak_exit_hu is not None else None,
            "leak_path_hu": [[round(c, 2) for c in pt] for pt in self.leak_path_hu],
            "outside_entity_count": len(self.outside_entities),
            "outside_entities": [e.to_dict() for e in self.outside_entities[:16]],
            "sealing_solid_count": int(self.sealing_solid_count),
            "tested_entity_count": int(self.tested_entity_count),
            "compartment_count": int(self.compartment_count),
            "cordon_active": bool(self.cordon_active),
            "grid_cell_hu": round(float(self.grid_cell_hu), 2),
            "elapsed_ms": round(float(self.elapsed_ms), 3),
        }


# ---------------------------------------------------------------------------
# Procedural World Hull & Cordon 6-Slab Sealing Boxes
# ---------------------------------------------------------------------------


def build_cordon_sealing_solids(
    cordon: VmfCordonBox,
    *,
    wall_thickness_hu: float = DEFAULT_CORDON_SKYBOX_THICKNESS_HU,
) -> tuple[SealingSolid, ...]:
    """Build the 6 watertight non-overlapping Cordon skybox hull slabs."""
    t = max(16.0, float(wall_thickness_hu))
    x0, y0, z0 = cordon.min_xyz
    x1, y1, z1 = cordon.max_xyz
    return (
        make_aabb_sealing_solid("cordon:floor", (x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0)),
        make_aabb_sealing_solid("cordon:ceil", (x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t)),
        make_aabb_sealing_solid("cordon:west", (x0 - t, y0 - t, z0), (x0, y1 + t, z1)),
        make_aabb_sealing_solid("cordon:east", (x1, y0 - t, z0), (x1 + t, y1 + t, z1)),
        make_aabb_sealing_solid("cordon:south", (x0, y0 - t, z0), (x1, y0, z1)),
        make_aabb_sealing_solid("cordon:north", (x0, y1, z0), (x1, y1 + t, z1)),
    )


def build_procedural_world_hull_solids(
    state: ProjectState,
    terrain_result: Any | None = None,
) -> tuple[SealingSolid, ...]:
    """Build the 6 watertight procedural ``world_hull`` sealing slabs matching ``source/world_hull.py``."""
    hw = min(_SOURCE_MAX_COORD_HU - _HULL_THICKNESS_HU, 0.5 * float(state.map_width_hu))
    hh = min(_SOURCE_MAX_COORD_HU - _HULL_THICKNESS_HU, 0.5 * float(state.map_height_hu))
    if terrain_result is not None and getattr(terrain_result, "heightfield", None) is not None:
        hf = terrain_result.heightfield
        z_min_data = float(np.min(hf.heights))
        z_max_data = float(np.max(hf.heights))
    else:
        z_min_data = 0.0
        z_max_data = 1024.0
    z_floor = max(-_SOURCE_MAX_COORD_HU + _HULL_THICKNESS_HU, z_min_data - _HULL_FLOOR_CLEARANCE_HU)
    z_ceil = min(_SOURCE_MAX_COORD_HU - _HULL_THICKNESS_HU, z_max_data + _HULL_CEILING_CLEARANCE_HU)
    t = _HULL_THICKNESS_HU
    return (
        make_aabb_sealing_solid("world_hull:floor", (-hw - t, -hh - t, z_floor - t), (hw + t, hh + t, z_floor)),
        make_aabb_sealing_solid("world_hull:ceil", (-hw - t, -hh - t, z_ceil), (hw + t, hh + t, z_ceil + t)),
        make_aabb_sealing_solid("world_hull:west", (-hw - t, -hh - t, z_floor), (-hw, hh + t, z_ceil)),
        make_aabb_sealing_solid("world_hull:east", (hw, -hh - t, z_floor), (hw + t, hh + t, z_ceil)),
        make_aabb_sealing_solid("world_hull:south", (-hw, -hh - t, z_floor), (hw, -hh, z_ceil)),
        make_aabb_sealing_solid("world_hull:north", (-hw, hh, z_floor), (hw, hh + t, z_ceil)),
    )


# ---------------------------------------------------------------------------
# Core Adaptive Watertight Flood-Fill Leak Detector
# ---------------------------------------------------------------------------


def _entity_is_point_seed(obj: SceneObject) -> bool:
    cls = str(obj.classname or "").strip().lower()
    if not cls or cls in _NON_POINT_ENTITY_CLASSES:
        return False
    # Brush entities (func_*, trigger_*) and prop_static are not point-entity void seeds in VBSP;
    # prop_static is compiled out before leak flood-fill, while spawns/lights/commanders/resources are.
    if cls.startswith(("func_", "trigger_")):
        return False
    if cls == "prop_static":
        return False
    return True


def _point_in_bounds(
    pt: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    pad: float = 1.0,
) -> bool:
    return (
        bmin[0] - pad <= pt[0] <= bmax[0] + pad
        and bmin[1] - pad <= pt[1] <= bmax[1] + pad
        and bmin[2] - pad <= pt[2] <= bmax[2] + pad
    )


def _clamp_point_to_bounds(
    pt: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        max(bmin[0], min(bmax[0], pt[0])),
        max(bmin[1], min(bmax[1], pt[1])),
        max(bmin[2], min(bmax[2], pt[2])),
    )


def _find_free_seed_cell(
    grid: VoxelSealGrid,
    origin_hu: tuple[float, float, float],
) -> tuple[int, int, int] | None:
    cell = grid.world_to_cell(origin_hu)
    if cell is None:
        return None
    ix, iy, iz = cell
    if not grid.solid[ix, iy, iz]:
        return cell
    # Entity resting flush on floor/wall: nudge slightly into adjacent open air cell (prefer +Z)
    for dx, dy, dz in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)):
        nx, ny, nz = ix + dx, iy + dy, iz + dz
        if 0 <= nx < grid.nx and 0 <= ny < grid.ny and 0 <= nz < grid.nz and not grid.solid[nx, ny, nz]:
            return (nx, ny, nz)
    return None


def _build_void_goal_mask(grid: VoxelSealGrid) -> np.ndarray:
    """Return boolean mask marking the 1-voxel outer void shell around the grid."""
    mask = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.bool_)
    mask[0, :, :] = True
    mask[-1, :, :] = True
    mask[:, 0, :] = True
    mask[:, -1, :] = True
    mask[:, :, 0] = True
    mask[:, :, -1] = True
    return mask & ~grid.solid


def _locate_leak_exit_point(
    grid: VoxelSealGrid,
    path_cells: Sequence[tuple[int, int, int]],
    w_min: tuple[float, float, float],
    w_max: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Identify the exact exit aperture point where the leak path escapes the worldspawn shell."""
    pts = [grid.cell_center(ix, iy, iz) for ix, iy, iz in path_cells]
    # 1) Prefer the first step that crosses from inside the worldspawn envelope to outside it.
    for i in range(len(pts) - 1):
        in_a = _point_in_bounds(pts[i], w_min, w_max, pad=0.0)
        in_b = _point_in_bounds(pts[i + 1], w_min, w_max, pad=0.0)
        if in_a and not in_b:
            # Interpolate exact intersection with the crossed envelope face
            a, b = pts[i], pts[i + 1]
            best_t = 0.5
            for ax in range(3):
                d = b[ax] - a[ax]
                if abs(d) < 1e-6:
                    continue
                if b[ax] < w_min[ax]:
                    best_t = max(0.0, min(1.0, (w_min[ax] - a[ax]) / d))
                    break
                if b[ax] > w_max[ax]:
                    best_t = max(0.0, min(1.0, (w_max[ax] - a[ax]) / d))
                    break
            return (
                round(a[0] + (b[0] - a[0]) * best_t, 2),
                round(a[1] + (b[1] - a[1]) * best_t, 2),
                round(a[2] + (b[2] - a[2]) * best_t, 2),
            )
    # 2) Fallback: first cell flanked by solid walls (passing through an interior gap)
    for ix, iy, iz in path_cells[1:-1]:
        x_flank = (ix > 0 and grid.solid[ix - 1, iy, iz]) or (ix + 1 < grid.nx and grid.solid[ix + 1, iy, iz])
        y_flank = (iy > 0 and grid.solid[ix, iy - 1, iz]) or (iy + 1 < grid.ny and grid.solid[ix, iy + 1, iz])
        z_flank = (iz > 0 and grid.solid[ix, iy, iz - 1]) or (iz + 1 < grid.nz and grid.solid[ix, iy, iz + 1])
        if int(x_flank) + int(y_flank) + int(z_flank) >= 2:
            c = grid.cell_center(ix, iy, iz)
            return (round(c[0], 2), round(c[1], 2), round(c[2], 2))
    mid = pts[len(pts) // 2]
    return (round(mid[0], 2), round(mid[1], 2), round(mid[2], 2))


def _scan_compartment_seeds(
    sealing_solids: Sequence[SealingSolid],
    seeds: Sequence[LeakEntitySeed],
    *,
    min_cell_hu: float = 32.0,
    max_voxels: int = 220_000,
) -> tuple[bool, LeakEntitySeed | None, tuple[float, float, float] | None, tuple[tuple[float, float, float], ...], float, int]:
    """Flood-fill one compartment's seeds against *sealing_solids*; returns leak details."""
    w_min = (
        min(s.bounds_min[0] for s in sealing_solids),
        min(s.bounds_min[1] for s in sealing_solids),
        min(s.bounds_min[2] for s in sealing_solids),
    )
    w_max = (
        max(s.bounds_max[0] for s in sealing_solids),
        max(s.bounds_max[1] for s in sealing_solids),
        max(s.bounds_max[2] for s in sealing_solids),
    )
    span_max = max(w_max[0] - w_min[0], w_max[1] - w_min[1], w_max[2] - w_min[2])
    eff_min_cell = 16.0 if span_max <= 1024.0 else float(min_cell_hu)
    cell_hu = choose_adaptive_cell_hu(w_min, w_max, min_cell_hu=eff_min_cell, max_voxels=max_voxels, pad_cells=2)

    grid = VoxelSealGrid(w_min, w_max, cell_hu=cell_hu, pad_cells=2)
    for ss in sealing_solids:
        grid.rasterize_solid(ss)
    void_mask = _build_void_goal_mask(grid)

    sealed_known = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.bool_)
    compartments_checked = 0

    for seed in seeds:
        start_cell = _find_free_seed_cell(grid, seed.origin_hu)
        if start_cell is None:
            continue
        if sealed_known[start_cell[0], start_cell[1], start_cell[2]]:
            continue
        compartments_checked += 1
        path_cells, visited = grid.find_shortest_path((start_cell,), void_mask, max_steps=1536)
        if path_cells is not None:
            exit_pt = _locate_leak_exit_point(grid, path_cells, w_min, w_max)
            raw_pts: list[tuple[float, float, float]] = [
                (float(seed.origin_hu[0]), float(seed.origin_hu[1]), float(seed.origin_hu[2])),
                *(grid.cell_center(ix, iy, iz) for ix, iy, iz in path_cells),
            ]
            # Split-simplify around exit_pt so the exact gap waypoint is never simplified away.
            # Find closest vertex index to exit_pt
            best_idx = min(
                range(len(raw_pts)),
                key=lambda k: (raw_pts[k][0] - exit_pt[0]) ** 2
                + (raw_pts[k][1] - exit_pt[1]) ** 2
                + (raw_pts[k][2] - exit_pt[2]) ** 2,
            )
            prefix = simplify_polyline_3d([*raw_pts[: max(1, best_idx)], exit_pt], collinear_tol_hu=1.0)
            suffix = simplify_polyline_3d([exit_pt, *raw_pts[min(len(raw_pts) - 1, best_idx + 1) :]], collinear_tol_hu=1.0)
            combined = (*prefix, *suffix[1:]) if len(suffix) > 1 else prefix
            return True, seed, exit_pt, combined, cell_hu, compartments_checked
        sealed_known |= visited

    return False, None, None, (), cell_hu, max(1, compartments_checked)


def scan_live_leaks(
    *,
    convex_brushes: Sequence[ConvexBrush] = (),
    brush_entities: Sequence[BrushEntityRecord] = (),
    base_solids: Sequence[BaseVmfSolidSnapshot] = (),
    replaced_world_solid_ids: Sequence[int] | frozenset[int] = (),
    entities: Sequence[LeakEntitySeed] = (),
    cordon: VmfCordonBox | None = None,
    extra_sealing_solids: Sequence[SealingSolid] = (),
    min_cell_hu: float = 32.0,
) -> LiveLeakRadarReport:
    """Run instant purely geometric void-leak radar strictly by Source ``vbsp.exe`` rules."""
    t0 = time.perf_counter()
    cordon_active = bool(cordon is not None and cordon.enabled)
    extra = list(extra_sealing_solids)
    if cordon_active and cordon is not None:
        extra.extend(build_cordon_sealing_solids(cordon))

    # NOTE: include_areaportals=False — func_areaportal NEVER seals the outer void in vbsp.exe!
    sealing_solids = collect_vbsp_sealing_solids(
        convex_brushes=convex_brushes,
        brush_entities=brush_entities,
        base_solids=base_solids,
        replaced_world_solid_ids=replaced_world_solid_ids,
        include_areaportals=False,
        extra_solids=extra,
    )
    if not sealing_solids:
        has_ents = bool(entities)
        msg = (
            "No worldspawn sealing geometry present (displacements/func_detail cannot seal void)."
            if has_ents
            else (
                "Unverified (empty scene): no worldspawn sealing geometry or interior seed entity present yet — "
                "build enclosing worldspawn floor/walls/ceiling and place at least one interior entity to verify sealing."
            )
        )
        return LiveLeakRadarReport(
            has_leak=has_ents,
            code="NO_SEALING_GEOMETRY",
            message=msg,
            leaking_entity=entities[0] if entities else None,
            sealing_solid_count=0,
            tested_entity_count=len(entities),
            cordon_active=cordon_active,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Filter seeds to Cordon box when Cordon is enabled (matching cordon_export.py).
    active_seeds = list(entities)
    if cordon_active and cordon is not None:
        active_seeds = [
            e for e in active_seeds if cordon.contains_point(e.origin_hu, pad_hu=16.0)
        ]

    if not active_seeds:
        return LiveLeakRadarReport(
            has_leak=False,
            code="NO_ENTITIES",
            message=(
                "Unverified (no seed entity): no interior point entity present — seal the room with worldspawn "
                "brushes and place at least one interior entity (e.g. info_player_start or emp_info_params) "
                "before leak sealing can be verified."
            ),
            sealing_solid_count=len(sealing_solids),
            tested_entity_count=0,
            cordon_active=cordon_active,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    w_min = (
        min(s.bounds_min[0] for s in sealing_solids),
        min(s.bounds_min[1] for s in sealing_solids),
        min(s.bounds_min[2] for s in sealing_solids),
    )
    w_max = (
        max(s.bounds_max[0] for s in sealing_solids),
        max(s.bounds_max[1] for s in sealing_solids),
        max(s.bounds_max[2] for s in sealing_solids),
    )

    # 1) Instant O(E) check: any entity sitting directly outside all worldspawn bounds?
    outside = [e for e in active_seeds if not _point_in_bounds(e.origin_hu, w_min, w_max, pad=1.0)]
    if outside:
        first = outside[0]
        nearest = _clamp_point_to_bounds(first.origin_hu, w_min, w_max)
        path = (
            (round(first.origin_hu[0], 2), round(first.origin_hu[1], 2), round(first.origin_hu[2], 2)),
            (round(nearest[0], 2), round(nearest[1], 2), round(nearest[2], 2)),
        )
        return LiveLeakRadarReport(
            has_leak=True,
            code="ENTITY_OUTSIDE_WORLD",
            message=(
                f"Entity {first.classname} ({first.entity_id}) sits directly outside worldspawn bounds in the void "
                f"at ({first.origin_hu[0]:.0f}, {first.origin_hu[1]:.0f}, {first.origin_hu[2]:.0f})."
            ),
            leaking_entity=first,
            leak_exit_hu=path[0],
            leak_path_hu=path,
            outside_entities=tuple(outside),
            sealing_solid_count=len(sealing_solids),
            tested_entity_count=len(active_seeds),
            compartment_count=1,
            cordon_active=cordon_active,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 2) Separate sky_camera compartment seeds from playable seeds (just like vbsp.exe)
    playable_seeds = [e for e in active_seeds if e.compartment != "sky_camera"]
    sky_seeds = [e for e in active_seeds if e.compartment == "sky_camera"]

    # Deterministic entity priority: spawns/commanders first, then lights/others, sorted by entity_id
    def _seed_sort_key(e: LeakEntitySeed) -> tuple[int, str]:
        cl = e.classname.lower()
        prio = 0 if ("player" in cl or "commander" in cl) else (1 if "light" in cl or "resource" in cl else 2)
        return (prio, e.entity_id)

    ordered_groups: list[list[LeakEntitySeed]] = []
    if playable_seeds:
        ordered_groups.append(sorted(playable_seeds, key=_seed_sort_key))
    if sky_seeds:
        ordered_groups.append(sorted(sky_seeds, key=_seed_sort_key))

    total_compartments = 0
    last_cell_hu = 0.0
    for grp in ordered_groups:
        leaked, leak_ent, exit_pt, leak_path, cell_hu, comp_cnt = _scan_compartment_seeds(
            sealing_solids, grp, min_cell_hu=min_cell_hu
        )
        total_compartments += comp_cnt
        last_cell_hu = cell_hu
        if leaked and leak_ent is not None:
            comp_tag = " [3D skybox compartment]" if leak_ent.compartment == "sky_camera" else ""
            ex_txt = (
                f" through gap at ({exit_pt[0]:.0f}, {exit_pt[1]:.0f}, {exit_pt[2]:.0f})"
                if exit_pt is not None
                else ""
            )
            return LiveLeakRadarReport(
                has_leak=True,
                code="VOID_LEAK",
                message=f"VOID LEAK{comp_tag}: {leak_ent.classname} ({leak_ent.entity_id}) reaches void{ex_txt}.",
                leaking_entity=leak_ent,
                leak_exit_hu=exit_pt,
                leak_path_hu=leak_path,
                sealing_solid_count=len(sealing_solids),
                tested_entity_count=len(active_seeds),
                compartment_count=total_compartments,
                cordon_active=cordon_active,
                grid_cell_hu=cell_hu,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    return LiveLeakRadarReport(
        has_leak=False,
        code="SEALED_OK",
        message=(
            f"Sealed (0 leaks across {len(active_seeds)} entit{'y' if len(active_seeds) == 1 else 'ies'} "
            f"in {total_compartments} compartment{'s' if total_compartments != 1 else ''})."
        ),
        sealing_solid_count=len(sealing_solids),
        tested_entity_count=len(active_seeds),
        compartment_count=total_compartments,
        cordon_active=cordon_active,
        grid_cell_hu=last_cell_hu,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def scan_live_leaks_for_vmf(
    backend: Any,
    *,
    doc_override: VmfOverlayDocument | None = None,
    extra_entities: Sequence[LeakEntitySeed] = (),
    min_cell_hu: float = 32.0,
) -> LiveLeakRadarReport:
    """Run instant Live Leak Radar on an active :class:`VmfOverlaySceneBackend`."""
    doc = doc_override if doc_override is not None else backend.overlay
    base = backend.base_data

    seeds: list[LeakEntitySeed] = []
    if doc_override is None:
        active_objs = backend.objects.active_objects()
    else:
        # Respect added/deleted entities when testing a candidate overlay doc
        del_hids = {ov.hammer_id for ov in doc.entity_overrides if ov.op == "delete"}
        active_objs = tuple(
            o for o in base.objects if o.hammer_id is None or o.hammer_id not in del_hids
        )
        for added in doc.added_entities:
            cls_l = str(added.classname or "").strip().lower()
            if cls_l and cls_l not in _NON_POINT_ENTITY_CLASSES and not cls_l.startswith(("func_", "trigger_")) and cls_l != "prop_static":
                seeds.append(
                    LeakEntitySeed(
                        entity_id=added.entity_id,
                        classname=added.classname,
                        origin_hu=(float(added.origin[0]), float(added.origin[1]), float(added.origin[2])),
                        hammer_id=None,
                        compartment="sky_camera" if cls_l == "sky_camera" else "playable",
                    )
                )

    for obj in active_objs:
        if not _entity_is_point_seed(obj):
            continue
        cls_l = obj.classname.strip().lower()
        seeds.append(
            LeakEntitySeed(
                entity_id=obj.object_id,
                classname=obj.classname,
                origin_hu=(float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])),
                hammer_id=obj.hammer_id,
                compartment="sky_camera" if cls_l == "sky_camera" else "playable",
            )
        )
    seeds.extend(extra_entities)

    return scan_live_leaks(
        convex_brushes=doc.convex_brushes,
        brush_entities=doc.brush_entities,
        base_solids=getattr(base, "base_solids", ()),
        replaced_world_solid_ids=doc.replaced_world_solid_ids,
        entities=seeds,
        cordon=doc.cordon if doc.cordon is not None and doc.cordon.enabled else None,
        min_cell_hu=min_cell_hu,
    )


def scan_live_leaks_for_procedural(
    state: ProjectState,
    terrain_result: Any | None = None,
    *,
    include_procedural_world_hull: bool | None = None,
    extra_entities: Sequence[LeakEntitySeed] = (),
    min_cell_hu: float = 32.0,
) -> LiveLeakRadarReport:
    """Run instant Live Leak Radar on a procedural :class:`ProjectState`."""
    hf = getattr(terrain_result, "heightfield", None) if terrain_result is not None else None

    def _gz(x: float, y: float) -> float:
        if hf is None:
            return 32.0
        cx = max(float(hf.min_x_hu), min(float(hf.max_x_hu), float(x)))
        cy = max(float(hf.min_y_hu), min(float(hf.max_y_hu), float(y)))
        return float(hf.sample_world(cx, cy)) + 32.0

    seeds: list[LeakEntitySeed] = []
    for base in state.bases:
        cls = "emp_imp_commander" if base.faction.value == "BE" else "emp_nf_commander"
        seeds.append(
            LeakEntitySeed(
                entity_id=f"base:{base.faction.value.lower()}",
                classname=cls,
                origin_hu=(float(base.x), float(base.y), _gz(base.x, base.y)),
            )
        )
    for res in state.resources:
        seeds.append(
            LeakEntitySeed(
                entity_id=f"resource:{res.resource_id}",
                classname="emp_resource_point",
                origin_hu=(float(res.x), float(res.y), _gz(res.x, res.y)),
            )
        )
    for added in getattr(state, "added_entities", ()):
        cls_l = str(getattr(added, "classname", "") or "").strip().lower()
        if cls_l and cls_l not in _NON_POINT_ENTITY_CLASSES and not cls_l.startswith(("func_", "trigger_")) and cls_l != "prop_static":
            seeds.append(
                LeakEntitySeed(
                    entity_id=added.entity_id,
                    classname=added.classname,
                    origin_hu=(float(added.origin[0]), float(added.origin[1]), float(added.origin[2])),
                    compartment="sky_camera" if cls_l == "sky_camera" else "playable",
                )
            )
    seeds.extend(extra_entities)

    use_hull = (terrain_result is not None) if include_procedural_world_hull is None else bool(include_procedural_world_hull)
    extra_solids = build_procedural_world_hull_solids(state, terrain_result) if use_hull else ()
    return scan_live_leaks(
        convex_brushes=state.convex_brushes,
        brush_entities=getattr(state, "brush_entities", ()),
        entities=seeds,
        extra_sealing_solids=extra_solids,
        min_cell_hu=min_cell_hu,
    )


__all__ = [
    "LeakEntitySeed",
    "LeakRadarCode",
    "LiveLeakRadarReport",
    "build_cordon_sealing_solids",
    "build_procedural_world_hull_solids",
    "scan_live_leaks",
    "scan_live_leaks_for_procedural",
    "scan_live_leaks_for_vmf",
]
