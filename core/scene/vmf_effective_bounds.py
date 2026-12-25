"""Single Source of Truth for dynamic playable ``SceneBounds`` in ``VmfOverlaySceneBackend``.

Unifies base VMF geometry bounds with live overlay additions (``ConvexBrush`` solids,
brush structures, block volumes, ``.mprefab`` instances, and point entities) so 2D
views, 3D camera framing, top-down renders, ``mapire://scene/topology``, Cordon,
compile staging, and Empires ``emp_info_map_overview`` auto-bounds always read one
authoritative envelope via ``backend.surface.bounds``.

Behavior invariants:
- Non-empty base VMFs preserve their existing bounds untouched when overlay edits sit
  inside the map, and expand smoothly when new overlay geometry extends beyond them.
- Empty/blank base VMFs (0 base triangles) immediately drop the initial ``±1024 HU``
  placeholder as soon as the first playable brush, structure, volume, or entity exists,
  and re-derive ``primary_heightfield`` to stay aligned with the grown playable extent.
- Isolated 3D-skybox items (``sky_camera`` entities and ``group_id == "skybox_3d"``
  brushes) never pollute playable scene bounds.

Pure Python — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, TYPE_CHECKING

from ..convex_brush import build_convex_brushes_collision_mesh
from ..mprefab_collision import build_vmf_mprefab_collision_mesh
from ..terrain.heightfield import HeightField
from .bvh_composite import CompositeBVH
from .interfaces import SceneBounds, SceneObject
from .vmf_structures import vmf_structure_footprint_xy
from .vmf_surface_store import MeshSurfaceQuery

if TYPE_CHECKING:
    from .overlay import VmfOverlayDocument
    from .vmf_surface_store import VmfBaseSceneData

_SKYBOX_3D_GROUP_ID: str = "skybox_3d"
_ENTITY_ONLY_PAD_XY_HU: float = 256.0
_MIN_HEIGHTFIELD_GRID: int = 17
_MAX_HEIGHTFIELD_GRID: int = 129


def bounds_nearly_equal(a: SceneBounds, b: SceneBounds, *, tol_hu: float = 1e-2) -> bool:
    """Return ``True`` when two :class:`SceneBounds` match within *tol_hu* on every axis."""
    tol = max(0.0, float(tol_hu))
    return (
        abs(a.min_x - b.min_x) <= tol
        and abs(a.max_x - b.max_x) <= tol
        and abs(a.min_y - b.min_y) <= tol
        and abs(a.max_y - b.max_y) <= tol
        and abs(a.min_z - b.min_z) <= tol
        and abs(a.max_z - b.max_z) <= tol
    )


def _merge_box(
    acc: list[float] | None,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> list[float] | None:
    vals = (float(x0), float(x1), float(y0), float(y1), float(z0), float(z1))
    if not all(math.isfinite(v) for v in vals):
        return acc
    lx0, lx1 = (vals[0], vals[1]) if vals[0] <= vals[1] else (vals[1], vals[0])
    ly0, ly1 = (vals[2], vals[3]) if vals[2] <= vals[3] else (vals[3], vals[2])
    lz0, lz1 = (vals[4], vals[5]) if vals[4] <= vals[5] else (vals[5], vals[4])
    if acc is None:
        return [lx0, lx1, ly0, ly1, lz0, lz1]
    acc[0] = min(acc[0], lx0)
    acc[1] = max(acc[1], lx1)
    acc[2] = min(acc[2], ly0)
    acc[3] = max(acc[3], ly1)
    acc[4] = min(acc[4], lz0)
    acc[5] = max(acc[5], lz1)
    return acc


def _merge_scene_bounds(acc: list[float] | None, b: SceneBounds | None) -> list[float] | None:
    if b is None:
        return acc
    return _merge_box(acc, b.min_x, b.max_x, b.min_y, b.max_y, b.min_z, b.max_z)


def compute_effective_vmf_bounds(
    base: VmfBaseSceneData,
    bvh: Any | None,
    overlay: VmfOverlayDocument | None,
    *,
    active_objects: Iterable[SceneObject] | None = None,
) -> SceneBounds:
    """Compute the authoritative playable :class:`SceneBounds` for a VMF + overlay scene."""
    acc: list[float] | None = None
    base_has_mesh = bool(base.mesh is not None and int(base.mesh.triangle_count) > 0)

    if bvh is not None and int(getattr(bvh, "triangle_count", 0)) > 0:
        acc = _merge_scene_bounds(acc, bvh.bounds)
    elif base_has_mesh:
        acc = _merge_scene_bounds(acc, base.bounds)

    if overlay is not None:
        for brush in overlay.convex_brushes:
            if str(getattr(brush, "group_id", "") or "").strip().lower() == _SKYBOX_3D_GROUP_ID:
                continue
            geom = brush.geometry()
            bmin, bmax = geom.bounds_min, geom.bounds_max
            acc = _merge_box(acc, bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])

        for st in overlay.structures():
            pts = vmf_structure_footprint_xy(st)
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                z0 = float(st.origin[2])
                z1 = z0 + max(1.0, float(st.height_hu))
                acc = _merge_box(acc, min(xs), max(xs), min(ys), max(ys), z0, z1)

        for vol in overlay.block_volumes():
            bmin, bmax = vol.bounds_min, vol.bounds_max
            acc = _merge_box(acc, bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])

        for mp in overlay.mprefab_instances():
            ox, oy, oz = float(mp.origin[0]), float(mp.origin[1]), float(mp.origin[2])
            acc = _merge_box(acc, ox, ox, oy, oy, oz, oz)

    if acc is not None:
        return SceneBounds(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5])

    # No playable mesh/brush geometry yet (e.g. blank VMF with point entities only).
    objs = active_objects if active_objects is not None else base.objects
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for obj in objs:
        if str(getattr(obj, "classname", "") or "").strip().lower() == "sky_camera":
            continue
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        if math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz):
            xs.append(ox)
            ys.append(oy)
            zs.append(oz)
    if xs:
        return SceneBounds(
            min(xs) - _ENTITY_ONLY_PAD_XY_HU,
            max(xs) + _ENTITY_ONLY_PAD_XY_HU,
            min(ys) - _ENTITY_ONLY_PAD_XY_HU,
            max(ys) + _ENTITY_ONLY_PAD_XY_HU,
            min(zs),
            max(zs),
        )

    return base.bounds


def should_refresh_primary_heightfield(
    prev_bounds: SceneBounds,
    next_bounds: SceneBounds,
    prev_hf: HeightField | None,
    *,
    bvh_triangle_count: int = 0,
    geometry_changed: bool = False,
    base_is_empty: bool = False,
) -> bool:
    """Return ``True`` when ``primary_heightfield`` must be re-derived for *next_bounds*."""
    if prev_hf is None:
        return True
    if not bounds_nearly_equal(prev_bounds, next_bounds, tol_hu=1e-2):
        return True
    if base_is_empty and geometry_changed and int(bvh_triangle_count) > 0:
        return True
    return False


def derive_effective_primary_heightfield(
    bvh: Any,
    bounds: SceneBounds,
    prev_hf: HeightField | None,
) -> HeightField:
    """Re-derive an aspect-proportional ``primary_heightfield`` covering *bounds*."""
    base_res = _MAX_HEIGHTFIELD_GRID
    if prev_hf is not None:
        base_res = max(_MIN_HEIGHTFIELD_GRID, min(_MAX_HEIGHTFIELD_GRID, max(int(prev_hf.grid_width), int(prev_hf.grid_height))))
    aspect = bounds.width_hu / max(1.0, bounds.height_hu)
    if aspect >= 1.0:
        gw = base_res
        gh = max(_MIN_HEIGHTFIELD_GRID, int(round(base_res / aspect)))
    else:
        gh = base_res
        gw = max(_MIN_HEIGHTFIELD_GRID, int(round(base_res * aspect)))
    return bvh.derive_primary_heightfield(bounds, grid_width=gw, grid_height=gh)


def rebuild_surface_for_convex_brushes(
    prev_surface: MeshSurfaceQuery,
    base: VmfBaseSceneData,
    doc: VmfOverlayDocument,
    *,
    base_has_mesh: bool,
) -> tuple[MeshSurfaceQuery, bool]:
    """Update brush BVH, effective bounds, and (when needed) primary heightfield."""
    playable_brushes = tuple(
        b for b in doc.convex_brushes
        if str(getattr(b, "group_id", "") or "").strip().lower() != _SKYBOX_3D_GROUP_ID
    )
    brush_mesh = build_convex_brushes_collision_mesh(
        playable_brushes,
        physics_classes=("solid",),
        brush_entities=doc.brush_entities,
    )
    cur_bvh = prev_surface.bvh
    if isinstance(cur_bvh, CompositeBVH):
        next_bvh = cur_bvh.with_updated_brushes(brush_mesh)
    else:
        next_bvh = CompositeBVH.from_mesh(cur_bvh.mesh).with_updated_brushes(brush_mesh)
    eff_bounds = compute_effective_vmf_bounds(base, next_bvh, doc)
    need_hf = should_refresh_primary_heightfield(
        prev_surface.bounds,
        eff_bounds,
        prev_surface.primary_heightfield,
        bvh_triangle_count=int(next_bvh.triangle_count),
        geometry_changed=True,
        base_is_empty=not base_has_mesh,
    )
    eff_hf = (
        derive_effective_primary_heightfield(next_bvh, eff_bounds, prev_surface.primary_heightfield)
        if need_hf
        else prev_surface.primary_heightfield
    )
    next_surface = MeshSurfaceQuery(
        next_bvh,  # type: ignore[arg-type]
        eff_bounds,
        eff_hf,
        revision=prev_surface.terrain_revision + 1,
        display_mesh=getattr(prev_surface, "_display_mesh", None),
    )
    return next_surface, need_hf


def rebuild_surface_for_mprefabs(
    prev_surface: MeshSurfaceQuery,
    doc: VmfOverlayDocument,
) -> MeshSurfaceQuery:
    """Update the ``CompositeBVH.mprefab_bvh`` branch from ``.phy`` collision hulls of placed mprefabs."""
    mp_mesh, _covered = build_vmf_mprefab_collision_mesh(doc.mprefab_instances())
    cur_bvh = prev_surface.bvh
    next_mesh = mp_mesh if mp_mesh.triangle_count > 0 else None
    if isinstance(cur_bvh, CompositeBVH):
        next_bvh = cur_bvh.with_updated_mprefabs(next_mesh, leaf_size=32)
    elif next_mesh is not None:
        next_bvh = CompositeBVH.from_mesh(cur_bvh.mesh).with_updated_mprefabs(next_mesh, leaf_size=32)
    else:
        return prev_surface
    if next_bvh is cur_bvh:
        return prev_surface
    return MeshSurfaceQuery(
        next_bvh,  # type: ignore[arg-type]
        prev_surface.bounds,
        prev_surface.primary_heightfield,
        revision=prev_surface.terrain_revision + 1,
        display_mesh=getattr(prev_surface, "_display_mesh", None),
    )


def sync_effective_surface_bounds(
    prev_surface: MeshSurfaceQuery,
    base: VmfBaseSceneData,
    doc: VmfOverlayDocument,
    *,
    active_objects: Iterable[SceneObject] | None = None,
    geometry_changed: bool = False,
    base_has_mesh: bool = True,
) -> MeshSurfaceQuery:
    """Return an updated :class:`MeshSurfaceQuery` if effective bounds or heightfield must change."""
    eff_bounds = compute_effective_vmf_bounds(
        base,
        prev_surface.bvh,
        doc,
        active_objects=active_objects,
    )
    need_hf = should_refresh_primary_heightfield(
        prev_surface.bounds,
        eff_bounds,
        prev_surface.primary_heightfield,
        bvh_triangle_count=int(getattr(prev_surface.bvh, "triangle_count", 0)),
        geometry_changed=geometry_changed,
        base_is_empty=not base_has_mesh,
    )
    if bounds_nearly_equal(prev_surface.bounds, eff_bounds) and not need_hf:
        return prev_surface
    eff_hf = (
        derive_effective_primary_heightfield(
            prev_surface.bvh,
            eff_bounds,
            prev_surface.primary_heightfield,
        )
        if need_hf
        else prev_surface.primary_heightfield
    )
    return MeshSurfaceQuery(
        prev_surface.bvh,
        eff_bounds,
        eff_hf,
        revision=prev_surface.terrain_revision + 1,
        display_mesh=getattr(prev_surface, "_display_mesh", None),
    )


__all__ = [
    "bounds_nearly_equal",
    "compute_effective_vmf_bounds",
    "derive_effective_primary_heightfield",
    "rebuild_surface_for_convex_brushes",
    "rebuild_surface_for_mprefabs",
    "should_refresh_primary_heightfield",
    "sync_effective_surface_bounds",
]
