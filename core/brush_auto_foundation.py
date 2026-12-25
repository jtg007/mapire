"""Pure-core deterministic Brush-to-Terrain Auto-Foundation engine (Etappe 4a.2).

Snugs terrain heights seamlessly underneath ``1..N`` selected :class:`ConvexBrush`
objects (ramps, road slabs, retaining walls, bunker foundations) across BOTH:
- **Procedural Mode** (``HeightField`` / ``ProjectState`` via persisted
  ``TerrainSettings.brush_foundations`` so ``Preview = Export``, Save/Reload,
  symmetry, optional seam texture paint, and local prop re-grounding all work in
  **1 atomic Undo step**).
- **VMF-Overlay Mode** (``VmfDisplacementEngine`` / ``VmfOverlayDocument`` keeping
  existing Power 2/3 displacement topology strictly intact — NEVER Power 4 —
  stitching neighbor seams watertight, optionally blending transition alpha,
  refitting ``CompositeBVH`` via ``refit_vertex_z``, and running ``vmf_reground``
  in **1 atomic Undo step**).

Mathematical guarantees:
- Exact ``float64`` half-space underside ``z_underside(x, y)`` and topside
  ``z_topside(x, y)`` projection for arbitrary tilted/rotated convex polyhedra.
- **Hard Ramp Poke-Through Guard**: verifies every terrain vertex AND every
  continuous triangle surface intersecting each brush's 2D footprint ``T ∩ P_xy``
  (via exact convex Sutherland-Hodgman clipping + minimum-L2 projection) so NO
  vertex, edge chord, or triangle interior ever protrudes above
  ``z_topside - min_surface_clearance_hu`` (``0.0 HU`` poke-through).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from .brush_auto_foundation_math import (
    AutoFoundationResult,
    BrushFoundationHull,
    BrushFoundationSpec,
    DEFAULT_EMBED_OFFSET_HU,
    DEFAULT_MIN_SURFACE_CLEARANCE_HU,
    DEFAULT_SEAM_ALPHA_STRENGTH,
    DEFAULT_SKIRT_WIDTH_HU,
    FoundationFalloff,
    VALID_FOUNDATION_FALLOFFS,
    _MAX_AUTO_SKIRT_HU,
    build_foundation_hull_from_brush,
    build_foundation_spec_from_brushes,
    compute_foundation_vertex_targets as _compute_foundation_vertex_targets,
    enforce_triangle_poke_through_guard as _enforce_triangle_poke_through_guard,
    evaluate_hull_z_bounds,
)
from .convex_brush import ConvexBrush
from .layout import Point2D, SymmetryMode
from .prop_snap import PropSnapBox, compute_stack_world_z
from .scene.vmf_reground import (
    DEFAULT_REGROUND_MAX_OFFSET_HU,
    DEFAULT_REGROUND_PAD_HU,
    apply_reground_targets_to_overlay,
    capture_reground_targets,
    commit_displacement_preview_with_reground,
)
from .symmetry.convex_brushes import mirror_convex_brushes
from .texture_paint import TexturePaintMode, TexturePaintStroke, mirror_texture_paint_strokes
from .texture_settings import TextureSettings

if TYPE_CHECKING:
    from .project_state import ProjectState
    from .scene.overlay import VmfOverlayDocument
    from .scene.vmf_backend import VmfOverlaySceneBackend
    from .scene.vmf_displacements import VmfDisplacementEngine
    from .terrain.results import TerrainResult


# ------------------------------------------------------------------ Procedural HeightField Implementation


def _grid_triangles_in_aabb(
    rows: int,
    cols: int,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
) -> np.ndarray:
    """Build exact triangle indices for grid cells ``[r0..r1-1] x [c0..c1-1]`` matching HeightField export."""
    if r1 - r0 < 2 or c1 - c0 < 2:
        return np.zeros((0, 3), dtype=np.int32)
    rs = np.arange(r0, r1 - 1, dtype=np.int32)
    cs = np.arange(c0, c1 - 1, dtype=np.int32)
    rr, cc = np.meshgrid(rs, cs, indexing="ij")
    rr = rr.reshape(-1)
    cc = cc.reshape(-1)
    v00 = rr * cols + cc
    v10 = v00 + 1
    v01 = v00 + cols
    v11 = v01 + 1
    t1 = np.column_stack((v00, v10, v11))
    t2 = np.column_stack((v00, v11, v01))
    return np.ascontiguousarray(np.vstack((t1, t2)), dtype=np.int32)


def apply_brush_foundation_to_grid_detailed(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    spec: BrushFoundationSpec,
    *,
    origin_x_hu: float = 0.0,
    origin_y_hu: float = 0.0,
) -> tuple[np.ndarray, int, int, float, tuple[float, float, float, float] | None]:
    """Apply one :class:`BrushFoundationSpec` to a ``float64`` height grid (``Preview = Export``)."""
    result = np.array(values, dtype=np.float64, copy=True)
    rows, cols = result.shape
    if rows < 2 or cols < 2 or not spec.hulls:
        return result, 0, 0, 0.0, None

    min_x = float(origin_x_hu) - float(world_width_hu) * 0.5
    min_y = float(origin_y_hu) - float(world_height_hu) * 0.5
    step_x = float(world_width_hu) / (cols - 1)
    step_y = float(world_height_hu) / (rows - 1)

    max_pad = _MAX_AUTO_SKIRT_HU if spec.max_slope_deg is not None else float(spec.skirt_width_hu) + max(step_x, step_y) * 2.0
    hx0 = min(h.bounds_min[0] for h in spec.hulls) - max_pad
    hy0 = min(h.bounds_min[1] for h in spec.hulls) - max_pad
    hx1 = max(h.bounds_max[0] for h in spec.hulls) + max_pad
    hy1 = max(h.bounds_max[1] for h in spec.hulls) + max_pad

    c0 = max(0, int(math.floor((hx0 - min_x) / step_x)) - 1)
    c1 = min(cols, int(math.ceil((hx1 - min_x) / step_x)) + 2)
    r0 = max(0, int(math.floor((hy0 - min_y) / step_y)) - 1)
    r1 = min(rows, int(math.ceil((hy1 - min_y) / step_y)) + 2)
    if c1 - c0 < 2 or r1 - r0 < 2:
        return result, 0, 0, 0.0, None

    sub_cols = c1 - c0
    sub_rows = r1 - r0
    xs_1d = min_x + np.arange(c0, c1, dtype=np.float64) * step_x
    ys_1d = min_y + np.arange(r0, r1, dtype=np.float64) * step_y
    gx, gy = np.meshgrid(xs_1d, ys_1d)
    sub_xy = np.column_stack((gx.reshape(-1), gy.reshape(-1)))
    sub_orig_z = result[r0:r1, c0:c1].reshape(-1).copy()

    new_z, touched, _seam_w = _compute_foundation_vertex_targets(sub_xy, sub_orig_z, spec)
    tris = _grid_triangles_in_aabb(sub_rows, sub_cols, 0, sub_rows, 0, sub_cols)
    fixes, max_poke, guard_touched = _enforce_triangle_poke_through_guard(sub_xy, new_z, tris, spec)
    touched |= guard_touched

    result[r0:r1, c0:c1] = new_z.reshape(sub_rows, sub_cols)
    mod_idx = np.nonzero(np.abs(new_z - sub_orig_z) >= 1e-4)[0]
    aabb: tuple[float, float, float, float] | None = None
    if mod_idx.size > 0:
        mx = sub_xy[mod_idx, 0]
        my = sub_xy[mod_idx, 1]
        aabb = (float(mx.min()), float(my.min()), float(mx.max()), float(my.max()))
    return result, int(mod_idx.size), fixes, max_poke, aabb


def apply_brush_foundations_to_grid(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    foundations: Sequence[BrushFoundationSpec],
    *,
    origin_x_hu: float = 0.0,
    origin_y_hu: float = 0.0,
) -> np.ndarray:
    """Apply all persisted :class:`BrushFoundationSpec` entries in deterministic order."""
    cur = np.array(values, dtype=np.float64, copy=True)
    for spec in foundations:
        cur, _mod, _fix, _poke, _aabb = apply_brush_foundation_to_grid_detailed(
            cur, world_width_hu, world_height_hu, spec, origin_x_hu=origin_x_hu, origin_y_hu=origin_y_hu
        )
    return cur


def _make_terrain_result_with_values(terrain: TerrainResult, values: np.ndarray) -> TerrainResult:
    from .terrain.heightfield import HeightField
    from .terrain.results import TerrainMetadata, TerrainResult as _TerrainResult

    hf = terrain.heightfield
    base_vals = hf.unsculpted_values if hf.unsculpted_values is not None else hf.values
    new_hf = HeightField(
        values=values, world_width_hu=hf.world_width_hu, world_height_hu=hf.world_height_hu,
        grid_width=hf.grid_width, grid_height=hf.grid_height,
        origin_x_hu=hf.origin_x_hu, origin_y_hu=hf.origin_y_hu, unsculpted_values=base_vals,
    )
    new_meta = TerrainMetadata(
        min_height_hu=float(new_hf.values.min()), max_height_hu=float(new_hf.values.max()),
        route_ids=terrain.metadata.route_ids, water_level_hu=terrain.metadata.water_level_hu,
        open_water_edges=terrain.metadata.open_water_edges,
    )
    return _TerrainResult(heightfield=new_hf, style=terrain.style, metadata=new_meta, walkability=terrain.walkability)


def apply_brush_foundations_to_terrain(
    terrain: TerrainResult,
    foundations: Sequence[BrushFoundationSpec],
) -> TerrainResult:
    """Incrementally apply ``foundations`` to an existing :class:`TerrainResult` (bit-identical to regen)."""
    if not foundations:
        return terrain
    hf = terrain.heightfield
    values = apply_brush_foundations_to_grid(
        hf.values, hf.world_width_hu, hf.world_height_hu, foundations,
        origin_x_hu=hf.origin_x_hu, origin_y_hu=hf.origin_y_hu,
    )
    return _make_terrain_result_with_values(terrain, values)


def _build_procedural_seam_paint_strokes(
    hulls: Sequence[BrushFoundationHull],
    skirt_width_hu: float,
    symmetry_mode: SymmetryMode,
) -> tuple[TexturePaintStroke, ...]:
    """Generate deterministic gravel/rock seam strokes tracing each brush perimeter."""
    radius = max(48.0, min(256.0, float(skirt_width_hu) * 0.45))
    strokes: list[TexturePaintStroke] = []
    for hull in hulls:
        if len(hull.footprint_xy) < 3:
            continue
        pts = tuple(Point2D(x, y) for x, y in (*hull.footprint_xy, hull.footprint_xy[0]))
        base = TexturePaintStroke(
            mode=TexturePaintMode.DIRT_GRAVEL, points=pts, radius_hu=radius,
            strength=DEFAULT_SEAM_ALPHA_STRENGTH, hardness=0.35,
        )
        strokes.extend(mirror_texture_paint_strokes(base, symmetry_mode))
    return tuple(strokes)


def _reground_procedural_props_for_foundation(
    state: ProjectState,
    old_terrain: TerrainResult,
    new_terrain: TerrainResult,
    hulls: Sequence[BrushFoundationHull],
    changed_xy_aabb: tuple[float, float, float, float] | None,
) -> tuple[ProjectState, tuple[str, ...]]:
    """Keep ground-snapped props flush on the updated terrain and roof/brush-stacked props pinned."""
    if changed_xy_aabb is None:
        return state, ()
    x0, y0, x1, y1 = changed_xy_aabb
    pad = 64.0
    old_hf, new_hf = old_terrain.heightfield, new_terrain.heightfield
    brush_boxes = tuple(
        PropSnapBox(
            target_id=h.brush_id, label=h.brush_id, kind="structure",
            x=0.5 * (h.bounds_min[0] + h.bounds_max[0]), y=0.5 * (h.bounds_min[1] + h.bounds_max[1]),
            world_z=float(h.bounds_min[2]), yaw_degrees=0.0,
            bounds_min_hu=(-0.5 * (h.bounds_max[0] - h.bounds_min[0]), -0.5 * (h.bounds_max[1] - h.bounds_min[1]), 0.0),
            bounds_max_hu=(0.5 * (h.bounds_max[0] - h.bounds_min[0]), 0.5 * (h.bounds_max[1] - h.bounds_min[1]), float(h.bounds_max[2] - h.bounds_min[2])),
        )
        for h in hulls
    )

    regrounded_ids: list[str] = []

    def _reground_seq(items: Sequence[Any], id_attr: str) -> tuple[tuple[Any, ...], bool]:
        out = list(items)
        changed = False
        for idx, item in enumerate(items):
            px, py = float(item.x), float(item.y)
            if not (x0 - pad <= px <= x1 + pad and y0 - pad <= py <= y1 + pad):
                continue
            if not (old_hf.min_x_hu <= px <= old_hf.max_x_hu and old_hf.min_y_hu <= py <= old_hf.max_y_hu):
                continue
            old_g, new_g = old_hf.sample_world(px, py), new_hf.sample_world(px, py)
            if abs(new_g - old_g) < 1e-2:
                continue
            old_world_z = old_g + float(item.z_offset_hu)
            stack_z, stack_tgt = compute_stack_world_z(px, py, brush_boxes, base_z=old_g)
            if stack_tgt is not None and old_world_z >= stack_z - 8.0:
                new_off = round(old_world_z - new_g, 3)
                if abs(new_off - float(item.z_offset_hu)) >= 1e-2:
                    out[idx] = replace(item, z_offset_hu=new_off)
                    changed = True
            regrounded_ids.append(str(getattr(item, id_attr)))
        return tuple(out), changed

    next_props, p_chg = _reground_seq(state.manual_props, "prop_id")
    next_mps, m_chg = _reground_seq(state.mprefab_instances, "instance_id")
    if p_chg or m_chg:
        state = replace(state, manual_props=next_props, mprefab_instances=next_mps)
    return state, tuple(regrounded_ids)


def apply_brush_auto_foundation_procedural(
    state: ProjectState,
    brush_ids: Sequence[str],
    *,
    skirt_width_hu: float = DEFAULT_SKIRT_WIDTH_HU,
    embed_offset_hu: float = DEFAULT_EMBED_OFFSET_HU,
    min_surface_clearance_hu: float = DEFAULT_MIN_SURFACE_CLEARANCE_HU,
    falloff: FoundationFalloff = "smoothstep",
    max_slope_deg: float | None = None,
    paint_seam_alpha: bool = True,
    reground_props: bool = True,
    mirror: bool = False,
) -> tuple[ProjectState, AutoFoundationResult]:
    """Pure-core Procedural Auto-Foundation returning ``(next_state, AutoFoundationResult)``."""
    by_id = {b.brush_id: b for b in state.convex_brushes}
    selected = [by_id[k] for k in dict.fromkeys(str(x) for x in brush_ids) if k in by_id]
    if not selected:
        raise ValueError("No valid ConvexBrush IDs found for Auto-Foundation.")

    all_brushes: list[ConvexBrush] = list(selected)
    if mirror and state.symmetry_mode is not SymmetryMode.OFF:
        for br in selected:
            all_brushes.extend(mirror_convex_brushes(br, state.symmetry_mode, all_brushes))

    spec = build_foundation_spec_from_brushes(
        all_brushes, skirt_width_hu=skirt_width_hu, embed_offset_hu=embed_offset_hu,
        min_surface_clearance_hu=min_surface_clearance_hu, falloff=falloff, max_slope_deg=max_slope_deg,
    )
    next_settings = replace(state.terrain_settings, brush_foundations=(*state.terrain_settings.brush_foundations, spec))

    next_textures, seam_count = state.textures, 0
    if paint_seam_alpha:
        paint_strokes = _build_procedural_seam_paint_strokes(
            spec.hulls, spec.skirt_width_hu, SymmetryMode.OFF if mirror else state.symmetry_mode
        )
        if paint_strokes:
            base_tex = next_textures if next_textures is not None else TextureSettings()
            next_textures = replace(base_tex, paint_strokes=(*base_tex.paint_strokes, *paint_strokes))
            seam_count = len(paint_strokes)

    old_terrain = state.terrain_result
    mod_verts, fixes, max_poke, changed_aabb, next_terrain = 0, 0, 0.0, None, old_terrain
    if old_terrain is not None:
        hf = old_terrain.heightfield
        vals, mod_verts, fixes, max_poke, changed_aabb = apply_brush_foundation_to_grid_detailed(
            hf.values, hf.world_width_hu, hf.world_height_hu, spec,
            origin_x_hu=hf.origin_x_hu, origin_y_hu=hf.origin_y_hu,
        )
        next_terrain = _make_terrain_result_with_values(old_terrain, vals)

    next_state = replace(state, terrain_settings=next_settings, terrain_result=next_terrain, textures=next_textures)
    regrounded_ids: tuple[str, ...] = ()
    if reground_props and old_terrain is not None and next_terrain is not None:
        next_state, regrounded_ids = _reground_procedural_props_for_foundation(
            next_state, old_terrain, next_terrain, spec.hulls, changed_aabb
        )
    return next_state, AutoFoundationResult(
        brush_ids=tuple(b.brush_id for b in selected), modified_vertices=mod_verts,
        clamped_poke_through_fixes=fixes, max_poke_through_after_hu=max_poke,
        seam_alpha_vertices=seam_count, regrounded_count=len(regrounded_ids),
        regrounded_ids=regrounded_ids, changed_xy_aabb=changed_aabb,
    )


# ------------------------------------------------------------------ VMF-Overlay Displacement Implementation


def _apply_foundation_to_disp_engine(
    engine: VmfDisplacementEngine,
    spec: BrushFoundationSpec,
    *,
    paint_seam_alpha: bool = True,
    seam_alpha_strength: float = DEFAULT_SEAM_ALPHA_STRENGTH,
) -> tuple[int, int, float, int, tuple[float, float, float, float] | None]:
    """Mutate *engine* displacement vertices watertightly (keeping Power 2/3 strictly intact)."""
    if not engine.has_displacements or engine._disp_vidx.size == 0:
        return 0, 0, 0.0, 0, None

    # Work on full vertex buffer arrays indexed by mesh triangles so guard checks exact displacement tris.
    full_xy = engine._verts[:, :2].astype(np.float64)
    full_z_orig = engine._verts[:, 2].astype(np.float64).copy()
    full_z = full_z_orig.copy()

    disp_vidx = engine._disp_vidx
    disp_xy = full_xy[disp_vidx]
    disp_orig_z = full_z_orig[disp_vidx]

    new_disp_z, touched_disp, seam_w = _compute_foundation_vertex_targets(disp_xy, disp_orig_z, spec)
    full_z[disp_vidx] = new_disp_z

    # Synchronize coincident seam vertices conservatively BEFORE triangle poke-through guard.
    touched_global = disp_vidx[touched_disp]
    if touched_global.size > 0 and engine._seam_groups:
        seen_gids: set[int] = set()
        for gid in np.unique(engine._vert_to_seam[touched_global]).tolist():
            if gid < 0 or gid in seen_gids:
                continue
            seen_gids.add(gid)
            members = engine._seam_groups[gid][0]
            full_z[members] = float(np.mean(full_z[members]))

    # Extract displacement triangles only for exact T ∩ P_xy poke-through enforcement.
    from .scene.interfaces import TriangleMeshData

    base_mesh = engine._base_mesh
    disp_tri_mask = base_mesh.surface_kinds == TriangleMeshData.KIND_DISPLACEMENT
    disp_tris = base_mesh.indices[disp_tri_mask]

    fixes, max_poke, guard_touched_full = _enforce_triangle_poke_through_guard(
        full_xy,
        full_z,
        disp_tris,
        spec,
        seam_groups=engine._seam_groups,
        vert_to_seam=engine._vert_to_seam,
    )

    # Final watertight seam pass: any seam group touched by guard uses min-Z (never pulls upward!),
    # other touched seam groups keep exact consensus Z.
    all_changed = np.abs(full_z - full_z_orig) >= 1e-4
    # Only allow displacement vertices to change (never non-displacement world brushes).
    disp_mask_full = engine._vert_to_patch >= 0
    all_changed &= disp_mask_full
    changed_vidx = np.nonzero(all_changed)[0].astype(np.int32)

    if changed_vidx.size > 0 and engine._seam_groups:
        for gid in np.unique(engine._vert_to_seam[changed_vidx]).tolist():
            if gid < 0:
                continue
            members = engine._seam_groups[gid][0]
            if bool(np.any(guard_touched_full[members])):
                full_z[members] = float(np.min(full_z[members]))
            else:
                full_z[members] = float(np.mean(full_z[members]))
            all_changed[members] = True

    changed_vidx = np.nonzero(all_changed)[0].astype(np.int32)
    engine._verts[disp_vidx, 2] = full_z[disp_vidx].astype(np.float32)

    seam_alpha_count = 0
    alpha_touched_list: list[np.ndarray] = []
    if paint_seam_alpha and np.any(seam_w > 1e-3):
        strength = max(0.0, min(1.0, float(seam_alpha_strength)))
        a_mask = seam_w > 1e-3
        a_vidx = disp_vidx[a_mask]
        old_a = engine._alphas[a_vidx].astype(np.float64)
        tgt_a = np.clip(old_a + strength * seam_w[a_mask] * (1.0 - old_a), 0.0, 1.0)
        delta_a = np.abs(tgt_a - old_a) >= 1e-4
        if np.any(delta_a):
            upd_vidx = a_vidx[delta_a]
            engine._alphas[upd_vidx] = tgt_a[delta_a].astype(np.float32)
            seam_alpha_count = int(upd_vidx.size)
            alpha_touched_list.append(upd_vidx)

    # Stitch alpha on matching-material seams and mark all touched patches dirty + recompute normals.
    touched_patches: set[int] = set()
    if changed_vidx.size > 0:
        for p_idx in np.unique(engine._vert_to_patch[changed_vidx]).tolist():
            if p_idx >= 0:
                touched_patches.add(int(p_idx))
                engine._dirty_side_ids.add(int(engine._patches[int(p_idx)].side_id))
    if alpha_touched_list:
        a_all = np.unique(np.concatenate(alpha_touched_list))
        touched_patches.update(engine._stitch_seams(a_all, stitch_z=False, stitch_alpha=True))

    if touched_patches:
        engine._recompute_patch_normals(touched_patches)

    changed_aabb: tuple[float, float, float, float] | None = None
    if changed_vidx.size > 0:
        cx = full_xy[changed_vidx, 0]
        cy = full_xy[changed_vidx, 1]
        changed_aabb = (float(cx.min()), float(cy.min()), float(cx.max()), float(cy.max()))

    return int(changed_vidx.size), fixes, max_poke, seam_alpha_count, changed_aabb


def apply_brush_auto_foundation_vmf(
    backend: VmfOverlaySceneBackend,
    brush_ids: Sequence[str],
    *,
    skirt_width_hu: float = DEFAULT_SKIRT_WIDTH_HU,
    embed_offset_hu: float = DEFAULT_EMBED_OFFSET_HU,
    min_surface_clearance_hu: float = DEFAULT_MIN_SURFACE_CLEARANCE_HU,
    falloff: FoundationFalloff = "smoothstep",
    max_slope_deg: float | None = None,
    paint_seam_alpha: bool = True,
    seam_alpha_strength: float = DEFAULT_SEAM_ALPHA_STRENGTH,
    reground_props: bool = True,
) -> AutoFoundationResult:
    """Apply Auto-Foundation onto *backend* displacements + CompositeBVH + reground in **1 Undo step**."""
    by_id = {b.brush_id: b for b in backend.overlay.convex_brushes}
    selected = [by_id[str(bid)] for bid in dict.fromkeys(str(x) for x in brush_ids) if str(bid) in by_id]
    if not selected:
        raise ValueError("No valid ConvexBrush IDs found in VMF overlay for Auto-Foundation.")
    if not backend.displacement_engine.has_displacements:
        raise ValueError("VMF scene contains no displacements to conform to the selected brush(es).")

    spec = build_foundation_spec_from_brushes(
        selected, skirt_width_hu=skirt_width_hu, embed_offset_hu=embed_offset_hu,
        min_surface_clearance_hu=min_surface_clearance_hu, falloff=falloff, max_slope_deg=max_slope_deg,
    )
    engine = backend.displacement_engine
    engine.load_overlay_deltas(backend.overlay.displacement_deltas)
    mod_verts, fixes, max_poke, seam_alpha_cnt, changed_aabb = _apply_foundation_to_disp_engine(
        engine, spec, paint_seam_alpha=paint_seam_alpha, seam_alpha_strength=seam_alpha_strength,
    )
    _committed, reground_res = commit_displacement_preview_with_reground(backend, reground_objects=reground_props)
    return AutoFoundationResult(
        brush_ids=tuple(b.brush_id for b in selected), modified_vertices=mod_verts,
        clamped_poke_through_fixes=fixes, max_poke_through_after_hu=max_poke,
        seam_alpha_vertices=seam_alpha_cnt, regrounded_count=reground_res.regrounded_count,
        regrounded_ids=reground_res.affected_ids, changed_xy_aabb=changed_aabb or reground_res.changed_xy_aabb,
    )


def build_brush_auto_foundation_vmf_overlay(
    backend: VmfOverlaySceneBackend,
    doc: VmfOverlayDocument,
    brush_ids: Sequence[str],
    *,
    skirt_width_hu: float = DEFAULT_SKIRT_WIDTH_HU,
    embed_offset_hu: float = DEFAULT_EMBED_OFFSET_HU,
    min_surface_clearance_hu: float = DEFAULT_MIN_SURFACE_CLEARANCE_HU,
    falloff: FoundationFalloff = "smoothstep",
    max_slope_deg: float | None = None,
    paint_seam_alpha: bool = True,
    seam_alpha_strength: float = DEFAULT_SEAM_ALPHA_STRENGTH,
    reground_props: bool = True,
) -> tuple[VmfOverlayDocument, AutoFoundationResult]:
    """Non-mutating ACID overlay builder for ``mapire_apply_scene_batch`` (VMF mode)."""
    from .scene.vmf_backend_ops import rebuild_surface_from_displacements
    from .scene.vmf_displacements import VmfDisplacementEngine

    by_id = {b.brush_id: b for b in doc.convex_brushes}
    selected = [by_id[k] for k in dict.fromkeys(str(x) for x in brush_ids) if k in by_id]
    if not selected:
        raise ValueError("No valid ConvexBrush IDs found in VMF overlay for Auto-Foundation.")
    if not backend.base_data.displacement_patches:
        raise ValueError("VMF scene contains no displacements to conform to the selected brush(es).")

    spec = build_foundation_spec_from_brushes(
        selected, skirt_width_hu=skirt_width_hu, embed_offset_hu=embed_offset_hu,
        min_surface_clearance_hu=min_surface_clearance_hu, falloff=falloff, max_slope_deg=max_slope_deg,
    )
    scratch = VmfDisplacementEngine(backend.base_data.mesh, backend.base_data.displacement_patches)
    scratch.load_overlay_deltas(doc.displacement_deltas)
    mod_verts, fixes, max_poke, seam_alpha_cnt, changed_aabb = _apply_foundation_to_disp_engine(
        scratch, spec, paint_seam_alpha=paint_seam_alpha, seam_alpha_strength=seam_alpha_strength,
    )
    nxt = doc.with_displacement_deltas(scratch.to_overlay_deltas())

    regrounded_ids: tuple[str, ...] = ()
    if reground_props and changed_aabb is not None:
        change_info = scratch.pending_z_change_info(pad_hu=DEFAULT_REGROUND_PAD_HU)
        if change_info is not None:
            c_aabb, mod_sids = change_info
            targets = capture_reground_targets(backend, c_aabb, mod_sids, max_offset_hu=DEFAULT_REGROUND_MAX_OFFSET_HU)
            if targets:
                tmp_surface = rebuild_surface_from_displacements(
                    backend.surface, mesh=scratch.current_mesh(), base_bounds=backend.surface.bounds,
                    display_mesh=None, changed_xy_aabb=c_aabb, z_changed=True,
                )
                nxt, regrounded_ids = apply_reground_targets_to_overlay(nxt, targets, tmp_surface)

    return nxt, AutoFoundationResult(
        brush_ids=tuple(b.brush_id for b in selected), modified_vertices=mod_verts,
        clamped_poke_through_fixes=fixes, max_poke_through_after_hu=max_poke,
        seam_alpha_vertices=seam_alpha_cnt, regrounded_count=len(regrounded_ids),
        regrounded_ids=regrounded_ids, changed_xy_aabb=changed_aabb,
    )


__all__ = [
    "AutoFoundationResult",
    "BrushFoundationHull",
    "BrushFoundationSpec",
    "DEFAULT_EMBED_OFFSET_HU",
    "DEFAULT_MIN_SURFACE_CLEARANCE_HU",
    "DEFAULT_SEAM_ALPHA_STRENGTH",
    "DEFAULT_SKIRT_WIDTH_HU",
    "FoundationFalloff",
    "VALID_FOUNDATION_FALLOFFS",
    "apply_brush_auto_foundation_procedural",
    "apply_brush_auto_foundation_vmf",
    "apply_brush_foundation_to_grid_detailed",
    "apply_brush_foundations_to_grid",
    "apply_brush_foundations_to_terrain",
    "build_brush_auto_foundation_vmf_overlay",
    "build_foundation_hull_from_brush",
    "build_foundation_spec_from_brushes",
    "evaluate_hull_z_bounds",
]
