"""Pure-core seamless multi-biome displacement material painting (``paint_displacement_material``).

Allows painting different ``WorldVertexTransition`` biome blends (e.g. alpine snow<->gravel scree,
snow<->glacier ice, snow<->Jekotia stone rubble) onto arbitrary polygons or road corridors across
VMF Power-2/3/4 displacements with:
- Full 4-way ``symmetry_mode`` (``none`` | ``point_180`` | ``mirror_x`` | ``mirror_y``).
- Automatic cliff protection (``max_slope_deg`` keeps steep cliff tiles on rock blends).
- Organic multi-octave noise modulation inside the painted region (no artificial sharp polygons).
- **Mathematically guaranteed zero square tile seams:** every shared seam vertex between two
  adjacent displacement tiles carrying DIFFERENT effective materials is strictly locked to
  ``alpha = 0.0`` (shared base snow texture) with a smooth 1-ring interior taper!

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .build_recipes_geom import _polygon_outside_distance_vec, r2
from .convex_brush_uv import is_tool_material, normalize_brush_material
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_displacements import VmfDisplacementEngine
from .scene.vmf_materials import (
    FaceMaterialOverride,
    build_face_material_override_maps,
    normalize_vmf_material,
)
from .symmetry_transform import (
    resolve_step_symmetry_mode,
    transform_polygon_xy,
    transform_polyline_xyz,
)
from .terrain.grade_ramp import _quintic_fade
from .terrain.noise import smooth_value_noise_at
from .terrain_alpine_math import compute_welded_disp_normals, measure_max_seam_error
from .terrain_corridor_ops import (
    _finalize_vmf_disp,
    _polyline_coords_vec,
    _resample_waypoints,
    _validate_xy,
)

TERRAIN_MATERIAL_BATCH_OPS: frozenset[str] = frozenset(("paint_displacement_material",))


def effective_patch_material_map(
    patches: tuple[Any, ...],
    overrides: tuple[FaceMaterialOverride, ...],
) -> dict[int, str]:
    """Return ``{patch_index: normalized_effective_material}`` after applying *overrides*."""
    global_map, side_map = build_face_material_override_maps(overrides)
    out: dict[int, str] = {}
    for p_idx, patch in enumerate(patches):
        base_m = normalize_vmf_material(getattr(patch, "material_name", ""))
        sid = int(getattr(patch, "side_id", -1))
        out[p_idx] = side_map.get(sid) or global_map.get(base_m, base_m)
    return out


def lock_heterogeneous_material_seams(
    scratch: VmfDisplacementEngine,
    full_a: np.ndarray,
    eff_mat_by_patch: Mapping[int, str],
    *,
    taper_inner_ring: bool = True,
) -> int:
    """Clamp every shared vertex between differing displacement materials strictly to ``alpha=0.0``."""
    locked_verts: set[int] = set()
    hetero_patches: set[int] = set()
    for members, _base_same_mat in scratch._seam_groups:
        p_indices = {int(scratch._vert_to_patch[int(v)]) for v in members if int(scratch._vert_to_patch[int(v)]) >= 0}
        if len(p_indices) <= 1:
            continue
        mats = {eff_mat_by_patch.get(pi, "") for pi in p_indices}
        if len(mats) > 1:
            for v in members:
                vi = int(v)
                full_a[vi] = 0.0
                locked_verts.add(vi)
            hetero_patches.update(p_indices)

    if taper_inner_ring and hetero_patches:
        for p_idx in sorted(hetero_patches):
            p = scratch._patches[p_idx]
            sz, v0 = int(p.size), int(p.vertex_start)
            if sz < 3:
                continue
            v1 = v0 + sz * sz
            grid = full_a[v0:v1].reshape(sz, sz)
            locked_mask = np.zeros((sz, sz), dtype=bool)
            for r in range(sz):
                for c in range(sz):
                    if (v0 + r * sz + c) in locked_verts:
                        locked_mask[r, c] = True
            if not np.any(locked_mask):
                continue
            # Smooth 2-ring taper next to locked boundary edges so biome blends dissolve organically
            # into wind-drifted snow tongues (0.00 -> <=0.18 -> <=0.52) with zero sawtooth tile corners.
            def _dilate4(mask: np.ndarray) -> np.ndarray:
                out = np.zeros_like(mask)
                out[1:, :] |= mask[:-1, :]
                out[:-1, :] |= mask[1:, :]
                out[:, 1:] |= mask[:, :-1]
                out[:, :-1] |= mask[:, 1:]
                return out

            ring1 = _dilate4(locked_mask) & (~locked_mask)
            ring2 = _dilate4(locked_mask | ring1) & (~locked_mask) & (~ring1)
            changed = False
            if np.any(ring1):
                grid[ring1] = np.minimum(grid[ring1], 0.18)
                changed = True
            if np.any(ring2):
                grid[ring2] = np.minimum(grid[ring2], 0.52)
                changed = True
            if changed:
                full_a[v0:v1] = grid.ravel()
    return len(locked_verts)


def _merge_side_material_overrides(
    existing: tuple[FaceMaterialOverride, ...],
    swapped_side_ids: set[int],
    target_material: str,
) -> tuple[FaceMaterialOverride, ...]:
    kept = [
        ov
        for ov in existing
        if not (ov.scope == "side" and ov.side_id is not None and int(ov.side_id) in swapped_side_ids)
    ]
    for sid in sorted(swapped_side_ids):
        kept.append(
            FaceMaterialOverride(
                scope="side",
                side_id=int(sid),
                target_material=target_material,
            )
        )
    return tuple(kept)


def apply_terrain_material_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    fail_fn: Callable[[int, str, str, str], Exception],
    mirror_axis: Any = None,
    surface_override: Any = None,
    rebuilt_surface_out: list[Any] | None = None,
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Execute ``paint_displacement_material`` onto VMF Power-2/3/4 displacements."""
    if op != "paint_displacement_material":
        raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported terrain material op {op!r}.")

    raw_mat = str(step.get("material") or "").strip()
    if not raw_mat:
        raise fail_fn(idx, op, "MISSING_MATERIAL", "paint_displacement_material requires a non-empty 'material'.")
    try:
        target_mat = normalize_vmf_material(normalize_brush_material(raw_mat))
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_MATERIAL", str(exc)) from exc
    if not target_mat or is_tool_material(target_mat):
        raise fail_fn(idx, op, "INVALID_MATERIAL", f"Tool or empty material {raw_mat!r} cannot be painted onto displacements.")

    try:
        sym_mode = resolve_step_symmetry_mode(step, fallback_axis=mirror_axis)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc

    raw_poly = step.get("polygon_hu") or step.get("region_polygon_hu") or step.get("region_polygon")
    raw_wps = step.get("waypoints_hu") or step.get("points_hu") or step.get("waypoints")
    if raw_poly is None and raw_wps is None:
        raise fail_fn(idx, op, "INVALID_REGION", "paint_displacement_material requires 'polygon_hu' or 'waypoints_hu'.")

    patches = getattr(backend.base_data, "displacement_patches", ())
    if not patches:
        return doc, {
            "step_index": idx, "op": op, "material": target_mat, "symmetry_mode": sym_mode,
            "swapped_tiles": 0, "modified_disp_vertices": 0, "locked_seam_vertices": 0,
            "note": "No VMF displacements in scene.",
        }

    eff_surf = surface_override if surface_override is not None else backend.surface
    scratch = VmfDisplacementEngine(backend.base_data.mesh, patches)
    scratch.load_overlay_deltas(doc.displacement_deltas)
    disp_vidx = scratch._disp_vidx
    full_z = scratch._verts[:, 2].astype(np.float64).copy()
    orig_z = full_z.copy()
    full_a = scratch._alphas.astype(np.float64).copy()
    orig_a = full_a.copy()
    px = scratch._verts[disp_vidx, 0].astype(np.float64)
    py = scratch._verts[disp_vidx, 1].astype(np.float64)

    paint_alpha = max(0.0, min(1.0, float(step.get("paint_alpha", 0.85))))
    falloff = max(32.0, float(step.get("falloff_hu", 256.0)))
    width_hu = max(64.0, float(step.get("width_hu", step.get("road_width_hu", 512.0))))
    noise_amp = max(0.0, min(0.45, float(step.get("noise_amplitude", 0.22))))
    noise_wl = max(64.0, float(step.get("noise_wavelength_hu", 384.0)))
    max_slope_deg = max(5.0, min(85.0, float(step.get("max_slope_deg", 24.0))))
    protect_cliff_tiles = bool(step.get("protect_steep_cliff_tiles", True))
    min_tile_coverage = max(0.05, min(0.95, float(step.get("min_tile_coverage", 0.22))))
    seed = int(step.get("seed", 77))

    w_geom = np.zeros(px.shape, dtype=np.float64)
    if raw_poly is not None:
        if not isinstance(raw_poly, (list, tuple)) or len(raw_poly) < 3:
            raise fail_fn(idx, op, "INVALID_POLYGON", "paint_displacement_material polygon_hu requires >= 3 [x, y] vertices.")
        poly = [_validate_xy(p[0], p[1], idx, op, fail_fn) for p in raw_poly]
        polys = [poly, transform_polygon_xy(poly, sym_mode)] if sym_mode != "none" else [poly]
        for p_item in polys:
            dist = _polygon_outside_distance_vec(px, py, p_item)
            w_p = np.where(dist <= 0.0, 1.0, _quintic_fade(np.clip(1.0 - dist / falloff, 0.0, 1.0)))
            w_geom = np.maximum(w_geom, w_p)
    else:
        if not isinstance(raw_wps, (list, tuple)) or len(raw_wps) < 2:
            raise fail_fn(idx, op, "INVALID_WAYPOINTS", "paint_displacement_material waypoints_hu requires >= 2 [x, y] points.")
        wps = [(*_validate_xy(p[0], p[1], idx, op, fail_fn), 0.0) for p in raw_wps]
        passes = [wps, transform_polyline_xyz(wps, sym_mode)] if sym_mode != "none" else [wps]
        half_w = 0.5 * width_hu
        for pass_wps in passes:
            poly_xy, poly_s, _, _ = _resample_waypoints(pass_wps, lambda _x, _y: 0.0, step_hu=64.0)
            _, lat, d_beyond = _polyline_coords_vec(px, py, poly_xy, poly_s)
            d_edge = np.hypot(np.maximum(lat - half_w, 0.0), d_beyond)
            w_c = np.where(d_edge <= 0.0, 1.0, _quintic_fade(np.clip(1.0 - d_edge / falloff, 0.0, 1.0)))
            w_geom = np.maximum(w_geom, w_c)

    # Slope protection so steep cliff faces stay on alpine rock blends
    welded_nrm = compute_welded_disp_normals(scratch)[disp_vidx]
    slope_deg = np.degrees(np.arccos(np.clip(np.abs(welded_nrm[:, 2]), 0.0, 1.0)))
    slope_w = _quintic_fade(np.clip((max_slope_deg + 4.0 - slope_deg) / 8.0, 0.0, 1.0))

    # Organic multi-octave noise modulation so edges break naturally into snowdrifts
    span, o0 = float(SOURCE_SAFE_COORD_LIMIT_HU) * 2.0, -float(SOURCE_SAFE_COORD_LIMIT_HU)
    n1 = smooth_value_noise_at(px, py, seed=seed, stream=613, wavelength_hu=noise_wl, origin_x=o0, origin_y=o0, span_x=span, span_y=span)
    n2 = smooth_value_noise_at(px, py, seed=seed, stream=619, wavelength_hu=noise_wl * 0.45, origin_x=o0, origin_y=o0, span_x=span, span_y=span)
    organic = (0.65 * n1 + 0.35 * n2 - 0.5) * 2.0 * noise_amp

    eff_w = np.clip(w_geom * slope_w, 0.0, 1.0)
    target_a = np.clip(paint_alpha * eff_w + organic * np.clip(eff_w * 1.4, 0.0, 1.0), 0.0, 1.0)

    # Decide which displacement tiles switch to target_mat (protecting cliff-dominant tiles
    # and avoiding swapping outer neighbors that only graze the polygon's border vertices!)
    swapped_side_ids: set[int] = set()
    swapped_patch_indices: set[int] = set()
    for p_idx, patch in enumerate(scratch._patches):
        v0, v1 = int(patch.vertex_start), int(patch.vertex_start + patch.vertex_count)
        local_mask = (disp_vidx >= v0) & (disp_vidx < v1)
        if not np.any(local_mask):
            continue
        p_w = eff_w[local_mask]
        if float(p_w.mean()) < min_tile_coverage:
            continue
        p_slopes = slope_deg[local_mask]
        if protect_cliff_tiles and float(np.mean(p_slopes > (max_slope_deg + 4.0))) >= 0.30:
            continue
        swapped_side_ids.add(int(patch.side_id))
        swapped_patch_indices.add(p_idx)

    # Apply new per-side FaceMaterialOverrides
    new_overrides = _merge_side_material_overrides(doc.face_material_overrides, swapped_side_ids, target_mat)
    doc = doc.with_face_material_overrides(new_overrides)
    eff_mat_by_patch = effective_patch_material_map(scratch._patches, doc.face_material_overrides)

    # Update alpha ONLY on tiles whose effective material is target_mat
    for idx_in_disp, v_idx in enumerate(disp_vidx.tolist()):
        p_idx = int(scratch._vert_to_patch[v_idx])
        if p_idx in swapped_patch_indices and eff_w[idx_in_disp] > 0.01:
            full_a[v_idx] = max(full_a[v_idx] * (1.0 - eff_w[idx_in_disp]), float(target_a[idx_in_disp]))

    # Guarantee 0.000% visible square tile seams along all heterogeneous material boundaries!
    locked_n = lock_heterogeneous_material_seams(scratch, full_a, eff_mat_by_patch, taper_inner_ring=True)

    # Note: _finalize_vmf_disp averages seam alphas ONLY when base same_mat is True; to prevent
    # averaging across newly heterogeneous seams, keep locked_verts pinned to 0.0 explicitly after!
    nxt_doc, mod_n, _max_dz, rebuilt_surf = _finalize_vmf_disp(
        backend, doc, scratch, full_z, orig_z, full_a, orig_a, surface_override=eff_surf
    )
    if locked_n > 0:
        # Re-pin any heterogeneous boundary vertices after seam sync so they stay strictly 0.0.
        a_after = scratch._alphas.astype(np.float64).copy()
        lock_heterogeneous_material_seams(scratch, a_after, eff_mat_by_patch, taper_inner_ring=False)
        scratch._alphas[disp_vidx] = np.clip(a_after[disp_vidx], 0.0, 1.0).astype(np.float32)
        nxt_doc = nxt_doc.with_displacement_deltas(scratch.to_overlay_deltas())

    if rebuilt_surface_out is not None and rebuilt_surf is not None:
        rebuilt_surface_out.append(rebuilt_surf)

    return nxt_doc, {
        "step_index": idx,
        "op": op,
        "material": target_mat,
        "symmetry_mode": sym_mode,
        "swapped_tiles": len(swapped_side_ids),
        "swapped_side_ids": sorted(swapped_side_ids)[:32],
        "modified_disp_vertices": mod_n,
        "locked_seam_vertices": locked_n,
        "seam_max_error_hu": round(measure_max_seam_error(scratch), 6),
    }


__all__ = [
    "TERRAIN_MATERIAL_BATCH_OPS",
    "apply_terrain_material_vmf_step",
    "effective_patch_material_map",
    "lock_heterogeneous_material_seams",
]
