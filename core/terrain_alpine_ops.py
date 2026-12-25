"""Pure-core VMF-displacement alpine ridge tectonics, hydraulic/talus erosion & physical snow/rock alpha (Etappe 7B).

Implements three deterministic VMF-displacement batch operations with guaranteed
``0.000 HU`` cross-patch seam stitching and structure/road protection masks:
- ``sculpt_alpine_ridge``
- ``erode_terrain_region``
- ``recompute_displacement_alpha``

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .build_recipes_geom import _polygon_outside_distance_vec, r2
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_displacements import VmfDisplacementEngine, _is_path_or_seabed_only_material
from .symmetry_transform import (
    resolve_step_symmetry_mode,
    transform_polygon_xy,
    transform_polyline_xyz,
)
from .terrain.grade_ramp import _quintic_fade
from .terrain.noise import smooth_value_noise_at
from .terrain_alpine_math import (
    apply_local_grid_erosion,
    build_protection_mask,
    compute_patch_laplacian_curvature,
    compute_welded_disp_normals,
    eval_ridged_multifractal_world,
    measure_max_seam_error,
    parse_polygon_list,
    signed_polyline_coords,
)
from .terrain_corridor_ops import _finalize_vmf_disp, _resample_waypoints, _validate_xy
from .terrain_material_ops import effective_patch_material_map, lock_heterogeneous_material_seams

ALPINE_TERRAIN_BATCH_OPS: frozenset[str] = frozenset(
    ("sculpt_alpine_ridge", "erode_terrain_region", "recompute_displacement_alpha")
)


def apply_alpine_terrain_vmf_step(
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
    """Apply ``sculpt_alpine_ridge``, ``erode_terrain_region``, or ``recompute_displacement_alpha``."""
    eff_surf = surface_override if surface_override is not None else backend.surface
    try:
        sym_mode = resolve_step_symmetry_mode(step, fallback_axis=mirror_axis)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc

    patches = getattr(backend.base_data, "displacement_patches", ())
    scratch = VmfDisplacementEngine(backend.base_data.mesh, patches) if patches else None
    if scratch is None or not scratch.has_displacements:
        return doc, {"step_index": idx, "op": op, "symmetry_mode": sym_mode, "modified_disp_vertices": 0, "note": "No VMF displacements in scene."}
    scratch.load_overlay_deltas(doc.displacement_deltas)

    disp_vidx = scratch._disp_vidx
    full_z = scratch._verts[:, 2].astype(np.float64).copy()
    full_a = scratch._alphas.astype(np.float64).copy()
    orig_z, orig_a = full_z.copy(), full_a.copy()
    px = scratch._verts[disp_vidx, 0].astype(np.float64)
    py = scratch._verts[disp_vidx, 1].astype(np.float64)
    excl_polys = parse_polygon_list(step.get("exclude_polygons"), idx, op, fail_fn)

    def _sample_z(x: float, y: float) -> float:
        hit = eff_surf.sample_ground(float(x), float(y))
        return float(hit.z) if hit is not None else 0.0

    if op == "sculpt_alpine_ridge":
        raw_line = step.get("ridge_polyline_hu") or step.get("waypoints_hu") or step.get("points_hu") or step.get("polyline_hu")
        raw_poly = step.get("polygon_hu") or step.get("region_polygon_hu")
        if raw_line is None and raw_poly is None:
            raise fail_fn(idx, op, "MISSING_GEOMETRY", "sculpt_alpine_ridge requires 'ridge_polyline_hu' (>=2 pts) or 'polygon_hu' (>=3 pts).")
        seed = int(step.get("seed", 77))
        sharpness = max(1.0, min(5.0, float(step.get("ridge_sharpness", 2.4))))
        width_hu = max(128.0, float(step.get("width_hu", 2048.0)))
        asym = max(-0.6, min(0.6, float(step.get("asymmetry", 0.2))))
        left_w = max(96.0, float(step.get("left_width_hu", 0.5 * width_hu * (1.0 - asym))))
        right_w = max(96.0, float(step.get("right_width_hu", 0.5 * width_hu * (1.0 + asym))))
        end_falloff = max(64.0, float(step.get("end_falloff_hu", 0.35 * width_hu)))
        warp_amp = max(0.0, float(step.get("warp_amplitude_hu", 520.0)))
        blend_mode = str(step.get("blend_mode") or "raise").strip().lower()
        protect_rad = max(0.0, float(step.get("protect_structures_radius_hu", 256.0)))
        allow = build_protection_mask(px, py, doc, exclude_polygons=excl_polys, protect_structures_radius_hu=protect_rad, sym_mode=sym_mode)

        z_cur = full_z[disp_vidx].copy()
        w_accum = np.zeros(disp_vidx.shape, dtype=np.float64)
        if raw_line is not None:
            if not isinstance(raw_line, (list, tuple)) or len(raw_line) < 2:
                raise fail_fn(idx, op, "INVALID_POLYLINE", "ridge_polyline_hu must have >= 2 points.")
            wps = [(_validate_xy(p[0], p[1], idx, op, fail_fn)[0], _validate_xy(p[0], p[1], idx, op, fail_fn)[1], float(p[2]) if len(p) >= 3 and p[2] is not None else None) for p in raw_line]
            amp_hu = float(step.get("amplitude_hu", 960.0))
            peak_z_opt = float(step["peak_z_hu"]) if step.get("peak_z_hu") is not None else None
            crag_amp = float(step.get("crag_amplitude_hu", max(140.0, 0.36 * abs(amp_hu))))
            passes = [wps, transform_polyline_xyz(wps, sym_mode)] if sym_mode != "none" else [wps]
            for p_idx_pass, wp_list in enumerate(passes):
                pxy, ps, zs, _ = _resample_waypoints(wp_list, _sample_z, step_hu=64.0)
                s_a, s_lat, d_b = signed_polyline_coords(px, py, pxy, ps)
                eff_lat = -s_lat if (p_idx_pass == 1 and sym_mode in ("mirror_x", "mirror_y")) else s_lat
                side_w = np.where(eff_lat >= 0.0, right_w, left_w)
                u_lat = np.clip(np.abs(eff_lat) / np.maximum(side_w, 1.0), 0.0, 1.0)
                w_lat = np.power(1.0 - u_lat, 1.0 + 0.45 * (sharpness - 1.0))
                w_end = 1.0 - _quintic_fade(np.clip(d_b / end_falloff, 0.0, 1.0))
                w = np.clip(w_lat * w_end * allow, 0.0, 1.0)
                nx_q = -px if (p_idx_pass == 1 and sym_mode in ("mirror_x", "point_180")) else px
                ny_q = -py if (p_idx_pass == 1 and sym_mode in ("mirror_y", "point_180")) else py
                ridge_n = eval_ridged_multifractal_world(nx_q, ny_q, seed=seed, sharpness=sharpness, warp_amp_hu=warp_amp)
                if peak_z_opt is not None:
                    z_tgt = z_cur + w * (peak_z_opt - z_cur) + (w ** 0.7) * (ridge_n - 0.32) * crag_amp
                elif any(pt[2] is not None for pt in wp_list):
                    z_spine = np.interp(np.clip(s_a, 0.0, float(ps[-1])), ps, zs)
                    z_tgt = z_cur + w * (z_spine - z_cur) + (w ** 0.7) * (ridge_n - 0.32) * crag_amp
                else:
                    z_tgt = z_cur + w * amp_hu * (0.62 + 0.76 * ridge_n)
                z_cur = np.maximum(z_cur, z_tgt) if blend_mode == "raise" else (z_cur + (z_tgt - z_cur) * np.where(w > 1e-4, 1.0, 0.0))
                w_accum = np.maximum(w_accum, w)
        else:
            if not isinstance(raw_poly, (list, tuple)) or len(raw_poly) < 3:
                raise fail_fn(idx, op, "INVALID_POLYGON", "polygon_hu must have >= 3 [x, y] vertices.")
            poly = [_validate_xy(p[0], p[1], idx, op, fail_fn) for p in raw_poly]
            falloff = max(64.0, float(step.get("falloff_hu", 384.0)))
            amp_hu = float(step.get("amplitude_hu", 960.0))
            polys = [poly, transform_polygon_xy(poly, sym_mode)] if sym_mode != "none" else [poly]
            for p_idx_pass, p_item in enumerate(polys):
                dist = _polygon_outside_distance_vec(px, py, p_item)
                w = np.where(dist <= 0.0, 1.0, _quintic_fade(np.clip(1.0 - dist / falloff, 0.0, 1.0))) * allow
                nx_q = -px if (p_idx_pass == 1 and sym_mode in ("mirror_x", "point_180")) else px
                ny_q = -py if (p_idx_pass == 1 and sym_mode in ("mirror_y", "point_180")) else py
                ridge_n = eval_ridged_multifractal_world(nx_q, ny_q, seed=seed, sharpness=sharpness, warp_amp_hu=warp_amp)
                z_tgt = z_cur + w * amp_hu * np.power(ridge_n, 0.85)
                z_cur = np.maximum(z_cur, z_tgt) if blend_mode == "raise" else z_tgt
                w_accum = np.maximum(w_accum, w)

        c_depth = max(0.0, float(step.get("couloir_depth_hu", 110.0)))
        c_steps = max(0, min(24, int(step.get("couloir_steps", 12))))
        t_iters = max(0, min(24, int(step.get("talus_iterations", 4))))
        t_angle = max(25.0, min(42.0, float(step.get("talus_angle_deg", 32.0))))
        if (c_depth > 0.0 and c_steps > 0) or t_iters > 0:
            z_cur = apply_local_grid_erosion(px, py, z_cur, np.clip(w_accum * allow, 0.0, 1.0), couloir_depth_hu=c_depth, couloir_steps=c_steps, talus_angle_deg=t_angle, talus_iterations=t_iters)
        full_z[disp_vidx] = z_cur
        nxt_doc, mod_n, max_dz, rebuilt = _finalize_vmf_disp(backend, doc, scratch, full_z, orig_z, full_a, orig_a, surface_override=eff_surf)
        if rebuilt_surface_out is not None and rebuilt is not None:
            rebuilt_surface_out.append(rebuilt)
        curv = compute_patch_laplacian_curvature(scratch)
        touched_mask = np.abs(full_z[disp_vidx] - orig_z[disp_vidx]) >= 1e-3
        mean_abs_curv = float(np.mean(np.abs(curv[disp_vidx[touched_mask]]))) if np.any(touched_mask) else 0.0
        return nxt_doc, {
            "step_index": idx, "op": op, "symmetry_mode": sym_mode, "ridge_sharpness": r2(sharpness),
            "modified_disp_vertices": mod_n, "max_delta_z_hu": r2(max_dz),
            "mean_abs_curvature_hu": round(mean_abs_curv, 3), "seam_max_error_hu": round(measure_max_seam_error(scratch), 6),
        }

    if op == "erode_terrain_region":
        raw_poly = step.get("polygon_hu") or step.get("region_polygon_hu") or step.get("region_polygon")
        falloff = max(32.0, float(step.get("falloff_hu", 256.0)))
        protect_rad = max(0.0, float(step.get("protect_structures_radius_hu", 256.0)))
        allow = build_protection_mask(px, py, doc, exclude_polygons=excl_polys, protect_structures_radius_hu=protect_rad, sym_mode=sym_mode)
        if raw_poly is not None:
            if not isinstance(raw_poly, (list, tuple)) or len(raw_poly) < 3:
                raise fail_fn(idx, op, "INVALID_POLYGON", "erode_terrain_region polygon_hu requires >= 3 [x, y] points.")
            poly = [_validate_xy(p[0], p[1], idx, op, fail_fn) for p in raw_poly]
            polys = [poly, transform_polygon_xy(poly, sym_mode)] if sym_mode != "none" else [poly]
            reg_w = np.zeros(px.shape, dtype=np.float64)
            for p_item in polys:
                d = _polygon_outside_distance_vec(px, py, p_item)
                reg_w = np.maximum(reg_w, np.where(d <= 0.0, 1.0, _quintic_fade(np.clip(1.0 - d / falloff, 0.0, 1.0))))
        else:
            reg_w = np.ones(px.shape, dtype=np.float64)
        z_new = apply_local_grid_erosion(
            px, py, full_z[disp_vidx], reg_w * allow,
            couloir_depth_hu=max(0.0, float(step.get("couloir_depth_hu", 140.0))),
            couloir_steps=max(0, min(28, int(step.get("couloir_steps", 14)))),
            talus_angle_deg=max(25.0, min(42.0, float(step.get("talus_angle_deg", 31.0)))),
            talus_iterations=max(0, min(28, int(step.get("talus_iterations", 10)))),
            min_slope_deg=max(5.0, min(45.0, float(step.get("min_slope_deg", 18.0)))),
        )
        full_z[disp_vidx] = z_new
        nxt_doc, mod_n, max_dz, rebuilt = _finalize_vmf_disp(backend, doc, scratch, full_z, orig_z, full_a, orig_a, surface_override=eff_surf)
        if rebuilt_surface_out is not None and rebuilt is not None:
            rebuilt_surface_out.append(rebuilt)
        return nxt_doc, {
            "step_index": idx, "op": op, "symmetry_mode": sym_mode,
            "modified_disp_vertices": mod_n, "max_delta_z_hu": r2(max_dz),
            "seam_max_error_hu": round(measure_max_seam_error(scratch), 6),
        }

    if op == "recompute_displacement_alpha":
        raw_poly = step.get("region_polygon") or step.get("polygon_hu") or step.get("region_polygon_hu")
        snow_deg = max(2.0, min(45.0, float(step.get("slope_snow_full_deg", 22.0))))
        rock_deg = max(snow_deg + 2.0, min(80.0, float(step.get("slope_rock_full_deg", 34.0))))
        curv_w = max(0.0, min(0.6, float(step.get("curvature_weight", 0.24))))
        aspect_w = max(0.0, min(0.3, float(step.get("aspect_weight", 0.08))))
        elev_w = max(0.0, min(0.3, float(step.get("elevation_weight", 0.06))))
        noise_amp = max(0.0, min(0.35, float(step.get("noise_amplitude", 0.14))))
        wind_az = math.radians(float(step.get("wind_azimuth_deg", 315.0)))
        protect_roads = bool(step.get("protect_road_blends", True))
        seed = int(step.get("seed", 77))

        welded_nrm = compute_welded_disp_normals(scratch)
        allow = build_protection_mask(px, py, doc, exclude_polygons=excl_polys, protect_structures_radius_hu=0.0, sym_mode=sym_mode, protect_routes=protect_roads)
        if raw_poly is not None:
            if not isinstance(raw_poly, (list, tuple)) or len(raw_poly) < 3:
                raise fail_fn(idx, op, "INVALID_POLYGON", "recompute_displacement_alpha region_polygon requires >= 3 [x, y] points.")
            poly = [_validate_xy(p[0], p[1], idx, op, fail_fn) for p in raw_poly]
            polys = [poly, transform_polygon_xy(poly, sym_mode)] if sym_mode != "none" else [poly]
            reg_w = np.zeros(px.shape, dtype=np.float64)
            falloff = max(32.0, float(step.get("falloff_hu", 128.0)))
            for p_item in polys:
                d = _polygon_outside_distance_vec(px, py, p_item)
                reg_w = np.maximum(reg_w, np.where(d <= 0.0, 1.0, _quintic_fade(np.clip(1.0 - d / falloff, 0.0, 1.0))))
        else:
            reg_w = np.ones(px.shape, dtype=np.float64)
        if protect_roads:
            eff_mats = effective_patch_material_map(scratch._patches, doc.face_material_overrides)
            p_arr = scratch._vert_to_patch[disp_vidx]
            road_mat_mask = np.array(
                [
                    (
                        _is_path_or_seabed_only_material(eff_mats.get(int(pi), ""))
                        or any(k in eff_mats.get(int(pi), "").lower() for k in ("gravel", "glacier", "rubble"))
                    )
                    if pi >= 0
                    else False
                    for pi in p_arr
                ],
                dtype=bool,
            )
            allow = np.where(road_mat_mask, 0.0, allow)

        nrm = welded_nrm[disp_vidx]
        slope_deg = np.degrees(np.arccos(np.clip(np.abs(nrm[:, 2]), 0.0, 1.0)))
        curv_norm = np.clip(compute_patch_laplacian_curvature(scratch)[disp_vidx] / 24.0, -1.0, 1.0)
        wind_exp = np.clip(nrm[:, 0] * math.cos(wind_az) + nrm[:, 1] * math.sin(wind_az), -1.0, 1.0)
        zs_d = full_z[disp_vidx]
        z_span = max(64.0, float(np.percentile(zs_d, 98.0) - np.percentile(zs_d, 2.0)))
        elev_norm = np.clip((zs_d - float(np.percentile(zs_d, 50.0))) / z_span, -0.5, 0.5)

        span, o0 = float(SOURCE_SAFE_COORD_LIMIT_HU) * 2.0, -float(SOURCE_SAFE_COORD_LIMIT_HU)
        c1 = smooth_value_noise_at(px, py, seed=seed, stream=941, wavelength_hu=240.0, origin_x=o0, origin_y=o0, span_x=span, span_y=span)
        c2 = smooth_value_noise_at(px, py, seed=seed, stream=953, wavelength_hu=112.0, origin_x=o0, origin_y=o0, span_x=span, span_y=span)
        cryst = (0.62 * c1 + 0.38 * c2 - 0.5) * 2.0

        t_slope = np.clip((slope_deg - snow_deg) / max(rock_deg - snow_deg, 1.0), 0.0, 1.0)
        band_gate = np.clip(1.0 - np.abs(2.0 * t_slope - 1.0), 0.0, 1.0)
        phys = t_slope + curv_w * curv_norm * (0.25 + 0.75 * band_gate) + (aspect_w * wind_exp + elev_w * elev_norm + noise_amp * cryst) * band_gate
        alpha_01 = np.clip(phys, 0.0, 1.0)
        alpha_01 = alpha_01 * alpha_01 * (3.0 - 2.0 * alpha_01)
        alpha_01 = np.where(slope_deg >= rock_deg + 1.5, np.maximum(alpha_01, 0.94), alpha_01)
        alpha_01 = np.where(slope_deg <= snow_deg - 3.5, np.minimum(alpha_01, 0.05), alpha_01)

        eff_w = np.clip(reg_w * allow, 0.0, 1.0)
        full_a[disp_vidx] = full_a[disp_vidx] * (1.0 - eff_w) + alpha_01 * eff_w
        eff_mats_all = effective_patch_material_map(scratch._patches, doc.face_material_overrides)
        locked_seams = lock_heterogeneous_material_seams(scratch, full_a, eff_mats_all, taper_inner_ring=False)
        nxt_doc, mod_n, _max_dz, _ = _finalize_vmf_disp(backend, doc, scratch, full_z, orig_z, full_a, orig_a, surface_override=eff_surf)
        if locked_seams > 0:
            a_after = scratch._alphas.astype(np.float64).copy()
            lock_heterogeneous_material_seams(scratch, a_after, eff_mats_all, taper_inner_ring=False)
            scratch._alphas[disp_vidx] = np.clip(a_after[disp_vidx], 0.0, 1.0).astype(np.float32)
            nxt_doc = nxt_doc.with_displacement_deltas(scratch.to_overlay_deltas())
        steep, flat = slope_deg > (rock_deg + 2.0), slope_deg < (snow_deg - 4.0)
        return nxt_doc, {
            "step_index": idx, "op": op, "symmetry_mode": sym_mode,
            "slope_snow_full_deg": r2(snow_deg), "slope_rock_full_deg": r2(rock_deg),
            "modified_disp_vertices": mod_n,
            "mean_steep_alpha_255": round(float(np.mean(scratch._alphas[disp_vidx[steep]]) * 255.0), 1) if np.any(steep) else None,
            "mean_flat_alpha_255": round(float(np.mean(scratch._alphas[disp_vidx[flat]]) * 255.0), 1) if np.any(flat) else None,
            "seam_max_error_hu": round(measure_max_seam_error(scratch), 6),
        }

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported alpine terrain op {op!r}.")


__all__ = [
    "ALPINE_TERRAIN_BATCH_OPS",
    "apply_alpine_terrain_vmf_step",
]
