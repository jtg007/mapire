"""Pure-core parametric mountain terrain ops: ``sculpt_plateau_region`` & ``carve_graded_corridor`` (Etappe 6D).

Works deterministically on BOTH VMF Power-2/3/4 displacements (with 0.5 HU seam stitching,
C2 quintic shoulders, masked anti-step smoothing & blend alpha) and procedural heightfields
(via serializable :class:`SculptStroke` commands preserving ``Preview = Export`` & 1-Undo).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .build_recipes_geom import _polygon_outside_distance_vec, procedural_plateau_strokes_for_polygon, r2
from .commands import AddSculptStrokes, Command, CompoundCommand
from .layout import Point2D
from .project_state import ProjectState
from .scene.overlay import VmfOverlayDocument
from .symmetry_transform import (
    SymmetryTransformMode,
    resolve_step_symmetry_mode,
    transform_polygon_xy,
    transform_polyline_xyz,
)
from .terrain.grade_ramp import RAMP_DECK_WIDTH_FRACTION, _quintic_fade
from .terrain_settings import SculptFalloff, SculptKind, SculptStroke

TERRAIN_SCULPT_BATCH_OPS: frozenset[str] = frozenset(("sculpt_plateau_region", "carve_graded_corridor"))
DEFAULT_CORRIDOR_MAX_SLOPE_DEG: float = 14.0
_SLOPE_SAFETY_FACTOR: float = 0.96


def _validate_xy(x: Any, y: Any, idx: int, op: str, fail_fn: Callable[[int, str, str, str], Exception]) -> tuple[float, float]:
    fx, fy = float(x), float(y)
    if not (math.isfinite(fx) and math.isfinite(fy)):
        raise fail_fn(idx, op, "NON_FINITE_COORD", f"Coordinate ({x!r}, {y!r}) is not finite.")
    if abs(fx) > SOURCE_SAFE_COORD_LIMIT_HU or abs(fy) > SOURCE_SAFE_COORD_LIMIT_HU:
        raise fail_fn(idx, op, "COORD_OUT_OF_BOUNDS", f"Coordinate ({fx:g}, {fy:g}) exceeds ±{SOURCE_SAFE_COORD_LIMIT_HU:g} HU.")
    return (fx, fy)


def _resolve_blend_alpha(blend_material: Any) -> float | None:
    """Resolve blend material spec into normalized ``[0.0, 1.0]`` VMF displacement alpha."""
    if blend_material is None:
        return None
    raw = str(blend_material).strip().lower()
    if not raw or raw in ("none", "off", "keep"):
        return None
    try:
        v = float(raw)
        return max(0.0, min(1.0, v if v <= 1.0 else v / 255.0))
    except ValueError:
        return 0.0 if raw in ("blend_0", "base", "alpha_0", "snow") else 1.0


def _clamp_profile_slope(stations_s: np.ndarray, stations_z: np.ndarray, *, max_slope_deg: float) -> tuple[np.ndarray, float]:
    """Project 1D elevation profile onto ``|dz/ds| <= tan(max_slope_deg * safety)`` smoothly."""
    z, s = np.asarray(stations_z, dtype=np.float64).copy(), np.asarray(stations_s, dtype=np.float64)
    n = int(z.size)
    if n < 2:
        return z, 0.0
    ds = np.maximum(1e-3, np.diff(s))
    raw_max = float(np.degrees(np.arctan(np.abs(np.diff(z)) / ds)).max())
    lim = math.tan(math.radians(max(0.5, min(45.0, float(max_slope_deg))) * _SLOPE_SAFETY_FACTOR)) * ds

    for _ in range(max(64, n * 2)):
        changed = False
        for i in range(n - 1):
            dz = z[i + 1] - z[i]
            if dz > lim[i] + 1e-6:
                ex = 0.5 * (dz - lim[i]); z[i] += ex; z[i + 1] -= ex; changed = True
            elif dz < -lim[i] - 1e-6:
                ex = 0.5 * (-dz - lim[i]); z[i] -= ex; z[i + 1] += ex; changed = True
        if not changed:
            break
    if n >= 3:
        for _ in range(2):
            nxt = z.copy()
            nxt[1:-1] = 0.25 * z[:-2] + 0.50 * z[1:-1] + 0.25 * z[2:]
            z = nxt
        for i in range(n - 1):
            dz = z[i + 1] - z[i]
            if dz > lim[i]: z[i + 1] = z[i] + lim[i]
            elif dz < -lim[i]: z[i + 1] = z[i] - lim[i]
    return z, raw_max


def _resample_waypoints(
    waypoints: Sequence[tuple[float, float, float | None]],
    sample_z: Callable[[float, float], float],
    *, step_hu: float = 64.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float]]]:
    resolved = [(x, y, float(z) if z is not None else float(sample_z(x, y))) for x, y, z in waypoints]
    xs, ys, ss, zs, cum = [resolved[0][0]], [resolved[0][1]], [0.0], [resolved[0][2]], 0.0
    for a, b in zip(resolved, resolved[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg < 1e-3:
            continue
        n_sub = max(1, int(math.ceil(seg / max(16.0, float(step_hu)))))
        for k in range(1, n_sub + 1):
            t = k / n_sub
            xs.append(a[0] + (b[0] - a[0]) * t); ys.append(a[1] + (b[1] - a[1]) * t)
            zs.append(a[2] + (b[2] - a[2]) * t); ss.append(cum + seg * t)
        cum += seg
    return np.column_stack((np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))), np.asarray(ss, dtype=np.float64), np.asarray(zs, dtype=np.float64), resolved


def _polyline_coords_vec(px: np.ndarray, py: np.ndarray, poly_xy: np.ndarray, poly_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_pts, total_len = int(poly_xy.shape[0]), float(poly_s[-1])
    best_d2 = np.full(px.shape, np.inf, dtype=np.float64)
    best_s = np.zeros(px.shape, dtype=np.float64)
    best_lat = np.full(px.shape, np.inf, dtype=np.float64)
    for i in range(n_pts - 1):
        ax, ay, bx, by = float(poly_xy[i, 0]), float(poly_xy[i, 1]), float(poly_xy[i + 1, 0]), float(poly_xy[i + 1, 1])
        seg_len = float(poly_s[i + 1] - poly_s[i])
        if seg_len <= 1e-6:
            continue
        ux, uy = (bx - ax) / seg_len, (by - ay) / seg_len
        rx, ry = px - ax, py - ay
        proj = rx * ux + ry * uy
        clamped = np.clip(proj, 0.0, seg_len)
        d2 = (px - (ax + clamped * ux)) ** 2 + (py - (ay + clamped * uy)) ** 2
        closer = d2 < best_d2
        if np.any(closer):
            best_d2 = np.where(closer, d2, best_d2)
            lat = np.abs(-rx * uy + ry * ux)
            if i == 0: s_cand = np.where(proj < 0.0, proj, clamped)
            elif i == n_pts - 2: s_cand = np.where(proj > seg_len, float(poly_s[i]) + proj, float(poly_s[i]) + clamped)
            else: s_cand = float(poly_s[i]) + clamped
            best_s = np.where(closer, s_cand, best_s)
            best_lat = np.where(closer, lat, best_lat)
    d_beyond = np.where(best_s < 0.0, -best_s, np.where(best_s > total_len, best_s - total_len, 0.0))
    return best_s, best_lat, d_beyond


def _smooth_patch_shoulders(scratch: Any, full_z: np.ndarray, weight_all: np.ndarray, patches: set[int], passes: int) -> None:
    """Deterministically smooth Power-2/3/4 displacement shoulder band without perturbing road deck."""
    for _ in range(max(0, int(passes))):
        for p_idx in sorted(patches):
            p = scratch._patches[p_idx]
            sz, v0 = int(p.size), int(p.vertex_start)
            v1 = v0 + sz * sz
            if sz < 3 or v1 > full_z.size:
                continue
            gz, gw = full_z[v0:v1].reshape(sz, sz), weight_all[v0:v1].reshape(sz, sz)
            sh = (gw > 0.02) & (gw < 0.98)
            if not np.any(sh):
                continue
            pad = np.pad(gz, 1, mode="edge")
            blur = (pad[:-2, :-2] + 2.0 * pad[:-2, 1:-1] + pad[:-2, 2:] + 2.0 * pad[1:-1, :-2] + 4.0 * pad[1:-1, 1:-1] + 2.0 * pad[1:-1, 2:] + pad[2:, :-2] + 2.0 * pad[2:, 1:-1] + pad[2:, 2:]) / 16.0
            gz[sh] = 0.55 * gz[sh] + 0.45 * blur[sh]
            full_z[v0:v1] = gz.ravel()


def _finalize_vmf_disp(
    backend: Any, doc: VmfOverlayDocument, scratch: Any,
    full_z: np.ndarray, orig_z: np.ndarray, full_a: np.ndarray, orig_a: np.ndarray,
    *, surface_override: Any = None,
) -> tuple[VmfOverlayDocument, int, float, Any | None]:
    from .scene.vmf_backend_ops import rebuild_surface_from_displacements

    disp_vidx = scratch._disp_vidx
    changed = ((np.abs(full_z - orig_z) >= 1e-4) | (np.abs(full_a - orig_a) >= 1e-3)) & (scratch._vert_to_patch >= 0)
    changed_vidx = np.nonzero(changed)[0].astype(np.int32)
    if changed_vidx.size == 0:
        return doc, 0, 0.0, None
    if scratch._seam_groups:
        for gid in np.unique(scratch._vert_to_seam[changed_vidx]).tolist():
            if gid >= 0:
                members, same_mat = scratch._seam_groups[gid]
                full_z[members] = float(np.mean(full_z[members]))
                if same_mat:
                    full_a[members] = float(np.mean(full_a[members]))
                changed[members] = True
        changed_vidx = np.nonzero(changed)[0].astype(np.int32)
    scratch._verts[disp_vidx, 2] = full_z[disp_vidx].astype(np.float32)
    scratch._alphas[disp_vidx] = np.clip(full_a[disp_vidx], 0.0, 1.0).astype(np.float32)
    touched: set[int] = set()
    for p_idx in np.unique(scratch._vert_to_patch[changed_vidx]).tolist():
        if p_idx >= 0:
            touched.add(int(p_idx))
            scratch._dirty_side_ids.add(int(scratch._patches[int(p_idx)].side_id))
    z_changed = bool(np.any(np.abs(full_z[changed_vidx] - orig_z[changed_vidx]) >= 1e-4))
    if touched and z_changed:
        scratch._recompute_patch_normals(touched)
    max_dz = float(np.max(np.abs(full_z[changed_vidx] - orig_z[changed_vidx])))
    base_surf = surface_override if surface_override is not None else backend.surface
    rebuilt = rebuild_surface_from_displacements(base_surf, mesh=scratch.current_mesh(), base_bounds=base_surf.bounds, display_mesh=None, z_changed=z_changed)
    return doc.with_displacement_deltas(scratch.to_overlay_deltas()), int(changed_vidx.size), max_dz, rebuilt


def _parse_plateau(
    step: Mapping[str, Any], idx: int, op: str, sample_z: Callable[[float, float], float],
    fail_fn: Callable[[int, str, str, str], Exception], *, fallback_axis: Any = None,
) -> tuple[list[tuple[float, float]], float, float, str | None, SymmetryTransformMode]:
    raw_poly = step.get("polygon_hu") or step.get("region_polygon_hu") or step.get("points_xy") or step.get("polygon")
    if not isinstance(raw_poly, (list, tuple)) or len(raw_poly) < 3:
        raise fail_fn(idx, op, "INVALID_POLYGON", "sculpt_plateau_region requires 'polygon_hu' with >= 3 [x, y] vertices.")
    poly = [_validate_xy(p[0], p[1], idx, op, fail_fn) for p in raw_poly]
    raw_tz = step.get("target_z_hu", "auto")
    if raw_tz is None or str(raw_tz).strip().lower() == "auto":
        cx, cy = sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
        tz = round(float(np.median([sample_z(x, y) for x, y in poly] + [sample_z(cx, cy)])), 2)
    else:
        tz = float(raw_tz)
        if not math.isfinite(tz) or abs(tz) > SOURCE_SAFE_COORD_LIMIT_HU:
            raise fail_fn(idx, op, "INVALID_TARGET_Z", f"Invalid target_z_hu={raw_tz!r}.")
    falloff = max(32.0, float(step.get("falloff_hu", step.get("skirt_width_hu", 384.0))))
    blend_mat = str(step["blend_material"]).strip() if step.get("blend_material") else None
    try:
        sym_mode = resolve_step_symmetry_mode(step, fallback_axis=fallback_axis)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc
    return poly, tz, falloff, blend_mat, sym_mode


def _parse_corridor(
    step: Mapping[str, Any], idx: int, op: str, fail_fn: Callable[[int, str, str, str], Exception], *, fallback_axis: Any = None,
) -> tuple[list[tuple[float, float, float | None]], float, float, float, int, str | None, SymmetryTransformMode]:
    raw_wps = step.get("waypoints_hu") or step.get("points_hu") or step.get("points") or step.get("waypoints")
    if not isinstance(raw_wps, (list, tuple)) or len(raw_wps) < 2:
        raise fail_fn(idx, op, "INVALID_WAYPOINTS", "carve_graded_corridor requires 'waypoints_hu' with >= 2 points.")
    wps: list[tuple[float, float, float | None]] = []
    for p in raw_wps:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            raise fail_fn(idx, op, "INVALID_WAYPOINTS", f"Invalid waypoint {p!r}; expected [x, y] or [x, y, z].")
        x, y = _validate_xy(p[0], p[1], idx, op, fail_fn)
        z = float(p[2]) if len(p) >= 3 and p[2] is not None else None
        if z is not None and (not math.isfinite(z) or abs(z) > SOURCE_SAFE_COORD_LIMIT_HU):
            raise fail_fn(idx, op, "COORD_OUT_OF_BOUNDS", f"Waypoint Z={z:g} exceeds safe Source bounds.")
        wps.append((x, y, z))
    try:
        sym_mode = resolve_step_symmetry_mode(step, fallback_axis=fallback_axis)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc
    return (
        wps, max(64.0, float(step.get("road_width_hu", step.get("width_hu", 512.0)))),
        max(32.0, float(step.get("shoulder_falloff_hu", step.get("falloff_hu", 384.0)))),
        max(1.0, min(45.0, float(step.get("max_slope_deg", DEFAULT_CORRIDOR_MAX_SLOPE_DEG)))),
        max(0, min(6, int(step.get("smooth_passes", 2)))),
        str(step["blend_material"]).strip() if step.get("blend_material") else None,
        sym_mode,
    )


def _measure_surface_slope(poly_xy: np.ndarray, poly_s: np.ndarray, sample_z: Callable[[float, float], float]) -> float:
    if poly_xy.shape[0] < 2:
        return 0.0
    zs = [float(sample_z(float(poly_xy[i, 0]), float(poly_xy[i, 1]))) for i in range(int(poly_xy.shape[0]))]
    return max((math.degrees(math.atan2(abs(zs[i + 1] - zs[i]), float(poly_s[i + 1] - poly_s[i]))) for i in range(len(zs) - 1) if float(poly_s[i + 1] - poly_s[i]) > 1.0), default=0.0)


def apply_terrain_sculpt_vmf_step(
    backend: Any, doc: VmfOverlayDocument, step: Mapping[str, Any], idx: int, op: str,
    *, fail_fn: Callable[[int, str, str, str], Exception],
    mirror_axis: Any = None,
    surface_override: Any = None,
    rebuilt_surface_out: list[Any] | None = None,
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Apply ``sculpt_plateau_region`` or ``carve_graded_corridor`` onto VMF Power-2/3/4 displacements."""
    from .scene.vmf_displacements import VmfDisplacementEngine

    eff_surf = surface_override if surface_override is not None else backend.surface

    def _sample_z(x: float, y: float) -> float:
        hit = eff_surf.sample_ground(float(x), float(y))
        return float(hit.z) if hit is not None else 0.0

    scratch = VmfDisplacementEngine(backend.base_data.mesh, backend.base_data.displacement_patches) if backend.base_data.displacement_patches else None
    if scratch is not None:
        scratch.load_overlay_deltas(doc.displacement_deltas)

    if op == "sculpt_plateau_region":
        poly, tz, falloff, blend_mat, sym_mode = _parse_plateau(step, idx, op, _sample_z, fail_fn, fallback_axis=mirror_axis)
        polys = [poly, transform_polygon_xy(poly, sym_mode)] if sym_mode != "none" else [poly]
        if scratch is None or not scratch.has_displacements:
            return doc, {"step_index": idx, "op": op, "target_z_hu": r2(tz), "falloff_hu": r2(falloff), "blend_material": blend_mat, "symmetry_mode": sym_mode, "mirror_180": sym_mode == "point_180", "modified_disp_vertices": 0, "note": "No VMF displacements in scene."}
        disp_vidx = scratch._disp_vidx
        full_z, full_a = scratch._verts[:, 2].astype(np.float64).copy(), scratch._alphas.astype(np.float64).copy()
        orig_z, orig_a = full_z.copy(), full_a.copy()
        px, py = scratch._verts[disp_vidx, 0].astype(np.float64), scratch._verts[disp_vidx, 1].astype(np.float64)
        a_tgt = _resolve_blend_alpha(blend_mat)
        for p_item in polys:
            dist = _polygon_outside_distance_vec(px, py, p_item)
            w = np.where(dist <= 0.0, 1.0, _quintic_fade(np.clip(1.0 - dist / falloff, 0.0, 1.0)))
            mask = w > 1e-4
            if np.any(mask):
                sv = disp_vidx[mask]
                full_z[sv] += w[mask] * (tz - full_z[sv])
                if a_tgt is not None:
                    full_a[sv] += w[mask] * (a_tgt - full_a[sv])
        nxt_doc, mod_n, max_dz, rebuilt_surf = _finalize_vmf_disp(
            backend, doc, scratch, full_z, orig_z, full_a, orig_a, surface_override=eff_surf
        )
        if rebuilt_surface_out is not None and rebuilt_surf is not None:
            rebuilt_surface_out.append(rebuilt_surf)
        return nxt_doc, {"step_index": idx, "op": op, "target_z_hu": r2(tz), "falloff_hu": r2(falloff), "blend_material": blend_mat, "symmetry_mode": sym_mode, "mirror_180": sym_mode == "point_180", "modified_disp_vertices": mod_n, "max_delta_z_hu": r2(max_dz)}

    if op == "carve_graded_corridor":
        wps, road_w, shoulder, max_slope, smooth_passes, blend_mat, sym_mode = _parse_corridor(step, idx, op, fail_fn, fallback_axis=mirror_axis)
        passes = [wps, transform_polyline_xyz(wps, sym_mode)] if sym_mode != "none" else [wps]
        half_w, a_tgt = 0.5 * road_w, _resolve_blend_alpha(blend_mat)
        if scratch is None or not scratch.has_displacements:
            _, s0, zr0, _ = _resample_waypoints(wps, _sample_z)
            zc0, rm0 = _clamp_profile_slope(s0, zr0, max_slope_deg=max_slope)
            return doc, {"step_index": idx, "op": op, "road_width_hu": r2(road_w), "shoulder_falloff_hu": r2(shoulder), "max_slope_deg_limit": r2(max_slope), "measured_max_slope_deg": 0.0, "raw_max_slope_deg": r2(rm0), "corridor_length_hu": r2(float(s0[-1])), "start_z_hu": r2(float(zc0[0])), "end_z_hu": r2(float(zc0[-1])), "symmetry_mode": sym_mode, "mirror_180": sym_mode == "point_180", "modified_disp_vertices": 0, "note": "No VMF displacements in scene."}
        disp_vidx = scratch._disp_vidx
        full_z, full_a = scratch._verts[:, 2].astype(np.float64).copy(), scratch._alphas.astype(np.float64).copy()
        orig_z, orig_a, w_all = full_z.copy(), full_a.copy(), np.zeros(full_z.shape, dtype=np.float64)
        px, py = scratch._verts[disp_vidx, 0].astype(np.float64), scratch._verts[disp_vidx, 1].astype(np.float64)
        use_spline = bool(step.get("catmull_rom", True))
        aa_radius = max(0.0, float(step.get("alpha_supersample_radius_hu", 36.0)))
        profiles: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        for wp_list in passes:
            if use_spline and len(wp_list) >= 3:
                from .spline_overlay_ribbon import sample_catmull_rom_xy

                pxy_raw, ps_raw, zr_raw, _ = _resample_waypoints(wp_list, _sample_z, step_hu=64.0)
                pxy, ps = sample_catmull_rom_xy([(w[0], w[1]) for w in wp_list], step_hu=48.0)
                zr = np.interp(ps, np.linspace(0.0, float(ps[-1]), int(zr_raw.size)), zr_raw) if ps[-1] > 1e-3 else zr_raw[: pxy.shape[0]]
            else:
                pxy, ps, zr, _ = _resample_waypoints(wp_list, _sample_z, step_hu=64.0)
            zc, rm = _clamp_profile_slope(ps, zr, max_slope_deg=max_slope)
            profiles.append((pxy, ps, zc, rm))
            s_a, d_l, d_b = _polyline_coords_vec(px, py, pxy, ps)
            w_l = np.where(d_l <= half_w, 1.0, 1.0 - _quintic_fade(np.clip((d_l - half_w) / shoulder, 0.0, 1.0)))
            w_e = np.where(d_b <= 0.0, 1.0, 1.0 - _quintic_fade(np.clip(d_b / shoulder, 0.0, 1.0)))
            w = np.clip(w_l * w_e, 0.0, 1.0)
            mask = w > 1e-4
            if np.any(mask):
                sv = disp_vidx[mask]
                zt = np.interp(np.clip(s_a[mask], 0.0, float(ps[-1])), ps, zc)
                full_z[sv] += w[mask] * (zt - full_z[sv])
                w_all[sv] = np.maximum(w_all[sv], w[mask])
                if a_tgt is not None:
                    if aa_radius > 1.0:
                        # 5-tap sub-vertex supersampling eliminates 96-HU stair-stepping on curved road edges.
                        mx, my = px[mask], py[mask]
                        a_acc = w[mask].copy()
                        for ox_s, oy_s in ((-aa_radius, 0.0), (aa_radius, 0.0), (0.0, -aa_radius), (0.0, aa_radius)):
                            _, dl_s, db_s = _polyline_coords_vec(mx + ox_s, my + oy_s, pxy, ps)
                            wl_s = np.where(dl_s <= half_w, 1.0, 1.0 - _quintic_fade(np.clip((dl_s - half_w) / shoulder, 0.0, 1.0)))
                            we_s = np.where(db_s <= 0.0, 1.0, 1.0 - _quintic_fade(np.clip(db_s / shoulder, 0.0, 1.0)))
                            a_acc += np.clip(wl_s * we_s, 0.0, 1.0)
                        w_alpha = a_acc * 0.2
                    else:
                        w_alpha = w[mask]
                    full_a[sv] += w_alpha * (a_tgt - full_a[sv])
        touched_p = {int(p) for p in np.unique(scratch._vert_to_patch[w_all > 1e-4]).tolist() if p >= 0}
        if smooth_passes > 0 and touched_p:
            _smooth_patch_shoulders(scratch, full_z, w_all, touched_p, smooth_passes)
        nxt_doc, mod_n, max_dz, rebuilt_surf = _finalize_vmf_disp(
            backend, doc, scratch, full_z, orig_z, full_a, orig_a, surface_override=eff_surf
        )
        if rebuilt_surface_out is not None and rebuilt_surf is not None:
            rebuilt_surface_out.append(rebuilt_surf)

        def _post_z(x: float, y: float) -> float:
            h = (rebuilt_surf or eff_surf).sample_ground(x, y)
            return float(h.z) if h is not None else 0.0

        meas = max(_measure_surface_slope(xy, s, _post_z) for xy, s, _, _ in profiles)
        _, s0, zc0, rm0 = profiles[0]
        return nxt_doc, {"step_index": idx, "op": op, "road_width_hu": r2(road_w), "shoulder_falloff_hu": r2(shoulder), "max_slope_deg_limit": r2(max_slope), "measured_max_slope_deg": r2(meas), "raw_max_slope_deg": r2(rm0), "corridor_length_hu": r2(float(s0[-1])), "start_z_hu": r2(float(zc0[0])), "end_z_hu": r2(float(zc0[-1])), "blend_material": blend_mat, "symmetry_mode": sym_mode, "mirror_180": sym_mode == "point_180", "modified_disp_vertices": mod_n, "max_delta_z_hu": r2(max_dz)}

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported terrain sculpt op {op!r}.")


def apply_terrain_sculpt_procedural_step(
    cand: ProjectState, terrain_result: Any | None, step: Mapping[str, Any], idx: int, op: str,
    *, terrain_dirty: bool, fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[Command, ProjectState, dict[str, Any], bool]:
    """Apply ``sculpt_plateau_region`` or ``carve_graded_corridor`` onto procedural ``ProjectState``."""
    from .terrain.generator import generate_terrain

    hf = (
        cand.terrain_result
        if cand.terrain_result is not None
        else (terrain_result if (terrain_result is not None and not terrain_dirty) else generate_terrain(cand))
    ).heightfield

    def _sz(field: Any, x: float, y: float) -> float:
        return float(field.sample_world(max(float(field.min_x_hu) + 1e-3, min(float(field.max_x_hu) - 1e-3, float(x))), max(float(field.min_y_hu) + 1e-3, min(float(field.max_y_hu) - 1e-3, float(y)))))

    if op == "sculpt_plateau_region":
        poly, tz, falloff, blend_mat, sym_mode = _parse_plateau(step, idx, op, lambda x, y: _sz(hf, x, y), fail_fn)
        polys = [poly, transform_polygon_xy(poly, sym_mode)] if sym_mode != "none" else [poly]
        strokes = [st for p_item in polys for st in procedural_plateau_strokes_for_polygon(p_item, tz, falloff)]
        cmd: Command = AddSculptStrokes(tuple(strokes), update_terrain=True)
        return cmd, cmd.apply(cand), {"step_index": idx, "op": op, "target_z_hu": r2(tz), "falloff_hu": r2(falloff), "blend_material": blend_mat, "symmetry_mode": sym_mode, "mirror_180": sym_mode == "point_180", "sculpt_strokes_added": len(strokes)}, True

    if op == "carve_graded_corridor":
        wps, road_w, shoulder, max_slope, smooth_passes, blend_mat, sym_mode = _parse_corridor(step, idx, op, fail_fn)
        passes = [wps, transform_polyline_xyz(wps, sym_mode)] if sym_mode != "none" else [wps]
        half_w = 0.5 * road_w
        outer_r = max(half_w / RAMP_DECK_WIDTH_FRACTION, half_w + shoulder)
        strokes: list[SculptStroke] = []
        profiles: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        for wp_list in passes:
            pxy, ps, zr, resolved = _resample_waypoints(wp_list, lambda x, y: _sz(hf, x, y), step_hu=64.0)
            zc, rm = _clamp_profile_slope(ps, zr, max_slope_deg=max_slope)
            profiles.append((pxy, ps, zc, rm))
            strokes.append(SculptStroke(kind=SculptKind.PLATEAU, points=(Point2D(float(pxy[0, 0]), float(pxy[0, 1])),), radius_hu=outer_r, strength=1.0, target_height_hu=float(zc[0]), falloff=SculptFalloff.SHARP))
            if len(resolved) == 2:
                strokes.append(SculptStroke(kind=SculptKind.RAMP, points=(Point2D(float(pxy[0, 0]), float(pxy[0, 1])), Point2D(float(pxy[-1, 0]), float(pxy[-1, 1]))), radius_hu=outer_r, strength=1.0, target_height_hu=float(zc[-1]), falloff=SculptFalloff.SOFT))
            else:
                leg_s = 0.0
                for a, b in zip(resolved, resolved[1:]):
                    seg = math.hypot(b[0] - a[0], b[1] - a[1])
                    if seg >= 1.0:
                        leg_s += seg
                        strokes.append(SculptStroke(kind=SculptKind.RAMP, points=(Point2D(a[0], a[1]), Point2D(b[0], b[1])), radius_hu=outer_r, strength=1.0, target_height_hu=float(np.interp(leg_s, ps, zc)), falloff=SculptFalloff.SOFT))
            if smooth_passes > 0:
                pts_sm = tuple(Point2D(float(pxy[k, 0]), float(pxy[k, 1])) for k in range(0, len(pxy), max(1, len(pxy) // 16)))
                strokes.append(SculptStroke(kind=SculptKind.SMOOTH, points=pts_sm, radius_hu=half_w + 0.75 * shoulder, strength=0.35, falloff=SculptFalloff.SOFT))
        cmd = CompoundCommand((AddSculptStrokes(tuple(strokes), update_terrain=True),))
        nxt = cmd.apply(cand)
        post_hf = nxt.terrain_result.heightfield if nxt.terrain_result is not None else generate_terrain(nxt).heightfield
        meas = max(_measure_surface_slope(xy, s, lambda x, y: _sz(post_hf, x, y)) for xy, s, _, _ in profiles)
        _, s0, zc0, rm0 = profiles[0]
        return cmd, nxt, {"step_index": idx, "op": op, "road_width_hu": r2(road_w), "shoulder_falloff_hu": r2(shoulder), "max_slope_deg_limit": r2(max_slope), "measured_max_slope_deg": r2(meas), "raw_max_slope_deg": r2(rm0), "corridor_length_hu": r2(float(s0[-1])), "start_z_hu": r2(float(zc0[0])), "end_z_hu": r2(float(zc0[-1])), "blend_material": blend_mat, "symmetry_mode": sym_mode, "mirror_180": sym_mode == "point_180", "sculpt_strokes_added": len(strokes)}, True

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported terrain sculpt op {op!r}.")


__all__ = [
    "DEFAULT_CORRIDOR_MAX_SLOPE_DEG",
    "TERRAIN_SCULPT_BATCH_OPS",
    "apply_terrain_sculpt_procedural_step",
    "apply_terrain_sculpt_vmf_step",
]
