"""Pure-core structure-to-terrain embedding & wall-foot alpha stitching (Etappe 7C).

Smoothly stitches surrounding VMF displacement terrain within ``collar_width_hu`` onto
placed ``.mprefab`` instances, ``ConvexBrush`` solids, or explicit footprint polygons
without blocking roadways or protected polygons, blending wall-foot vertex alpha
organically into snowdrift or scree with ``0.000 HU`` cross-patch seam stitching.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .build_recipes_geom import _polygon_outside_distance_vec, r2
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_displacements import VmfDisplacementEngine
from .symmetry_transform import SymmetryTransformMode, transform_polygon_xy
from .terrain.grade_ramp import _quintic_fade
from .terrain.noise import smooth_value_noise_at
from .terrain_alpine_math import build_protection_mask, measure_max_seam_error, parse_polygon_list
from .terrain_corridor_ops import _finalize_vmf_disp


def _extract_stitch_footprints(
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    step_ids: Mapping[str, str] | None,
    sample_z: Callable[[float, float], float],
    fail_fn: Callable[[int, str, str, str], Exception],
) -> list[tuple[list[tuple[float, float]], float]]:
    """Collect ``(footprint_poly_xy, base_z_hu)`` targets from mprefabs, brushes, and polygons."""
    out: list[tuple[list[tuple[float, float]], float]] = []

    def _resolve_ids(raw: Any) -> list[str]:
        if raw is None:
            return []
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        res: list[str] = []
        for it in items:
            tok = str(it or "").strip()
            if step_ids and tok in step_ids:
                tok = step_ids[tok]
            for part in (tok.split(",") if "," in tok else [tok]):
                p = part.strip()
                if p:
                    res.append(p)
        return res

    mp_ids = set(_resolve_ids(step.get("mprefab_ids") or step.get("instance_ids") or step.get("mprefab_id")))
    br_ids = set(_resolve_ids(step.get("brush_ids") or step.get("brush_id")))
    for mp in doc.mprefab_instances():
        if mp_ids and mp.instance_id not in mp_ids:
            continue
        if not mp_ids and (br_ids or step.get("footprint_polygons_hu") or step.get("polygon_hu")):
            continue
        ox, oy, oz = float(mp.origin[0]), float(mp.origin[1]), float(mp.origin[2])
        sc = max(0.05, float(mp.scale))
        x0, y0 = float(mp.bounds_min_hu[0]) * sc, float(mp.bounds_min_hu[1]) * sc
        x1, y1 = float(mp.bounds_max_hu[0]) * sc, float(mp.bounds_max_hu[1]) * sc
        if x1 - x0 < 16.0:
            x0, x1 = -32.0, 32.0
        if y1 - y0 < 16.0:
            y0, y1 = -32.0, 32.0
        rad = math.radians(float(mp.angles[1]))
        c, s = math.cos(rad), math.sin(rad)
        poly = [(ox + lx * c - ly * s, oy + lx * s + ly * c) for lx, ly in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        out.append((poly, oz + float(mp.bounds_min_hu[2]) * sc))

    for br in doc.convex_brushes:
        if not br_ids or br.brush_id not in br_ids:
            continue
        b0, b1 = br.bounds_min, br.bounds_max
        poly = [(float(b0[0]), float(b0[1])), (float(b1[0]), float(b0[1])), (float(b1[0]), float(b1[1])), (float(b0[0]), float(b1[1]))]
        out.append((poly, float(b0[2])))

    raw_polys = step.get("footprint_polygons_hu")
    if raw_polys is None and (step.get("polygon_hu") or step.get("footprint_polygon_hu")):
        raw_polys = [step.get("polygon_hu") or step.get("footprint_polygon_hu")]
    for poly in parse_polygon_list(raw_polys, idx, op, fail_fn):
        raw_bz = step.get("base_z_hu", "auto")
        bz = float(np.median([sample_z(x, y) for x, y in poly])) if (raw_bz is None or str(raw_bz).strip().lower() == "auto") else float(raw_bz)
        out.append((poly, bz))
    return out


def apply_stitch_structure_to_terrain_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    scratch: VmfDisplacementEngine | None,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    sym_mode: SymmetryTransformMode,
    eff_surf: Any,
    step_ids: Mapping[str, str] | None,
    fail_fn: Callable[[int, str, str, str], Exception],
    rebuilt_surface_out: list[Any] | None = None,
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Execute ``stitch_structure_to_terrain`` onto VMF displacements with ``0.000 HU`` seam stitching."""
    if scratch is None or not scratch.has_displacements:
        return doc, {"step_index": idx, "op": op, "symmetry_mode": sym_mode, "modified_disp_vertices": 0, "note": "No VMF displacements in scene."}

    def _sz(x: float, y: float) -> float:
        hit = eff_surf.sample_ground(float(x), float(y))
        return float(hit.z) if hit is not None else 0.0

    targets = _extract_stitch_footprints(doc, step, idx, op, step_ids, _sz, fail_fn)
    if not targets:
        raise fail_fn(idx, op, "MISSING_TARGETS", "stitch_structure_to_terrain requires 'mprefab_ids', 'brush_ids', or 'footprint_polygons_hu'.")
    if sym_mode != "none":
        targets.extend((transform_polygon_xy(poly, sym_mode), bz) for poly, bz in list(targets))

    collar_w = max(32.0, float(step.get("collar_width_hu", 256.0)))
    embed_off = float(step.get("embed_offset_hu", -8.0))
    alpha_mode = str(step.get("collar_alpha_mode") or "auto").strip().lower()
    alpha_str = max(0.0, min(1.0, float(step.get("alpha_strength", 0.78))))
    excl_polys = parse_polygon_list(step.get("exclude_polygons"), idx, op, fail_fn)
    protect_roads = bool(step.get("protect_roads", True))

    disp_vidx = scratch._disp_vidx
    full_z, full_a = scratch._verts[:, 2].astype(np.float64).copy(), scratch._alphas.astype(np.float64).copy()
    orig_z, orig_a = full_z.copy(), full_a.copy()
    px, py = scratch._verts[disp_vidx, 0].astype(np.float64), scratch._verts[disp_vidx, 1].astype(np.float64)
    allow = build_protection_mask(px, py, doc, exclude_polygons=excl_polys, protect_structures_radius_hu=0.0, sym_mode=sym_mode, protect_routes=protect_roads)

    span, o0 = float(SOURCE_SAFE_COORD_LIMIT_HU) * 2.0, -float(SOURCE_SAFE_COORD_LIMIT_HU)
    drift_n = smooth_value_noise_at(px, py, seed=int(step.get("seed", 77)), stream=971, wavelength_hu=160.0, origin_x=o0, origin_y=o0, span_x=span, span_y=span)
    for poly, base_z in targets:
        dist = _polygon_outside_distance_vec(px, py, poly)
        w_z = np.where(dist <= 0.0, 1.0, _quintic_fade(np.clip(1.0 - dist / collar_w, 0.0, 1.0))) * allow
        mask = w_z > 1e-4
        if not np.any(mask):
            continue
        sv = disp_vidx[mask]
        tgt_z = float(base_z) + embed_off
        full_z[sv] += w_z[mask] * (tgt_z - full_z[sv])
        if alpha_str > 1e-4 and alpha_mode != "none":
            w_a = np.clip(w_z[mask] * alpha_str * (0.75 + 0.50 * drift_n[mask]), 0.0, 1.0)
            if alpha_mode in ("snowdrift", "snow"):
                a_tgt = np.zeros(sv.shape, dtype=np.float64)
            elif alpha_mode in ("scree", "rock", "talus"):
                a_tgt = np.ones(sv.shape, dtype=np.float64)
            else:
                dz_slope = np.abs(tgt_z - orig_z[sv]) / max(collar_w, 64.0)
                a_tgt = np.clip((dz_slope - 0.30) / 0.35 + (drift_n[mask] - 0.5) * 0.35, 0.0, 1.0)
            full_a[sv] += w_a * (a_tgt - full_a[sv])

    nxt_doc, mod_n, max_dz, rebuilt = _finalize_vmf_disp(backend, doc, scratch, full_z, orig_z, full_a, orig_a, surface_override=eff_surf)
    if rebuilt_surface_out is not None and rebuilt is not None:
        rebuilt_surface_out.append(rebuilt)
    return nxt_doc, {
        "step_index": idx, "op": op, "symmetry_mode": sym_mode,
        "stitched_target_count": len(targets), "collar_width_hu": r2(collar_w),
        "collar_alpha_mode": alpha_mode, "modified_disp_vertices": mod_n,
        "max_delta_z_hu": r2(max_dz), "seam_max_error_hu": round(measure_max_seam_error(scratch), 6),
    }


__all__ = ["apply_stitch_structure_to_terrain_vmf_step"]
