"""Pure-core spline ``info_overlay`` road ribbons & dispatch for Stage 7C ops.

Generates gaplessly chained terrain-hugging 4-corner ``info_overlay`` segments along a
2D/3D centripetal Catmull-Rom spline with mitered shared corners, continuous V-UV tiling,
BVH + displacement-patch ``sides`` binding (``1..64`` Source cap), and 4-way
``symmetry_mode`` (``none`` | ``point_180`` | ``mirror_x`` | ``mirror_y``).
Delegates ``stitch_structure_to_terrain`` to :mod:`core.terrain_structure_stitch`.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .build_recipes_geom import r2
from .convex_brush_uv import normalize_brush_material
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .scene.vmf_displacements import VmfDisplacementEngine
from .surface_overlays import (
    OVERLAY_MAX_FACES,
    SurfaceOverlaySpec,
    _next_overlay_entity_id,
    is_overlay_excluded_material,
    surface_overlay_to_keyvalues,
)
from .symmetry_transform import resolve_step_symmetry_mode, transform_polyline_xyz
from .terrain_corridor_ops import _validate_xy
from .terrain_structure_stitch import apply_stitch_structure_to_terrain_vmf_step

SPLINE_AND_STITCH_BATCH_OPS: frozenset[str] = frozenset(
    ("place_spline_overlay_ribbon", "stitch_structure_to_terrain")
)
DEFAULT_RIBBON_OVERLAY_MATERIAL: str = "decals/decalstain001a"


def _is_unsafe_ribbon_overlay_material(material: str) -> str | None:
    """Reject tool/water or WorldVertexTransition blend shaders on ``info_overlay`` ribbons."""
    if is_overlay_excluded_material(material):
        return f"Material {material!r} is a tool/water texture and cannot be used on info_overlay."
    base = material.rsplit("/", 1)[-1].lower()
    if base.startswith("blend_") or base.endswith("_blend") or "worldvertextransition" in base:
        return (
            f"Material {material!r} appears to be a displacement blend shader; "
            "info_overlay requires a LightmappedGeneric material with '$decal' '1'."
        )
    return None


def sample_catmull_rom_xy(
    pts_xy: Sequence[tuple[float, float]], *, step_hu: float = 32.0
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a smooth centripetal Catmull-Rom spline returning ``(xy[M,2], arc_s[M])``."""
    arr = np.asarray([(float(p[0]), float(p[1])) for p in pts_xy], dtype=np.float64)
    if arr.shape[0] < 2:
        return arr, np.zeros((arr.shape[0],), dtype=np.float64)
    keep = [arr[0]]
    for pt in arr[1:]:
        if math.hypot(float(pt[0] - keep[-1][0]), float(pt[1] - keep[-1][1])) > 1e-3:
            keep.append(pt)
    ctrl = np.asarray(keep, dtype=np.float64)
    n = int(ctrl.shape[0])
    if n < 2:
        return ctrl, np.zeros((n,), dtype=np.float64)
    if n == 2:
        seg = math.hypot(float(ctrl[1, 0] - ctrl[0, 0]), float(ctrl[1, 1] - ctrl[0, 1]))
        nsub = max(2, int(math.ceil(seg / max(8.0, float(step_hu)))))
        ts = np.linspace(0.0, 1.0, nsub + 1)
        return ctrl[0] * (1.0 - ts[:, None]) + ctrl[1] * ts[:, None], ts * seg

    p_ext = np.vstack((2.0 * ctrl[0] - ctrl[1], ctrl, 2.0 * ctrl[-1] - ctrl[-2]))
    out_pts: list[np.ndarray] = [ctrl[0]]
    for i in range(n - 1):
        p0, p1, p2, p3 = p_ext[i], p_ext[i + 1], p_ext[i + 2], p_ext[i + 3]
        chord = math.hypot(float(p2[0] - p1[0]), float(p2[1] - p1[1]))
        nsub = max(2, int(math.ceil(chord / max(8.0, float(step_hu)))))
        t0 = 0.0
        t1 = t0 + max(1e-3, float(np.linalg.norm(p1 - p0))) ** 0.5
        t2 = t1 + max(1e-3, float(np.linalg.norm(p2 - p1))) ** 0.5
        t3 = t2 + max(1e-3, float(np.linalg.norm(p3 - p2))) ** 0.5
        for k in range(1, nsub + 1):
            t = t1 + (t2 - t1) * (k / nsub)
            a1 = ((t1 - t) * p0 + (t - t0) * p1) / (t1 - t0)
            a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
            a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
            b1 = ((t2 - t) * a1 + (t - t0) * a2) / (t2 - t0)
            b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
            out_pts.append(((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1))
    dense = np.asarray(out_pts, dtype=np.float64)
    arc = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(dense[:, 0]), np.diff(dense[:, 1])))))
    return dense, arc


def _resample_arc_stations(dense_xy: np.ndarray, arc_s: np.ndarray, segment_length_hu: float) -> tuple[np.ndarray, np.ndarray]:
    total = float(arc_s[-1])
    if total <= 1e-3:
        return dense_xy[:1], np.zeros((1,), dtype=np.float64)
    n_seg = max(1, int(round(total / max(32.0, float(segment_length_hu)))))
    s_st = np.linspace(0.0, total, n_seg + 1)
    return np.column_stack((np.interp(s_st, arc_s, dense_xy[:, 0]), np.interp(s_st, arc_s, dense_xy[:, 1]))), s_st


def _resolve_ribbon_segment_sides(
    eff_surf: Any,
    scratch: VmfDisplacementEngine | None,
    patch_bboxes: Sequence[tuple[int, float, float, float, float, float, float, str]],
    corners_xyz: Sequence[tuple[float, float, float]],
    origin: tuple[float, float, float],
    projection_depth_hu: float,
) -> tuple[int, ...]:
    """Resolve ``1..64`` underlying VMF displacement/surface ``side_id``s via BVH + patch AABBs."""
    xs, ys, zs = [c[0] for c in corners_xyz], [c[1] for c in corners_xyz], [c[2] for c in corners_xyz]
    pad_xy = 24.0
    x0, x1 = min(xs) - pad_xy, max(xs) + pad_xy
    y0, y1 = min(ys) - pad_xy, max(ys) + pad_xy
    z0, z1 = min(zs) - projection_depth_hu, max(zs) + projection_depth_hu
    ox, oy, oz = origin

    ranked: dict[int, float] = {}
    probes = [
        (ox, oy), *((c[0], c[1]) for c in corners_xyz),
        (0.5 * (corners_xyz[0][0] + corners_xyz[1][0]), 0.5 * (corners_xyz[0][1] + corners_xyz[1][1])),
        (0.5 * (corners_xyz[2][0] + corners_xyz[3][0]), 0.5 * (corners_xyz[2][1] + corners_xyz[3][1])),
    ]
    for px_q, py_q in probes:
        hit = eff_surf.sample_ground(float(px_q), float(py_q), ref_z=oz + 32.0)
        if hit is None or str(getattr(hit, "surface_kind", "") or "").lower() in ("skybox", "water"):
            continue
        sid = getattr(hit, "source_id", None)
        if sid is not None and int(sid) > 0:
            dist2 = (float(px_q) - ox) ** 2 + (float(py_q) - oy) ** 2 + (float(hit.z) - oz) ** 2
            sid_i = int(sid)
            if sid_i not in ranked or dist2 < ranked[sid_i]:
                ranked[sid_i] = dist2

    if scratch is not None and patch_bboxes:
        for sid_i, bx0, bx1, by0, by1, bz0, bz1, mat in patch_bboxes:
            if is_overlay_excluded_material(mat):
                continue
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1 or bz1 < z0 or bz0 > z1:
                continue
            dist2 = (0.5 * (bx0 + bx1) - ox) ** 2 + (0.5 * (by0 + by1) - oy) ** 2 + (0.5 * (bz0 + bz1) - oz) ** 2
            if sid_i not in ranked or dist2 < ranked[sid_i]:
                ranked[sid_i] = dist2

    return tuple(sid for sid, _ in sorted(ranked.items(), key=lambda kv: (kv[1], kv[0])))[:OVERLAY_MAX_FACES]


def _build_ribbon_overlays_for_pass(
    eff_surf: Any,
    scratch: VmfDisplacementEngine | None,
    patch_bboxes: Sequence[tuple[int, float, float, float, float, float, float, str]],
    wps_xy: Sequence[tuple[float, float]],
    *,
    width_hu: float,
    segment_length_hu: float,
    v_tile_hu: float,
    material: str,
    render_order: int,
    projection_depth_hu: float,
    fademindist: float,
    fademaxdist: float,
    existing_entities: list[AddedEntity],
) -> tuple[list[AddedEntity], list[dict[str, Any]]]:
    dense, arc = sample_catmull_rom_xy(wps_xy, step_hu=min(32.0, 0.25 * segment_length_hu))
    stations, s_st = _resample_arc_stations(dense, arc, segment_length_hu)
    m = int(stations.shape[0])
    if m < 2:
        return [], []

    rights = np.zeros((m, 2), dtype=np.float64)
    for i in range(m):
        if i == 0:
            tx, ty = stations[1, 0] - stations[0, 0], stations[1, 1] - stations[0, 1]
        elif i == m - 1:
            tx, ty = stations[-1, 0] - stations[-2, 0], stations[-1, 1] - stations[-2, 1]
        else:
            tx, ty = stations[i + 1, 0] - stations[i - 1, 0], stations[i + 1, 1] - stations[i - 1, 1]
        ln = math.hypot(float(tx), float(ty))
        tx, ty = (tx / ln, ty / ln) if ln > 1e-6 else (1.0, 0.0)
        rights[i, 0], rights[i, 1] = ty, -tx

    hw = 0.5 * float(width_hu)

    def _sample_pt_nrm(x: float, y: float) -> tuple[float, tuple[float, float, float]]:
        hit = eff_surf.sample_ground(float(x), float(y))
        if hit is None:
            return 0.0, (0.0, 0.0, 1.0)
        nx, ny, nz = float(hit.normal[0]), float(hit.normal[1]), float(hit.normal[2])
        if nz < 0.0:
            nx, ny, nz = -nx, -ny, -nz
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        return float(hit.z), ((nx / ln, ny / ln, nz / ln) if ln > 1e-6 else (0.0, 0.0, 1.0))

    left_pts, right_pts = [], []
    for i in range(m):
        lx, ly = float(stations[i, 0] - hw * rights[i, 0]), float(stations[i, 1] - hw * rights[i, 1])
        rx, ry = float(stations[i, 0] + hw * rights[i, 0]), float(stations[i, 1] + hw * rights[i, 1])
        left_pts.append((lx, ly, _sample_pt_nrm(lx, ly)[0]))
        right_pts.append((rx, ry, _sample_pt_nrm(rx, ry)[0]))

    created_ents: list[AddedEntity] = []
    seg_meta: list[dict[str, Any]] = []
    for i in range(m - 1):
        c0, c1, c2, c3 = left_pts[i], left_pts[i + 1], right_pts[i + 1], right_pts[i]
        mx, my = 0.25 * (c0[0] + c1[0] + c2[0] + c3[0]), 0.25 * (c0[1] + c1[1] + c2[1] + c3[1])
        mz, bn = _sample_pt_nrm(mx, my)
        fx, fy = float(stations[i + 1, 0] - stations[i, 0]), float(stations[i + 1, 1] - stations[i, 1])
        fz = 0.5 * ((c1[2] + c2[2]) - (c0[2] + c3[2]))
        dot_fn = fx * bn[0] + fy * bn[1] + fz * bn[2]
        vx, vy, vz = fx - dot_fn * bn[0], fy - dot_fn * bn[1], fz - dot_fn * bn[2]
        vln = math.sqrt(vx * vx + vy * vy + vz * vz)
        bv = (vx / vln, vy / vln, vz / vln) if vln > 1e-6 else (0.0, 1.0, 0.0)
        ux, uy, uz = bv[1] * bn[2] - bv[2] * bn[1], bv[2] * bn[0] - bv[0] * bn[2], bv[0] * bn[1] - bv[1] * bn[0]
        uln = math.sqrt(ux * ux + uy * uy + uz * uz)
        bu = (ux / uln, uy / uln, uz / uln) if uln > 1e-6 else (1.0, 0.0, 0.0)

        origin = (round(mx, 4), round(my, 4), round(mz, 4))
        corners_uv = tuple(
            (
                round((c[0] - mx) * bu[0] + (c[1] - my) * bu[1] + (c[2] - mz) * bu[2], 4),
                round((c[0] - mx) * bv[0] + (c[1] - my) * bv[1] + (c[2] - mz) * bv[2], 4),
            )
            for c in (c0, c1, c2, c3)
        )
        start_v = float(s_st[i]) / max(16.0, float(v_tile_hu))
        end_v = float(s_st[i + 1]) / max(16.0, float(v_tile_hu))
        spec = SurfaceOverlaySpec(
            origin_hu=origin, normal=bn, material=material,
            width_hu=width_hu, height_hu=max(8.0, float(s_st[i + 1] - s_st[i])),
            corners_uv_hu=corners_uv, basis_u=bu, basis_v=bv,  # type: ignore[arg-type]
            start_u=0.0, end_u=1.0, start_v=start_v, end_v=end_v,
            render_order=render_order, projection_depth_hu=projection_depth_hu,
            fademindist=fademindist, fademaxdist=fademaxdist,
        ).normalized()
        kvs = list(surface_overlay_to_keyvalues(spec))
        sides = _resolve_ribbon_segment_sides(eff_surf, scratch, patch_bboxes, (c0, c1, c2, c3), origin, projection_depth_hu)
        if sides:
            kvs.append(("sides", " ".join(str(s) for s in sides)))
        eid = _next_overlay_entity_id(existing_entities)
        ent = AddedEntity(entity_id=eid, classname="info_overlay", origin=origin, angles=(0.0, 0.0, 0.0), keyvalues=tuple(kvs), kind="entity")
        existing_entities.append(ent)
        created_ents.append(ent)
        seg_meta.append({"entity_id": eid, "start_v": round(start_v, 4), "end_v": round(end_v, 4), "side_count": len(sides), "sides": list(sides)})
    return created_ents, seg_meta


def apply_spline_and_stitch_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
    mirror_axis: Any = None,
    surface_override: Any = None,
    rebuilt_surface_out: list[Any] | None = None,
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Apply ``place_spline_overlay_ribbon`` or ``stitch_structure_to_terrain`` onto VMF overlay."""
    eff_surf = surface_override if surface_override is not None else backend.surface
    try:
        sym_mode = resolve_step_symmetry_mode(step, fallback_axis=mirror_axis)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc

    patches = getattr(backend.base_data, "displacement_patches", ())
    scratch = VmfDisplacementEngine(backend.base_data.mesh, patches) if patches else None
    if scratch is not None:
        scratch.load_overlay_deltas(doc.displacement_deltas)

    if op == "stitch_structure_to_terrain":
        return apply_stitch_structure_to_terrain_vmf_step(
            backend, doc, scratch, step, idx, op,
            sym_mode=sym_mode, eff_surf=eff_surf, step_ids=step_ids,
            fail_fn=fail_fn, rebuilt_surface_out=rebuilt_surface_out,
        )

    if op == "place_spline_overlay_ribbon":
        raw_wps = step.get("waypoints_hu") or step.get("points_hu") or step.get("points") or step.get("spline_points_hu")
        if not isinstance(raw_wps, (list, tuple)) or len(raw_wps) < 2:
            raise fail_fn(idx, op, "INVALID_WAYPOINTS", "place_spline_overlay_ribbon requires 'waypoints_hu' with >= 2 points.")
        wps_3d = [(*_validate_xy(p[0], p[1], idx, op, fail_fn), float(p[2]) if len(p) >= 3 and p[2] is not None else None) for p in raw_wps]
        width_hu = max(16.0, float(step.get("width_hu", 512.0)))
        seg_len = max(32.0, float(step.get("segment_length_hu", 256.0)))
        v_tile = max(16.0, float(step.get("v_tile_hu", width_hu)))
        mat = normalize_brush_material(str(step.get("material") or DEFAULT_RIBBON_OVERLAY_MATERIAL))
        unsafe_msg = _is_unsafe_ribbon_overlay_material(mat)
        if unsafe_msg is not None:
            raise fail_fn(idx, op, "INVALID_OVERLAY_MATERIAL", unsafe_msg)
        ro = max(0, min(3, int(step.get("render_order", 0))))
        proj_d = max(8.0, min(512.0, float(step.get("projection_depth_hu", 96.0))))
        fmin, fmax = float(step.get("fademindist", -1.0)), float(step.get("fademaxdist", 0.0))

        patch_bboxes: list[tuple[int, float, float, float, float, float, float, str]] = []
        if scratch is not None and scratch.has_displacements:
            for p in scratch._patches:
                v0, v1 = int(p.vertex_start), int(p.vertex_start + p.vertex_count)
                pts = scratch._verts[v0:v1]
                patch_bboxes.append((int(p.side_id), float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max()), float(pts[:, 2].min()), float(pts[:, 2].max()), p.material_name))

        passes_xy = [[(p[0], p[1]) for p in wps_3d]]
        if sym_mode != "none":
            passes_xy.append([(p[0], p[1]) for p in transform_polyline_xyz(wps_3d, sym_mode)])
        cur_ents = list(doc.added_entities)
        all_ids: list[str] = []
        all_meta: list[dict[str, Any]] = []
        for pass_pts in passes_xy:
            new_ents, meta = _build_ribbon_overlays_for_pass(
                eff_surf, scratch, patch_bboxes, pass_pts,
                width_hu=width_hu, segment_length_hu=seg_len, v_tile_hu=v_tile,
                material=mat, render_order=ro, projection_depth_hu=proj_d,
                fademindist=fmin, fademaxdist=fmax, existing_entities=cur_ents,
            )
            all_ids.extend(e.entity_id for e in new_ents)
            all_meta.extend(meta)
        if step_ids is not None and all_ids:
            step_ids[f"$step_{idx}"] = all_ids[0]
            step_ids[f"$step_{idx}.all"] = ",".join(all_ids)
        return replace(doc, added_entities=tuple(cur_ents)), {
            "step_index": idx, "op": op, "material": mat, "symmetry_mode": sym_mode,
            "width_hu": r2(width_hu), "segment_length_hu": r2(seg_len),
            "segment_count": len(all_ids), "created_ids": all_ids, "segments": all_meta,
        }

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported spline/stitch op {op!r}.")


__all__ = [
    "DEFAULT_RIBBON_OVERLAY_MATERIAL",
    "SPLINE_AND_STITCH_BATCH_OPS",
    "apply_spline_and_stitch_vmf_step",
    "sample_catmull_rom_xy",
]
