"""Pure-core ``float64`` half-space projection, 2D footprint hull, and ramp poke-through guard (Etappe 4a.2).

Separated from :mod:`core.brush_auto_foundation` so both modules stay around ~500 lines
with generous headroom below the 1,000-line guardrail.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .convex_brush import ConvexBrush

FoundationFalloff = Literal["smoothstep", "cosine", "linear"]
VALID_FOUNDATION_FALLOFFS: frozenset[str] = frozenset(("smoothstep", "cosine", "linear"))

DEFAULT_SKIRT_WIDTH_HU: float = 320.0
DEFAULT_EMBED_OFFSET_HU: float = 3.0
DEFAULT_MIN_SURFACE_CLEARANCE_HU: float = 2.0
DEFAULT_SEAM_ALPHA_STRENGTH: float = 0.72
_GUARD_PASSES: int = 8
_GUARD_EPS_HU: float = 1e-4
_MAX_AUTO_SKIRT_HU: float = 4096.0


def _convex_hull_2d_ccw(points_xy: np.ndarray) -> tuple[tuple[float, float], ...]:
    """Deterministic Andrew monotone-chain 2D convex hull in CCW order (``float64``)."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return ()
    uniq: dict[tuple[int, int], tuple[float, float]] = {}
    for x, y in pts.tolist():
        key = (int(round(x * 1e4)), int(round(y * 1e4)))
        if key not in uniq:
            uniq[key] = (float(x), float(y))
    ordered = sorted(uniq.values())
    if len(ordered) < 3:
        return ()

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in ordered:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-9:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(ordered):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-9:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return tuple((round(p[0], 4), round(p[1], 4)) for p in hull) if len(hull) >= 3 else ()


def _clip_poly_2d_against_ccw_convex(
    subject: list[tuple[float, float]],
    clip_ccw: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman 2D polygon intersection ``subject ∩ clip_ccw`` in ``float64``."""
    out = list(subject)
    n_clip = len(clip_ccw)
    if n_clip < 3 or len(out) < 3:
        return []
    for i in range(n_clip):
        ax, ay = clip_ccw[i]
        bx, by = clip_ccw[(i + 1) % n_clip]
        ex, ey = bx - ax, by - ay
        inp = out
        out = []
        m = len(inp)
        if m == 0:
            break
        for j in range(m):
            sx, sy = inp[j]
            px, py = inp[(j + 1) % m]
            cs = ex * (sy - ay) - ey * (sx - ax)
            cp = ex * (py - ay) - ey * (px - ax)
            in_s, in_p = cs >= -1e-7, cp >= -1e-7
            if in_s:
                out.append((sx, sy))
            if in_s != in_p:
                denom = cs - cp
                t = 0.5 if abs(denom) < 1e-12 else max(0.0, min(1.0, cs / denom))
                out.append((sx + (px - sx) * t, sy + (py - sy) * t))
    return out


@dataclass(frozen=True)
class BrushFoundationHull:
    """Exact ``f64`` half-space & 2D convex footprint snapshot of one :class:`ConvexBrush`."""

    brush_id: str
    planes: tuple[tuple[float, float, float, float], ...]
    footprint_xy: tuple[tuple[float, float], ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "brush_id": self.brush_id,
            "planes": [[round(v, 8) for v in p] for p in self.planes],
            "footprint_xy": [[round(p[0], 4), round(p[1], 4)] for p in self.footprint_xy],
            "bounds_min": [round(v, 4) for v in self.bounds_min],
            "bounds_max": [round(v, 4) for v in self.bounds_max],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BrushFoundationHull":
        planes = tuple((float(p[0]), float(p[1]), float(p[2]), float(p[3])) for p in (raw.get("planes") or ()))
        fp = tuple((float(p[0]), float(p[1])) for p in (raw.get("footprint_xy") or ()))
        bmin = raw.get("bounds_min") or (0.0, 0.0, 0.0)
        bmax = raw.get("bounds_max") or (0.0, 0.0, 0.0)
        return cls(
            brush_id=str(raw.get("brush_id") or ""),
            planes=planes,
            footprint_xy=fp,
            bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        )


@dataclass(frozen=True)
class BrushFoundationSpec:
    """Serializable, deterministic Brush Auto-Foundation operation stored in ``TerrainSettings``."""

    hulls: tuple[BrushFoundationHull, ...]
    skirt_width_hu: float = DEFAULT_SKIRT_WIDTH_HU
    embed_offset_hu: float = DEFAULT_EMBED_OFFSET_HU
    min_surface_clearance_hu: float = DEFAULT_MIN_SURFACE_CLEARANCE_HU
    falloff: FoundationFalloff = "smoothstep"
    max_slope_deg: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.hulls, list):
            object.__setattr__(self, "hulls", tuple(self.hulls))
        fo = str(self.falloff or "smoothstep").strip().lower()
        if fo not in VALID_FOUNDATION_FALLOFFS:
            fo = "smoothstep"
        object.__setattr__(self, "falloff", fo)
        object.__setattr__(self, "skirt_width_hu", max(16.0, min(_MAX_AUTO_SKIRT_HU, float(self.skirt_width_hu))))
        object.__setattr__(self, "embed_offset_hu", max(0.0, min(64.0, float(self.embed_offset_hu))))
        object.__setattr__(self, "min_surface_clearance_hu", max(0.5, min(64.0, float(self.min_surface_clearance_hu))))
        if self.max_slope_deg is not None:
            object.__setattr__(self, "max_slope_deg", max(5.0, min(75.0, float(self.max_slope_deg))))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "hulls": [h.to_dict() for h in self.hulls],
            "skirt_width_hu": round(float(self.skirt_width_hu), 3),
            "embed_offset_hu": round(float(self.embed_offset_hu), 3),
            "min_surface_clearance_hu": round(float(self.min_surface_clearance_hu), 3),
            "falloff": str(self.falloff),
        }
        if self.max_slope_deg is not None:
            out["max_slope_deg"] = round(float(self.max_slope_deg), 3)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BrushFoundationSpec":
        hulls = tuple(BrushFoundationHull.from_dict(h) for h in (raw.get("hulls") or ()))
        ms = raw.get("max_slope_deg")
        return cls(
            hulls=hulls,
            skirt_width_hu=float(raw.get("skirt_width_hu", DEFAULT_SKIRT_WIDTH_HU)),
            embed_offset_hu=float(raw.get("embed_offset_hu", DEFAULT_EMBED_OFFSET_HU)),
            min_surface_clearance_hu=float(raw.get("min_surface_clearance_hu", DEFAULT_MIN_SURFACE_CLEARANCE_HU)),
            falloff=str(raw.get("falloff", "smoothstep")),  # type: ignore[arg-type]
            max_slope_deg=float(ms) if ms is not None else None,
        )


@dataclass(frozen=True)
class AutoFoundationResult:
    """Deterministic diagnostic summary returned by Auto-Foundation in Procedural & VMF modes."""

    brush_ids: tuple[str, ...]
    modified_vertices: int
    clamped_poke_through_fixes: int
    max_poke_through_after_hu: float
    seam_alpha_vertices: int
    regrounded_count: int
    regrounded_ids: tuple[str, ...]
    changed_xy_aabb: tuple[float, float, float, float] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "brush_ids": list(self.brush_ids),
            "modified_vertices": int(self.modified_vertices),
            "clamped_poke_through_fixes": int(self.clamped_poke_through_fixes),
            "max_poke_through_after_hu": round(float(self.max_poke_through_after_hu), 4),
            "seam_alpha_vertices": int(self.seam_alpha_vertices),
            "regrounded_count": int(self.regrounded_count),
            "regrounded_ids": list(self.regrounded_ids),
            "changed_xy_aabb": [round(float(v), 2) for v in self.changed_xy_aabb] if self.changed_xy_aabb is not None else None,
        }


def build_foundation_hull_from_brush(brush: ConvexBrush) -> BrushFoundationHull:
    """Capture exact ``f64`` half-spaces & CCW 2D footprint convex hull from *brush*."""
    geom = brush.geometry()
    verts_xy = np.vstack([f.vertices[:, :2] for f in geom.faces if f.vertices.shape[0] > 0])
    fp = _convex_hull_2d_ccw(verts_xy)
    if len(fp) < 3:
        x0, y0, _ = geom.bounds_min
        x1, y1, _ = geom.bounds_max
        fp = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    planes = tuple((float(f.normal[0]), float(f.normal[1]), float(f.normal[2]), float(f.dist)) for f in brush.faces)
    return BrushFoundationHull(
        brush_id=brush.brush_id, planes=planes, footprint_xy=fp,
        bounds_min=geom.bounds_min, bounds_max=geom.bounds_max,
    )


def build_foundation_spec_from_brushes(
    brushes: Sequence[ConvexBrush],
    *,
    skirt_width_hu: float = DEFAULT_SKIRT_WIDTH_HU,
    embed_offset_hu: float = DEFAULT_EMBED_OFFSET_HU,
    min_surface_clearance_hu: float = DEFAULT_MIN_SURFACE_CLEARANCE_HU,
    falloff: FoundationFalloff = "smoothstep",
    max_slope_deg: float | None = None,
) -> BrushFoundationSpec:
    """Construct a :class:`BrushFoundationSpec` from ``1..N`` :class:`ConvexBrush` instances."""
    if not brushes:
        raise ValueError("At least one ConvexBrush is required for Auto-Foundation.")
    return BrushFoundationSpec(
        hulls=tuple(build_foundation_hull_from_brush(br) for br in brushes),
        skirt_width_hu=skirt_width_hu, embed_offset_hu=embed_offset_hu,
        min_surface_clearance_hu=min_surface_clearance_hu, falloff=falloff, max_slope_deg=max_slope_deg,
    )


def evaluate_hull_z_bounds(
    hull: BrushFoundationHull,
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact ``f64`` ``(inside_mask, z_underside, z_topside)`` at ``(xs, ys)``."""
    x_arr = np.asarray(xs, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(ys, dtype=np.float64).reshape(-1)
    n = int(x_arr.shape[0])
    if n == 0 or not hull.planes:
        return np.zeros((n,), dtype=bool), np.full((n,), np.nan), np.full((n,), np.nan)

    p = np.asarray(hull.planes, dtype=np.float64)
    nx, ny, nz, dist = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    rhs = dist[None, :] - x_arr[:, None] * nx[None, :] - y_arr[:, None] * ny[None, :]

    up_mask = nz > 1e-6
    dn_mask = nz < -1e-6
    vert_mask = ~(up_mask | dn_mask)

    vert_ok = np.all(rhs[:, vert_mask] >= -1e-3, axis=1) if np.any(vert_mask) else np.ones((n,), dtype=bool)
    z_top = np.min(rhs[:, up_mask] / nz[None, up_mask], axis=1) if np.any(up_mask) else np.full((n,), hull.bounds_max[2])
    z_under = np.max(rhs[:, dn_mask] / nz[None, dn_mask], axis=1) if np.any(dn_mask) else np.full((n,), hull.bounds_min[2])

    inside = vert_ok & (z_under <= z_top + 1e-2)
    return inside, z_under, z_top


def _closest_boundary_points_2d(
    poly_ccw: Sequence[tuple[float, float]],
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(min_dist, closest_x, closest_y)`` from ``(xs, ys)`` to closed polygon edges."""
    n = int(xs.shape[0])
    best_d2 = np.full((n,), np.inf, dtype=np.float64)
    best_x = np.zeros((n,), dtype=np.float64)
    best_y = np.zeros((n,), dtype=np.float64)
    m = len(poly_ccw)
    for i in range(m):
        ax, ay = poly_ccw[i]
        bx, by = poly_ccw[(i + 1) % m]
        ex, ey = bx - ax, by - ay
        len2 = ex * ex + ey * ey
        if len2 <= 1e-12:
            px, py = np.full((n,), ax, dtype=np.float64), np.full((n,), ay, dtype=np.float64)
        else:
            t = np.clip(((xs - ax) * ex + (ys - ay) * ey) / len2, 0.0, 1.0)
            px, py = ax + t * ex, ay + t * ey
        d2 = (xs - px) ** 2 + (ys - py) ** 2
        better = d2 < best_d2
        if np.any(better):
            best_d2[better], best_x[better], best_y[better] = d2[better], px[better], py[better]
    return np.sqrt(best_d2), best_x, best_y


def _falloff_curve(u: np.ndarray, falloff: FoundationFalloff) -> np.ndarray:
    c = np.clip(u, 0.0, 1.0)
    if falloff == "cosine":
        return 0.5 * (1.0 - np.cos(math.pi * c))
    if falloff == "linear":
        return c
    return c * c * (3.0 - 2.0 * c)


def compute_foundation_vertex_targets(
    verts_xy: np.ndarray,
    orig_z: np.ndarray,
    spec: BrushFoundationSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(new_z, touched_mask, seam_band_weight)`` across all hulls in *spec*."""
    n = int(verts_xy.shape[0])
    out_z = np.asarray(orig_z, dtype=np.float64).copy()
    seam_w = np.zeros((n,), dtype=np.float64)
    if n == 0 or not spec.hulls:
        return out_z, np.zeros((n,), dtype=bool), seam_w

    xs_all = np.asarray(verts_xy[:, 0], dtype=np.float64)
    ys_all = np.asarray(verts_xy[:, 1], dtype=np.float64)
    inside_any = np.zeros((n,), dtype=bool)
    core_target = np.full((n,), -np.inf, dtype=np.float64)
    hard_cap = np.full((n,), np.inf, dtype=np.float64)
    skirt_w_sum = np.zeros((n,), dtype=np.float64)
    skirt_z_sum = np.zeros((n,), dtype=np.float64)

    base_skirt = float(spec.skirt_width_hu)
    embed = float(spec.embed_offset_hu)
    min_clr = float(spec.min_surface_clearance_hu)
    slope_tan = math.tan(math.radians(float(spec.max_slope_deg))) if spec.max_slope_deg is not None else None
    slope_mult = 1.5 if spec.falloff == "smoothstep" else (math.pi * 0.5 if spec.falloff == "cosine" else 1.0)

    for hull in spec.hulls:
        max_pad = _MAX_AUTO_SKIRT_HU if slope_tan is not None else base_skirt + 4.0
        cand_mask = (
            (xs_all >= hull.bounds_min[0] - max_pad) & (xs_all <= hull.bounds_max[0] + max_pad)
            & (ys_all >= hull.bounds_min[1] - max_pad) & (ys_all <= hull.bounds_max[1] + max_pad)
        )
        cand_idx = np.nonzero(cand_mask)[0]
        if cand_idx.size == 0:
            continue

        cx, cy, cz0 = xs_all[cand_idx], ys_all[cand_idx], orig_z[cand_idx]
        inside, z_under, z_top = evaluate_hull_z_bounds(hull, cx, cy)
        if np.any(inside):
            in_g = cand_idx[inside]
            cap_i = z_top[inside] - min_clr
            tgt_i = np.minimum(z_under[inside] - embed, cap_i)
            inside_any[in_g] = True
            hard_cap[in_g] = np.minimum(hard_cap[in_g], cap_i)
            core_target[in_g] = np.maximum(core_target[in_g], tgt_i)

        out_local = ~inside
        if np.any(out_local) and len(hull.footprint_xy) >= 3:
            ox, oy, oz = cx[out_local], cy[out_local], cz0[out_local]
            out_g = cand_idx[out_local]
            dist, bx, by = _closest_boundary_points_2d(hull.footprint_xy, ox, oy)
            pcx = sum(p[0] for p in hull.footprint_xy) / len(hull.footprint_xy)
            pcy = sum(p[1] for p in hull.footprint_xy) / len(hull.footprint_xy)
            in_dx, in_dy = pcx - bx, pcy - by
            in_len = np.hypot(in_dx, in_dy)
            nudge = np.where(in_len > 1e-6, np.minimum(0.5, in_len * 0.1) / np.maximum(in_len, 1e-6), 0.0)
            _in_b, zb_under, zb_top = evaluate_hull_z_bounds(hull, bx + in_dx * nudge, by + in_dy * nudge)
            z_edge = np.minimum(zb_under - embed, zb_top - min_clr)
            if slope_tan is not None:
                req_skirt = slope_mult * np.abs(z_edge - oz) / max(1e-3, slope_tan)
                eff_skirt = np.clip(np.maximum(base_skirt, req_skirt), base_skirt, _MAX_AUTO_SKIRT_HU)
            else:
                eff_skirt = np.full_like(dist, base_skirt)
            in_skirt = dist < eff_skirt
            if np.any(in_skirt):
                sg = out_g[in_skirt]
                w = _falloff_curve(1.0 - dist[in_skirt] / eff_skirt[in_skirt], spec.falloff)
                z_blend = oz[in_skirt] + w * (z_edge[in_skirt] - oz[in_skirt])
                skirt_w_sum[sg] += w
                skirt_z_sum[sg] += w * z_blend
                band = _falloff_curve(1.0 - dist[in_skirt] / np.maximum(32.0, 0.65 * eff_skirt[in_skirt]), "smoothstep")
                seam_w[sg] = np.maximum(seam_w[sg], band)

    has_skirt = (~inside_any) & (skirt_w_sum > 1e-9)
    if np.any(has_skirt):
        out_z[has_skirt] = skirt_z_sum[has_skirt] / skirt_w_sum[has_skirt]
    if np.any(inside_any):
        out_z[inside_any] = np.minimum(core_target[inside_any], hard_cap[inside_any])
        seam_w[inside_any] = np.maximum(seam_w[inside_any], 0.35)
    capped = np.isfinite(hard_cap) & (out_z > hard_cap)
    if np.any(capped):
        out_z[capped] = hard_cap[capped]
    return out_z, np.abs(out_z - orig_z) >= 1e-4, seam_w


def enforce_triangle_poke_through_guard(
    verts_xy: np.ndarray,
    z_vals: np.ndarray,
    triangles: np.ndarray,
    spec: BrushFoundationSpec,
    *,
    seam_groups: Sequence[tuple[np.ndarray, bool]] = (),
    vert_to_seam: np.ndarray | None = None,
) -> tuple[int, float, np.ndarray]:
    """Enforce ``z_tri(x, y) <= z_top(x, y) - min_surface_clearance_hu`` across all triangles overlapping *spec*."""
    n_verts = int(z_vals.shape[0])
    extra_touched = np.zeros((n_verts,), dtype=bool)
    if triangles.shape[0] == 0 or not spec.hulls:
        return 0, 0.0, extra_touched

    min_clr = float(spec.min_surface_clearance_hu)
    vxy = np.asarray(verts_xy, dtype=np.float64)
    t_a, t_b, t_c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    pa, pb, pc = vxy[t_a], vxy[t_b], vxy[t_c]
    tmin_x = np.minimum(np.minimum(pa[:, 0], pb[:, 0]), pc[:, 0])
    tmax_x = np.maximum(np.maximum(pa[:, 0], pb[:, 0]), pc[:, 0])
    tmin_y = np.minimum(np.minimum(pa[:, 1], pb[:, 1]), pc[:, 1])
    tmax_y = np.maximum(np.maximum(pa[:, 1], pb[:, 1]), pc[:, 1])

    constraints: list[tuple[int, int, int, float, float, float, float]] = []
    for hull in spec.hulls:
        if len(hull.footprint_xy) < 3:
            continue
        ov = (
            (tmax_x >= hull.bounds_min[0] - 1e-3) & (tmin_x <= hull.bounds_max[0] + 1e-3)
            & (tmax_y >= hull.bounds_min[1] - 1e-3) & (tmin_y <= hull.bounds_max[1] + 1e-3)
        )
        ov_idx = np.nonzero(ov)[0]
        if ov_idx.size == 0:
            continue
        pcx = sum(p[0] for p in hull.footprint_xy) / len(hull.footprint_xy)
        pcy = sum(p[1] for p in hull.footprint_xy) / len(hull.footprint_xy)
        for tid in ov_idx.tolist():
            ia, ib, ic = int(t_a[tid]), int(t_b[tid]), int(t_c[tid])
            ax, ay, bx, by, cx, cy = float(vxy[ia, 0]), float(vxy[ia, 1]), float(vxy[ib, 0]), float(vxy[ib, 1]), float(vxy[ic, 0]), float(vxy[ic, 1])
            area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(area2) < 1e-8:
                continue
            tri_pts = [(ax, ay), (bx, by), (cx, cy)] if area2 > 0.0 else [(ax, ay), (cx, cy), (bx, by)]
            inter = _clip_poly_2d_against_ccw_convex(tri_pts, hull.footprint_xy)
            if not inter:
                continue
            inv_area2 = 1.0 / area2
            q_xs = np.array([q[0] for q in inter], dtype=np.float64)
            q_ys = np.array([q[1] for q in inter], dtype=np.float64)
            dx_c, dy_c = pcx - q_xs, pcy - q_ys
            dl = np.hypot(dx_c, dy_c)
            nudge = np.where(dl > 1e-6, np.minimum(1e-3, dl * 0.01) / np.maximum(dl, 1e-6), 0.0)
            _in_q, _zu, z_top_q = evaluate_hull_z_bounds(hull, q_xs + dx_c * nudge, q_ys + dy_c * nudge)
            for k in range(len(inter)):
                qx, qy = float(q_xs[k]), float(q_ys[k])
                la = max(0.0, min(1.0, ((bx - qx) * (cy - qy) - (by - qy) * (cx - qx)) * inv_area2))
                lb = max(0.0, min(1.0, ((cx - qx) * (ay - qy) - (cy - qy) * (ax - qx)) * inv_area2))
                lc = max(0.0, min(1.0, 1.0 - la - lb))
                s = la + lb + lc
                if s <= 1e-9:
                    continue
                z_cap = float(z_top_q[k]) - min_clr
                if math.isfinite(z_cap):
                    constraints.append((ia, ib, ic, la / s, lb / s, lc / s, z_cap))

    if not constraints:
        return 0, 0.0, extra_touched

    fixes = 0
    for _it in range(_GUARD_PASSES):
        any_fix = False
        touched_in_pass: set[int] = set()
        for ia, ib, ic, la, lb, lc, z_cap in constraints:
            excess = (la * z_vals[ia] + lb * z_vals[ib] + lc * z_vals[ic]) - z_cap
            if excess <= _GUARD_EPS_HU:
                continue
            denom = la * la + lb * lb + lc * lc
            if denom <= 1e-12:
                continue
            scale = (excess + 1e-4) / denom
            for vid, w_k in ((ia, la), (ib, lb), (ic, lc)):
                if w_k > 1e-6:
                    z_vals[vid] -= scale * w_k
                    extra_touched[vid] = True
                    touched_in_pass.add(vid)
            fixes += 1
            any_fix = True

        if any_fix and vert_to_seam is not None and seam_groups:
            synced: set[int] = set()
            for vid in touched_in_pass:
                gid = int(vert_to_seam[vid])
                if gid < 0 or gid in synced:
                    continue
                synced.add(gid)
                members = seam_groups[gid][0]
                z_vals[members] = float(np.min(z_vals[members]))
                extra_touched[members] = True
        if not any_fix:
            break

    max_v = max((float(la * z_vals[ia] + lb * z_vals[ib] + lc * z_vals[ic] - z_cap) for ia, ib, ic, la, lb, lc, z_cap in constraints), default=0.0)
    return fixes, max(0.0, max_v), extra_touched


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
    "_MAX_AUTO_SKIRT_HU",
    "build_foundation_hull_from_brush",
    "build_foundation_spec_from_brushes",
    "compute_foundation_vertex_targets",
    "enforce_triangle_poke_through_guard",
    "evaluate_hull_z_bounds",
]
