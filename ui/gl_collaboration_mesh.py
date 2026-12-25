"""Pure CPU mesh & vehicle-trace builders for :mod:`ui.gl_collaboration_overlay` (Etappe 3B).

Constructs GPU-ready float32 vertex arrays for:
- Chalk Pins (beacon + ground ring + directional arrow), Commander Boxes, Line Ribbons,
  and Region Polygons (with Z-bias against snow displacement Z-fighting).
- Cyan 3D Change Pulses & hovered Mini-Feed highlight shells.
- Color-coded Vehicle & Clearance Traces (Green = smooth, Amber > 14°, Red X/frame = stuck/blocked).

Zero ``source.*``, ``tools.*``, ``srctools``, or ``mapire_native`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from core.chalk_annotations import (
    CHALK_COLOR_RGB,
    ChalkAnnotationStore,
    ChalkBox,
    ChalkColor,
    ChalkPin,
    ChalkStroke,
)

AABB6 = tuple[float, float, float, float, float, float]
Vec3 = tuple[float, float, float]

CYAN_RGB: tuple[float, float, float] = (0.16, 0.90, 1.0)
TRACE_RGB: dict[str, tuple[float, float, float]] = {
    "ok": (0.22, 0.92, 0.48),
    "steep": (0.98, 0.78, 0.18),
    "stuck": (1.0, 0.24, 0.24),
    "PASS": (0.22, 0.92, 0.48),
    "MARGINAL": (0.98, 0.78, 0.18),
    "BLOCKED": (1.0, 0.24, 0.24),
    "TOO_STEEP": (1.0, 0.24, 0.24),
}


@dataclass(frozen=True)
class VehicleTraceOverlay:
    """Volatile 3D drive-path and clearance-collision overlay built from probe/guardian results."""

    unit_label: str
    segments: tuple[tuple[Vec3, Vec3, str], ...] = ()
    stuck_point_hu: Vec3 | None = None
    stuck_reason: str = ""
    clearance_boxes: tuple[tuple[AABB6, str, str], ...] = ()


def build_vehicle_trace_from_probe(probe_result: Mapping[str, Any]) -> VehicleTraceOverlay | None:
    """Extract color-coded 3D drive segments (Green / Amber > 14° / Red stuck) from probe JSON."""
    vp = probe_result.get("vehicle_probe") if isinstance(probe_result.get("vehicle_probe"), Mapping) else probe_result
    if not isinstance(vp, Mapping):
        return None
    raw_samples = vp.get("path_samples_hu")
    if not isinstance(raw_samples, (list, tuple)) or len(raw_samples) < 2:
        return None
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in raw_samples if isinstance(p, (list, tuple)) and len(p) >= 3]
    if len(pts) < 2:
        return None
    segs: list[tuple[Vec3, Vec3, str]] = []
    for a, b in zip(pts, pts[1:]):
        horiz = math.hypot(b[0] - a[0], b[1] - a[1])
        slope_deg = math.degrees(math.atan2(abs(b[2] - a[2]), max(1e-3, horiz)))
        segs.append((a, b, "steep" if slope_deg > 14.0 else "ok"))
    stuck_pt: Vec3 | None = None
    raw_stuck = vp.get("stuck_at_hu")
    if vp.get("stuck") and isinstance(raw_stuck, (list, tuple)) and len(raw_stuck) >= 3:
        stuck_pt = (float(raw_stuck[0]), float(raw_stuck[1]), float(raw_stuck[2]))
        if segs:
            segs[-1] = (segs[-1][0], segs[-1][1], "stuck")
    return VehicleTraceOverlay(
        unit_label=str(vp.get("unit_label") or vp.get("unit") or "Vehicle"),
        segments=tuple(segs),
        stuck_point_hu=stuck_pt,
        stuck_reason=str(vp.get("stuck_reason") or ("stuck" if stuck_pt else "")),
    )


def build_clearance_trace_from_guardians(guardian_result: Mapping[str, Any]) -> VehicleTraceOverlay | None:
    """Extract 3D clearance chokepoint/ramp markers from ``run_studio_guardians`` JSON."""
    cg = guardian_result.get("clearance_gauge")
    if not isinstance(cg, Mapping):
        return None
    boxes: list[tuple[AABB6, str, str]] = []
    stuck_pt: Vec3 | None = None
    for ch in cg.get("chokepoints") or ():
        if not isinstance(ch, Mapping) or not isinstance(ch.get("origin_hu"), (list, tuple)):
            continue
        o = ch["origin_hu"]
        ox, oy, oz = float(o[0]), float(o[1]), float(o[2])
        hw = 0.5 * max(64.0, float(ch.get("required_width_hu", 192.0)))
        hh = max(64.0, float(ch.get("required_height_hu", 128.0)))
        st = str(ch.get("status") or "MARGINAL")
        boxes.append(((ox - hw, oy - hw, oz, ox + hw, oy + hw, oz + hh), st, str(ch.get("label") or st)))
        if st == "BLOCKED" and stuck_pt is None:
            stuck_pt = (ox, oy, oz)
    for rm in cg.get("ramps") or ():
        if not isinstance(rm, Mapping):
            continue
        verts = rm.get("face_vertices_hu") or ()
        if not verts:
            continue
        xs, ys, zs = [float(v[0]) for v in verts], [float(v[1]) for v in verts], [float(v[2]) for v in verts]
        st = str(rm.get("status") or "MARGINAL")
        boxes.append(((min(xs), min(ys), min(zs), max(xs), max(ys), max(zs) + 16.0), st, f"Ramp {rm.get('slope_deg', 0):.0f}°"))
    if not boxes and stuck_pt is None:
        return None
    return VehicleTraceOverlay(
        unit_label=str(cg.get("vehicle_label") or cg.get("vehicle") or "Clearance"),
        stuck_point_hu=stuck_pt,
        stuck_reason="CLEARANCE BLOCKED" if stuck_pt else "",
        clearance_boxes=tuple(boxes),
    )


def _append_wire_box(lines: list[np.ndarray], b: AABB6, rgb: tuple[float, float, float]) -> None:
    x0, y0, z0, x1, y1, z1 = b
    c = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float32)
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
    arr = np.empty((24, 6), dtype=np.float32)
    for i, (a, e) in enumerate(edges):
        arr[i * 2, 0:3], arr[i * 2 + 1, 0:3] = c[a], c[e]
    arr[:, 3:6] = rgb
    lines.append(arr)


def _append_box_fill(fills: list[np.ndarray], b: AABB6, rgb: tuple[float, float, float]) -> None:
    x0, y0, z0, x1, y1, z1 = b
    c = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float32)
    quads = (
        ((4, 5, 6, 7), (0, 0, 1)), ((0, 3, 2, 1), (0, 0, -1)),
        ((0, 1, 5, 4), (0, -1, 0)), ((2, 3, 7, 6), (0, 1, 0)),
        ((1, 2, 6, 5), (1, 0, 0)), ((3, 0, 4, 7), (-1, 0, 0)),
    )
    tri = np.empty((36, 9), dtype=np.float32)
    k = 0
    for (i0, i1, i2, i3), nrm in quads:
        for idx in (i0, i1, i2, i0, i2, i3):
            tri[k, 0:3], tri[k, 3:6], tri[k, 6:9] = c[idx], nrm, rgb
            k += 1
    fills.append(tri)


def _append_ribbon(
    fills: list[np.ndarray], lines: list[np.ndarray], pts: Sequence[Vec3],
    half_w: float, rgb: tuple[float, float, float], *, z_bias: float = 8.0,
) -> None:
    if len(pts) < 2:
        return
    segs = len(pts) - 1
    tri = np.empty((segs * 6, 9), dtype=np.float32)
    lin = np.empty((segs * 2, 6), dtype=np.float32)
    for i in range(segs):
        a, b = pts[i], pts[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        sl = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / sl * half_w, dx / sl * half_w
        p0 = (a[0] - nx, a[1] - ny, a[2] + z_bias)
        p1 = (a[0] + nx, a[1] + ny, a[2] + z_bias)
        p2 = (b[0] + nx, b[1] + ny, b[2] + z_bias)
        p3 = (b[0] - nx, b[1] - ny, b[2] + z_bias)
        for k, p in enumerate((p0, p1, p2, p0, p2, p3)):
            tri[i * 6 + k, 0:3], tri[i * 6 + k, 3:6], tri[i * 6 + k, 6:9] = p, (0.0, 0.0, 1.0), rgb
        lin[i * 2, 0:3] = (a[0], a[1], a[2] + z_bias + 4.0)
        lin[i * 2 + 1, 0:3] = (b[0], b[1], b[2] + z_bias + 4.0)
    lin[:, 3:6] = rgb
    fills.append(tri)
    lines.append(lin)


def _append_polygon_ground(
    fills: list[np.ndarray], lines: list[np.ndarray], poly_xy: Sequence[tuple[float, float]],
    z_val: float, rgb: tuple[float, float, float], *, z_bias: float = 8.0,
) -> None:
    n = len(poly_xy)
    if n < 3:
        return
    z = float(z_val) + z_bias
    cx, cy = sum(p[0] for p in poly_xy) / n, sum(p[1] for p in poly_xy) / n
    tri = np.empty((n * 3, 9), dtype=np.float32)
    lin = np.empty((n * 2, 6), dtype=np.float32)
    for i in range(n):
        a, b = poly_xy[i], poly_xy[(i + 1) % n]
        tri[i * 3 + 0, 0:3], tri[i * 3 + 1, 0:3], tri[i * 3 + 2, 0:3] = (cx, cy, z), (a[0], a[1], z), (b[0], b[1], z)
        lin[i * 2 + 0, 0:3], lin[i * 2 + 1, 0:3] = (a[0], a[1], z + 4.0), (b[0], b[1], z + 4.0)
    tri[:, 3:6], tri[:, 6:9], lin[:, 3:6] = (0.0, 0.0, 1.0), rgb, rgb
    fills.append(tri)
    lines.append(lin)


def _append_pin(lines: list[np.ndarray], pin: ChalkPin) -> None:
    ox, oy, oz = pin.origin_hu
    rgb = CHALK_COLOR_RGB[pin.color]
    segs: list[tuple[Vec3, Vec3]] = [((ox, oy, oz + 2.0), (ox, oy, oz + 160.0))]
    ring_n, rad = 16, 44.0
    for k in range(ring_n):
        a0, a1 = 2.0 * math.pi * k / ring_n, 2.0 * math.pi * ((k + 1) % ring_n) / ring_n
        segs.append(((ox + math.cos(a0) * rad, oy + math.sin(a0) * rad, oz + 8.0), (ox + math.cos(a1) * rad, oy + math.sin(a1) * rad, oz + 8.0)))
    if pin.facing_yaw_deg is not None:
        yr = math.radians(pin.facing_yaw_deg)
        fx, fy = math.cos(yr), math.sin(yr)
        lx, ly = -fy, fx
        tip = (ox + fx * 180.0, oy + fy * 180.0, oz + 28.0)
        segs.append(((ox, oy, oz + 28.0), tip))
        segs.append((tip, (ox + fx * 132.0 + lx * 34.0, oy + fy * 132.0 + ly * 34.0, oz + 28.0)))
        segs.append((tip, (ox + fx * 132.0 - lx * 34.0, oy + fy * 132.0 - ly * 34.0, oz + 28.0)))
    arr = np.empty((len(segs) * 2, 6), dtype=np.float32)
    for i, (a, b) in enumerate(segs):
        arr[i * 2, 0:3], arr[i * 2 + 1, 0:3] = a, b
    arr[:, 3:6] = rgb
    lines.append(arr)


def _append_red_x_marker(lines: list[np.ndarray], pt: Vec3, *, size_hu: float = 96.0) -> None:
    x, y, z = pt
    s = float(size_hu)
    segs = [
        ((x - s, y - s, z + 16.0), (x + s, y + s, z + 16.0)),
        ((x - s, y + s, z + 16.0), (x + s, y - s, z + 16.0)),
        ((x, y, z + 4.0), (x, y, z + 220.0)),
    ]
    arr = np.empty((len(segs) * 2, 6), dtype=np.float32)
    for i, (a, b) in enumerate(segs):
        arr[i * 2, 0:3], arr[i * 2 + 1, 0:3] = a, b
    arr[:, 3:6] = TRACE_RGB["stuck"]
    lines.append(arr)


def build_collaboration_buffers(
    *,
    store: ChalkAnnotationStore | None,
    show_chalk: bool,
    show_traces: bool,
    draft_kind: str | None,
    draft_points: Sequence[Vec3],
    draft_color: ChalkColor,
    draft_radius: float,
    traces: Sequence[VehicleTraceOverlay],
    active_pulse_box: AABB6 | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build GPU-ready ``(fill_9f, line_6f, pulse_fill_9f, pulse_line_6f)`` float32 arrays."""
    fills: list[np.ndarray] = []
    lines: list[np.ndarray] = []
    p_fills: list[np.ndarray] = []
    p_lines: list[np.ndarray] = []

    if show_chalk and store is not None:
        for it in store.annotations:
            rgb = CHALK_COLOR_RGB[it.color]
            if isinstance(it, ChalkPin):
                _append_pin(lines, it)
            elif isinstance(it, ChalkBox):
                _append_polygon_ground(fills, lines, it.region_polygon_hu, it.mean_z_hu, rgb)
                _append_wire_box(lines, (it.min_hu[0], it.min_hu[1], it.mean_z_hu + 4.0, it.max_hu[0], it.max_hu[1], it.mean_z_hu + 48.0), rgb)
            elif isinstance(it, ChalkStroke):
                if it.kind == "line":
                    _append_ribbon(fills, lines, it.centerline_hu, min(64.0, max(20.0, it.brush_radius_hu * 0.35)), rgb)
                elif len(it.region_polygon_hu) >= 3:
                    _append_polygon_ground(fills, lines, it.region_polygon_hu, it.mean_z_hu, rgb)

    if show_chalk and draft_kind and draft_points:
        drgb = CHALK_COLOR_RGB[draft_color]
        if draft_kind == "box" and len(draft_points) >= 2:
            a, b = draft_points[0], draft_points[-1]
            x0, x1, y0, y1 = min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])
            _append_polygon_ground(fills, lines, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), 0.5 * (a[2] + b[2]), drgb)
        elif draft_kind == "pin":
            p0, yaw = draft_points[0], None
            if len(draft_points) >= 2:
                dx, dy = draft_points[-1][0] - p0[0], draft_points[-1][1] - p0[1]
                if math.hypot(dx, dy) >= 48.0:
                    yaw = math.degrees(math.atan2(dy, dx)) % 360.0
            _append_pin(lines, ChalkPin("draft", "Draft", draft_color, p0, facing_yaw_deg=yaw))
        elif len(draft_points) >= 2:
            _append_ribbon(fills, lines, draft_points, min(72.0, max(24.0, draft_radius * 0.4)), drgb)

    if show_traces:
        for tr in traces:
            for a, b, tone in tr.segments:
                _append_ribbon(fills, lines, (a, b), 22.0, TRACE_RGB.get(tone, TRACE_RGB["ok"]), z_bias=12.0)
            if tr.stuck_point_hu is not None:
                _append_red_x_marker(lines, tr.stuck_point_hu)
            for box, status, _lbl in tr.clearance_boxes:
                _append_wire_box(lines, box, TRACE_RGB.get(status, TRACE_RGB["MARGINAL"]))
                if status == "BLOCKED":
                    _append_red_x_marker(lines, (0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), box[2]), size_hu=72.0)

    if active_pulse_box is not None:
        _append_box_fill(p_fills, active_pulse_box, CYAN_RGB)
        _append_wire_box(p_lines, active_pulse_box, CYAN_RGB)

    e9, e6 = np.empty((0, 9), dtype=np.float32), np.empty((0, 6), dtype=np.float32)
    return (
        np.ascontiguousarray(np.vstack(fills), dtype=np.float32) if fills else e9,
        np.ascontiguousarray(np.vstack(lines), dtype=np.float32) if lines else e6,
        np.ascontiguousarray(np.vstack(p_fills), dtype=np.float32) if p_fills else e9,
        np.ascontiguousarray(np.vstack(p_lines), dtype=np.float32) if p_lines else e6,
    )


__all__ = [
    "AABB6",
    "CYAN_RGB",
    "TRACE_RGB",
    "Vec3",
    "VehicleTraceOverlay",
    "build_clearance_trace_from_guardians",
    "build_collaboration_buffers",
    "build_vehicle_trace_from_probe",
]
