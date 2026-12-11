"""Focused 3D concentric pad-ring geometry & interactive radius-handle gizmos (AP 10b).

Kept strictly free of ``source.*``, ``tools``, and Qt widget imports so 3D double-ring
builders, ray/plane handle picking, and live resize preview logic stay compact
(< 1,000 lines), headless-testable, and cleanly decoupled from ``ui/viewport_3d.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from core import (
    Faction,
    HeightField,
    PadRingRadii,
    Point2D,
    ProjectState,
    SymmetryMode,
    harmonic_pad_smoothing_radius_hu,
    pad_ring_radii_for_state,
    style_pad_reach_params,
    symmetric_point,
)

from .tools import EditorTool, Selection, SelectionKind
from .vmf_picking_3d import ray_world_from_canvas


PAD_GIZMO_KINDS = frozenset({
    SelectionKind.BASE,
    SelectionKind.BUILD_PLOT,
    SelectionKind.RESOURCE,
    SelectionKind.JUNCTION,
})

PAD_GIZMO_BOUNDS_HU: dict[SelectionKind, tuple[float, float]] = {
    SelectionKind.BASE: (512.0, 4096.0),
    SelectionKind.BUILD_PLOT: (256.0, 6144.0),
    SelectionKind.RESOURCE: (256.0, 2048.0),
    SelectionKind.JUNCTION: (128.0, 4096.0),
}

_CARDINAL_DIRS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0),
)


@dataclass(frozen=True)
class PadTarget3D:
    """Resolved pad center, concentric radii, display color, and resize limits in world HU."""

    selection: Selection
    center: Point2D
    flat_radius_hu: float
    smoothing_radius_hu: float
    rgb: tuple[float, float, float]
    min_hu: float
    max_hu: float


@dataclass
class PadResizeDrag3D:
    """Active 3D drag-handle resize gesture (live preview only; commits on mouse release)."""

    selection: Selection
    center: Point2D
    plane_z_hu: float
    original_radius_hu: float
    radius_hu: float
    min_hu: float
    max_hu: float
    handle_index: int = 0
    step_hu: float = 32.0


def _sample_z_array(field: HeightField, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    rows, cols = field.values.shape
    gx = np.clip((xs + field.world_width_hu / 2.0) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + field.world_height_hu / 2.0) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(np.int32), max(0, cols - 2))
    y0 = np.minimum(np.floor(gy).astype(np.int32), max(0, rows - 2))
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = gx - x0, gy - y0
    v = field.values
    top = v[y0, x0] * (1.0 - fx) + v[y0, x1] * fx
    bot = v[y1, x0] * (1.0 - fx) + v[y1, x1] * fx
    return top * (1.0 - fy) + bot * fy


def _sample_z_scalar(field: HeightField, x: float, y: float) -> float:
    return float(_sample_z_array(field, np.array([x], dtype=np.float64), np.array([y], dtype=np.float64))[0])


def append_solid_pad_ring(
    out: list[np.ndarray], field: HeightField, cx: float, cy: float, radius: float,
    thickness: float, z_offset: float, rgb: tuple[float, float, float],
    *, sides: int = 64, min_z_hu: float | None = None,
) -> None:
    """Append a terrain-hugging solid ring (exact 100% flat build-pad perimeter)."""

    if radius <= 1.0:
        return
    angles = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    r_in, r_out = max(8.0, float(radius) - float(thickness)), float(radius)
    xs_in, ys_in = cx + r_in * np.cos(angles), cy + r_in * np.sin(angles)
    xs_out, ys_out = cx + r_out * np.cos(angles), cy + r_out * np.sin(angles)
    base_in, base_out = _sample_z_array(field, xs_in, ys_in), _sample_z_array(field, xs_out, ys_out)
    if min_z_hu is not None:
        base_in = np.maximum(base_in, float(min_z_hu))
        base_out = np.maximum(base_out, float(min_z_hu))
    zs_in, zs_out = base_in + z_offset, base_out + z_offset
    r, g, b = rgb
    rows = []
    for i in range(sides):
        p00, p10 = (xs_in[i], ys_in[i], zs_in[i]), (xs_out[i], ys_out[i], zs_out[i])
        p11, p01 = (xs_out[i + 1], ys_out[i + 1], zs_out[i + 1]), (xs_in[i + 1], ys_in[i + 1], zs_in[i + 1])
        for tri in ((p00, p10, p11), (p00, p11, p01)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
    if rows:
        out.append(np.asarray(rows, dtype=np.float32))


def append_dashed_pad_ring(
    out: list[np.ndarray], field: HeightField, cx: float, cy: float, radius: float,
    thickness: float, z_offset: float, rgb: tuple[float, float, float],
    *, dash_count: int = 28, dash_duty: float = 0.56, subdivisions: int = 2, min_z_hu: float | None = None,
) -> None:
    """Append a terrain-hugging dashed ring (real harmonic smoothing run-out ``reach_scale``)."""

    if radius <= 1.0 or dash_count <= 0:
        return
    r_out = float(radius)
    r_in = max(8.0, r_out - float(thickness))
    step_angle = 2.0 * math.pi / float(dash_count)
    dash_arc = step_angle * max(0.15, min(0.85, float(dash_duty)))
    subs = max(1, int(subdivisions))
    r, g, b = rgb

    angles = np.asarray(
        [d * step_angle + dash_arc * (s / subs) for d in range(dash_count) for s in range(subs + 1)],
        dtype=np.float64,
    )
    xs_in, ys_in = cx + r_in * np.cos(angles), cy + r_in * np.sin(angles)
    xs_out, ys_out = cx + r_out * np.cos(angles), cy + r_out * np.sin(angles)
    base_in, base_out = _sample_z_array(field, xs_in, ys_in), _sample_z_array(field, xs_out, ys_out)
    if min_z_hu is not None:
        base_in = np.maximum(base_in, float(min_z_hu))
        base_out = np.maximum(base_out, float(min_z_hu))
    zs_in, zs_out = base_in + z_offset, base_out + z_offset

    stride = subs + 1
    rows = []
    for d in range(dash_count):
        base_idx = d * stride
        for s in range(subs):
            i0, i1 = base_idx + s, base_idx + s + 1
            p00, p10 = (xs_in[i0], ys_in[i0], zs_in[i0]), (xs_out[i0], ys_out[i0], zs_out[i0])
            p11, p01 = (xs_out[i1], ys_out[i1], zs_out[i1]), (xs_in[i1], ys_in[i1], zs_in[i1])
            for tri in ((p00, p10, p11), (p00, p11, p01)):
                for p in tri:
                    rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
    if rows:
        out.append(np.asarray(rows, dtype=np.float32))


def append_pad_double_rings(
    out: list[np.ndarray], field: HeightField, cx: float, cy: float,
    flat_radius_hu: float, smoothing_radius_hu: float, rgb: tuple[float, float, float],
    *, solid_thickness: float = 34.0, dashed_thickness: float = 24.0, z_offset: float = 14.0,
    z_scale: float = 1.0, min_z_hu: float | None = None, highlight: bool = False,
) -> None:
    """Append concentric double rings: inner solid 100% flat core + outer dashed smoothing run-out."""

    inv_z = 1.0 / max(1.0, float(z_scale))
    flat_r, smooth_r = float(flat_radius_hu), float(smoothing_radius_hu)
    if flat_r <= 1.0:
        return
    inner_rgb = (
        (min(1.0, rgb[0] * 0.65 + 0.35), min(1.0, rgb[1] * 0.65 + 0.35), min(1.0, rgb[2] * 0.65 + 0.35))
        if highlight else rgb
    )
    append_solid_pad_ring(
        out, field, cx, cy, flat_r, solid_thickness * (1.15 if highlight else 1.0), z_offset * inv_z,
        inner_rgb, sides=64 if flat_r >= 900.0 else 48, min_z_hu=min_z_hu,
    )
    if smooth_r > flat_r + 1.0:
        f = 0.86 if highlight else 0.72
        append_dashed_pad_ring(
            out, field, cx, cy, smooth_r, dashed_thickness, (z_offset - 2.0) * inv_z,
            (rgb[0] * f, rgb[1] * f, rgb[2] * f), dash_count=32 if smooth_r >= 2400.0 else 24, min_z_hu=min_z_hu,
        )


def _append_octahedron(
    out: list[np.ndarray], cx: float, cy: float, cz: float, radius_xy: float, half_h: float,
    rgb: tuple[float, float, float],
) -> None:
    top, bot = (cx, cy, cz + half_h), (cx, cy, cz - half_h)
    ring = ((cx + radius_xy, cy, cz), (cx, cy + radius_xy, cz), (cx - radius_xy, cy, cz), (cx, cy - radius_xy, cz))
    r, g, b = rgb
    rows = []
    for i in range(4):
        a, b_pt = ring[i], ring[(i + 1) % 4]
        for tri, nz in (((a, b_pt, top), 0.7), ((b_pt, a, bot), -0.7)):
            nx, ny = (a[0] + b_pt[0]) * 0.5 - cx, (a[1] + b_pt[1]) * 0.5 - cy
            inv = 1.0 / max(math.hypot(nx, ny, nz * radius_xy), 1e-6)
            for p in tri:
                rows.append((p[0], p[1], p[2], nx * inv, ny * inv, nz * radius_xy * inv, r, g, b))
    out.append(np.asarray(rows, dtype=np.float32))


def append_junction_beacon(
    out: list[np.ndarray], field: HeightField, cx: float, cy: float,
    rgb: tuple[float, float, float] = (0.72, 0.48, 0.92),
) -> None:
    """Append a compact 3D beacon diamond for a layout junction node."""

    _append_octahedron(out, cx, cy, _sample_z_scalar(field, cx, cy) + 110.0, 56.0, 96.0, rgb)


def pad_handle_positions_3d(
    field: HeightField, center: Point2D, flat_radius_hu: float,
    *, z_scale: float = 1.0, min_z_hu: float | None = None,
) -> tuple[tuple[float, float, float], ...]:
    """Return the 4 cardinal 3D rim drag-handle positions ``(x, y, z_unscaled)``."""

    inv_z = 1.0 / max(1.0, float(z_scale))
    r = max(32.0, float(flat_radius_hu))
    pts: list[tuple[float, float, float]] = []
    for ux, uy in _CARDINAL_DIRS:
        hx, hy = float(center.x) + ux * r, float(center.y) + uy * r
        hz = _sample_z_scalar(field, hx, hy)
        if min_z_hu is not None:
            hz = max(hz, float(min_z_hu))
        pts.append((hx, hy, hz + 56.0 * inv_z))
    return tuple(pts)


def append_pad_resize_handles_3d(
    out: list[np.ndarray], field: HeightField, center: Point2D, flat_radius_hu: float,
    *, hovered_index: int | None = None, active_index: int | None = None,
    z_scale: float = 1.0, min_z_hu: float | None = None,
) -> None:
    """Append 4 interactive 3D rim drag-handle knobs (+ outward radial chevrons) on the flat pad ring."""

    inv_z = 1.0 / max(1.0, float(z_scale))
    knob_r = max(48.0, min(92.0, float(flat_radius_hu) * 0.055))
    knob_h = knob_r * 1.15 * inv_z
    positions = pad_handle_positions_3d(field, center, flat_radius_hu, z_scale=z_scale, min_z_hu=min_z_hu)
    for idx, ((hx, hy, hz), (ux, uy)) in enumerate(zip(positions, _CARDINAL_DIRS)):
        is_active, is_hover = active_index == idx, hovered_index == idx
        rgb = (1.0, 0.94, 0.48) if is_active else (0.76, 1.0, 0.94) if is_hover else (0.42, 0.92, 0.84)
        scale = 1.25 if (is_active or is_hover) else 1.0
        _append_octahedron(out, hx, hy, hz, knob_r * scale, knob_h * scale, rgb)
        stem_len, stem_w = knob_r * 1.35, max(14.0, knob_r * 0.24)
        px, py = -uy * stem_w, ux * stem_w
        ax, ay = hx + ux * (knob_r * 0.7), hy + uy * (knob_r * 0.7)
        bx, by = hx + ux * (knob_r * 0.7 + stem_len), hy + uy * (knob_r * 0.7 + stem_len)
        az, bz = _sample_z_scalar(field, ax, ay), _sample_z_scalar(field, bx, by)
        if min_z_hu is not None:
            az, bz = max(az, float(min_z_hu)), max(bz, float(min_z_hu))
        az, bz = az + 34.0 * inv_z, bz + 34.0 * inv_z
        r, g, b = rgb
        out.append(np.asarray([
            (ax - px, ay - py, az, 0.0, 0.0, 1.0, r, g, b),
            (ax + px, ay + py, az, 0.0, 0.0, 1.0, r, g, b),
            (bx, by, bz, 0.0, 0.0, 1.0, r, g, b),
        ], dtype=np.float32))


def pad_rgb_for_selection(state: ProjectState, selection: Selection) -> tuple[float, float, float]:
    """Consistent 3D pad ring RGB palette shared across markers, selection, drag, and placement."""

    if selection.kind is SelectionKind.BASE:
        return (0.30, 0.64, 1.0) if selection.object_id == Faction.BE.value else (1.0, 0.38, 0.38)
    if selection.kind is SelectionKind.BUILD_PLOT:
        plot = next((p for p in state.build_plots if p.plot_id == selection.object_id), None)
        if plot is not None and plot.faction is Faction.BE:
            return (0.30, 0.64, 1.0)
        if plot is not None and plot.faction is Faction.NF:
            return (1.0, 0.40, 0.40)
        return (0.36, 0.78, 0.96)
    if selection.kind is SelectionKind.RESOURCE:
        res = next((r for r in state.resources if r.resource_id == selection.object_id), None)
        return (0.96, 0.76, 0.22) if (res is not None and float(res.value_multiplier) > 1.01) else (0.38, 0.84, 0.60)
    if selection.kind is SelectionKind.JUNCTION:
        return (0.72, 0.48, 0.92)
    return (0.42, 0.92, 0.84)


def resolve_pad_target(
    state: ProjectState, selection: Selection | None, *, flat_radius_override_hu: float | None = None,
) -> PadTarget3D | None:
    """Resolve one editable pad target (center, concentric radii, RGB, bounds) from ``state``."""

    if selection is None or selection.kind not in PAD_GIZMO_KINDS:
        return None
    center: Point2D | None = None
    if selection.kind is SelectionKind.BASE:
        base = state.be_base if selection.object_id == Faction.BE.value else state.nf_base if selection.object_id == Faction.NF.value else None
        center = Point2D(base.x, base.y) if base is not None else None
    elif selection.kind is SelectionKind.BUILD_PLOT:
        plot = next((p for p in state.build_plots if p.plot_id == selection.object_id), None)
        center = Point2D(plot.x, plot.y) if plot is not None else None
    elif selection.kind is SelectionKind.RESOURCE:
        res = next((r for r in state.resources if r.resource_id == selection.object_id), None)
        center = Point2D(res.x, res.y) if res is not None else None
    elif selection.kind is SelectionKind.JUNCTION:
        junc = next((j for j in state.junctions if j.junction_id == selection.object_id), None)
        center = Point2D(junc.x, junc.y) if junc is not None else None
    if center is None:
        return None
    radii: PadRingRadii | None = pad_ring_radii_for_state(
        state, selection.kind.value, selection.object_id, flat_radius_override_hu=flat_radius_override_hu,
    )
    if radii is None or radii.flat_radius_hu <= 0.0:
        return None
    min_hu, max_hu = PAD_GIZMO_BOUNDS_HU[selection.kind]
    return PadTarget3D(
        selection, center, radii.flat_radius_hu, radii.smoothing_radius_hu,
        pad_rgb_for_selection(state, selection), min_hu, max_hu,
    )


def pick_pad_handle_ray(
    origin: np.ndarray, direction: np.ndarray, field: HeightField, state: ProjectState,
    selection: Selection | None, *, z_scale: float = 1.0, min_z_hu: float | None = None,
    flat_radius_override_hu: float | None = None,
) -> tuple[int, PadTarget3D] | None:
    """Ray-sphere test against the 4 cardinal 3D rim drag handles of ``selection``."""

    target = resolve_pad_target(state, selection, flat_radius_override_hu=flat_radius_override_hu)
    if target is None:
        return None
    zs = max(0.05, float(z_scale))
    ro, rd = np.asarray(origin, dtype=np.float64), np.asarray(direction, dtype=np.float64)
    rd_norm = float(np.linalg.norm(rd))
    if rd_norm <= 1e-9:
        return None
    rd = rd / rd_norm

    positions = pad_handle_positions_3d(field, target.center, target.flat_radius_hu, z_scale=zs, min_z_hu=min_z_hu)
    best_idx: int | None = None
    best_t = math.inf
    for idx, (hx, hy, hz) in enumerate(positions):
        pt = np.array([hx, hy, hz * zs], dtype=np.float64)
        t = float((pt - ro) @ rd)
        if t <= 0.0:
            continue
        perp_dist = float(np.linalg.norm(pt - (ro + rd * t)))
        if perp_dist <= max(130.0, min(460.0, t * 0.024)) and t < best_t:
            best_t, best_idx = t, idx
    return (best_idx, target) if best_idx is not None else None


def intersect_horizontal_plane(origin: np.ndarray, direction: np.ndarray, plane_z_scaled: float) -> Point2D | None:
    """Intersect a 3D camera ray with horizontal plane ``z = plane_z_scaled``."""

    dz = float(direction[2])
    if abs(dz) < 1e-6:
        return None
    t = (float(plane_z_scaled) - float(origin[2])) / dz
    if t <= 0.0 or t > 300000.0:
        return None
    return Point2D(float(origin[0]) + float(direction[0]) * t, float(origin[1]) + float(direction[1]) * t)


class PadGizmoController3D:
    """Owns 3D pad-radius drag-handle state, live slider preview, viewport callbacks, and double-ring overlays."""

    def __init__(self) -> None:
        self.active_resize: PadResizeDrag3D | None = None
        self.preview_selection: Selection | None = None
        self.preview_radius_hu: float | None = None
        self.hovered_handle_index: int | None = None

    @property
    def is_dragging(self) -> bool:
        return self.active_resize is not None

    def active_preview_for(self, selection: Selection | None) -> float | None:
        if selection is None:
            return None
        if self.active_resize is not None and self.active_resize.selection == selection:
            return float(self.active_resize.radius_hu)
        if self.preview_selection == selection and self.preview_radius_hu is not None:
            return float(self.preview_radius_hu)
        return None

    def set_slider_preview(self, selection: Selection | None, radius_hu: float | None) -> bool:
        if selection is None or radius_hu is None or selection.kind not in PAD_GIZMO_KINDS:
            changed = self.preview_selection is not None or self.preview_radius_hu is not None
            self.preview_selection = None
            self.preview_radius_hu = None
            return changed
        self.preview_selection = selection
        self.preview_radius_hu = float(radius_hu)
        return True

    def cancel(self) -> bool:
        changed = self.active_resize is not None or self.preview_selection is not None or self.hovered_handle_index is not None
        self.active_resize = None
        self.preview_selection = None
        self.preview_radius_hu = None
        self.hovered_handle_index = None
        return changed

    def update_hover(
        self, origin: np.ndarray, direction: np.ndarray, field: HeightField, state: ProjectState,
        selection: Selection | None, *, z_scale: float = 1.0, min_z_hu: float | None = None,
    ) -> tuple[bool, bool]:
        hit = pick_pad_handle_ray(
            origin, direction, field, state, selection,
            z_scale=z_scale, min_z_hu=min_z_hu, flat_radius_override_hu=self.active_preview_for(selection),
        )
        new_idx = hit[0] if hit is not None else None
        changed = new_idx != self.hovered_handle_index
        self.hovered_handle_index = new_idx
        return changed, new_idx is not None

    def begin_drag(
        self, origin: np.ndarray, direction: np.ndarray, field: HeightField, state: ProjectState,
        selection: Selection | None, *, z_scale: float = 1.0, min_z_hu: float | None = None,
    ) -> bool:
        hit = pick_pad_handle_ray(
            origin, direction, field, state, selection,
            z_scale=z_scale, min_z_hu=min_z_hu, flat_radius_override_hu=self.active_preview_for(selection),
        )
        if hit is None:
            return False
        handle_idx, target = hit
        gz = _sample_z_scalar(field, target.center.x, target.center.y)
        if min_z_hu is not None:
            gz = max(gz, float(min_z_hu))
        self.active_resize = PadResizeDrag3D(
            target.selection, target.center, gz, target.flat_radius_hu, target.flat_radius_hu,
            target.min_hu, target.max_hu, handle_index=handle_idx,
        )
        self.hovered_handle_index = handle_idx
        return True

    def update_drag(self, origin: np.ndarray, direction: np.ndarray, *, z_scale: float = 1.0) -> float | None:
        drag = self.active_resize
        if drag is None:
            return None
        hit = intersect_horizontal_plane(origin, direction, drag.plane_z_hu * max(0.05, float(z_scale)))
        if hit is None:
            return None
        raw_r = math.hypot(hit.x - drag.center.x, hit.y - drag.center.y)
        drag.radius_hu = max(drag.min_hu, min(drag.max_hu, float(round(raw_r / drag.step_hu) * drag.step_hu)))
        return drag.radius_hu

    def finish_drag(self) -> tuple[Selection, float, float] | None:
        drag = self.active_resize
        if drag is None:
            return None
        self.active_resize = None
        self.hovered_handle_index = None
        return drag.selection, float(drag.original_radius_hu), float(drag.radius_hu)

    @staticmethod
    def _ray_from_viewport(vp, pos) -> tuple[np.ndarray, np.ndarray] | None:
        ray = ray_world_from_canvas(vp.canvas, pos, unscale_z=False, require_sized=True)
        if ray is None:
            return None
        return np.asarray(ray[0], dtype=np.float64), np.asarray(ray[1], dtype=np.float64)

    def try_begin_viewport_drag(self, vp, pos) -> bool:
        if vp._terrain is None or vp.selection is None or vp.selection.kind not in PAD_GIZMO_KINDS:
            return False
        ray = self._ray_from_viewport(vp, pos)
        if ray is None:
            return False
        if self.begin_drag(
            ray[0], ray[1], vp._terrain.heightfield, vp.controller.draft_state, vp.selection,
            z_scale=vp.canvas.z_scale, min_z_hu=vp._terrain.water_level_hu,
        ):
            vp._refresh_tool_overlay()
            return True
        return False

    def update_viewport_hover(self, vp, pos) -> bool:
        if vp._terrain is None or vp.selection is None or vp.selection.kind not in PAD_GIZMO_KINDS:
            if self.hovered_handle_index is not None:
                self.hovered_handle_index = None
                vp._refresh_tool_overlay()
            return False
        ray = self._ray_from_viewport(vp, pos)
        if ray is None:
            return False
        changed, over = self.update_hover(
            ray[0], ray[1], vp._terrain.heightfield, vp.controller.draft_state, vp.selection,
            z_scale=vp.canvas.z_scale, min_z_hu=vp._terrain.water_level_hu,
        )
        if changed:
            vp._refresh_tool_overlay()
        return over

    def update_viewport_drag(self, vp, pos) -> None:
        ray = self._ray_from_viewport(vp, pos)
        if ray is None:
            return
        new_r = self.update_drag(ray[0], ray[1], z_scale=vp.canvas.z_scale)
        if new_r is not None and self.active_resize is not None:
            vp.tool_options_bar.selection_bar.preview_pad_radius(self.active_resize.selection.kind, new_r)
            vp._refresh_tool_overlay()

    def finish_viewport_drag(self, vp) -> None:
        res = self.finish_drag()
        if res is None:
            return
        sel, orig_r, new_r = res
        if abs(new_r - orig_r) > 1e-3:
            if vp._try_result(
                lambda: self.commit_pad_radius(
                    vp.controller, sel, radius_hu=new_r, symmetry_mode=vp.symmetry_mode
                )
            ):
                vp._emit_status(f"Resized {sel.object_id} flat pad radius to {new_r:.0f} HU. Ctrl+Z undoes.")
                vp.layout_edited.emit()
        vp._sync_prop_options()
        vp._refresh_tool_overlay()

    def handle_slider_preview(self, vp, kind: SelectionKind, radius_hu: float) -> None:
        if vp.selection is None or vp.selection.kind is not kind:
            return
        self.set_slider_preview(vp.selection, radius_hu)
        vp._refresh_tool_overlay()

    def handle_slider_commit(self, vp, kind: SelectionKind, radius_hu: float) -> None:
        self.set_slider_preview(None, None)
        if vp.selection is None or vp.selection.kind is not kind:
            return
        sel = vp.selection
        if vp._try_result(
            lambda: self.commit_pad_radius(
                vp.controller, sel, radius_hu=float(radius_hu), symmetry_mode=vp.symmetry_mode
            )
        ):
            vp._emit_status(f"Set {sel.object_id} flat pad radius to {radius_hu:.0f} HU. Ctrl+Z undoes.")
            vp.layout_edited.emit()
        vp._sync_prop_options()
        vp._refresh_tool_overlay()

    def handle_slider_reset(self, vp, kind: SelectionKind) -> None:
        self.set_slider_preview(None, None)
        if vp.selection is None or vp.selection.kind is not kind:
            return
        sel = vp.selection
        if vp._try_result(
            lambda: self.commit_pad_radius(
                vp.controller, sel, clear_radius=True, symmetry_mode=vp.symmetry_mode
            )
        ):
            vp.layout_edited.emit()
        vp._sync_prop_options()
        vp._refresh_tool_overlay()

    @staticmethod
    def commit_pad_radius(
        controller, selection: Selection, *, radius_hu: float | None = None,
        clear_radius: bool = False, symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> bool:
        """Commit one pad radius change (or Auto reset) to ``controller`` in a single Undo step."""

        if selection.kind is SelectionKind.BASE:
            base = controller.base(selection.object_id)
            if base is None:
                return False
            if clear_radius:
                if base.radius_hu is None:
                    return False
                controller.update_base(base.faction, clear_radius=True, symmetry_mode=symmetry_mode)
                return True
            if radius_hu is None or (base.radius_hu is not None and abs(float(base.radius_hu) - float(radius_hu)) < 1e-6):
                return False
            controller.update_base(base.faction, radius_hu=float(radius_hu), symmetry_mode=symmetry_mode)
            return True
        if selection.kind is SelectionKind.BUILD_PLOT:
            if clear_radius or radius_hu is None:
                return False
            try:
                plot = controller.build_plot(selection.object_id)
            except StopIteration:
                return False
            if abs(float(plot.radius_hu) - float(radius_hu)) < 1e-6:
                return False
            controller.update_build_plot(plot.plot_id, radius_hu=float(radius_hu), symmetry_mode=symmetry_mode)
            return True
        if selection.kind is SelectionKind.RESOURCE:
            try:
                res = controller.resource(selection.object_id)
            except StopIteration:
                return False
            if clear_radius:
                if res.radius_hu is None:
                    return False
                controller.update_resource(
                    res.resource_id, clear_radius=True, keep_barracks_spot=True, symmetry_mode=symmetry_mode,
                )
                return True
            if radius_hu is None or (res.radius_hu is not None and abs(float(res.radius_hu) - float(radius_hu)) < 1e-6):
                return False
            controller.update_resource(
                res.resource_id, radius_hu=float(radius_hu), keep_barracks_spot=True, symmetry_mode=symmetry_mode,
            )
            return True
        if selection.kind is SelectionKind.JUNCTION:
            try:
                junc = controller.junction(selection.object_id)
            except StopIteration:
                return False
            if clear_radius:
                if junc.radius is None:
                    return False
                controller.update_junction(junc.junction_id, clear_radius=True, symmetry_mode=symmetry_mode)
                return True
            if radius_hu is None or (junc.radius is not None and abs(float(junc.radius) - float(radius_hu)) < 1e-6):
                return False
            controller.update_junction(junc.junction_id, radius=float(radius_hu), symmetry_mode=symmetry_mode)
            return True
        return False

    def build_selection_or_resize_vertices(
        self, field: HeightField, state: ProjectState, selection: Selection | None, controller,
        *, symmetry_mode: SymmetryMode = SymmetryMode.OFF, z_scale: float = 1.0, min_z_hu: float | None = None,
    ) -> tuple[np.ndarray, str | None]:
        """Build highlighted 3D concentric double rings + cardinal resize handles for ``selection``."""

        active_sel = (
            self.active_resize.selection if self.active_resize is not None
            else (self.preview_selection if self.preview_selection is not None else selection)
        )
        if active_sel is None or active_sel.kind not in PAD_GIZMO_KINDS:
            return np.zeros((0, 9), dtype=np.float32), None
        override_r = self.active_preview_for(active_sel)
        target = resolve_pad_target(state, active_sel, flat_radius_override_hu=override_r)
        if target is None:
            return np.zeros((0, 9), dtype=np.float32), None

        chunks: list[np.ndarray] = []
        append_pad_double_rings(
            chunks, field, target.center.x, target.center.y, target.flat_radius_hu, target.smoothing_radius_hu,
            target.rgb, solid_thickness=40.0, dashed_thickness=28.0, z_offset=24.0,
            z_scale=z_scale, min_z_hu=min_z_hu, highlight=True,
        )
        append_pad_resize_handles_3d(
            chunks, field, target.center, target.flat_radius_hu,
            hovered_index=self.hovered_handle_index,
            active_index=self.active_resize.handle_index if self.active_resize is not None else None,
            z_scale=z_scale, min_z_hu=min_z_hu,
        )
        if override_r is not None and symmetry_mode is not SymmetryMode.OFF and controller is not None:
            for pid in controller._symmetric_partner_ids(active_sel, symmetry_mode):
                partner = resolve_pad_target(state, Selection(active_sel.kind, pid), flat_radius_override_hu=override_r)
                if partner is None:
                    continue
                dim = (partner.rgb[0] * 0.78, partner.rgb[1] * 0.78, partner.rgb[2] * 0.78)
                append_pad_double_rings(
                    chunks, field, partner.center.x, partner.center.y, partner.flat_radius_hu,
                    partner.smoothing_radius_hu, dim, solid_thickness=32.0, dashed_thickness=22.0,
                    z_offset=22.0, z_scale=z_scale, min_z_hu=min_z_hu, highlight=False,
                )
        hint: str | None = None
        if self.active_resize is not None:
            smooth_part = f" · Smooth {target.smoothing_radius_hu:.0f} HU" if target.smoothing_radius_hu > target.flat_radius_hu + 1.0 else ""
            hint = f"<b>Resize {active_sel.object_id}:</b> Flat {target.flat_radius_hu:.0f} HU{smooth_part} · Release to rebuild terrain"
        verts = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32) if chunks else np.zeros((0, 9), dtype=np.float32)
        return verts, hint

    @staticmethod
    def build_pad_move_or_place_vertices(
        field: HeightField, state: ProjectState, *, center: Point2D, kind: SelectionKind,
        object_id: str | None = None, flat_radius_hu: float | None = None,
        rgb: tuple[float, float, float] | None = None, symmetry_mode: SymmetryMode = SymmetryMode.OFF,
        z_scale: float = 1.0, min_z_hu: float | None = None,
    ) -> np.ndarray:
        """Build 3D concentric double rings for dragging or placing a Base, Plot, Resource, or Junction."""

        if object_id is not None:
            target = resolve_pad_target(state, Selection(kind, object_id), flat_radius_override_hu=flat_radius_hu)
            if target is not None:
                flat_r, smooth_r, color = target.flat_radius_hu, target.smoothing_radius_hu, (rgb or target.rgb)
            else:
                flat_r = float(flat_radius_hu or 512.0)
                rs, os_ = style_pad_reach_params(state.terrain_settings.style, isolated_auto=False)
                smooth_r, color = harmonic_pad_smoothing_radius_hu(flat_r, reach_scale=rs, outward_scale=os_), (rgb or (0.42, 0.92, 0.84))
        else:
            flat_r = float(flat_radius_hu or 512.0)
            rs, os_ = style_pad_reach_params(state.terrain_settings.style, isolated_auto=(kind is SelectionKind.BASE and not state.routes))
            smooth_r, color = harmonic_pad_smoothing_radius_hu(flat_r, reach_scale=rs, outward_scale=os_), (rgb or (0.42, 0.92, 0.84))

        chunks: list[np.ndarray] = []
        append_pad_double_rings(
            chunks, field, center.x, center.y, flat_r, smooth_r, color,
            solid_thickness=36.0, dashed_thickness=24.0, z_offset=24.0,
            z_scale=z_scale, min_z_hu=min_z_hu, highlight=True,
        )
        if object_id is None and kind in (SelectionKind.BUILD_PLOT, SelectionKind.RESOURCE) and symmetry_mode is not SymmetryMode.OFF:
            mirror = symmetric_point(center, symmetry_mode)
            if mirror is not None:
                dim = (color[0] * 0.72, color[1] * 0.72, color[2] * 0.72)
                append_pad_double_rings(
                    chunks, field, mirror.x, mirror.y, flat_r, smooth_r, dim,
                    solid_thickness=30.0, dashed_thickness=20.0, z_offset=22.0,
                    z_scale=z_scale, min_z_hu=min_z_hu, highlight=False,
                )
        return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32) if chunks else np.zeros((0, 9), dtype=np.float32)


def tool_pad_preview_spec(
    state: ProjectState, tool: EditorTool, plot_radius_hu: float,
) -> tuple[SelectionKind, float, tuple[float, float, float]] | None:
    """Return ``(kind, flat_radius_hu, rgb)`` for 3D placement hover of pad-creating tools."""

    settings = state.terrain_settings
    if tool is EditorTool.BUILD_PLOT:
        return SelectionKind.BUILD_PLOT, float(plot_radius_hu), (0.38, 0.80, 0.98)
    if tool is EditorTool.RESOURCE:
        return SelectionKind.RESOURCE, float(settings.resource_pad_radius_hu or 512.0), (0.39, 0.86, 0.60)
    if tool in (EditorTool.BE_BASE, EditorTool.NF_BASE):
        rgb = (0.30, 0.64, 1.0) if tool is EditorTool.BE_BASE else (1.0, 0.38, 0.38)
        return SelectionKind.BASE, float(settings.base_pad_radius_hu or 2048.0), rgb
    return None


__all__ = [
    "PAD_GIZMO_BOUNDS_HU", "PAD_GIZMO_KINDS", "PadGizmoController3D", "PadResizeDrag3D", "PadTarget3D",
    "append_dashed_pad_ring", "append_junction_beacon", "append_pad_double_rings",
    "append_pad_resize_handles_3d", "append_solid_pad_ring", "intersect_horizontal_plane",
    "pad_handle_positions_3d", "pad_rgb_for_selection", "pick_pad_handle_ray",
    "resolve_pad_target", "tool_pad_preview_spec",
]
