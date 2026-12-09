"""2D VMF Map-Zone/Route direct handle editing and VMF sculpt/paint 2D gesture helpers (VMF 3b/3c).

Extracted out of ``ui/map_editor.py`` to keep ``MapEditor`` strictly non-growing while adding:
- Direct 2D selection, corner/waypoint dragging, edge/midpoint insertion, and Alt+click vertex
  deletion for existing ``VmfBlockVolume`` zones and ``VmfOverlayRoute`` corridors.
- Full 2D VMF sculpt & ``TEXTURE_PAINT`` preview/gesture support (including Grade Ramp A->B
  ribbon with live tank-grade badge, Cliff escarpment line, Roughen, and Blend-Alpha paint).

Strictly free of ``source.*`` and ``tools.*`` imports (< 1,000 lines).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF

from core import (
    Point2D,
    RAMP_DECK_WIDTH_FRACTION,
    SculptFalloff,
    TexturePaintMode,
    map_zone_spec,
)
from core.scene import (
    hit_test_block_volume_2d,
    hit_test_block_volume_edge_2d,
    hit_test_block_volume_vertex_2d,
    hit_test_overlay_route_2d,
    hit_test_overlay_route_segment_2d,
    hit_test_overlay_route_waypoint_2d,
    measure_vmf_ramp_metrics,
    volume_polygon_xy,
)

from .prop_brush_tool import ramp_grade_hex, ramp_grade_label
from .tools import EditorTool
from .vmf_selection_2d import handle_vmf_select_press_2d

_HANDLE_HIT_PX = 12.0


def vmf_paint_mode_from_bar(bar: Any) -> str:
    """Map the active ``TexturePaintMode`` on *bar* to a VMF displacement alpha brush mode."""
    pm = bar.texture_paint_mode
    if pm is TexturePaintMode.GRASS_FLOOR:
        return "alpha_lower"
    if pm is TexturePaintMode.ERASE_PAINT:
        return "alpha_reset"
    return "alpha_raise"


def vmf_sculpt_color(mode: str) -> QColor:
    """Consistent 2D brush color for all 8 VMF sculpt kinds + 3 blend-alpha paint modes."""
    return {
        "raise": QColor("#f0a04b"),
        "lower": QColor("#ff6b6b"),
        "flatten": QColor("#5ec7f5"),
        "smooth": QColor("#8fe37a"),
        "plateau": QColor("#b892ff"),
        "ramp": QColor("#45d483"),
        "roughen": QColor("#e8b86d"),
        "cliff": QColor("#d97757"),
        "alpha_raise": QColor("#c58cff"),
        "alpha_lower": QColor("#6cebd6"),
        "alpha_reset": QColor("#9aa5b1"),
    }.get(str(mode).lower(), QColor("#f0a04b"))


def vmf_paint_hover_hint(bar: Any) -> tuple[str, QColor]:
    mode = vmf_paint_mode_from_bar(bar)
    labels = {
        "alpha_raise": "Drag: Paint blend alpha + (Layer 2)",
        "alpha_lower": "Drag: Paint blend alpha − (Layer 1)",
        "alpha_reset": "Drag: Restore original base blend alpha",
    }
    return labels.get(mode, "Drag: Paint VMF blend alpha"), vmf_sculpt_color(mode)


def vmf_sculpt_hover_hint(bar: Any) -> tuple[str, QColor]:
    mode = bar.vmf_sculpt_mode
    strength = bar.vmf_sculpt_strength
    labels = {
        "raise": f"Drag: Raise displacement (+{strength:.0f})",
        "lower": f"Drag: Lower displacement (-{strength:.0f})",
        "flatten": "Drag: Flatten displacement to start height",
        "smooth": "Drag: Smooth displacement",
        "plateau": "Drag: Build flat-topped plateau",
        "ramp": "Drag A → B: Grade tank-drivable ramp (Green ≤20°, Yellow 20–28°, Red >28°)",
        "roughen": f"Drag: Roughen micro-relief (±{strength:.0f})",
        "cliff": "Drag directed line: Carve cliff escarpment (left raised, right floor)",
        "alpha_raise": "Drag: Paint blend texture 2 (+)",
        "alpha_lower": "Drag: Paint blend texture 1 (−)",
        "alpha_reset": "Drag: Restore original base blend alpha",
    }
    return labels.get(mode, f"Drag: Sculpt ({mode})"), vmf_sculpt_color(mode)


@dataclass
class _VmfHandleDrag:
    kind: str  # "zone_vertex" | "route_waypoint"
    item_id: str
    index: int
    current_xy: tuple[float, float]


class VmfOverlayEdit2DController:
    """Lightweight 2D selection & handle-drag state for VMF Map-Zones and Overlay Routes."""

    def __init__(self) -> None:
        self.selected_zone_id: str | None = None
        self.selected_route_id: str | None = None
        self.drag: _VmfHandleDrag | None = None
        self.hover_vertex_index: int | None = None
        self.hover_edge_index: int | None = None
        self.hover_route_wp_index: int | None = None
        self.hover_route_mid_index: int | None = None

    @property
    def is_dragging(self) -> bool:
        return self.drag is not None

    def reset(self) -> None:
        self.selected_zone_id = None
        self.selected_route_id = None
        self.drag = None
        self._clear_hover()

    def _clear_hover(self) -> None:
        self.hover_vertex_index = None
        self.hover_edge_index = None
        self.hover_route_wp_index = None
        self.hover_route_mid_index = None

    def set_selected_zone(self, zone_id: str | None) -> None:
        self.selected_zone_id = zone_id
        if zone_id is not None:
            self.selected_route_id = None
        self.drag = None

    def set_selected_route(self, route_id: str | None) -> None:
        self.selected_route_id = route_id
        if route_id is not None:
            self.selected_zone_id = None
        self.drag = None

    def _world_radius_for_px(self, editor: Any, px: float = _HANDLE_HIT_PX) -> float:
        scale = max(1e-6, float(editor.transform.scale_px_per_hu))
        return max(32.0, float(px) / scale)

    def handle_select_press(self, editor: Any, screen: Any, world: Point2D, *, shift: bool, alt: bool) -> bool:
        """Handle Left-Press in 2D VMF SELECT mode across handles, entities, routes, and zones."""
        backend = editor._scene_backend
        if backend is None:
            return False
        ov = getattr(backend, "overlay", None)
        if ov is None:
            handle_vmf_select_press_2d(editor, screen, shift=shift)
            return True

        hit_r = self._world_radius_for_px(editor, _HANDLE_HIT_PX)

        # 1) Selected zone corner / edge-midpoint handles
        if self.selected_zone_id:
            vol = next((v for v in ov.block_volumes() if v.volume_id == self.selected_zone_id), None)
            if vol is not None:
                v_idx = hit_test_block_volume_vertex_2d(vol, world.x, world.y, radius_hu=hit_r)
                if v_idx is not None:
                    if alt:
                        editor.vmf_zone_vertex_delete_requested.emit(vol.volume_id, int(v_idx))
                    else:
                        pts = volume_polygon_xy(vol)
                        self.drag = _VmfHandleDrag("zone_vertex", vol.volume_id, int(v_idx), pts[v_idx])
                    editor.update()
                    return True
                e_hit = hit_test_block_volume_edge_2d(vol, world.x, world.y, radius_hu=hit_r * 0.85)
                if e_hit is not None:
                    e_idx, proj = e_hit
                    editor.vmf_zone_vertex_insert_requested.emit(vol.volume_id, int(e_idx), float(proj[0]), float(proj[1]))
                    editor.update()
                    return True

        # 2) Selected route waypoint / segment-midpoint handles
        if self.selected_route_id:
            rt = next((r for r in ov.routes if r.route_id == self.selected_route_id), None)
            if rt is not None:
                wp_idx = hit_test_overlay_route_waypoint_2d(rt, world.x, world.y, radius_hu=hit_r)
                if wp_idx is not None:
                    if alt:
                        editor.vmf_route_waypoint_delete_requested.emit(rt.route_id, int(wp_idx))
                    else:
                        self.drag = _VmfHandleDrag("route_waypoint", rt.route_id, int(wp_idx), rt.points[wp_idx])
                    editor.update()
                    return True
                s_hit = hit_test_overlay_route_segment_2d(rt, world.x, world.y, radius_hu=hit_r * 0.85)
                if s_hit is not None:
                    s_idx, proj = s_hit
                    editor.vmf_route_waypoint_insert_requested.emit(rt.route_id, int(s_idx), float(proj[0]), float(proj[1]))
                    editor.update()
                    return True

        # 3) Entity pick takes priority over clicking inside a broad zone/route
        oid = editor._pick_vmf_object_2d(screen)
        if oid is not None:
            if self.selected_zone_id is not None:
                self.selected_zone_id = None
                editor.vmf_zone_selected.emit(None)
            if self.selected_route_id is not None:
                self.selected_route_id = None
                editor.vmf_route_selected.emit(None)
            handle_vmf_select_press_2d(editor, screen, shift=shift)
            return True

        # 4) Route corridor pick
        if ov.routes:
            rt_hit = hit_test_overlay_route_2d(ov.routes, world.x, world.y, tolerance_hu=hit_r)
            if rt_hit is not None:
                self.set_selected_route(rt_hit.route_id)
                editor.vmf_object_selected.emit(None)
                editor.vmf_route_selected.emit(rt_hit.route_id)
                editor.update()
                return True

        # 5) Map-Zone footprint pick
        vols = ov.block_volumes()
        if vols:
            z_hit = hit_test_block_volume_2d(vols, world.x, world.y, margin_hu=0.0)
            if z_hit is not None:
                self.set_selected_zone(z_hit.volume_id)
                editor.vmf_object_selected.emit(None)
                editor.vmf_zone_selected.emit(z_hit.volume_id)
                editor.update()
                return True

        # 6) Empty click -> clear zone/route selection and fall through to marquee/deselect
        if not shift:
            if self.selected_zone_id is not None:
                self.selected_zone_id = None
                editor.vmf_zone_selected.emit(None)
            if self.selected_route_id is not None:
                self.selected_route_id = None
                editor.vmf_route_selected.emit(None)
        handle_vmf_select_press_2d(editor, screen, shift=shift)
        return True

    def handle_move(self, editor: Any, world: Point2D) -> bool:
        """Update active vertex/waypoint drag or hover state. Returns True if event consumed."""
        if self.drag is not None:
            clamped = editor._snap_world(world)
            self.drag.current_xy = (float(clamped.x), float(clamped.y))
            editor.update()
            return True

        self._clear_hover()
        backend = editor._scene_backend
        ov = getattr(backend, "overlay", None) if backend is not None else None
        if ov is None or editor.current_tool is not EditorTool.SELECT:
            return False
        hit_r = self._world_radius_for_px(editor, _HANDLE_HIT_PX)
        if self.selected_zone_id:
            vol = next((v for v in ov.block_volumes() if v.volume_id == self.selected_zone_id), None)
            if vol is not None:
                self.hover_vertex_index = hit_test_block_volume_vertex_2d(vol, world.x, world.y, radius_hu=hit_r)
                if self.hover_vertex_index is None:
                    eh = hit_test_block_volume_edge_2d(vol, world.x, world.y, radius_hu=hit_r * 0.85)
                    self.hover_edge_index = eh[0] if eh is not None else None
        if self.selected_route_id:
            rt = next((r for r in ov.routes if r.route_id == self.selected_route_id), None)
            if rt is not None:
                self.hover_route_wp_index = hit_test_overlay_route_waypoint_2d(rt, world.x, world.y, radius_hu=hit_r)
                if self.hover_route_wp_index is None:
                    sh = hit_test_overlay_route_segment_2d(rt, world.x, world.y, radius_hu=hit_r * 0.85)
                    self.hover_route_mid_index = sh[0] if sh is not None else None
        return False

    def handle_release(self, editor: Any) -> bool:
        """Commit active vertex/waypoint drag in 1 Undo step. Returns True if a drag finished."""
        drag = self.drag
        if drag is None:
            return False
        self.drag = None
        x, y = drag.current_xy
        if drag.kind == "zone_vertex":
            editor.vmf_zone_vertex_moved.emit(drag.item_id, int(drag.index), float(x), float(y))
        elif drag.kind == "route_waypoint":
            editor.vmf_route_waypoint_moved.emit(drag.item_id, int(drag.index), float(x), float(y))
        editor.update()
        return True

    def cancel_drag(self) -> bool:
        if self.drag is None:
            return False
        self.drag = None
        return True

    def draw_overlays(
        self,
        painter: QPainter,
        transform: Any,
        backend: Any,
        *,
        show_routes: bool,
    ) -> None:
        """Draw VMF overlay routes, selected route/zone handles, and live drag ghosts in 2D."""
        ov = getattr(backend, "overlay", None)
        if ov is None:
            return
        scale = float(transform.scale_px_per_hu)

        # 1) Selected Map-Zone outline, draggable corner handles & edge midpoint insert dots
        if self.selected_zone_id:
            vol = next((v for v in ov.block_volumes() if v.volume_id == self.selected_zone_id), None)
            if vol is not None:
                pts = list(volume_polygon_xy(vol))
                if self.drag is not None and self.drag.kind == "zone_vertex" and self.drag.item_id == vol.volume_id:
                    if 0 <= self.drag.index < len(pts):
                        pts[self.drag.index] = self.drag.current_xy
                spec = map_zone_spec(vol.resolved_zone_kind)
                qpoly = QPolygonF(
                    [QPointF(transform.world_to_screen(Point2D(px, py)).x, transform.world_to_screen(Point2D(px, py)).y) for px, py in pts]
                )
                painter.setPen(QPen(QColor("#ffffff"), 2.8))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPolygon(qpoly)
                painter.setPen(QPen(QColor(spec.color_hex), 1.5, Qt.PenStyle.DashLine))
                painter.drawPolygon(qpoly)

                n = len(pts)
                for idx in range(n):
                    ax, ay = pts[idx]
                    bx, by = pts[(idx + 1) % n]
                    mid_sc = transform.world_to_screen(Point2D(0.5 * (ax + bx), 0.5 * (ay + by)))
                    is_eh = self.hover_edge_index == idx
                    painter.setPen(QPen(QColor("#11191e"), 1.2))
                    painter.setBrush(QBrush(QColor("#ffe84a" if is_eh else "#9adcf8")))
                    painter.drawEllipse(QPointF(mid_sc.x, mid_sc.y), 4.5 if is_eh else 3.2, 4.5 if is_eh else 3.2)

                for idx, (vx, vy) in enumerate(pts):
                    sc = transform.world_to_screen(Point2D(vx, vy))
                    is_hov = self.hover_vertex_index == idx or (
                        self.drag is not None and self.drag.kind == "zone_vertex" and self.drag.index == idx
                    )
                    r = 6.2 if is_hov else 5.0
                    painter.setPen(QPen(QColor("#11191e"), 1.6))
                    painter.setBrush(QBrush(QColor("#ffe84a" if is_hov else "#ffffff")))
                    painter.drawRect(int(round(sc.x - r)), int(round(sc.y - r)), int(round(2 * r)), int(round(2 * r)))

        # 2) Overlay routes + selected route highlight & draggable waypoint handles
        ov_routes = getattr(ov, "routes", ())
        if ov_routes and (show_routes or self.selected_route_id is not None):
            for route in ov_routes:
                pts = list(route.points)
                if len(pts) < 2:
                    continue
                is_sel = route.route_id == self.selected_route_id
                if is_sel and self.drag is not None and self.drag.kind == "route_waypoint" and self.drag.item_id == route.route_id:
                    if 0 <= self.drag.index < len(pts):
                        pts[self.drag.index] = self.drag.current_xy
                sc_pts = [
                    QPointF(transform.world_to_screen(Point2D(px, py)).x, transform.world_to_screen(Point2D(px, py)).y)
                    for px, py in pts
                ]
                band_w = max(4.0, float(route.width_hu) * scale)
                band_col = QColor(255, 224, 110, 96) if is_sel else QColor(240, 160, 75, 72)
                painter.setPen(
                    QPen(band_col, band_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                )
                painter.drawPolyline(QPolygonF(sc_pts))
                line_col = QColor("#ffe84a") if is_sel else QColor("#f0a04b")
                painter.setPen(
                    QPen(line_col, 3.0 if is_sel else 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                )
                painter.drawPolyline(QPolygonF(sc_pts))

                if is_sel:
                    for idx in range(len(pts) - 1):
                        mx = 0.5 * (pts[idx][0] + pts[idx + 1][0])
                        my = 0.5 * (pts[idx][1] + pts[idx + 1][1])
                        msc = transform.world_to_screen(Point2D(mx, my))
                        is_mh = self.hover_route_mid_index == idx
                        painter.setPen(QPen(QColor("#11191e"), 1.2))
                        painter.setBrush(QBrush(QColor("#ffe84a" if is_mh else "#7dd3fc")))
                        painter.drawEllipse(QPointF(msc.x, msc.y), 4.5 if is_mh else 3.2, 4.5 if is_mh else 3.2)

                for idx, pt_s in enumerate(sc_pts):
                    is_hov = is_sel and (
                        self.hover_route_wp_index == idx
                        or (self.drag is not None and self.drag.kind == "route_waypoint" and self.drag.index == idx)
                    )
                    r = 6.2 if is_hov else (5.0 if is_sel else 3.5)
                    painter.setBrush(QBrush(QColor("#ffe84a" if is_hov else ("#ffffff" if is_sel else "#fff2d6"))))
                    painter.setPen(QPen(QColor("#1e2024"), 1.4 if is_sel else 1.0))
                    painter.drawEllipse(pt_s, r, r)


# ---------------------------------------------------------------------------
# 2D VMF Sculpt & Texture Paint Gesture + Preview Helpers
# ---------------------------------------------------------------------------


def start_vmf_sculpt_or_paint_2d(editor: Any, world: Point2D) -> bool:
    """Begin a 2D VMF displacement sculpt or blend-alpha paint stroke."""
    backend = editor._scene_backend
    if backend is None or not backend.capabilities.supports_displacement_deltas:
        return False
    clamped = editor._limit_world(world)
    bar = editor.tool_options_bar
    if editor.current_tool is EditorTool.TEXTURE_PAINT:
        editor._vmf_sculpt_mode = vmf_paint_mode_from_bar(bar)
        editor._vmf_sculpt_target_z = None
        editor._vmf_sculpt_points = [(float(clamped.x), float(clamped.y))]
        editor.update()
        return True
    mode = bar.vmf_sculpt_mode
    hit = backend.surface.sample_ground(float(clamped.x), float(clamped.y))
    editor._vmf_sculpt_mode = mode
    if mode == "plateau":
        base_z = float(hit.z) if hit is not None else 0.0
        editor._vmf_sculpt_target_z = base_z + max(48.0, float(bar.vmf_sculpt_strength) * 1.5)
    elif mode == "flatten" and hit is not None:
        editor._vmf_sculpt_target_z = float(hit.z)
    else:
        editor._vmf_sculpt_target_z = None
    editor._vmf_sculpt_points = [(float(clamped.x), float(clamped.y))]
    editor.update()
    return True


def update_vmf_sculpt_or_paint_2d(editor: Any, world: Point2D) -> bool:
    if editor._vmf_sculpt_points is None:
        return False
    clamped = editor._limit_world(world)
    pt = (float(clamped.x), float(clamped.y))
    if editor._vmf_sculpt_mode == "ramp":
        if len(editor._vmf_sculpt_points) == 1:
            editor._vmf_sculpt_points.append(pt)
        else:
            editor._vmf_sculpt_points[1] = pt
    else:
        editor._vmf_sculpt_points.append(pt)
    editor.update()
    return True


def commit_vmf_sculpt_or_paint_2d(editor: Any) -> bool:
    if editor._vmf_sculpt_points is None:
        return False
    pts = tuple(editor._vmf_sculpt_points)
    mode = editor._vmf_sculpt_mode
    tz = editor._vmf_sculpt_target_z
    editor._vmf_sculpt_points = None
    editor._vmf_sculpt_target_z = None
    bar = editor.tool_options_bar
    is_paint = editor.current_tool is EditorTool.TEXTURE_PAINT
    radius = float(bar.texture_paint_radius_hu if is_paint else bar.sculpt_radius_hu)
    strength = float(bar.texture_paint_strength * 100.0 if is_paint else bar.vmf_sculpt_strength)
    falloff = "soft" if is_paint else bar.sculpt_falloff.value
    if pts and not (mode in ("ramp", "cliff") and len(pts) < 2):
        editor.vmf_sculpt_stroke.emit(mode, pts, radius, strength, tz, falloff)
    editor.update()
    return True


def draw_vmf_sculpt_stroke_2d(painter: QPainter, editor: Any) -> None:
    """Draw live 2D VMF sculpt/paint stroke preview (including ramp ribbon & tank grade badge)."""
    pts = editor._vmf_sculpt_points
    if not pts:
        return
    scale = float(editor.transform.scale_px_per_hu)
    mode = editor._vmf_sculpt_mode
    is_paint = editor.current_tool is EditorTool.TEXTURE_PAINT
    radius_hu = float(
        editor.tool_options_bar.texture_paint_radius_hu if is_paint else editor.tool_options_bar.sculpt_radius_hu
    )

    if mode == "ramp" and len(pts) >= 2 and editor._scene_backend is not None:
        a_xy, b_xy = pts[0], pts[-1]
        metrics = measure_vmf_ramp_metrics(editor._scene_backend.surface, a_xy, b_xy)
        rcol = QColor(ramp_grade_hex(metrics.grade_class))
        dx, dy = b_xy[0] - a_xy[0], b_xy[1] - a_xy[1]
        seg_len = math.hypot(dx, dy)
        if seg_len >= 1.0:
            nx, ny = -dy / seg_len, dx / seg_len
            deck_half = max(32.0, radius_hu * RAMP_DECK_WIDTH_FRACTION)
            for hw, fill_a, lstyle in ((radius_hu, 28, Qt.PenStyle.DashLine), (deck_half, 56, Qt.PenStyle.SolidLine)):
                corners = [
                    editor.transform.world_to_screen(Point2D(a_xy[0] + nx * hw, a_xy[1] + ny * hw)),
                    editor.transform.world_to_screen(Point2D(b_xy[0] + nx * hw, b_xy[1] + ny * hw)),
                    editor.transform.world_to_screen(Point2D(b_xy[0] - nx * hw, b_xy[1] - ny * hw)),
                    editor.transform.world_to_screen(Point2D(a_xy[0] - nx * hw, a_xy[1] - ny * hw)),
                ]
                fc = QColor(rcol)
                fc.setAlpha(fill_a)
                painter.setBrush(QBrush(fc))
                painter.setPen(QPen(rcol, 1.8, lstyle))
                painter.drawPolygon(QPolygonF([QPointF(c.x, c.y) for c in corners]))
            sa = editor.transform.world_to_screen(Point2D(a_xy[0], a_xy[1]))
            sb = editor.transform.world_to_screen(Point2D(b_xy[0], b_xy[1]))
            painter.setPen(QPen(rcol, 2.2))
            painter.drawLine(QPointF(sa.x, sa.y), QPointF(sb.x, sb.y))
            mid = editor.transform.world_to_screen(Point2D(0.5 * (a_xy[0] + b_xy[0]), 0.5 * (a_xy[1] + b_xy[1])))
            editor._draw_world_pill_badge(painter, QPointF(mid.x, mid.y - 16.0), ramp_grade_label(metrics), rcol)
        return

    sc_pts = [
        QPointF(editor.transform.world_to_screen(Point2D(px, py)).x, editor.transform.world_to_screen(Point2D(px, py)).y)
        for px, py in pts
    ]
    stroke_col = vmf_sculpt_color(mode)
    r_px = max(6.0, radius_hu * scale)
    band = QColor(stroke_col)
    band.setAlpha(65)
    painter.setPen(
        QPen(band, max(4.0, r_px * 2.0), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    )
    if len(sc_pts) >= 2:
        painter.drawPolyline(QPolygonF(sc_pts))
    else:
        painter.setBrush(QBrush(band))
        painter.drawEllipse(sc_pts[0], r_px, r_px)
    painter.setPen(QPen(stroke_col, 2.0, Qt.PenStyle.DashLine))
    if len(sc_pts) >= 2:
        painter.drawPolyline(QPolygonF(sc_pts))


def draw_vmf_paint_hover_2d(painter: QPainter, editor: Any, hover: Point2D) -> None:
    """Draw the 2D hover brush ring when ``TEXTURE_PAINT`` is active in VMF mode."""
    scale = float(editor.transform.scale_px_per_hu)
    r_px = max(6.0, float(editor.tool_options_bar.texture_paint_radius_hu) * scale)
    pcol = vmf_sculpt_color(vmf_paint_mode_from_bar(editor.tool_options_bar))
    sc = editor.transform.world_to_screen(hover)
    fc = QColor(pcol)
    fc.setAlpha(34)
    painter.setBrush(QBrush(fc))
    painter.setPen(QPen(pcol, 2.0))
    painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)


__all__ = [
    "VmfOverlayEdit2DController",
    "commit_vmf_sculpt_or_paint_2d",
    "draw_vmf_paint_hover_2d",
    "draw_vmf_sculpt_stroke_2d",
    "start_vmf_sculpt_or_paint_2d",
    "update_vmf_sculpt_or_paint_2d",
    "vmf_paint_hover_hint",
    "vmf_paint_mode_from_bar",
    "vmf_sculpt_color",
    "vmf_sculpt_hover_hint",
]
