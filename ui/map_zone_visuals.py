"""2D and 3D visual rendering, hit-testing, and context formatting for Empires & Bot Map Zones.

Focused helper module (< 500 lines, zero ``source.*`` imports) keeping ``ui/viewport_3d.py``,
``ui/map_editor.py``, and ``ui/main_window.py`` compact while sharing one consistent color
language and Preview = Export representation across procedural and loaded-VMF scenes.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from core import (
    DEFAULT_HURT_DAMAGE,
    HeightField,
    MapZone,
    MapZoneKind,
    Point2D,
    SymmetryMode,
    VmfBlockVolume,
    WalkabilityBrushStroke,
    build_map_zones_symmetric,
    decompose_polygon_to_convex_2d,
    map_zone_spec,
    point_in_polygon_2d,
    polygon_centroid_2d,
    rect_polygon,
    symmetric_point,
    symmetric_polylines,
    zone_display_tag,
)
from core.symmetry.geometry import symmetric_points

from .mesh_3d import ColoredMesh, build_brush_ring_mesh, build_polyline_ribbon_mesh
from .tools import EditorTool, Selection, SelectionKind
from .transforms import WorldScreenTransform

_HATCHED_ZONE_KINDS: frozenset[MapZoneKind] = frozenset(
    {
        MapZoneKind.CLIP_ALL,
        MapZoneKind.PLAYER_CLIP,
        MapZoneKind.BLOCK_BULLETS,
        MapZoneKind.COMM_RESTRICT,
        MapZoneKind.ENG_RESTRICT,
        MapZoneKind.MINE_RESTRICT,
        MapZoneKind.INFANTRY_RESTRICT,
        MapZoneKind.TRIGGER_HURT,
        MapZoneKind.NAV_BLOCKER,
    }
)


def hit_test_map_zone(map_zones: Sequence[MapZone], x_hu: float, y_hu: float) -> MapZone | None:
    """Return the topmost procedural :class:`MapZone` containing ``(x_hu, y_hu)``, or ``None``."""

    for zone in reversed(map_zones):
        if point_in_polygon_2d(x_hu, y_hu, zone.points):
            return zone
    return None


def _draw_polygon_2d(
    painter: QPainter,
    transform: WorldScreenTransform,
    points: Sequence[Point2D],
    *,
    color_hex: str,
    hatched: bool,
    selected: bool = False,
    dashed: bool = False,
    tag: str = "",
    label_font: QFont | None = None,
    alpha_scale: float = 1.0,
) -> None:
    if len(points) < 3:
        return
    qpoly = QPolygonF(
        [QPointF(sc.x, sc.y) for sc in (transform.world_to_screen(pt) for pt in points)]
    )
    base = QColor(color_hex)
    fill_a = max(12, min(140, int(round(52 * alpha_scale))))
    hatch_a = max(24, min(185, int(round(92 * alpha_scale))))
    edge_a = max(90, min(255, int(round(235 * alpha_scale))))

    fill = QColor(base.red(), base.green(), base.blue(), fill_a)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(fill))
    painter.drawPolygon(qpoly)
    if hatched:
        hcol = QColor(base.red(), base.green(), base.blue(), hatch_a)
        painter.setBrush(QBrush(hcol, Qt.BrushStyle.BDiagPattern))
        painter.drawPolygon(qpoly)

    pen_col = QColor(255, 255, 255, 245) if selected else QColor(base.red(), base.green(), base.blue(), edge_a)
    pen_style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
    painter.setPen(QPen(pen_col, 2.6 if selected else 1.8, pen_style))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPolygon(qpoly)

    if selected:
        painter.setPen(QPen(QColor(base.red(), base.green(), base.blue(), 240), 1.3))
        painter.drawPolygon(qpoly)

    if tag:
        brect = qpoly.boundingRect()
        if brect.width() >= 38.0 and brect.height() >= 16.0:
            center_w = polygon_centroid_2d(points)
            center_s = transform.world_to_screen(center_w)
            if label_font is not None:
                painter.setFont(label_font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(tag) + 10
            th = fm.height() + 4
            pill = QRectF(center_s.x - tw * 0.5, center_s.y - th * 0.5, tw, th)
            if pill.width() <= brect.width() + 24.0:
                painter.setPen(QPen(QColor(base.red(), base.green(), base.blue(), 210), 1.0))
                painter.setBrush(QBrush(QColor(18, 22, 26, 200)))
                painter.drawRoundedRect(pill, 4.0, 4.0)
                painter.setPen(QPen(QColor(244, 247, 250, 245), 1.0))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)


def draw_map_zones_2d(
    painter: QPainter,
    transform: WorldScreenTransform,
    map_zones: Sequence[MapZone],
    *,
    selected_ids: frozenset[str] = frozenset(),
    label_font: QFont | None = None,
    show_existing: bool = True,
    draft_points: Sequence[Point2D] = (),
    draft_box: tuple[Point2D, Point2D] | None = None,
    hover: Point2D | None = None,
    active_kind: MapZoneKind = MapZoneKind.CLIP_ALL,
    active_team: str = "ALL",
    active_damage: int = DEFAULT_HURT_DAMAGE,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
) -> None:
    """Paint procedural :class:`MapZone` polygons and active Box/Polygon draft previews in 2D."""

    painter.save()
    if show_existing and map_zones:
        for zone in map_zones:
            spec = map_zone_spec(zone.kind)
            _draw_polygon_2d(
                painter,
                transform,
                zone.points,
                color_hex=spec.color_hex,
                hatched=zone.kind in _HATCHED_ZONE_KINDS,
                selected=zone.zone_id in selected_ids,
                tag=zone.display_label,
                label_font=label_font,
            )

    spec = map_zone_spec(active_kind)
    tag = zone_display_tag(active_kind, active_team, active_damage)
    if draft_box is not None:
        p0, p1 = draft_box
        pts = rect_polygon(p0.x, p0.y, p1.x, p1.y)
        _draw_polygon_2d(
            painter,
            transform,
            pts,
            color_hex=spec.color_hex,
            hatched=active_kind in _HATCHED_ZONE_KINDS,
            dashed=True,
            tag=tag,
            label_font=label_font,
        )
        for mirror_pts in symmetric_polylines(pts, symmetry_mode):
            _draw_polygon_2d(
                painter,
                transform,
                mirror_pts,
                color_hex=spec.color_hex,
                hatched=False,
                dashed=True,
                alpha_scale=0.65,
            )
    elif draft_points:
        preview_pts = tuple(draft_points) + ((hover,) if hover is not None else ())
        if len(preview_pts) >= 3:
            _draw_polygon_2d(
                painter,
                transform,
                preview_pts,
                color_hex=spec.color_hex,
                hatched=active_kind in _HATCHED_ZONE_KINDS,
                dashed=True,
                tag=tag,
                label_font=label_font,
            )
            for mirror_pts in symmetric_polylines(preview_pts, symmetry_mode):
                _draw_polygon_2d(
                    painter,
                    transform,
                    mirror_pts,
                    color_hex=spec.color_hex,
                    hatched=False,
                    dashed=True,
                    alpha_scale=0.65,
                )
        elif len(preview_pts) == 2:
            a = transform.world_to_screen(preview_pts[0])
            b = transform.world_to_screen(preview_pts[1])
            painter.setPen(QPen(QColor(spec.color_hex), 2.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(a.x, a.y), QPointF(b.x, b.y))
        # Vertex dots
        base = QColor(spec.color_hex)
        for idx, pt in enumerate(draft_points):
            sc = transform.world_to_screen(pt)
            r = 5.5 if idx == 0 else 4.0
            painter.setPen(QPen(QColor(255, 255, 255, 240), 1.5))
            painter.setBrush(QBrush(base))
            painter.drawEllipse(QPointF(sc.x, sc.y), r, r)
    painter.restore()


def draw_vmf_block_zones_2d(
    painter: QPainter,
    transform: WorldScreenTransform,
    block_vols: Sequence[VmfBlockVolume],
    *,
    label_font: QFont | None = None,
    draft_points: Sequence[Point2D] = (),
    draft_box: tuple[Point2D, Point2D] | None = None,
    hover: Point2D | None = None,
    active_kind: MapZoneKind = MapZoneKind.CLIP_ALL,
    active_team: str = "ALL",
    active_damage: int = DEFAULT_HURT_DAMAGE,
) -> None:
    """Paint non-destructive VMF :class:`VmfBlockVolume` boxes & polygons in 2D with per-kind colors."""

    painter.save()
    for bvol in block_vols:
        kind = bvol.resolved_zone_kind
        spec = map_zone_spec(kind)
        if bvol.points_xy and len(bvol.points_xy) >= 3:
            pts: Sequence[Point2D] = tuple(Point2D(px, py) for px, py in bvol.points_xy)
        else:
            pts = rect_polygon(bvol.bounds_min[0], bvol.bounds_min[1], bvol.bounds_max[0], bvol.bounds_max[1])
        tag = zone_display_tag(kind, bvol.team, bvol.damage)
        _draw_polygon_2d(
            painter,
            transform,
            pts,
            color_hex=spec.color_hex,
            hatched=kind in _HATCHED_ZONE_KINDS,
            tag=tag,
            label_font=label_font,
        )
    if draft_box is not None or draft_points:
        draw_map_zones_2d(
            painter,
            transform,
            (),
            label_font=label_font,
            show_existing=False,
            draft_points=draft_points,
            draft_box=draft_box,
            hover=hover,
            active_kind=active_kind,
            active_team=active_team,
            active_damage=active_damage,
        )
    painter.restore()


def append_vmf_zone_volume_mesh(
    chunks: list[np.ndarray],
    bvol: VmfBlockVolume,
    append_aabb_box: Callable[
        [list[np.ndarray], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
        None,
    ],
) -> None:
    """Append 3D colored geometry for one :class:`VmfBlockVolume` (AABB box or polygon prism)."""

    spec = map_zone_spec(bvol.resolved_zone_kind)
    rgb = spec.color_rgb
    if not bvol.points_xy or len(bvol.points_xy) < 3:
        append_aabb_box(chunks, bvol.bounds_min, bvol.bounds_max, rgb)
        return
    z0, z1 = float(bvol.bounds_min[2]), float(bvol.bounds_max[2])
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    tris: list[tuple[float, ...]] = []
    for ring in decompose_polygon_to_convex_2d(bvol.points_xy):
        k = len(ring)
        if k < 3:
            continue
        # Top & bottom fan
        x0, y0 = ring[0]
        for i in range(1, k - 1):
            x1, y1 = ring[i]
            x2, y2 = ring[i + 1]
            for px, py, pz, nz in (
                (x0, y0, z1, 1.0), (x1, y1, z1, 1.0), (x2, y2, z1, 1.0),
                (x0, y0, z0, -1.0), (x2, y2, z0, -1.0), (x1, y1, z0, -1.0),
            ):
                tris.append((px, py, pz, 0.0, 0.0, nz, r, g, b))
        # Side quads
        for i in range(k):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % k]
            dx, dy = bx - ax, by - ay
            elen = max(1e-6, float(np.hypot(dx, dy)))
            nx, ny = dy / elen, -dx / elen
            for px, py, pz in (
                (ax, ay, z0), (bx, by, z0), (bx, by, z1),
                (ax, ay, z0), (bx, by, z1), (ax, ay, z1),
            ):
                tris.append((px, py, pz, nx, ny, 0.0, r, g, b))
    if tris:
        chunks.append(np.asarray(tris, dtype=np.float32))
    else:
        append_aabb_box(chunks, bvol.bounds_min, bvol.bounds_max, rgb)


def _merge_colored_meshes(meshes: Sequence[ColoredMesh | None]) -> ColoredMesh | None:
    arrays = [m.vertices for m in meshes if m is not None and m.vertex_count > 0]
    if not arrays:
        return None
    merged = np.vstack(arrays)
    return ColoredMesh(merged, int(merged.shape[0]))


def _polygon_ribbon_mesh_3d(
    field: HeightField,
    points: Sequence[Point2D],
    rgb: tuple[float, float, float],
    *,
    closed: bool = True,
    half_width_hu: float = 32.0,
    z_offset_hu: float = 26.0,
) -> ColoredMesh | None:
    if len(points) < 2:
        return None
    pts = [(float(p.x), float(p.y)) for p in points]
    if closed and len(pts) >= 3:
        pts.append(pts[0])
    return build_polyline_ribbon_mesh(field, tuple(pts), rgb, half_width_hu=half_width_hu, z_offset_hu=z_offset_hu)


def build_map_zones_mesh_3d(
    field: HeightField,
    map_zones: Sequence[MapZone],
    *,
    selected_zone_id: str | None = None,
    show_existing: bool = True,
    draft_points: Sequence[Point2D] = (),
    draft_box: tuple[Point2D, Point2D] | None = None,
    hover: Point2D | None = None,
    active_kind: MapZoneKind = MapZoneKind.CLIP_ALL,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
) -> ColoredMesh | None:
    """Build combined 3D terrain-following ribbons for placed procedural MapZones & active drafts."""

    meshes: list[ColoredMesh | None] = []
    if show_existing and map_zones:
        for zone in map_zones:
            spec = map_zone_spec(zone.kind)
            is_sel = selected_zone_id is not None and zone.zone_id == selected_zone_id
            rgb = (1.0, 1.0, 1.0) if is_sel else spec.color_rgb
            meshes.append(
                _polygon_ribbon_mesh_3d(
                    field,
                    zone.points,
                    rgb,
                    closed=True,
                    half_width_hu=44.0 if is_sel else 28.0,
                    z_offset_hu=32.0 if is_sel else 24.0,
                )
            )
    spec = map_zone_spec(active_kind)
    rgb = spec.color_rgb
    dim = (rgb[0] * 0.72, rgb[1] * 0.72, rgb[2] * 0.72)
    if draft_box is not None:
        p0, p1 = draft_box
        pts = rect_polygon(p0.x, p0.y, p1.x, p1.y)
        meshes.append(_polygon_ribbon_mesh_3d(field, pts, rgb, closed=True, half_width_hu=34.0, z_offset_hu=34.0))
        for mp in symmetric_polylines(pts, symmetry_mode):
            meshes.append(_polygon_ribbon_mesh_3d(field, mp, dim, closed=True, half_width_hu=26.0, z_offset_hu=30.0))
    elif draft_points:
        preview = tuple(draft_points) + ((hover,) if hover is not None else ())
        if len(preview) >= 2:
            meshes.append(
                _polygon_ribbon_mesh_3d(
                    field, preview, rgb, closed=(len(preview) >= 3), half_width_hu=34.0, z_offset_hu=34.0
                )
            )
            for mp in symmetric_polylines(preview, symmetry_mode):
                meshes.append(
                    _polygon_ribbon_mesh_3d(
                        field, mp, dim, closed=(len(mp) >= 3), half_width_hu=26.0, z_offset_hu=30.0
                    )
                )
    return _merge_colored_meshes(meshes)


def build_walkability_tool_overlay_3d(
    field: HeightField,
    *,
    mode: str,
    shape: str,
    zone_kind: MapZoneKind,
    radius_hu: float,
    hover: Point2D,
    symmetry_mode: SymmetryMode,
    water_level_hu: float | None,
    z_scale: float,
    brush_points: Sequence[Point2D] = (),
    draft_points: Sequence[Point2D] = (),
    draft_box: tuple[Point2D, Point2D] | None = None,
    map_zones: Sequence[MapZone] = (),
    selected_zone_id: str | None = None,
) -> ColoredMesh | None:
    """Build the complete 3D hover/draft/existing overlay mesh while ``WALKABILITY_ZONE`` is active."""

    parts: list[ColoredMesh | None] = [
        build_map_zones_mesh_3d(
            field,
            map_zones,
            selected_zone_id=selected_zone_id,
            show_existing=True,
            draft_points=draft_points,
            draft_box=draft_box,
            hover=hover,
            active_kind=zone_kind,
            symmetry_mode=symmetry_mode,
        )
    ]
    spec = map_zone_spec(zone_kind)
    use_brush = (mode == "unblock") or (mode == "block" and shape == "brush")
    if use_brush:
        rgb = (0.30, 0.80, 0.96) if mode == "unblock" else spec.color_rgb
        dim = (rgb[0] * 0.72, rgb[1] * 0.72, rgb[2] * 0.72)
        if brush_points and len(brush_points) >= 2:
            pts = tuple((p.x, p.y) for p in brush_points)
            parts.append(
                build_polyline_ribbon_mesh(field, pts, rgb, half_width_hu=max(48.0, radius_hu * 0.65), z_offset_hu=34.0)
            )
        else:
            rings = [(hover.x, hover.y, radius_hu, rgb)]
            for mp in symmetric_points(hover, symmetry_mode):
                rings.append((mp.x, mp.y, radius_hu, dim))
            parts.append(build_brush_ring_mesh(field, tuple(rings), min_z_hu=water_level_hu, z_scale=z_scale))
    elif mode == "block" and shape in ("box", "polygon") and draft_box is None and not draft_points:
        # Subtle cursor reticle ring so the user sees exact placement point + symmetry mirrors.
        rgb = spec.color_rgb
        dim = (rgb[0] * 0.72, rgb[1] * 0.72, rgb[2] * 0.72)
        reticle_r = 96.0
        rings = [(hover.x, hover.y, reticle_r, rgb)]
        for mp in symmetric_points(hover, symmetry_mode):
            rings.append((mp.x, mp.y, reticle_r, dim))
        parts.append(build_brush_ring_mesh(field, tuple(rings), min_z_hu=water_level_hu, z_scale=z_scale))
    return _merge_colored_meshes(parts)


def format_zone_tool_context_html(
    tool: EditorTool,
    *,
    is_vmf: bool,
    mode: str,
    shape: str,
    zone_kind: MapZoneKind,
    team: str,
    damage: int,
    radius_hu: float,
    full_height: bool = False,
    raise_cliff: bool = False,
    draft_vertex_count: int = 0,
    dragging_box: bool = False,
    cam_hint: str = "",
) -> tuple[EditorTool, str, bool]:
    """Return ``(tool, html, gesture_active)`` for the 2D/3D context status bar."""

    spec = map_zone_spec(zone_kind)
    tag = zone_display_tag(zone_kind, team, damage)
    dot = f"<span style='color:{spec.color_hex};'>■</span>"
    tail = f" · {cam_hint}" if cam_hint else ""
    if mode == "unblock":
        return (
            tool,
            f"<b>Zones · Erase:</b> Click/drag to remove zones or unblock painted areas (radius {radius_hu:.0f} · <b>[ / ]</b>){tail}",
            False,
        )
    if mode == "toggle" and not is_vmf:
        return (
            tool,
            f"<b>Zones · Toggle:</b> Click any coloured plateau/basin to flip Blocked (red) ↔ Walkable (blue){tail}",
            False,
        )
    if draft_vertex_count > 0:
        return (
            tool,
            f"{dot} <b>{tag} Polygon ({draft_vertex_count} pts):</b> Click vertices · <b>Double-click / Enter</b> finish · <b>Esc</b> cancel",
            True,
        )
    if dragging_box:
        return (
            tool,
            f"{dot} <b>{tag} Box:</b> Release to place zone · <b>Esc</b> cancel",
            True,
        )
    if is_vmf:
        z_label = "Full Height" if full_height else "Surface → Sky"
        action = "Click vertices (Double-click/Enter close)" if shape == "polygon" else "Left-drag a box (or click)"
        return (
            tool,
            f"{dot} <b>VMF {tag} ({z_label}):</b> {action} to place · <b>Erase</b> removes · <b>Ctrl+Z</b> undo{tail}",
            False,
        )
    if shape == "brush" and zone_kind is MapZoneKind.CLIP_ALL:
        kind_note = "Raised Cliff" if raise_cliff else "Invisible Clip"
        return (
            tool,
            f"{dot} <b>{tag} Brush ({kind_note}):</b> Left-drag to paint (radius {radius_hu:.0f} · <b>[ / ]</b>){tail}",
            False,
        )
    if shape == "polygon":
        return (
            tool,
            f"{dot} <b>{tag} Polygon:</b> Click ≥3 vertices · <b>Double-click / Enter</b> close · <b>Esc</b> cancel{tail}",
            False,
        )
    return (
        tool,
        f"{dot} <b>{tag} Box:</b> Left-drag rectangle on terrain to place zone{tail}",
        False,
    )


class MapZoneToolController3D:
    """Encapsulates 3D brush/box/polygon zone gesture state & commits for ``TerrainViewport3D``."""

    def __init__(self) -> None:
        self.brush_points: list[Point2D] | None = None
        self.brush_blocked: bool = True
        self.box_start: Point2D | None = None
        self.box_current: Point2D | None = None
        self.poly_points: list[Point2D] = []
        self.vmf_poly_points: list[tuple[float, float, float]] = []

    def has_active_gesture(self) -> bool:
        return bool(
            self.brush_points
            or self.box_start is not None
            or self.poly_points
            or self.vmf_poly_points
        )

    @property
    def active_vertex_count(self) -> int:
        return len(self.vmf_poly_points) if self.vmf_poly_points else len(self.poly_points)

    def cancel(self) -> None:
        self.brush_points = None
        self.box_start = None
        self.box_current = None
        self.poly_points.clear()
        self.vmf_poly_points.clear()

    def press_procedural(self, vp: Any, world: Point2D) -> None:
        bar = vp.tool_options_bar
        mode = bar.walkability_brush_mode
        shape = bar.walkability_draw_shape
        clamped = vp._limit_world(world)
        if mode == "block" and shape == "box":
            self.box_start = clamped
            self.box_current = clamped
            vp._refresh_tool_overlay()
            vp.context_changed.emit()
            return
        if mode == "block" and shape == "polygon":
            if len(self.poly_points) >= 3:
                first = self.poly_points[0]
                if math.hypot(clamped.x - first.x, clamped.y - first.y) <= 220.0:
                    self.finish_polygon(vp)
                    return
            if not self.poly_points or math.hypot(clamped.x - self.poly_points[-1].x, clamped.y - self.poly_points[-1].y) >= 1.0:
                self.poly_points.append(clamped)
            vp._sync_prop_options()
            vp._position_floating()
            vp._refresh_tool_overlay()
            vp.context_changed.emit()
            return
        if mode == "unblock":
            removed = vp._try_result(
                lambda: vp.controller.remove_map_zones_at(clamped.x, clamped.y, symmetry_mode=vp.symmetry_mode)
            )
            if removed:
                vp._emit_status(f"Removed {removed} placed zone{'s' if removed != 1 else ''} in 3D. Ctrl+Z undoes.")
                vp._refresh_tool_overlay()
                return
        if vp._terrain is None:
            vp._emit_status("Generate terrain first to paint terrain block brushes (or switch to Box / Poly).")
            return
        if vp.controller.terrain_generation_pending:
            vp._emit_status("Updating terrain — try again once ready.")
            return
        if mode in ("block", "unblock"):
            self.brush_blocked = mode == "block"
            self.brush_points = [clamped]
            vp._refresh_tool_overlay()
            return
        if vp._terrain.walkability is None:
            vp._emit_status("Auto rim is off — switch to Add to place zones freely, or enable Auto rim.")
            return
        res = vp._try_result(lambda: vp.controller.toggle_walkability_at_world(world.x, world.y))
        if res is None:
            vp._emit_status("Clicked playable ground or water — switch to Add to place a zone here.")
        else:
            count = len(vp.controller.draft_state.terrain_settings.walkability_overrides)
            vp._emit_status(f"3D zone toggled ({count} override{'s' if count != 1 else ''}).")
            vp.layout_edited.emit()

    def drag_procedural(self, vp: Any, world: Point2D) -> bool:
        if self.box_start is not None:
            self.box_current = vp._limit_world(world)
            vp._refresh_tool_overlay()
            return True
        if self.brush_points is not None:
            last = self.brush_points[-1]
            min_step = max(40.0, vp.tool_options_bar.walkability_radius_hu * 0.14)
            if math.hypot(world.x - last.x, world.y - last.y) >= min_step:
                self.brush_points.append(world)
                vp._refresh_tool_overlay()
            return True
        return False

    def _commit_procedural_polygon(self, vp: Any, points: tuple[Point2D, ...]) -> None:
        bar = vp.tool_options_bar
        zones = build_map_zones_symmetric(
            bar.walkability_zone_kind,
            points,
            existing_ids=[z.zone_id for z in vp.controller.draft_state.map_zones],
            symmetry_mode=vp.symmetry_mode,
            team=bar.walkability_zone_team,
            damage=bar.walkability_zone_damage,
            nav_tags=bar.walkability_nav_tags,
        )
        if vp._try(lambda: vp.controller.add_map_zones(zones)):
            vp._set_selection_3d(Selection.map_zone(zones[0].zone_id))
            sym_note = f" (+{len(zones) - 1} mirrored)" if len(zones) > 1 else ""
            vp._emit_status(f"3D {zones[0].display_label} zone placed{sym_note}. Ctrl+Z undoes.")
        vp._refresh_tool_overlay()
        vp.context_changed.emit()

    def release_procedural(self, vp: Any) -> bool:
        if self.box_start is not None:
            p0 = self.box_start
            p1 = self.box_current or p0
            self.box_start = None
            self.box_current = None
            if abs(p1.x - p0.x) < 16.0 and abs(p1.y - p0.y) < 16.0:
                r = max(128.0, float(vp.tool_options_bar.walkability_radius_hu))
                pts = rect_polygon(p0.x - r, p0.y - r, p0.x + r, p0.y + r)
            else:
                pts = rect_polygon(p0.x, p0.y, p1.x, p1.y)
            self._commit_procedural_polygon(vp, pts)
            return True
        if self.brush_points is not None:
            pts = self.brush_points
            blocked = self.brush_blocked
            self.brush_points = None
            radius = vp.tool_options_bar.walkability_radius_hu
            raise_cliff = bool(blocked and vp.tool_options_bar.walkability_raise_cliff)
            primary = WalkabilityBrushStroke(
                blocked=blocked, points=tuple(pts), radius_hu=radius, raise_terrain=raise_cliff
            )
            if vp.symmetry_mode is SymmetryMode.OFF:
                strokes: tuple[WalkabilityBrushStroke, ...] = (primary,)
            else:
                mirrored = tuple(symmetric_point(p, vp.symmetry_mode) or p for p in pts)
                strokes = (
                    primary,
                    WalkabilityBrushStroke(
                        blocked=blocked, points=mirrored, radius_hu=radius, raise_terrain=raise_cliff
                    ),
                )
            if vp._try(lambda: vp.controller.add_walkability_brush_strokes(strokes)):
                verb = "Raised cliff zone painted" if raise_cliff else ("Blocked zone painted" if blocked else "Blocked zone cleared")
                count = len(vp.controller.draft_state.terrain_settings.walkability_brush_strokes)
                vp._emit_status(f"3D {verb} ({count} brush edit{'s' if count != 1 else ''}). Ctrl+Z undoes.")
                vp.layout_edited.emit()
            vp._refresh_tool_overlay()
            return True
        return False

    def press_vmf_polygon(self, vp: Any, hit_xyz: tuple[float, float, float]) -> None:
        if len(self.vmf_poly_points) >= 3:
            fx, fy, _fz = self.vmf_poly_points[0]
            if math.hypot(hit_xyz[0] - fx, hit_xyz[1] - fy) <= 180.0:
                self.finish_polygon(vp)
                return
        if not self.vmf_poly_points or math.hypot(
            hit_xyz[0] - self.vmf_poly_points[-1][0], hit_xyz[1] - self.vmf_poly_points[-1][1]
        ) >= 1.0:
            self.vmf_poly_points.append(hit_xyz)
        vp._sync_prop_options()
        vp._position_floating()
        vp.canvas._update_vmf_brush_overlay()
        vp.context_changed.emit()

    def finish_polygon(self, vp: Any) -> bool:
        if self.vmf_poly_points:
            pts_xyz = list(self.vmf_poly_points)
            self.vmf_poly_points.clear()
            if len(pts_xyz) >= 3:
                pts_xy = tuple((float(p[0]), float(p[1])) for p in pts_xyz)
                ref_z = float(pts_xyz[0][2])
                vp.vmf_block_zone_polygon_requested.emit(
                    pts_xy, ref_z, bool(vp.tool_options_bar.walkability_vmf_full_height)
                )
            vp._sync_prop_options()
            vp._position_floating()
            vp.canvas._update_vmf_brush_overlay()
            vp.context_changed.emit()
            return True
        if self.poly_points:
            cleaned: list[Point2D] = []
            for pt in self.poly_points:
                if not cleaned or math.hypot(pt.x - cleaned[-1].x, pt.y - cleaned[-1].y) >= 1.0:
                    cleaned.append(pt)
            if len(cleaned) >= 2 and math.hypot(cleaned[0].x - cleaned[-1].x, cleaned[0].y - cleaned[-1].y) < 1.0:
                cleaned.pop()
            self.poly_points.clear()
            if len(cleaned) >= 3:
                self._commit_procedural_polygon(vp, tuple(cleaned))
            vp._sync_prop_options()
            vp._position_floating()
            vp._refresh_tool_overlay()
            vp.context_changed.emit()
            return True
        return False

    def build_overlay_mesh(self, vp: Any, field: HeightField, hover: Point2D) -> ColoredMesh | None:
        bar = vp.tool_options_bar
        sel_id = vp.selection.object_id if (vp.selection is not None and vp.selection.kind is SelectionKind.MAP_ZONE) else None
        draft_box = (self.box_start, self.box_current or hover) if self.box_start is not None else None
        return build_walkability_tool_overlay_3d(
            field,
            mode=bar.walkability_brush_mode,
            shape=bar.walkability_draw_shape,
            zone_kind=bar.walkability_zone_kind,
            radius_hu=bar.walkability_radius_hu,
            hover=hover,
            symmetry_mode=vp.symmetry_mode,
            water_level_hu=vp._terrain.water_level_hu if vp._terrain is not None else None,
            z_scale=vp.canvas.z_scale,
            brush_points=self.brush_points or (),
            draft_points=self.poly_points,
            draft_box=draft_box,
            map_zones=vp.controller.draft_state.map_zones,
            selected_zone_id=sel_id,
        )


__all__ = [
    "MapZoneToolController3D",
    "append_vmf_zone_volume_mesh",
    "build_map_zones_mesh_3d",
    "build_walkability_tool_overlay_3d",
    "draw_map_zones_2d",
    "draw_vmf_block_zones_2d",
    "format_zone_tool_context_html",
    "hit_test_map_zone",
]
