"""Unified studio selection context bar (inline object editors + quick actions).

Extracts all selected-object UI out of ``ui/tool_options_bar.py`` and unifies
``RouteInspector``, ``JunctionInspector``, ``ResourceInspector``, ``BaseInspector``,
``BuildPlotInlineEditor``, and ``PropZoneInlineEditor`` inside one docked bottom
studio bar shared across 2D and 3D viewports — eliminating top-bar viewport jumping.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from core import (
    BuildPlot,
    DEFAULT_HURT_DAMAGE,
    Faction,
    MapZone,
    MapZoneKind,
    PropZone,
    PropZoneKind,
    SymmetryMode,
    resolve_symmetry_mode,
    validate_ramp_feasibility,
    validate_water_clearance,
)
from core.scene import (
    COMMON_EMPIRES_NAV_TAGS,
    format_nav_tags,
    parse_nav_tags,
    toggle_nav_tag,
)

from .branding import BE_BLUE, NF_RED, RESOURCE_GREEN
from .inspector_ui import BaseInspector, JunctionInspector, ResourceInspector, RouteInspector
from .mprefab_inline_editor import MprefabInlineEditor
from .tool_option_icons import (
    INK_ACTIVE,
    INK_DANGER,
    INK_DANGER_ACTIVE,
    INK_DISABLED,
    INK_NORMAL,
    SelectionDot,
    bar_divider,
    describe_selection_context,
    make_scrub_slider,
    option_bar_icon,
    segment_group_frame,
)
from .tools import EditorTool, Selection, SelectionKind

BUILD_PLOT_RADIUS_MIN_STEP = 4  # 512 HU
BUILD_PLOT_RADIUS_MAX_STEP = 24  # 3072 HU
BUILD_PLOT_RADIUS_STEP_HU = 128.0

_SYMMETRY_SHORT_LABELS: dict[SymmetryMode, str] = {
    SymmetryMode.POINT_180: "180°",
    SymmetryMode.MIRROR_X: "Mirror X",
    SymmetryMode.MIRROR_Y: "Mirror Y",
    SymmetryMode.QUAD_XY: "4-Way",
    SymmetryMode.OFF: "Auto",
}


def _draw_selection_glyph(painter: QPainter, name: str, ink: QColor) -> None:
    pen = QPen(ink, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    if name == "duplicate":
        painter.drawRoundedRect(QRectF(2.4, 5.2, 8.2, 8.2), 1.4, 1.4)
        back = QPainterPath(QPointF(5.6, 5.2))
        for x, y in ((5.6, 2.8), (13.2, 2.8), (13.2, 10.4), (10.6, 10.4)):
            back.lineTo(x, y)
        painter.drawPath(back)
    elif name == "mirror_sym":
        painter.setPen(QPen(ink, 1.25, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(8.0, 2.0), QPointF(8.0, 14.0))
        painter.setPen(pen)
        painter.drawPolygon(QPolygonF([QPointF(6.0, 4.0), QPointF(2.2, 8.0), QPointF(6.0, 12.0)]))
        painter.setBrush(ink)
        painter.drawPolygon(QPolygonF([QPointF(10.0, 4.0), QPointF(13.8, 8.0), QPointF(10.0, 12.0)]))
    elif name == "focus_cam":
        for x0, y0, dx, dy in ((2.4, 2.4, 3.0, 3.0), (13.6, 2.4, -3.0, 3.0), (2.4, 13.6, 3.0, -3.0), (13.6, 13.6, -3.0, -3.0)):
            painter.drawPolyline(QPolygonF([QPointF(x0 + dx, y0), QPointF(x0, y0), QPointF(x0, y0 + dy)]))
        painter.setBrush(ink)
        painter.drawEllipse(QPointF(8.0, 8.0), 1.8, 1.8)
    elif name == "falloff_soft":
        path = QPainterPath(QPointF(1.8, 12.6))
        path.cubicTo(QPointF(4.8, 12.6), QPointF(5.4, 3.6), QPointF(8.0, 3.6))
        path.cubicTo(QPointF(10.6, 3.6), QPointF(11.2, 12.6), QPointF(14.2, 12.6))
        painter.drawPath(path)
    elif name == "falloff_linear":
        painter.drawPolyline(QPolygonF([QPointF(1.8, 12.6), QPointF(8.0, 3.6), QPointF(14.2, 12.6)]))
    elif name == "falloff_sharp":
        path = QPainterPath(QPointF(1.8, 12.6))
        path.cubicTo(QPointF(3.6, 12.6), QPointF(3.6, 3.6), QPointF(5.8, 3.6))
        path.lineTo(QPointF(10.2, 3.6))
        path.cubicTo(QPointF(12.4, 3.6), QPointF(12.4, 12.6), QPointF(14.2, 12.6))
        painter.drawPath(path)


def _render_selection_pixmap(name: str, size: int, color: str) -> QPixmap:
    dpr = 2
    pix = QPixmap(size * dpr, size * dpr)
    pix.fill(Qt.GlobalColor.transparent)
    pix.setDevicePixelRatio(float(dpr))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 16.0, size / 16.0)
    _draw_selection_glyph(painter, name, QColor(color))
    painter.end()
    return pix


def selection_bar_icon(
    name: str,
    size: int = 14,
    *,
    normal_color: str = INK_NORMAL,
    active_color: str = INK_ACTIVE,
    disabled_color: str = INK_DISABLED,
) -> QIcon:
    """Dual-state 2x oversampled vector icon matching ``ui/tool_option_icons.py``."""

    icon = QIcon()
    icon.addPixmap(_render_selection_pixmap(name, size, normal_color), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_render_selection_pixmap(name, size, active_color), QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(_render_selection_pixmap(name, size, active_color), QIcon.Mode.Active, QIcon.State.On)
    icon.addPixmap(_render_selection_pixmap(name, size, disabled_color), QIcon.Mode.Disabled, QIcon.State.Off)
    icon.addPixmap(_render_selection_pixmap(name, size, disabled_color), QIcon.Mode.Disabled, QIcon.State.On)
    return icon


@dataclass(frozen=True)
class SelectionContextInfo:
    """Resolved identity, capability flags, and camera focus target for current selection."""

    label: str = ""
    accent: str = BE_BLUE
    deletable_count: int = 0
    can_delete: bool = False
    can_duplicate: bool = False
    can_mirror: bool = False
    can_focus: bool = False
    focus_target: tuple[float, float, float] | None = None


def _selection_point_and_span(
    controller,
    sel: Selection,
    *,
    starter_building_boxes: dict[str, object] | None = None,
) -> tuple[float, float, float] | None:
    try:
        if sel.kind is SelectionKind.BASE:
            base = controller.base(sel.object_id)
            return None if base is None else (float(base.x), float(base.y), 1400.0)
        if sel.kind is SelectionKind.RESOURCE:
            r = controller.resource(sel.object_id)
            return (float(r.x), float(r.y), 900.0)
        if sel.kind is SelectionKind.JUNCTION:
            j = controller.junction(sel.object_id)
            return (float(j.x), float(j.y), max(900.0, float(j.radius if j.radius is not None else 1200.0)))
        if sel.kind is SelectionKind.BUILD_PLOT:
            p = controller.build_plot(sel.object_id)
            return (float(p.x), float(p.y), max(900.0, float(p.radius_hu)))
        if sel.kind is SelectionKind.PROP:
            p = controller.prop(sel.object_id)
            return (float(p.x), float(p.y), 640.0)
        if sel.kind is SelectionKind.STRUCTURE:
            s = controller.structure(sel.object_id)
            return (float(s.x), float(s.y), max(900.0, float(s.length_hu), float(s.width_hu)))
        if sel.kind is SelectionKind.MPREFAB:
            inst = next(m for m in controller.draft_state.mprefab_instances if m.instance_id == sel.object_id)
            defn = next((d for d in controller.draft_state.mprefab_definitions if d.asset_id == inst.asset_id), None)
            span = max(720.0, float(defn.footprint_radius_hu) * 2.4) if defn is not None else 900.0
            return (float(inst.x), float(inst.y), span)
        if sel.kind is SelectionKind.CONVEX_BRUSH:
            br = next(b for b in controller.draft_state.convex_brushes if b.brush_id == sel.object_id)
            cx, cy, _cz = br.center_xyz
            bmin, bmax = br.bounds_min, br.bounds_max
            span = max(640.0, float(bmax[0] - bmin[0]), float(bmax[1] - bmin[1])) * 1.6
            return (float(cx), float(cy), span)
        if sel.kind is SelectionKind.STARTER_BUILDING:
            box = starter_building_boxes.get(sel.object_id) if starter_building_boxes else None
            if box is not None:
                return (float(getattr(box, "x")), float(getattr(box, "y")), 820.0)
            from core import parse_starter_building_id

            fac, kind = parse_starter_building_id(sel.object_id)
            ov = controller.starter_building_override(fac, kind)
            if ov is not None and ov.x is not None and ov.y is not None:
                return (float(ov.x), float(ov.y), 820.0)
            base = controller.base(fac.value)
            return None if base is None else (float(base.x), float(base.y), 900.0)
        if sel.kind is SelectionKind.ROUTE:
            route = controller.route(sel.object_id)
            if not route.points:
                return None
            xs, ys = [float(p.x) for p in route.points], [float(p.y) for p in route.points]
            mid = route.points[len(route.points) // 2]
            return (float(mid.x), float(mid.y), max(900.0, min(4200.0, 0.5 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)))))
        if sel.kind is SelectionKind.PROP_ZONE:
            zone = next(z for z in controller.draft_state.prop_zones if z.zone_id == sel.object_id)
            if not zone.points:
                return None
            xs, ys = [float(p.x) for p in zone.points], [float(p.y) for p in zone.points]
            return (sum(xs) / len(xs), sum(ys) / len(ys), max(900.0, min(4200.0, 0.5 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)))))
        if sel.kind is SelectionKind.MAP_ZONE:
            mzone = next(z for z in controller.draft_state.map_zones if z.zone_id == sel.object_id)
            if not mzone.points:
                return None
            xs, ys = [float(p.x) for p in mzone.points], [float(p.y) for p in mzone.points]
            return (sum(xs) / len(xs), sum(ys) / len(ys), max(900.0, min(4200.0, 0.5 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)))))
    except (StopIteration, ValueError):
        return None
    return None


def describe_unified_selection_context(
    controller,
    selections: Sequence[Selection],
    *,
    vmf_backend=None,
    vmf_selected_object_id: str | None = None,
    vmf_selected_object_ids: Sequence[str] = (),
    starter_building_boxes: dict[str, object] | None = None,
) -> SelectionContextInfo:
    """Resolve chip label, accent, action capabilities, and camera focus target for 2D & 3D."""

    if vmf_backend is not None and not vmf_backend.capabilities.supports_procedural_generation:
        ids = tuple(vmf_selected_object_ids) if vmf_selected_object_ids else ((vmf_selected_object_id,) if vmf_selected_object_id else ())
        if not ids:
            return SelectionContextInfo()
        objs = [
            obj
            for oid in ids
            if (obj := (vmf_backend.objects.get(oid) if hasattr(vmf_backend, "objects") else None)) is not None
        ]
        if len(objs) > 1:
            editable = [o for o in objs if not o.locked and o.origin_layer != "procedural_zone"]
            xs = [float(o.origin[0]) for o in objs]
            ys = [float(o.origin[1]) for o in objs]
            span = max(1024.0, min(4800.0, 0.5 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)) + 400.0))
            focus = (sum(xs) / len(xs), sum(ys) / len(ys), span)
            can_edit = bool(editable)
            return SelectionContextInfo(
                label=f"{len(objs)} VMF entities", accent=BE_BLUE, deletable_count=len(editable),
                can_delete=can_edit, can_duplicate=can_edit, can_mirror=can_edit, can_focus=True, focus_target=focus,
            )
        primary_id = objs[0].object_id if objs else ids[0]
        label, accent, count, can_del = describe_selection_context(
            controller, (), vmf_backend=vmf_backend, vmf_selected_object_id=primary_id,
        )
        obj = objs[0] if objs else None
        origin = getattr(obj, "origin", None) if obj is not None else None
        focus = (float(origin[0]), float(origin[1]), 1024.0) if (origin is not None and len(origin) >= 2) else None
        return SelectionContextInfo(
            label=label, accent=accent or BE_BLUE, deletable_count=count if can_del else 0,
            can_delete=can_del, can_duplicate=can_del, can_mirror=can_del, can_focus=focus is not None, focus_target=focus,
        )

    sel_tuple = tuple(selections)
    if not sel_tuple:
        return SelectionContextInfo()

    targets = [
        t
        for t in (
            _selection_point_and_span(controller, s, starter_building_boxes=starter_building_boxes)
            for s in sel_tuple
        )
        if t is not None
    ]
    focus_target: tuple[float, float, float] | None = None
    if len(targets) == 1:
        focus_target = targets[0]
    elif targets:
        xs, ys = [t[0] for t in targets], [t[1] for t in targets]
        span = max(max(t[2] for t in targets), min(4800.0, 0.5 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)) + 400.0))
        focus_target = (sum(xs) / len(xs), sum(ys) / len(ys), span)

    if len(sel_tuple) == 1 and sel_tuple[0].kind is SelectionKind.BASE:
        faction = Faction.BE if sel_tuple[0].object_id == Faction.BE.value else Faction.NF
        return SelectionContextInfo(
            label=f"{faction.value} Base", accent=BE_BLUE if faction is Faction.BE else NF_RED,
            deletable_count=1, can_delete=True, can_duplicate=False, can_mirror=True,
            can_focus=focus_target is not None, focus_target=focus_target,
        )

    label, accent, count, can_del = describe_selection_context(controller, sel_tuple)
    if not label and all(s.kind is SelectionKind.BASE for s in sel_tuple):
        label, accent = f"{len(sel_tuple)} Bases", BE_BLUE
    elif len(sel_tuple) == 1 and sel_tuple[0].kind is SelectionKind.RESOURCE:
        try:
            if float(controller.resource(sel_tuple[0].object_id).value_multiplier) > 1.01:
                accent = "#f2c14e"
        except StopIteration:
            pass
    return SelectionContextInfo(
        label=label, accent=accent or BE_BLUE, deletable_count=count,
        can_delete=can_del,
        can_duplicate=can_del and any(s.kind not in (SelectionKind.BASE, SelectionKind.STARTER_BUILDING) for s in sel_tuple),
        can_mirror=bool(label),
        can_focus=focus_target is not None, focus_target=focus_target,
    )


def node_ramp_warning(state, kind_name: str, node_id: str) -> str:
    """Return a concise water-clearance or steep-ramp warning string for one layout node."""

    for warn in validate_water_clearance(state):
        if kind_name == "BASE" and warn.path == f"{node_id.lower()}_base.base_height":
            return f"Warning: {warn.message}"
        if kind_name in ("JUNCTION", "RESOURCE") and f"'{node_id}'" in warn.message:
            return f"Warning: {warn.message}"
    warnings = validate_ramp_feasibility(state)
    if not warnings:
        return ""
    attached = {
        r.route_id
        for r in state.routes
        if (r.start_endpoint is not None and r.start_endpoint.kind.value == kind_name and r.start_endpoint.node_id == node_id)
        or (r.end_endpoint is not None and r.end_endpoint.kind.value == kind_name and r.end_endpoint.node_id == node_id)
    }
    for warn in warnings:
        if any(f"'{rid}'" in warn.message for rid in attached):
            return f"Warning: {warn.message}"
    return ""


def _make_seg_button(parent: QWidget, text: str, tip: str) -> QToolButton:
    btn = QToolButton(parent)
    btn.setObjectName("toolOptionSegment")
    btn.setText(text)
    btn.setToolTip(tip)
    btn.setCheckable(True)
    btn.setFixedHeight(24)
    btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return btn


class StarterBuildingInlineEditor(QFrame):
    """Inline studio controls for one selected starter building or Command Vehicle (AP 10d)."""

    yaw_previewed = Signal(float)
    yaw_committed = Signal(float)
    z_offset_previewed = Signal(float)
    z_offset_committed = Signal(float)
    reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("selectionInlineStrip")
        self.setFrameShape(QFrame.Shape.NoFrame)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.yaw_slider = make_scrub_slider(
            self, minimum=0, maximum=355, value=0, width=104,
            tooltip="Drag to rotate this starter building / Command Vehicle (5° steps, [ / ] rotates ±15°).",
            default_value=0,
        )
        self.yaw_slider.setSingleStep(5)
        self.yaw_slider.setPageStep(15)
        self.yaw_slider.set_display_text("Yaw", "0°")
        self.yaw_slider.valueChanged.connect(self._on_yaw_changed)
        self.yaw_slider.sliderReleased.connect(self._on_yaw_released)

        self.z_slider = make_scrub_slider(
            self, minimum=-64, maximum=64, value=0, width=94,
            tooltip="Vertical ground offset in 4 HU steps (-256..+256 HU; double-click resets to 0).",
            default_value=0,
        )
        self.z_slider.set_display_text("Z", "+0")
        self.z_slider.valueChanged.connect(self._on_z_changed)
        self.z_slider.sliderReleased.connect(self._on_z_released)

        self.reset_button = QToolButton(self)
        self.reset_button.setObjectName("toolOptionChip")
        self.reset_button.setFixedHeight(26)
        self.reset_button.setText("Reset Auto")
        self.reset_button.setToolTip("Reset this starter building / Command Vehicle back to Auto-Layout.")
        self.reset_button.clicked.connect(self.reset_requested)

        self.warning_label = QLabel("", self)
        self.warning_label.setObjectName("inspectorWarningLabel")
        self.warning_label.setVisible(False)

        for w in (self.yaw_slider, self.z_slider, self.reset_button, self.warning_label):
            layout.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        self.setVisible(False)

    def _on_yaw_changed(self, deg: int) -> None:
        val = float(deg % 360)
        self.yaw_slider.set_display_text("Yaw", f"{val:.0f}°")
        (self.yaw_previewed if self.yaw_slider.isSliderDown() else self.yaw_committed).emit(val)

    def _on_yaw_released(self) -> None:
        val = float(self.yaw_slider.value() % 360)
        self.yaw_slider.set_display_text("Yaw", f"{val:.0f}°")
        self.yaw_committed.emit(val)

    def _on_z_changed(self, step: int) -> None:
        val = float(step) * 4.0
        self.z_slider.set_display_text("Z", f"{val:+.0f}")
        (self.z_offset_previewed if self.z_slider.isSliderDown() else self.z_offset_committed).emit(val)

    def _on_z_released(self) -> None:
        val = float(self.z_slider.value()) * 4.0
        self.z_slider.set_display_text("Z", f"{val:+.0f}")
        self.z_offset_committed.emit(val)

    def set_starter_building(
        self,
        *,
        visible: bool,
        yaw_degrees: float = 0.0,
        z_offset_hu: float = 0.0,
        is_overridden: bool = False,
        warning_text: str = "",
    ) -> None:
        self.setVisible(bool(visible))
        if not visible:
            self.warning_label.setVisible(False)
            return
        deg = int(round(float(yaw_degrees) % 360.0))
        was = self.yaw_slider.blockSignals(True)
        self.yaw_slider.setValue(min(355, max(0, deg)))
        self.yaw_slider.blockSignals(was)
        self.yaw_slider.set_display_text("Yaw", f"{deg % 360}°")

        z_step = max(-64, min(64, int(round(float(z_offset_hu) / 4.0))))
        was_z = self.z_slider.blockSignals(True)
        self.z_slider.setValue(z_step)
        self.z_slider.blockSignals(was_z)
        self.z_slider.set_display_text("Z", f"{float(z_offset_hu):+.0f}")

        self.reset_button.setEnabled(bool(is_overridden))
        if warning_text:
            self.warning_label.setText("! 1-Team CV")
            self.warning_label.setToolTip(warning_text)
            self.warning_label.setVisible(True)
        else:
            self.warning_label.setVisible(False)


class BuildPlotInlineEditor(QFrame):
    """Inline studio controls for editing a selected BuildPlot's radius and faction ownership."""

    radius_previewed = Signal(float)
    radius_committed = Signal(float)
    faction_committed = Signal(object)  # None | Faction.BE | Faction.NF

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("selectionInlineStrip")
        self.setFrameShape(QFrame.Shape.NoFrame)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.radius_slider = make_scrub_slider(
            self, minimum=BUILD_PLOT_RADIUS_MIN_STEP, maximum=BUILD_PLOT_RADIUS_MAX_STEP, value=12, width=120,
            tooltip="Selected build plot radius in Hammer units (drag or scroll; double-click resets to 1536).",
            default_value=12,
        )
        self.radius_slider.set_display_text("Radius", "1536")
        self.radius_slider.valueChanged.connect(self._on_radius_changed)
        self.radius_slider.sliderReleased.connect(self._on_radius_released)

        seg, seg_l = segment_group_frame(self)
        self.faction_buttons: dict[Faction | None, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for fac, label, tip in (
            (None, "Auto", "Neutral / Auto faction ownership (assigned by nearest base)."),
            (Faction.BE, "BE", "Assign this build plot to Brenodi Empire (BE)."),
            (Faction.NF, "NF", "Assign this build plot to Northern Faction (NF)."),
        ):
            btn = _make_seg_button(seg, label, tip)
            btn.clicked.connect(lambda _c=False, f=fac: self.faction_committed.emit(f))
            group.addButton(btn)
            seg_l.addWidget(btn)
            self.faction_buttons[fac] = btn
        self.faction_buttons[None].setChecked(True)
        layout.addWidget(self.radius_slider)
        layout.addWidget(seg)
        self.setVisible(False)

    def _on_radius_changed(self, step: int) -> None:
        radius = float(step) * BUILD_PLOT_RADIUS_STEP_HU
        self.radius_slider.set_display_text("Radius", f"{radius:.0f}")
        (self.radius_previewed if self.radius_slider.isSliderDown() else self.radius_committed).emit(radius)

    def _on_radius_released(self) -> None:
        radius = float(self.radius_slider.value()) * BUILD_PLOT_RADIUS_STEP_HU
        self.radius_slider.set_display_text("Radius", f"{radius:.0f}")
        self.radius_committed.emit(radius)

    def set_radius_preview_display(self, radius_hu: float) -> None:
        step = max(
            self.radius_slider.minimum(),
            min(self.radius_slider.maximum(), round(float(radius_hu) / BUILD_PLOT_RADIUS_STEP_HU)),
        )
        was = self.radius_slider.blockSignals(True)
        self.radius_slider.setValue(step)
        self.radius_slider.blockSignals(was)
        self.radius_slider.set_display_text("Radius", f"{float(radius_hu):.0f}")

    def set_build_plot(self, plot: BuildPlot | None) -> None:
        self.setVisible(plot is not None)
        if plot is None:
            return
        step = max(self.radius_slider.minimum(), min(self.radius_slider.maximum(), round(float(plot.radius_hu) / BUILD_PLOT_RADIUS_STEP_HU)))
        was = self.radius_slider.blockSignals(True)
        self.radius_slider.setValue(step)
        self.radius_slider.blockSignals(was)
        self.radius_slider.set_display_text("Radius", f"{float(plot.radius_hu):.0f}")
        btn = self.faction_buttons.get(plot.faction)
        if btn is not None:
            b_was = btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(b_was)


class PropZoneInlineEditor(QFrame):
    """Inline studio controls for editing a selected PropZone's type, custom mix, and density."""

    kind_committed = Signal(object)  # PropZoneKind
    density_committed = Signal(float)
    mix_committed = Signal(tuple)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("selectionInlineStrip")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._current_mix: tuple = ()
        self._current_kind: PropZoneKind = PropZoneKind.FOREST
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        seg, seg_l = segment_group_frame(self)
        self.kind_buttons: dict[PropZoneKind, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for zkind, label, tip in (
            (PropZoneKind.FOREST, "Forest", "Convert zone to additive Forest zone."),
            (PropZoneKind.BUSH, "Bush", "Convert zone to additive Bush zone."),
            (PropZoneKind.ROCK, "Rock", "Convert zone to additive Rock zone."),
            (PropZoneKind.EXCLUSION, "Exclusion", "Convert zone to Exclusion clearing (removes all props inside)."),
        ):
            btn = _make_seg_button(seg, label, tip)
            btn.clicked.connect(lambda _c=False, k=zkind: self._on_kind_clicked(k))
            group.addButton(btn)
            seg_l.addWidget(btn)
            self.kind_buttons[zkind] = btn
        self.kind_buttons[PropZoneKind.FOREST].setChecked(True)

        self.mix_button = QPushButton("Mix…", self)
        self.mix_button.setObjectName("toolOptionAction")
        self.mix_button.setIcon(option_bar_icon("mix", 13))
        self.mix_button.setIconSize(QSize(13, 13))
        self.mix_button.setFixedHeight(26)
        self.mix_button.setToolTip("Edit weighted multi-model mix ratios for this Prop Zone.")
        self.mix_button.clicked.connect(self._open_mix_dialog)

        self.density_slider = make_scrub_slider(
            self, minimum=2, maximum=30, value=10, width=116,
            tooltip="Prop density multiplier for this additive Prop Zone (double-click resets to 1.0×).",
            default_value=10,
        )
        self.density_slider.set_display_text("Density", "1.0×")
        self.density_slider.valueChanged.connect(self._on_density_changed)
        self.density_slider.sliderReleased.connect(self._on_density_released)

        for w in (seg, self.mix_button, self.density_slider):
            layout.addWidget(w)
        self.setVisible(False)

    def _on_kind_clicked(self, kind: PropZoneKind) -> None:
        self._current_kind = kind
        is_additive = kind is not PropZoneKind.EXCLUSION
        self.mix_button.setVisible(is_additive)
        self.density_slider.setVisible(is_additive)
        self.kind_committed.emit(kind)

    def _on_density_changed(self, step: int) -> None:
        density = round(float(step) * 0.1, 2)
        self.density_slider.set_display_text("Density", f"{density:.1f}×")
        if not self.density_slider.isSliderDown():
            self.density_committed.emit(density)

    def _on_density_released(self) -> None:
        density = round(float(self.density_slider.value()) * 0.1, 2)
        self.density_slider.set_display_text("Density", f"{density:.1f}×")
        self.density_committed.emit(density)

    def _open_mix_dialog(self) -> None:
        from .prop_mix_dialog import PropMixDialog

        dlg = PropMixDialog(self._current_mix, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._current_mix = tuple(dlg.mix_entries())
            self._update_mix_label()
            self.mix_committed.emit(self._current_mix)

    def _update_mix_label(self) -> None:
        self.mix_button.setText(f"Mix ({len(self._current_mix)})…" if self._current_mix else "Mix…")

    def set_prop_zone(self, zone: PropZone | None) -> None:
        self.setVisible(zone is not None)
        if zone is None:
            return
        self._current_kind = zone.kind
        self._current_mix = tuple(zone.mix)
        btn = self.kind_buttons.get(zone.kind)
        if btn is not None:
            b_was = btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(b_was)
        is_additive = zone.kind is not PropZoneKind.EXCLUSION
        self.mix_button.setVisible(is_additive)
        self.density_slider.setVisible(is_additive)
        self._update_mix_label()
        step = max(self.density_slider.minimum(), min(self.density_slider.maximum(), round(float(zone.density) * 10.0)))
        was = self.density_slider.blockSignals(True)
        self.density_slider.setValue(step)
        self.density_slider.blockSignals(was)
        self.density_slider.set_display_text("Density", f"{float(zone.density):.1f}×")


_MAP_ZONE_DAMAGE_STEPS: tuple[int, ...] = (50, 100, 200, 500, 1000)
_MAP_ZONE_NAV_TAG_KINDS: frozenset[MapZoneKind] = frozenset(
    {MapZoneKind.NAV_AVOID, MapZoneKind.NAV_PREFER}
)


class MapZoneInlineEditor(QWidget):
    """Inline studio editor for selected procedural ``MapZone`` team, damage, and bot ``nav_tags``."""

    zone_updated = Signal(dict)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._syncing = False
        self._current_damage: int = DEFAULT_HURT_DAMAGE
        self._current_nav_tags: str = ""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.team_seg, team_l = segment_group_frame(self)
        self.team_buttons: dict[str, QToolButton] = {}
        team_group = QButtonGroup(self)
        team_group.setExclusive(True)
        for code, lbl, tip in (
            ("ALL", "All", "Apply this zone to all teams."),
            ("BE", "BE", "Apply this zone to Brenodi Empire (BE)."),
            ("NF", "NF", "Apply this zone to Northern Faction (NF)."),
        ):
            btn = _make_seg_button(self.team_seg, lbl, tip)
            btn.clicked.connect(lambda _c=False, t=code: self._on_team_clicked(t))
            team_group.addButton(btn)
            team_l.addWidget(btn)
            self.team_buttons[code] = btn
        self.team_buttons["ALL"].setChecked(True)

        self.damage_button = QToolButton(self)
        self.damage_button.setObjectName("toolOptionChip")
        self.damage_button.setFixedHeight(26)
        self.damage_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.damage_button.setText(f"{DEFAULT_HURT_DAMAGE} DMG")
        self.damage_button.setToolTip("Cycle trigger_hurt damage per tick (50 / 100 / 200 / 500 / 1000).")
        self.damage_button.clicked.connect(self._cycle_damage)

        self.nav_tags_label = QLabel("Tags", self)
        self.nav_tags_label.setObjectName("toolOptionLabel")
        self.nav_tags_edit = QLineEdit(self)
        self.nav_tags_edit.setObjectName("toolOptionInput")
        self.nav_tags_edit.setFixedHeight(24)
        self.nav_tags_edit.setFixedWidth(132)
        self.nav_tags_edit.setPlaceholderText("e.g. tank flank")
        self.nav_tags_edit.setToolTip(
            "Optional space-separated Source 'tags' keyvalue for func_nav_avoid / func_nav_prefer (Enter applies)."
        )
        self.nav_tags_edit.editingFinished.connect(self._on_nav_tags_finished)

        self.nav_tags_menu_button = QToolButton(self)
        self.nav_tags_menu_button.setObjectName("toolOptionChip")
        self.nav_tags_menu_button.setFixedHeight(26)
        self.nav_tags_menu_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.nav_tags_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.nav_tags_menu_button.setText("+ Tags ▾")
        self.nav_tags_menu_button.setToolTip("Quick-toggle common Empires bot navigation tags.")
        self.nav_tags_menu = QMenu(self.nav_tags_menu_button)
        self.nav_tag_actions: dict[str, QAction] = {}
        for tag in COMMON_EMPIRES_NAV_TAGS:
            act = QAction(tag, self.nav_tags_menu)
            act.setCheckable(True)
            act.triggered.connect(lambda _c=False, t=tag: self._on_nav_tag_toggled(t))
            self.nav_tags_menu.addAction(act)
            self.nav_tag_actions[tag] = act
        self.nav_tags_menu_button.setMenu(self.nav_tags_menu)

        for w in (
            self.team_seg,
            self.damage_button,
            self.nav_tags_label,
            self.nav_tags_edit,
            self.nav_tags_menu_button,
        ):
            layout.addWidget(w)
        self.setVisible(False)

    def _on_team_clicked(self, team: str) -> None:
        if not self._syncing:
            self.zone_updated.emit({"team": team})

    def _cycle_damage(self) -> None:
        if self._syncing:
            return
        try:
            idx = _MAP_ZONE_DAMAGE_STEPS.index(self._current_damage)
            nxt = _MAP_ZONE_DAMAGE_STEPS[(idx + 1) % len(_MAP_ZONE_DAMAGE_STEPS)]
        except ValueError:
            nxt = DEFAULT_HURT_DAMAGE
        self._current_damage = nxt
        self.damage_button.setText(f"{nxt} DMG")
        self.zone_updated.emit({"damage": nxt})

    def _sync_tag_actions(self, tags_str: str) -> None:
        active = set(parse_nav_tags(tags_str))
        for tag, act in self.nav_tag_actions.items():
            was = act.blockSignals(True)
            act.setChecked(tag in active)
            act.blockSignals(was)

    def _on_nav_tags_finished(self) -> None:
        if self._syncing:
            return
        formatted = format_nav_tags(self.nav_tags_edit.text())
        if self.nav_tags_edit.text() != formatted:
            was = self.nav_tags_edit.blockSignals(True)
            self.nav_tags_edit.setText(formatted)
            self.nav_tags_edit.blockSignals(was)
        self._sync_tag_actions(formatted)
        if formatted != self._current_nav_tags:
            self._current_nav_tags = formatted
            self.zone_updated.emit({"nav_tags": formatted})

    def _on_nav_tag_toggled(self, tag: str) -> None:
        if self._syncing:
            return
        updated = toggle_nav_tag(self.nav_tags_edit.text(), tag)
        self._syncing = True
        try:
            self.nav_tags_edit.setText(updated)
            self._sync_tag_actions(updated)
            self._current_nav_tags = updated
        finally:
            self._syncing = False
        self.zone_updated.emit({"nav_tags": updated})

    def set_map_zone(self, zone: MapZone | None) -> bool:
        """Sync controls for *zone* and return True when at least one inline control is shown."""

        if zone is None:
            self.setVisible(False)
            return False
        show_team = bool(zone.spec.supports_team)
        show_dmg = zone.kind is MapZoneKind.TRIGGER_HURT
        show_tags = zone.kind in _MAP_ZONE_NAV_TAG_KINDS
        has_any = show_team or show_dmg or show_tags
        self.setVisible(has_any)
        if not has_any:
            return False

        self._syncing = True
        try:
            self.team_seg.setVisible(show_team)
            if show_team:
                btn = self.team_buttons.get(zone.team) or self.team_buttons["ALL"]
                btn.setChecked(True)
            self.damage_button.setVisible(show_dmg)
            self._current_damage = int(zone.damage)
            self.damage_button.setText(f"{self._current_damage} DMG")
            self.nav_tags_label.setVisible(show_tags)
            self.nav_tags_edit.setVisible(show_tags)
            self.nav_tags_menu_button.setVisible(show_tags)
            self._current_nav_tags = format_nav_tags(zone.nav_tags)
            self.nav_tags_edit.setText(self._current_nav_tags)
            self._sync_tag_actions(self._current_nav_tags)
        finally:
            self._syncing = False
        return True


_TUNING_MULT_STEP = 0.1
_TUNING_MULT_MAX_STEP = 30  # 3.0×
_FLOOR_UNDULATION_MAX_HU = 1000.0


class ElementTuningButton(QToolButton):
    """Compact popover button for per-route / per-junction local floor undulation & prop multipliers."""

    tuning_committed = Signal(dict)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("toolOptionChip")
        self.setCheckable(False)
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setText("Tuning ▾")
        self._syncing = False
        self._global_floor_hu = 0.0
        self._element_kind = "route"

        self.menu_popup = QMenu(self)
        panel = QFrame(self.menu_popup)
        panel.setObjectName("selectionTuningPopover")
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(6)

        self.header_label = QLabel("Route Tuning", panel)
        self.header_label.setStyleSheet("font-weight: 600;")
        outer.addWidget(self.header_label)

        hint = QLabel(
            "Local Floor undulation overrides global long-wavelength swells (distinct from fine Var bumps). "
            "Prop sliders scale local density around this element.",
            panel,
        )
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        hint.setMaximumWidth(270)
        outer.addWidget(hint)

        self.floor_override_check = QCheckBox("Override global floor undulation", panel)
        self.floor_override_check.setToolTip(
            "Unchecked: inherits the map's global Floor undulation (HU). Checked: uses a custom swell amplitude here."
        )
        outer.addWidget(self.floor_override_check)

        floor_row = QHBoxLayout()
        floor_row.setContentsMargins(0, 0, 0, 0)
        floor_row.setSpacing(6)
        self.floor_spin = QDoubleSpinBox(panel)
        self.floor_spin.setRange(0.0, _FLOOR_UNDULATION_MAX_HU)
        self.floor_spin.setSingleStep(16.0)
        self.floor_spin.setDecimals(0)
        self.floor_spin.setSuffix(" HU")
        self.floor_spin.setToolTip("Local floor undulation amplitude in HU (0 = smooth out global floor swells here).")
        self.floor_auto_button = QPushButton("Auto", panel)
        self.floor_auto_button.setToolTip("Reset to inherit the map's global Floor undulation.")
        floor_row.addWidget(self.floor_spin, 1)
        floor_row.addWidget(self.floor_auto_button, 0)
        outer.addLayout(floor_row)

        self.global_floor_hint = QLabel("Global floor undulation: 0 HU", panel)
        self.global_floor_hint.setObjectName("hintLabel")
        outer.addWidget(self.global_floor_hint)

        self.tree_slider = make_scrub_slider(
            panel, minimum=0, maximum=_TUNING_MULT_MAX_STEP, value=10, width=248,
            tooltip="Local tree density multiplier (0.0× clears trees here, 1.0× default, up to 3.0×; double-click resets).",
            default_value=10,
        )
        self.rock_slider = make_scrub_slider(
            panel, minimum=0, maximum=_TUNING_MULT_MAX_STEP, value=10, width=248,
            tooltip="Local rock density multiplier (0.0× clears rocks here, 1.0× default, up to 3.0×; double-click resets).",
            default_value=10,
        )
        self.bush_slider = make_scrub_slider(
            panel, minimum=0, maximum=_TUNING_MULT_MAX_STEP, value=10, width=248,
            tooltip="Local bush density multiplier (0.0× clears bushes here, 1.0× default, up to 3.0×; double-click resets).",
            default_value=10,
        )
        for lbl, slider in (("Trees", self.tree_slider), ("Rocks", self.rock_slider), ("Bushes", self.bush_slider)):
            slider.set_display_text(lbl, "1.0×")
            outer.addWidget(slider)

        self.reset_button = QPushButton("Reset Local Tuning", panel)
        self.reset_button.setToolTip("Restore Auto floor undulation and 1.0× prop multipliers on this element.")
        outer.addWidget(self.reset_button)

        action = QWidgetAction(self.menu_popup)
        action.setDefaultWidget(panel)
        self.menu_popup.addAction(action)
        self.setMenu(self.menu_popup)

        self.floor_override_check.toggled.connect(self._on_floor_override_toggled)
        self.floor_spin.editingFinished.connect(self._emit_current)
        self.floor_auto_button.clicked.connect(self._reset_floor_to_auto)
        for lbl, slider in (("Trees", self.tree_slider), ("Rocks", self.rock_slider), ("Bushes", self.bush_slider)):
            slider.valueChanged.connect(lambda v, s=slider, t=lbl: self._on_mult_changed(s, t, v))
            slider.sliderReleased.connect(self._emit_current)
        self.reset_button.clicked.connect(self._reset_all)
        self.setVisible(False)

    def _on_floor_override_toggled(self, checked: bool) -> None:
        self.floor_spin.setEnabled(checked)
        self.floor_auto_button.setEnabled(checked)
        if not self._syncing:
            self._emit_current()

    def _reset_floor_to_auto(self) -> None:
        if self.floor_override_check.isChecked():
            self.floor_override_check.setChecked(False)
        else:
            self._emit_current()

    def _on_mult_changed(self, slider, label: str, step: int) -> None:
        slider.set_display_text(label, f"{step * _TUNING_MULT_STEP:.1f}×")
        if not self._syncing and not slider.isSliderDown():
            self._emit_current()

    def _reset_all(self) -> None:
        self._syncing = True
        try:
            self.floor_override_check.setChecked(False)
            self.floor_spin.setEnabled(False)
            self.floor_auto_button.setEnabled(False)
            self.floor_spin.setValue(self._global_floor_hu)
            for lbl, slider in (("Trees", self.tree_slider), ("Rocks", self.rock_slider), ("Bushes", self.bush_slider)):
                slider.setValue(10)
                slider.set_display_text(lbl, "1.0×")
        finally:
            self._syncing = False
        self._emit_current()

    def payload(self) -> dict[str, object]:
        override_floor = self.floor_override_check.isChecked()
        return {
            "prop_tree_multiplier": round(self.tree_slider.value() * _TUNING_MULT_STEP, 2),
            "prop_rock_multiplier": round(self.rock_slider.value() * _TUNING_MULT_STEP, 2),
            "prop_bush_multiplier": round(self.bush_slider.value() * _TUNING_MULT_STEP, 2),
            "floor_undulation_hu": float(self.floor_spin.value()) if override_floor else None,
            "clear_floor_undulation": not override_floor,
        }

    def _emit_current(self) -> None:
        if self._syncing:
            return
        data = self.payload()
        self._update_button_summary(
            float(data["prop_tree_multiplier"]),
            float(data["prop_rock_multiplier"]),
            float(data["prop_bush_multiplier"]),
            data["floor_undulation_hu"],  # type: ignore[arg-type]
        )
        self.tuning_committed.emit(data)

    def _update_button_summary(
        self, tree_m: float, rock_m: float, bush_m: float, floor_u: float | None
    ) -> None:
        tags: list[str] = []
        if abs(tree_m - 1.0) > 1e-4:
            tags.append(f"T{tree_m:g}×")
        if abs(rock_m - 1.0) > 1e-4:
            tags.append(f"R{rock_m:g}×")
        if abs(bush_m - 1.0) > 1e-4:
            tags.append(f"B{bush_m:g}×")
        if floor_u is not None:
            tags.append(f"F{floor_u:.0f}")
        self.setText(f"Tuning · {' '.join(tags)} ▾" if tags else "Tuning ▾")
        floor_txt = f"{floor_u:.0f} HU (local)" if floor_u is not None else f"Auto ({self._global_floor_hu:.0f} HU global)"
        self.setToolTip(
            f"{self._element_kind.title()} tuning — Trees {tree_m:.1f}× · Rocks {rock_m:.1f}× · "
            f"Bushes {bush_m:.1f}× · Floor undulation: {floor_txt}"
        )

    def set_element(self, element, *, element_kind: str, global_floor_relief_hu: float = 0.0) -> None:
        visible = element is not None
        self.setVisible(visible)
        if not visible:
            return
        self._element_kind = element_kind
        self._global_floor_hu = max(0.0, float(global_floor_relief_hu))
        self.header_label.setText(f"{element_kind.title()} Tuning")
        self.global_floor_hint.setText(f"Global floor undulation: {self._global_floor_hu:.0f} HU")
        tree_m = max(0.0, float(element.prop_tree_multiplier))
        rock_m = max(0.0, float(element.prop_rock_multiplier))
        bush_m = max(0.0, float(element.prop_bush_multiplier))
        floor_u = element.floor_undulation_hu
        self._syncing = True
        try:
            has_floor = floor_u is not None
            self.floor_override_check.setChecked(has_floor)
            self.floor_spin.setEnabled(has_floor)
            self.floor_auto_button.setEnabled(has_floor)
            self.floor_spin.setValue(float(floor_u) if has_floor else self._global_floor_hu)
            for lbl, slider, val in (
                ("Trees", self.tree_slider, tree_m),
                ("Rocks", self.rock_slider, rock_m),
                ("Bushes", self.bush_slider, bush_m),
            ):
                step = max(0, min(_TUNING_MULT_MAX_STEP, round(val / _TUNING_MULT_STEP)))
                slider.setValue(step)
                slider.set_display_text(lbl, f"{val:.1f}×")
        finally:
            self._syncing = False
        self._update_button_summary(tree_m, rock_m, bush_m, floor_u)


class SelectionContextBar(QWidget):
    """Owns the selection identity chip, all inline object editors, and right-pinned quick actions."""

    route_type_changed = Signal(str)
    route_width_previewed = Signal(float)
    route_width_committed = Signal(float)
    route_variation_committed = Signal(float)
    route_tuning_committed = Signal(dict)
    route_bend_requested = Signal()

    junction_height_committed = Signal(float)
    junction_radius_previewed = Signal(float)
    junction_radius_committed = Signal(float)
    junction_radius_reset_requested = Signal()
    junction_variation_committed = Signal(float)
    junction_tuning_committed = Signal(dict)

    resource_height_committed = Signal(float)
    resource_radius_previewed = Signal(float)
    resource_radius_committed = Signal(float)
    resource_radius_reset_requested = Signal()
    resource_value_committed = Signal(float)
    base_height_committed = Signal(float)
    base_radius_previewed = Signal(float)
    base_radius_committed = Signal(float)
    base_radius_reset_requested = Signal()
    base_starter_buildings_reset_requested = Signal()

    starter_yaw_previewed = Signal(float)
    starter_yaw_committed = Signal(float)
    starter_z_offset_previewed = Signal(float)
    starter_z_offset_committed = Signal(float)
    starter_reset_requested = Signal()

    build_plot_radius_previewed = Signal(float)
    build_plot_radius_committed = Signal(float)
    build_plot_faction_committed = Signal(object)

    prop_zone_kind_committed = Signal(object)
    prop_zone_density_committed = Signal(float)
    prop_zone_mix_committed = Signal(tuple)

    map_zone_updated = Signal(dict)

    mprefab_yaw_changed = Signal(float)
    mprefab_z_offset_changed = Signal(float)
    mprefab_scale_previewed = Signal(float)
    mprefab_scale_committed = Signal(float)
    mprefab_scale_cancelled = Signal()
    mprefab_solid_toggled = Signal(bool)
    mprefab_vis_toggled = Signal(bool)
    mprefab_zones_toggled = Signal(bool)
    mprefab_carve_pocket_requested = Signal()

    duplicate_selection_requested = Signal()
    mirror_selection_requested = Signal()
    focus_selection_requested = Signal()
    delete_selection_requested = Signal()

    def __init__(self, parent: QWidget, *, strip_parent: QWidget, actions_parent: QWidget):
        super().__init__(parent)
        self.setVisible(False)
        self._compact_actions = False

        self.selection_chip = QFrame(strip_parent)
        self.selection_chip.setObjectName("selectionIdentityChip")
        self.selection_chip.setFixedHeight(26)
        self.selection_chip.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        chip_l = QHBoxLayout(self.selection_chip)
        chip_l.setContentsMargins(8, 0, 9, 0)
        chip_l.setSpacing(6)
        self.selection_dot = SelectionDot(self.selection_chip)
        self.selection_label = QLabel("", self.selection_chip)
        self.selection_label.setObjectName("selectionIdentityLabel")
        self.selection_label.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        chip_l.addWidget(self.selection_dot)
        chip_l.addWidget(self.selection_label)
        self.selection_chip.setVisible(False)

        self.selection_divider = bar_divider(strip_parent)
        self.selection_divider.setVisible(False)

        self.inline_container = QWidget(strip_parent)
        inline_l = QHBoxLayout(self.inline_container)
        inline_l.setContentsMargins(0, 0, 0, 0)
        inline_l.setSpacing(6)

        self.route_inspector = RouteInspector(self.inline_container, embedded=True)
        self.junction_inspector = JunctionInspector(self.inline_container, embedded=True)
        self.element_tuning_button = ElementTuningButton(self.inline_container)
        self.resource_inspector = ResourceInspector(self.inline_container, embedded=True)
        self.base_inspector = BaseInspector(self.inline_container, embedded=True)
        self.starter_building_editor = StarterBuildingInlineEditor(self.inline_container)
        self.build_plot_editor = BuildPlotInlineEditor(self.inline_container)
        self.prop_zone_editor = PropZoneInlineEditor(self.inline_container)
        self.map_zone_editor = MapZoneInlineEditor(self.inline_container)
        self.mprefab_editor = MprefabInlineEditor(self.inline_container)
        for ed in (
            self.route_inspector, self.junction_inspector, self.element_tuning_button,
            self.resource_inspector, self.base_inspector, self.starter_building_editor,
            self.build_plot_editor, self.prop_zone_editor, self.map_zone_editor, self.mprefab_editor,
        ):
            inline_l.addWidget(ed, 0, Qt.AlignmentFlag.AlignVCenter)
        self.inline_container.setVisible(False)
        self._tuning_target_kind: str | None = None

        self.route_inspector.route_type_changed.connect(self.route_type_changed)
        self.route_inspector.width_previewed.connect(self.route_width_previewed)
        self.route_inspector.width_committed.connect(self.route_width_committed)
        self.route_inspector.height_variation_committed.connect(self.route_variation_committed)
        self.route_inspector.bend_requested.connect(self.route_bend_requested)
        self.junction_inspector.height_committed.connect(self.junction_height_committed)
        self.junction_inspector.radius_previewed.connect(self.junction_radius_previewed)
        self.junction_inspector.radius_committed.connect(self.junction_radius_committed)
        self.junction_inspector.radius_reset_requested.connect(self.junction_radius_reset_requested)
        self.junction_inspector.height_variation_committed.connect(self.junction_variation_committed)
        self.element_tuning_button.tuning_committed.connect(self._on_element_tuning_committed)
        self.resource_inspector.height_committed.connect(self.resource_height_committed)
        self.resource_inspector.radius_previewed.connect(self.resource_radius_previewed)
        self.resource_inspector.radius_committed.connect(self.resource_radius_committed)
        self.resource_inspector.radius_reset_requested.connect(self.resource_radius_reset_requested)
        self.resource_inspector.value_multiplier_committed.connect(self.resource_value_committed)
        self.base_inspector.height_committed.connect(self.base_height_committed)
        self.base_inspector.radius_previewed.connect(self.base_radius_previewed)
        self.base_inspector.radius_committed.connect(self.base_radius_committed)
        self.base_inspector.radius_reset_requested.connect(self.base_radius_reset_requested)
        self.base_inspector.starter_buildings_reset_requested.connect(self.base_starter_buildings_reset_requested)
        self.starter_building_editor.yaw_previewed.connect(self.starter_yaw_previewed)
        self.starter_building_editor.yaw_committed.connect(self.starter_yaw_committed)
        self.starter_building_editor.z_offset_previewed.connect(self.starter_z_offset_previewed)
        self.starter_building_editor.z_offset_committed.connect(self.starter_z_offset_committed)
        self.starter_building_editor.reset_requested.connect(self.starter_reset_requested)
        self.build_plot_editor.radius_previewed.connect(self.build_plot_radius_previewed)
        self.build_plot_editor.radius_committed.connect(self.build_plot_radius_committed)
        self.build_plot_editor.faction_committed.connect(self.build_plot_faction_committed)
        self.prop_zone_editor.kind_committed.connect(self.prop_zone_kind_committed)
        self.prop_zone_editor.density_committed.connect(self.prop_zone_density_committed)
        self.prop_zone_editor.mix_committed.connect(self.prop_zone_mix_committed)
        self.map_zone_editor.zone_updated.connect(self.map_zone_updated)
        self.mprefab_editor.yaw_changed.connect(self.mprefab_yaw_changed)
        self.mprefab_editor.z_offset_changed.connect(self.mprefab_z_offset_changed)
        self.mprefab_editor.scale_previewed.connect(self.mprefab_scale_previewed)
        self.mprefab_editor.scale_committed.connect(self.mprefab_scale_committed)
        self.mprefab_editor.scale_cancelled.connect(self.mprefab_scale_cancelled)
        self.mprefab_editor.solid_toggled.connect(self.mprefab_solid_toggled)
        self.mprefab_editor.vis_toggled.connect(self.mprefab_vis_toggled)
        self.mprefab_editor.zones_toggled.connect(self.mprefab_zones_toggled)
        self.mprefab_editor.carve_pocket_requested.connect(self.mprefab_carve_pocket_requested)

        self.actions_divider = bar_divider(actions_parent)
        self.actions_divider.setVisible(False)
        self.actions_container = QWidget(actions_parent)
        act_l = QHBoxLayout(self.actions_container)
        act_l.setContentsMargins(0, 0, 0, 0)
        act_l.setSpacing(4)

        self.duplicate_button = self._make_quick_btn(
            self.actions_container, "Duplicate", "duplicate",
            "Duplicate selected object(s) with slight offset · Ctrl+Z undoes.",
        )
        self.duplicate_button.clicked.connect(self.duplicate_selection_requested)
        self.mirror_button = self._make_quick_btn(
            self.actions_container, "Mirror", "mirror_sym",
            "Mirror / sync selected object(s) onto the symmetric counterpart side · Ctrl+Z undoes.",
        )
        self.mirror_button.clicked.connect(self.mirror_selection_requested)
        self.focus_button = self._make_quick_btn(
            self.actions_container, "Focus", "focus_cam", "Focus camera on selected object (F).",
        )
        self.focus_button.clicked.connect(self.focus_selection_requested)

        self._quick_buttons = (self.duplicate_button, self.mirror_button, self.focus_button)
        for btn in self._quick_buttons:
            btn.setVisible(False)
            act_l.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.actions_container.setVisible(False)

    @staticmethod
    def _make_quick_btn(parent: QWidget, text: str, icon_name: str, tip: str) -> QToolButton:
        btn = QToolButton(parent)
        btn.setObjectName("toolOptionChip")
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        btn.setIcon(selection_bar_icon(icon_name, 13))
        btn.setIconSize(QSize(13, 13))
        btn.setText(text)
        btn.setToolTip(tip)
        btn.setFixedHeight(26)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return btn

    def has_inline_editor_visible(self) -> bool:
        return not self.inline_container.isHidden()

    def has_any_visible(self) -> bool:
        return (not self.selection_chip.isHidden()) or (not self.inline_container.isHidden()) or (not self.actions_container.isHidden())

    def sync_selection(
        self,
        tool: EditorTool,
        controller,
        selections: Sequence[Selection],
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
        vmf_backend=None,
        vmf_selected_object_id: str | None = None,
        vmf_selected_object_ids: Sequence[str] = (),
        has_extra_tool_controls: bool = False,
        starter_building_boxes: dict[str, object] | None = None,
    ) -> SelectionContextInfo:
        """Populate chip, matching inline inspector strip, and right-pinned quick actions."""

        is_select = tool is EditorTool.SELECT
        info = describe_unified_selection_context(
            controller, selections if is_select else (),
            vmf_backend=vmf_backend,
            vmf_selected_object_id=vmf_selected_object_id if is_select else None,
            vmf_selected_object_ids=vmf_selected_object_ids if is_select else (),
            starter_building_boxes=starter_building_boxes,
        )
        is_vmf = vmf_backend is not None and not vmf_backend.capabilities.supports_procedural_generation
        single = selections[0] if (is_select and not is_vmf and len(selections) == 1) else None
        state = controller.draft_state
        max_h = max(512.0, float(state.terrain_settings.terrain_height_hu or 2048.0))

        route = junction = resource = base = build_plot = prop_zone = map_zone = starter_sel = mprefab_inst = None
        if single is not None:
            try:
                if single.kind is SelectionKind.ROUTE:
                    route = controller.route(single.object_id)
                elif single.kind is SelectionKind.JUNCTION:
                    junction = controller.junction(single.object_id)
                elif single.kind is SelectionKind.RESOURCE:
                    resource = controller.resource(single.object_id)
                elif single.kind is SelectionKind.BASE:
                    base = controller.base(single.object_id)
                elif single.kind is SelectionKind.STARTER_BUILDING:
                    starter_sel = single.object_id
                elif single.kind is SelectionKind.BUILD_PLOT:
                    build_plot = controller.build_plot(single.object_id)
                elif single.kind is SelectionKind.PROP_ZONE:
                    prop_zone = next((z for z in state.prop_zones if z.zone_id == single.object_id), None)
                elif single.kind is SelectionKind.MAP_ZONE:
                    map_zone = next((z for z in state.map_zones if z.zone_id == single.object_id), None)
                elif single.kind is SelectionKind.MPREFAB:
                    mprefab_inst = next((m for m in state.mprefab_instances if m.instance_id == single.object_id), None)
            except (StopIteration, ValueError):
                pass

        self.route_inspector.set_route(route)
        self.junction_inspector.set_junction(
            junction, default_radius_hu=float(state.terrain_settings.junction_basin_radius_hu or 640.0),
            max_height_hu=max_h,
            warning_text=node_ramp_warning(state, "JUNCTION", junction.junction_id) if junction is not None else "",
        )
        global_floor_hu = float(state.terrain_settings.floor_relief_hu or 0.0)
        if route is not None:
            self._tuning_target_kind = "route"
            self.element_tuning_button.set_element(route, element_kind="route", global_floor_relief_hu=global_floor_hu)
        elif junction is not None:
            self._tuning_target_kind = "junction"
            self.element_tuning_button.set_element(junction, element_kind="junction", global_floor_relief_hu=global_floor_hu)
        else:
            self._tuning_target_kind = None
            self.element_tuning_button.set_element(None, element_kind="route", global_floor_relief_hu=global_floor_hu)
        self.resource_inspector.set_resource(
            resource,
            default_radius_hu=float(state.terrain_settings.resource_pad_radius_hu or 512.0),
            max_height_hu=max_h,
            warning_text=node_ramp_warning(state, "RESOURCE", resource.resource_id) if resource is not None else "",
        )
        from core import commander_asymmetry_warning, parse_starter_building_id

        cv_warn = commander_asymmetry_warning(state) or ""
        base_warn = node_ramp_warning(state, "BASE", base.faction.value) if base is not None else ""
        if cv_warn and base is not None:
            base_warn = f"{base_warn} · {cv_warn}" if base_warn else cv_warn
        has_base_starter_ov = (
            base is not None
            and any(ov.faction is base.faction for ov in state.starter_building_overrides)
        )
        self.base_inspector.set_base(
            base,
            default_radius_hu=float(state.terrain_settings.base_pad_radius_hu or 2048.0),
            max_height_hu=max_h,
            warning_text=base_warn,
            has_starter_overrides=has_base_starter_ov,
        )
        if starter_sel is not None:
            box = starter_building_boxes.get(starter_sel) if starter_building_boxes else None
            sb_yaw = float(getattr(box, "yaw_degrees", 0.0)) if box is not None else 0.0
            sb_z = float(getattr(box, "z_offset_hu", 0.0)) if box is not None else 0.0
            sb_overridden = bool(getattr(box, "is_overridden", False)) if box is not None else False
            try:
                sb_fac, sb_kind = parse_starter_building_id(starter_sel)
                ov = controller.starter_building_override(sb_fac, sb_kind)
                if ov is not None:
                    sb_overridden = not ov.is_noop
                    if box is None:
                        sb_yaw = float(ov.yaw_degrees) if ov.yaw_degrees is not None else 0.0
                        sb_z = float(ov.z_offset_hu)
            except ValueError:
                pass
            self.starter_building_editor.set_starter_building(
                visible=True, yaw_degrees=sb_yaw, z_offset_hu=sb_z, is_overridden=sb_overridden, warning_text=cv_warn,
            )
        else:
            self.starter_building_editor.set_starter_building(visible=False)
        self.build_plot_editor.set_build_plot(build_plot)
        self.prop_zone_editor.set_prop_zone(prop_zone)
        has_map_zone_inline = self.map_zone_editor.set_map_zone(map_zone)
        mprefab_def = (
            next((d for d in state.mprefab_definitions if d.asset_id == mprefab_inst.asset_id), None)
            if mprefab_inst is not None
            else None
        )
        has_mprefab_inline = self.mprefab_editor.set_mprefab(
            mprefab_inst, mprefab_def, can_carve_pocket=(not is_vmf)
        )

        has_inline = (
            any(x is not None for x in (route, junction, resource, base, starter_sel, build_plot, prop_zone))
            or has_map_zone_inline
            or has_mprefab_inline
        )
        self.inline_container.setVisible(has_inline)

        show_dup, show_mir, show_foc = (
            is_select and info.can_duplicate,
            is_select and info.can_mirror,
            is_select and info.can_focus,
        )
        show_actions = show_dup or show_mir or show_foc
        show_chip = is_select and bool(info.label)
        self.selection_chip.setVisible(show_chip)
        self.selection_divider.setVisible(show_chip and (has_inline or has_extra_tool_controls))
        if show_chip:
            self.selection_dot.set_color(info.accent or BE_BLUE)
            self.selection_label.setText(info.label)
            self.selection_label.adjustSize()
            self.selection_chip.adjustSize()
            self.selection_chip.updateGeometry()

        if show_mir:
            eff_mode = symmetry_mode if symmetry_mode is not SymmetryMode.OFF else resolve_symmetry_mode(state, SymmetryMode.OFF)
            self.mirror_button.setToolTip(
                f"Mirror / sync selected object(s) across {_SYMMETRY_SHORT_LABELS.get(eff_mode, '180°')} symmetry · Ctrl+Z undoes."
            )

        self.duplicate_button.setVisible(show_dup)
        self.mirror_button.setVisible(show_mir)
        self.focus_button.setVisible(show_foc)
        self.actions_container.setVisible(show_actions)
        self.actions_divider.setVisible(show_actions and (show_chip or has_inline or has_extra_tool_controls))
        return info

    def sync_legacy_selection(
        self,
        tool: EditorTool,
        *,
        selection_label: str = "",
        selection_accent: str = "",
        selection_count: int = 0,
        can_delete: bool = False,
        has_extra_tool_controls: bool = False,
    ) -> None:
        """Fallback sync for callers invoking ``MapToolOptionsBar.show_for_tool`` without a controller."""

        del selection_count, can_delete
        is_select = tool is EditorTool.SELECT
        show_chip = is_select and bool(selection_label)
        self.inline_container.setVisible(False)
        self.selection_chip.setVisible(show_chip)
        self.selection_divider.setVisible(show_chip and has_extra_tool_controls)
        if show_chip:
            self.selection_dot.set_color(selection_accent or BE_BLUE)
            self.selection_label.setText(selection_label)
            self.selection_label.adjustSize()
            self.selection_chip.adjustSize()
        for btn in self._quick_buttons:
            btn.setVisible(False)
        self.actions_container.setVisible(False)
        self.actions_divider.setVisible(False)

    def preview_pad_radius(self, kind: SelectionKind, radius_hu: float) -> None:
        """Update inline radius ScrubSlider display live during 2D/3D handle drag without emitting commits."""

        if kind is SelectionKind.BASE:
            self.base_inspector.set_radius_preview_display(radius_hu)
        elif kind is SelectionKind.RESOURCE:
            self.resource_inspector.set_radius_preview_display(radius_hu)
        elif kind is SelectionKind.JUNCTION:
            self.junction_inspector.set_radius_preview_display(radius_hu)
        elif kind is SelectionKind.BUILD_PLOT:
            self.build_plot_editor.set_radius_preview_display(radius_hu)

    def _on_element_tuning_committed(self, payload: dict) -> None:
        if self._tuning_target_kind == "route":
            self.route_tuning_committed.emit(payload)
        elif self._tuning_target_kind == "junction":
            self.junction_tuning_committed.emit(payload)

    def set_compact_actions(self, compact: bool) -> None:
        compact = bool(compact)
        if compact == self._compact_actions:
            return
        self._compact_actions = compact
        style = Qt.ToolButtonStyle.ToolButtonIconOnly if compact else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        for btn in self._quick_buttons:
            btn.setToolButtonStyle(style)
            btn.setMinimumWidth(28 if compact else 0)
            btn.setMaximumWidth(28 if compact else 16777215)
            btn.updateGeometry()
        self.actions_container.layout().invalidate()
        self.actions_container.adjustSize()


__all__ = [
    "BUILD_PLOT_RADIUS_MAX_STEP",
    "BUILD_PLOT_RADIUS_MIN_STEP",
    "BUILD_PLOT_RADIUS_STEP_HU",
    "BaseInspector",
    "BuildPlotInlineEditor",
    "ElementTuningButton",
    "JunctionInspector",
    "MapZoneInlineEditor",
    "PropZoneInlineEditor",
    "ResourceInspector",
    "RouteInspector",
    "SelectionContextBar",
    "SelectionContextInfo",
    "StarterBuildingInlineEditor",
    "describe_unified_selection_context",
    "node_ramp_warning",
    "selection_bar_icon",
]
