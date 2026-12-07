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
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core import (
    BuildPlot,
    Faction,
    PropZone,
    PropZoneKind,
    SymmetryMode,
    resolve_symmetry_mode,
    validate_ramp_feasibility,
    validate_water_clearance,
)

from .branding import BE_BLUE, NF_RED, RESOURCE_GREEN
from .inspector_ui import BaseInspector, JunctionInspector, ResourceInspector, RouteInspector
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


def _selection_point_and_span(controller, sel: Selection) -> tuple[float, float, float] | None:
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
    except (StopIteration, ValueError):
        return None
    return None


def describe_unified_selection_context(
    controller,
    selections: Sequence[Selection],
    *,
    vmf_backend=None,
    vmf_selected_object_id: str | None = None,
) -> SelectionContextInfo:
    """Resolve chip label, accent, action capabilities, and camera focus target for 2D & 3D."""

    if vmf_backend is not None and not vmf_backend.capabilities.supports_procedural_generation:
        if not vmf_selected_object_id:
            return SelectionContextInfo()
        label, accent, count, can_del = describe_selection_context(
            controller, (), vmf_backend=vmf_backend, vmf_selected_object_id=vmf_selected_object_id,
        )
        obj = vmf_backend.objects.get(vmf_selected_object_id) if hasattr(vmf_backend, "objects") else None
        origin = getattr(obj, "origin", None) if obj is not None else None
        focus = (float(origin[0]), float(origin[1]), 1024.0) if (origin is not None and len(origin) >= 2) else None
        return SelectionContextInfo(
            label=label, accent=accent or BE_BLUE, deletable_count=count if can_del else 0,
            can_delete=can_del, can_duplicate=False, can_mirror=False, can_focus=focus is not None, focus_target=focus,
        )

    sel_tuple = tuple(selections)
    if not sel_tuple:
        return SelectionContextInfo()

    targets = [t for t in (_selection_point_and_span(controller, s) for s in sel_tuple) if t is not None]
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
            deletable_count=0, can_delete=False, can_duplicate=False, can_mirror=True,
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
        can_delete=can_del, can_duplicate=can_del, can_mirror=bool(label),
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


class BuildPlotInlineEditor(QFrame):
    """Inline studio controls for editing a selected BuildPlot's radius and faction ownership."""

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
        if not self.radius_slider.isSliderDown():
            self.radius_committed.emit(radius)

    def _on_radius_released(self) -> None:
        radius = float(self.radius_slider.value()) * BUILD_PLOT_RADIUS_STEP_HU
        self.radius_slider.set_display_text("Radius", f"{radius:.0f}")
        self.radius_committed.emit(radius)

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


class SelectionContextBar(QWidget):
    """Owns the selection identity chip, all inline object editors, and right-pinned quick actions."""

    route_type_changed = Signal(str)
    route_width_previewed = Signal(float)
    route_width_committed = Signal(float)
    route_variation_committed = Signal(float)
    route_bend_requested = Signal()

    junction_height_committed = Signal(float)
    junction_radius_previewed = Signal(float)
    junction_radius_committed = Signal(float)
    junction_radius_reset_requested = Signal()
    junction_variation_committed = Signal(float)

    resource_height_committed = Signal(float)
    resource_value_committed = Signal(float)
    base_height_committed = Signal(float)

    build_plot_radius_committed = Signal(float)
    build_plot_faction_committed = Signal(object)

    prop_zone_kind_committed = Signal(object)
    prop_zone_density_committed = Signal(float)
    prop_zone_mix_committed = Signal(tuple)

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
        self.resource_inspector = ResourceInspector(self.inline_container, embedded=True)
        self.base_inspector = BaseInspector(self.inline_container, embedded=True)
        self.build_plot_editor = BuildPlotInlineEditor(self.inline_container)
        self.prop_zone_editor = PropZoneInlineEditor(self.inline_container)
        for ed in (
            self.route_inspector, self.junction_inspector, self.resource_inspector,
            self.base_inspector, self.build_plot_editor, self.prop_zone_editor,
        ):
            inline_l.addWidget(ed, 0, Qt.AlignmentFlag.AlignVCenter)
        self.inline_container.setVisible(False)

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
        self.resource_inspector.height_committed.connect(self.resource_height_committed)
        self.resource_inspector.value_multiplier_committed.connect(self.resource_value_committed)
        self.base_inspector.height_committed.connect(self.base_height_committed)
        self.build_plot_editor.radius_committed.connect(self.build_plot_radius_committed)
        self.build_plot_editor.faction_committed.connect(self.build_plot_faction_committed)
        self.prop_zone_editor.kind_committed.connect(self.prop_zone_kind_committed)
        self.prop_zone_editor.density_committed.connect(self.prop_zone_density_committed)
        self.prop_zone_editor.mix_committed.connect(self.prop_zone_mix_committed)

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

        self.delete_selection_button = QPushButton("Delete", self.actions_container)
        self.delete_selection_button.setObjectName("toolOptionDanger")
        self.delete_selection_button.setIcon(
            option_bar_icon("trash", 14, normal_color=INK_DANGER, active_color=INK_DANGER_ACTIVE)
        )
        self.delete_selection_button.setIconSize(QSize(14, 14))
        self.delete_selection_button.setFixedHeight(26)
        self.delete_selection_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_selection_button.setToolTip("Delete selected object(s) (Del / X) · Ctrl+Z undoes.")
        self.delete_selection_button.clicked.connect(self.delete_selection_requested)

        self._quick_buttons = (self.duplicate_button, self.mirror_button, self.focus_button)
        for btn in (*self._quick_buttons, self.delete_selection_button):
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
        has_extra_tool_controls: bool = False,
    ) -> SelectionContextInfo:
        """Populate chip, matching inline inspector strip, and right-pinned quick actions."""

        is_select = tool is EditorTool.SELECT
        info = describe_unified_selection_context(
            controller, selections if is_select else (),
            vmf_backend=vmf_backend, vmf_selected_object_id=vmf_selected_object_id if is_select else None,
        )
        is_vmf = vmf_backend is not None and not vmf_backend.capabilities.supports_procedural_generation
        single = selections[0] if (is_select and not is_vmf and len(selections) == 1) else None
        state = controller.draft_state
        max_h = max(512.0, float(state.terrain_settings.terrain_height_hu or 2048.0))

        route = junction = resource = base = build_plot = prop_zone = None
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
                elif single.kind is SelectionKind.BUILD_PLOT:
                    build_plot = controller.build_plot(single.object_id)
                elif single.kind is SelectionKind.PROP_ZONE:
                    prop_zone = next((z for z in state.prop_zones if z.zone_id == single.object_id), None)
            except (StopIteration, ValueError):
                pass

        self.route_inspector.set_route(route)
        self.junction_inspector.set_junction(
            junction, default_radius_hu=float(state.terrain_settings.junction_basin_radius_hu or 640.0),
            max_height_hu=max_h,
            warning_text=node_ramp_warning(state, "JUNCTION", junction.junction_id) if junction is not None else "",
        )
        self.resource_inspector.set_resource(
            resource, max_height_hu=max_h,
            warning_text=node_ramp_warning(state, "RESOURCE", resource.resource_id) if resource is not None else "",
        )
        self.base_inspector.set_base(
            base, max_height_hu=max_h,
            warning_text=node_ramp_warning(state, "BASE", base.faction.value) if base is not None else "",
        )
        self.build_plot_editor.set_build_plot(build_plot)
        self.prop_zone_editor.set_prop_zone(prop_zone)

        has_inline = any(x is not None for x in (route, junction, resource, base, build_plot, prop_zone))
        self.inline_container.setVisible(has_inline)

        show_dup, show_mir, show_foc, show_del = (
            is_select and info.can_duplicate,
            is_select and info.can_mirror,
            is_select and info.can_focus,
            is_select and info.can_delete,
        )
        show_actions = show_dup or show_mir or show_foc or show_del
        show_chip = is_select and bool(info.label) and (has_inline or show_actions or has_extra_tool_controls)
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
        self.delete_selection_button.setVisible(show_del)
        if show_del:
            self.delete_selection_button.setText(f"Delete ({info.deletable_count})" if info.deletable_count > 1 else "Delete")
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

        is_select = tool is EditorTool.SELECT
        show_del = is_select and bool(can_delete)
        show_chip = is_select and bool(selection_label) and (show_del or has_extra_tool_controls)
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
        self.delete_selection_button.setVisible(show_del)
        if show_del:
            self.delete_selection_button.setText(f"Delete ({selection_count})" if selection_count > 1 else "Delete")
        self.actions_container.setVisible(show_del)
        self.actions_divider.setVisible(show_del and (has_extra_tool_controls or show_chip))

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
    "JunctionInspector",
    "PropZoneInlineEditor",
    "ResourceInspector",
    "RouteInspector",
    "SelectionContextBar",
    "SelectionContextInfo",
    "describe_unified_selection_context",
    "node_ramp_warning",
    "selection_bar_icon",
]
