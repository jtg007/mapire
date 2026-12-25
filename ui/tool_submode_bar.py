"""Vector tool icons, inline left-rail accordion drawer, and collapsed-rail flyout (AP 15b).

Provides:
- :func:`tool_icon`: crisp 2× oversampled monochrome vector icons for every ``EditorTool``.
- :func:`chevron_icon`: crisp 1.5 px vector expand/collapse chevron (``›`` / ``⌄``).
- :class:`ToolRailSubmodeDrawer`: indented inline accordion sub-mode list (+ flat ``[BE | NF]``
  team switcher for ``Bases & Buildings``) mounted directly below multi-tool group headers.
- :class:`ToolRailFlyoutPopup`: compact right-side studio flyout opened when clicking a
  multi-tool tile in the collapsed 48 px icon-only rail mode.

Contains zero ``source.*`` or ``tools.*`` imports and performs zero disk I/O.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .branding import BE_BLUE, NF_RED, RESOURCE_GREEN
from .tool_groups import (
    ToolGroupId,
    ToolGroupSpec,
    ToolSubModeSpec,
    escape_qt_mnemonic,
    is_submode_available,
    is_tool_available,
    submode_for_tool,
)
from .tool_option_icons import paint_swatch_icon
from .tools import EditorTool

_BE = QColor(BE_BLUE)
_NF = QColor(NF_RED)
_RESOURCE = QColor(RESOURCE_GREEN)
_INK = QColor("#cfd4dc")
_INK_MUTED = QColor("#8e95a3")


def tool_icon(tool: EditorTool, size: int = 20) -> QIcon:
    """Unified 1.5px monochrome vector tool icon with subtle BE/NF/Resource semantic pips."""

    dpr = 2
    pixmap = QPixmap(size * dpr, size * dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(dpr))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 16.0, size / 16.0)

    stroke = QPen(_INK, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(stroke)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if tool is EditorTool.SELECT:
        arrow = QPolygonF([
            QPointF(4.2, 2.4),
            QPointF(4.2, 13.0),
            QPointF(7.0, 10.2),
            QPointF(9.1, 13.8),
            QPointF(10.6, 13.0),
            QPointF(8.5, 9.5),
            QPointF(12.2, 9.5),
        ])
        painter.drawPolygon(arrow)
    elif tool in (EditorTool.BE_BASE, EditorTool.NF_BASE):
        colour = _BE if tool is EditorTool.BE_BASE else _NF
        diamond = QPolygonF([QPointF(8.0, 2.3), QPointF(13.5, 8.0), QPointF(8.0, 13.7), QPointF(2.5, 8.0)])
        fill = QColor(colour)
        fill.setAlpha(48)
        painter.setBrush(fill)
        painter.setPen(QPen(colour, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolygon(diamond)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawEllipse(QPointF(8.0, 8.0), 2.0, 2.0)
    elif tool is EditorTool.RESOURCE:
        fill = QColor(_RESOURCE)
        fill.setAlpha(38)
        painter.setBrush(fill)
        painter.setPen(QPen(_INK, 1.4))
        painter.drawEllipse(QPointF(8.0, 8.0), 4.8, 4.8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_RESOURCE)
        painter.drawEllipse(QPointF(8.0, 8.0), 2.1, 2.1)
    elif tool is EditorTool.BUILD_PLOT:
        painter.setPen(QPen(_INK_MUTED, 1.35, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.drawRoundedRect(QRectF(2.5, 2.5, 11.0, 11.0), 1.8, 1.8)
        painter.setPen(stroke)
        painter.drawRect(QRectF(5.8, 5.8, 4.4, 4.4))
    elif tool is EditorTool.PROP:
        painter.drawPolygon(QPolygonF([
            QPointF(8.0, 2.2), QPointF(12.2, 7.8), QPointF(9.6, 7.8),
            QPointF(12.8, 11.8), QPointF(3.2, 11.8), QPointF(6.4, 7.8), QPointF(3.8, 7.8),
        ]))
        painter.drawLine(QPointF(8.0, 11.8), QPointF(8.0, 14.0))
    elif tool is EditorTool.STRUCTURE:
        painter.drawLine(QPointF(2.0, 6.4), QPointF(14.0, 6.4))
        painter.drawLine(QPointF(2.0, 4.4), QPointF(14.0, 4.4))
        painter.drawLine(QPointF(4.2, 6.4), QPointF(4.2, 12.8))
        painter.drawLine(QPointF(11.8, 6.4), QPointF(11.8, 12.8))
        arch = QPainterPath(QPointF(4.2, 11.8))
        arch.quadTo(QPointF(8.0, 6.8), QPointF(11.8, 11.8))
        painter.drawPath(arch)
    elif tool is EditorTool.BRUSH_BLOCKOUT:
        # Isometric 3D convex brush cube icon
        painter.drawPolygon(QPolygonF([
            QPointF(8.0, 2.0), QPointF(13.4, 5.0), QPointF(8.0, 8.0), QPointF(2.6, 5.0),
        ]))
        painter.drawPolyline(QPolygonF([
            QPointF(2.6, 5.0), QPointF(2.6, 11.0), QPointF(8.0, 14.0), QPointF(13.4, 11.0), QPointF(13.4, 5.0),
        ]))
        painter.drawLine(QPointF(8.0, 8.0), QPointF(8.0, 14.0))
    elif tool is EditorTool.MAIN_ROUTE:
        path = QPainterPath(QPointF(2.4, 12.6))
        path.cubicTo(QPointF(5.6, 3.2), QPointF(10.4, 13.0), QPointF(13.6, 3.4))
        painter.setPen(QPen(_INK, 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(path)
    elif tool is EditorTool.SIDE_ROUTE:
        path = QPainterPath(QPointF(2.4, 12.6))
        path.cubicTo(QPointF(5.6, 3.2), QPointF(10.4, 13.0), QPointF(13.6, 3.4))
        painter.setPen(QPen(_INK_MUTED, 1.5, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(path)
    elif tool is EditorTool.CURVE_ROUTE:
        path = QPainterPath(QPointF(2.6, 12.0))
        path.cubicTo(QPointF(5.2, 2.8), QPointF(10.6, 13.2), QPointF(13.4, 4.0))
        painter.drawPath(path)
        painter.setBrush(QColor("#1c1d20"))
        painter.setPen(QPen(QColor(BE_BLUE), 1.5))
        painter.drawEllipse(QPointF(8.0, 8.0), 2.0, 2.0)
    elif tool is EditorTool.WALKABILITY_ZONE:
        painter.drawPolygon(QPolygonF([QPointF(2.4, 11.8), QPointF(4.8, 4.2), QPointF(11.4, 4.2), QPointF(13.6, 11.8)]))
        painter.drawPolyline(QPolygonF([QPointF(5.8, 8.2), QPointF(7.4, 9.8), QPointF(10.6, 6.4)]))
    elif tool is EditorTool.SCULPT:
        ridge = QPainterPath(QPointF(2.0, 12.6))
        ridge.cubicTo(QPointF(4.8, 12.6), QPointF(5.6, 6.8), QPointF(8.0, 6.8))
        ridge.cubicTo(QPointF(10.4, 6.8), QPointF(11.2, 12.6), QPointF(14.0, 12.6))
        painter.drawPath(ridge)
        painter.drawLine(QPointF(8.0, 2.2), QPointF(8.0, 5.4))
        painter.drawPolyline(QPolygonF([QPointF(6.2, 3.9), QPointF(8.0, 2.2), QPointF(9.8, 3.9)]))
    elif tool is EditorTool.TEXTURE_PAINT:
        painter.drawLine(QPointF(3.2, 12.8), QPointF(9.4, 6.6))
        tip = QPainterPath(QPointF(9.0, 6.2))
        tip.cubicTo(QPointF(10.8, 3.2), QPointF(13.2, 2.6), QPointF(13.4, 3.4))
        tip.cubicTo(QPointF(13.8, 5.2), QPointF(11.8, 7.2), QPointF(9.6, 7.0))
        painter.setBrush(QColor("#e0ad5c"))
        painter.drawPath(tip)
    elif tool is EditorTool.MEASURE:
        painter.drawLine(QPointF(3.0, 13.0), QPointF(13.0, 3.0))
        painter.setBrush(_INK)
        painter.drawEllipse(QPointF(3.3, 12.7), 1.5, 1.5)
        painter.drawEllipse(QPointF(12.7, 3.3), 1.5, 1.5)
    elif tool is EditorTool.BUILDING_VISUALIZER:
        painter.setPen(QPen(_INK_MUTED, 1.15, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(QRectF(2.0, 3.2, 12.0, 9.6), 1.4, 1.4)
        painter.setPen(stroke)
        painter.drawRect(QRectF(4.0, 5.2, 8.0, 5.6))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#35d07f"))
        painter.drawEllipse(QPointF(12.4, 4.0), 1.9, 1.9)
    elif tool is EditorTool.ARTILLERY_RANGE:
        painter.setPen(QPen(QColor("#f25c66"), 1.25))
        painter.drawEllipse(QPointF(8.0, 8.0), 6.1, 6.1)
        painter.setPen(QPen(QColor("#56a8f5"), 1.25))
        painter.drawEllipse(QPointF(8.0, 8.0), 3.7, 3.7)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f59f45"))
        painter.drawEllipse(QPointF(8.0, 8.0), 1.5, 1.5)
    elif tool is EditorTool.DELETE:
        painter.setPen(QPen(_NF, 1.75, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(4.2, 4.2), QPointF(11.8, 11.8))
        painter.drawLine(QPointF(11.8, 4.2), QPointF(4.2, 11.8))
    painter.end()
    return QIcon(pixmap)


def chevron_pixmap(expanded: bool, size: int = 12, *, active: bool = False) -> QPixmap:
    """Crisp 1.5px vector chevron pointing down (expanded) or right (collapsed)."""

    dpr = 2
    pixmap = QPixmap(size * dpr, size * dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(dpr))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 12.0, size / 12.0)

    color = QColor("#cfd4dc") if active else QColor("#757c8a")
    pen = QPen(color, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    if expanded:
        painter.drawPolyline(QPolygonF([QPointF(2.8, 4.3), QPointF(6.0, 7.7), QPointF(9.2, 4.3)]))
    else:
        painter.drawPolyline(QPolygonF([QPointF(4.4, 2.8), QPointF(7.8, 6.0), QPointF(4.4, 9.2)]))
    painter.end()
    return pixmap


class ToolRailSubmodeDrawer(QFrame):
    """Indented inline sub-mode list (+ flat BE/NF team row & VMF building buttons for Bases & Buildings)."""

    tool_selected = Signal(object)
    team_changed = Signal(str)
    vmf_building_requested = Signal(str)

    _VMF_BUILDING_SPECS: tuple[tuple[str, str, str], ...] = (
        ("barracks", "Barracks", "Place a faction Barracks (startBuilt=1) in 2D or 3D."),
        ("refinery", "Refinery", "Place a faction Refinery (startBuilt=1) in 2D or 3D."),
        ("vehiclefactory", "Vehicle Factory", "Place a faction Vehicle Factory (startBuilt=1) in 2D or 3D."),
    )

    def __init__(
        self,
        spec: ToolGroupSpec,
        parent: QWidget | None = None,
        *,
        in_flyout: bool = False,
    ) -> None:
        super().__init__(parent)
        self.spec = spec
        self._in_flyout = bool(in_flyout)
        self.setObjectName("toolRailFlyoutBody" if self._in_flyout else "toolRailSubDrawer")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._current_tool: EditorTool = spec.default_tool
        self._allowed_tools: frozenset[EditorTool] | None = None
        self._visible_tools: frozenset[EditorTool] | None = None
        self._active_team: str = "BE"
        self._syncing: bool = False
        self._vmf_mode: bool = False
        self._active_vmf_building_slug: str | None = None

        layout = QVBoxLayout(self)
        if self._in_flyout:
            layout.setContentsMargins(0, 0, 0, 0)
        else:
            layout.setContentsMargins(8, 2, 0, 4)
        layout.setSpacing(2)

        self.submode_buttons: dict[str, QToolButton] = {}
        self._submode_specs: dict[str, ToolSubModeSpec] = {}
        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)

        self.team_frame: QFrame | None = None
        self.team_buttons: dict[str, QToolButton] = {}
        self._team_group: QButtonGroup | None = None
        self.vmf_building_buttons: dict[str, QToolButton] = {}

        for sub in spec.submodes:
            btn = QToolButton(self)
            btn.setObjectName("mapToolSubButton")
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            btn.setIcon(tool_icon(sub.tools[0], 14))
            btn.setIconSize(QSize(14, 14))
            btn.setText(f" {escape_qt_mnemonic(sub.label)}")
            btn.setAccessibleName(sub.label)
            btn.setToolTip(f"<b>{sub.label.replace('&', '&amp;')}</b> ({sub.shortcut})<br>{sub.tooltip}")
            btn.setCheckable(True)
            btn.setFixedHeight(25)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _c=False, mode_id=sub.mode_id: self._on_submode_clicked(mode_id))

            row = QHBoxLayout(btn)
            row.setContentsMargins(0, 0, 6, 0)
            row.addStretch(1)
            key_lbl = QLabel(sub.shortcut, btn)
            key_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            key_lbl.setStyleSheet(
                "color: #666c78; font-family: monospace; font-size: 8pt; background: transparent;"
            )
            row.addWidget(key_lbl)

            self._button_group.addButton(btn)
            layout.addWidget(btn)
            self.submode_buttons[sub.mode_id] = btn
            self._submode_specs[sub.mode_id] = sub

            # Place the flat [BE | NF] team bar & VMF-only dedicated building buttons underneath Base
            if spec.group_id is ToolGroupId.BASES_BUILDINGS and sub.mode_id == "base":
                self._build_team_row(layout)
                self._build_vmf_building_rows(layout)

        if not self._in_flyout:
            self.setVisible(False)

    def _build_team_row(self, parent_layout: QVBoxLayout) -> None:
        self.team_frame = QFrame(self)
        self.team_frame.setObjectName("toolRailTeamSegment")
        self.team_frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        team_layout = QHBoxLayout(self.team_frame)
        team_layout.setContentsMargins(2, 2, 2, 2)
        team_layout.setSpacing(3)

        self._team_group = QButtonGroup(self)
        self._team_group.setExclusive(True)
        for team_key, swatch_hex, tip in (
            ("BE", BE_BLUE, "Brenodi Empire (BE) team — switches Starter Base to BE Base (B)."),
            ("NF", NF_RED, "Northern Faction (NF) team — switches Starter Base to NF Base (N)."),
        ):
            tbtn = QToolButton(self.team_frame)
            tbtn.setObjectName("mapToolTeamButton")
            tbtn.setProperty("team", team_key)
            tbtn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            tbtn.setIcon(paint_swatch_icon(swatch_hex, 8))
            tbtn.setIconSize(QSize(8, 8))
            tbtn.setText(f" {escape_qt_mnemonic(team_key)}")
            tbtn.setToolTip(tip)
            tbtn.setCheckable(True)
            tbtn.setFixedHeight(21)
            tbtn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            tbtn.clicked.connect(lambda _c=False, tk=team_key: self._on_team_clicked(tk))
            self._team_group.addButton(tbtn)
            team_layout.addWidget(tbtn, 1)
            self.team_buttons[team_key] = tbtn
        self.team_buttons["BE"].setChecked(True)
        parent_layout.addWidget(self.team_frame)

    def _build_vmf_building_rows(self, parent_layout: QVBoxLayout) -> None:
        for slug, label, tip in self._VMF_BUILDING_SPECS:
            btn = QToolButton(self)
            btn.setObjectName("mapToolSubButton")
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            btn.setIcon(tool_icon(EditorTool.BUILDING_VISUALIZER, 14))
            btn.setIconSize(QSize(14, 14))
            btn.setText(f" {escape_qt_mnemonic(label)}")
            btn.setAccessibleName(label)
            btn.setToolTip(f"<b>{label}</b><br>{tip}")
            btn.setCheckable(True)
            btn.setFixedHeight(25)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setVisible(False)
            btn.clicked.connect(lambda _c=False, s=slug: self._on_vmf_building_clicked(s))
            parent_layout.addWidget(btn)
            self.vmf_building_buttons[slug] = btn

    # ------------------------------------------------------------ Accessors & gating

    def set_vmf_mode(self, enabled: bool) -> None:
        self._vmf_mode = bool(enabled)
        if not self._vmf_mode:
            self._active_vmf_building_slug = None
        for btn in self.vmf_building_buttons.values():
            btn.setVisible(self._vmf_mode)
            if not self._vmf_mode:
                was = btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(was)
        if self._vmf_mode and self.team_frame is not None:
            self.team_frame.setVisible(True)
        self._update_vmf_building_tooltips()

    def set_active_vmf_building(self, entry_id: str | None) -> None:
        slug: str | None = None
        if entry_id:
            low = entry_id.strip().lower()
            for cand_slug, _lbl, _tip in self._VMF_BUILDING_SPECS:
                if low.endswith(f"_{cand_slug}"):
                    slug = cand_slug
                    if "_nf_" in low:
                        self.set_active_team("NF")
                    elif "_imp_" in low:
                        self.set_active_team("BE")
                    break
        self._active_vmf_building_slug = slug
        for cand_slug, btn in self.vmf_building_buttons.items():
            was = btn.blockSignals(True)
            btn.setChecked(cand_slug == slug)
            btn.blockSignals(was)
        if slug is not None and self.team_frame is not None and self._vmf_mode:
            self.team_frame.setVisible(True)

    def _update_vmf_building_tooltips(self) -> None:
        fac = "NF" if self._active_team == "NF" else "BE"
        prefix = "nf" if fac == "NF" else "imp"
        for slug, label, tip in self._VMF_BUILDING_SPECS:
            btn = self.vmf_building_buttons.get(slug)
            if btn is not None:
                btn.setToolTip(
                    f"<b>{fac} {label}</b> (<code>emp_building_{prefix}_{slug}</code>)<br>{tip}"
                )

    @property
    def active_team(self) -> str:
        return self._active_team

    def set_active_team(self, team: str) -> None:
        normalized = "NF" if str(team).strip().upper() == "NF" else "BE"
        self._active_team = normalized
        btn = self.team_buttons.get(normalized)
        if btn is not None:
            was = btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(was)
        base_btn = self.submode_buttons.get("base")
        if base_btn is not None:
            base_btn.setIcon(tool_icon(EditorTool.NF_BASE if normalized == "NF" else EditorTool.BE_BASE, 14))
        self._update_vmf_building_tooltips()

    def set_allowed_tools(
        self,
        allowed: frozenset[EditorTool] | None,
        *,
        visible: frozenset[EditorTool] | None = None,
    ) -> None:
        self._allowed_tools = allowed
        self._visible_tools = visible
        self._apply_button_availability()

    def has_available_submodes(self) -> bool:
        return any(
            is_submode_available(sub, self._allowed_tools, self._visible_tools)
            for sub in self.spec.submodes
        )

    def is_tool_enabled(self, tool: EditorTool) -> bool:
        if tool is EditorTool.BE_BASE and "BE" in self.team_buttons:
            return self.team_buttons["BE"].isEnabled() and self.submode_buttons["base"].isEnabled()
        if tool is EditorTool.NF_BASE and "NF" in self.team_buttons:
            return self.team_buttons["NF"].isEnabled() and self.submode_buttons["base"].isEnabled()
        sub = submode_for_tool(tool)
        if sub is None or sub.mode_id not in self.submode_buttons:
            return is_tool_available(tool, self._allowed_tools, self._visible_tools)
        return bool(self.submode_buttons[sub.mode_id].isEnabled())

    def clear_selection(self, *, keep_vmf_building: bool = False) -> None:
        """Uncheck all sub-mode rows and hide the team bar when another group is active."""
        self._syncing = True
        try:
            self._button_group.setExclusive(False)
            for btn in self.submode_buttons.values():
                was = btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(was)
            self._button_group.setExclusive(True)
            if not keep_vmf_building:
                self._active_vmf_building_slug = None
                for btn in self.vmf_building_buttons.values():
                    was = btn.blockSignals(True)
                    btn.setChecked(False)
                    btn.blockSignals(was)
            if self.team_frame is not None:
                self.team_frame.setVisible(bool(self._vmf_mode))
        finally:
            self._syncing = False

    def sync_for_tool(self, tool: EditorTool) -> None:
        """Synchronize checked sub-mode, Base icon tint, and BE/NF toggle without signal loops."""
        self._syncing = True
        try:
            self._current_tool = tool
            if tool is EditorTool.BE_BASE:
                self._active_team = "BE"
            elif tool is EditorTool.NF_BASE:
                self._active_team = "NF"

            self._apply_button_availability()

            base_btn = self.submode_buttons.get("base")
            if base_btn is not None:
                base_btn.setIcon(
                    tool_icon(EditorTool.NF_BASE if self._active_team == "NF" else EditorTool.BE_BASE, 14)
                )

            active_sub = submode_for_tool(tool)
            if active_sub is not None and active_sub.mode_id in self.submode_buttons:
                sbtn = self.submode_buttons[active_sub.mode_id]
                was = sbtn.blockSignals(True)
                sbtn.setChecked(True)
                sbtn.blockSignals(was)

            if tool is not EditorTool.PROP:
                self._active_vmf_building_slug = None
                for bbtn in self.vmf_building_buttons.values():
                    was = bbtn.blockSignals(True)
                    bbtn.setChecked(False)
                    bbtn.blockSignals(was)

            if self.team_frame is not None:
                is_base = active_sub is not None and active_sub.mode_id == "base"
                is_struct = active_sub is not None and active_sub.mode_id == "structures"
                show_team = is_base or is_struct or self._vmf_mode
                if is_base:
                    be_ok = is_tool_available(EditorTool.BE_BASE, self._allowed_tools, self._visible_tools)
                    nf_ok = is_tool_available(EditorTool.NF_BASE, self._allowed_tools, self._visible_tools)
                    self.team_buttons["BE"].setEnabled(be_ok)
                    self.team_buttons["BE"].setVisible(be_ok)
                    self.team_buttons["NF"].setEnabled(nf_ok)
                    self.team_buttons["NF"].setVisible(nf_ok)
                    show_team = be_ok or nf_ok
                elif is_struct:
                    struct_ok = is_tool_available(EditorTool.STRUCTURE, self._allowed_tools, self._visible_tools)
                    for tbtn in self.team_buttons.values():
                        tbtn.setEnabled(struct_ok)
                        tbtn.setVisible(struct_ok)
                    show_team = struct_ok
                elif self._vmf_mode:
                    for tbtn in self.team_buttons.values():
                        tbtn.setEnabled(True)
                        tbtn.setVisible(True)
                    show_team = True
                self.team_frame.setVisible(show_team)
                tbtn = self.team_buttons.get(self._active_team)
                if tbtn is not None:
                    was = tbtn.blockSignals(True)
                    tbtn.setChecked(True)
                    tbtn.blockSignals(was)
        finally:
            self._syncing = False

    # ------------------------------------------------------------ Internal helpers

    def _apply_button_availability(self) -> None:
        for mode_id, sub in self._submode_specs.items():
            ok = is_submode_available(sub, self._allowed_tools, self._visible_tools)
            btn = self.submode_buttons[mode_id]
            btn.setEnabled(ok)
            btn.setVisible(ok)
        if self.team_frame is not None and self._current_tool is not EditorTool.STRUCTURE:
            be_ok = is_tool_available(EditorTool.BE_BASE, self._allowed_tools, self._visible_tools)
            nf_ok = is_tool_available(EditorTool.NF_BASE, self._allowed_tools, self._visible_tools)
            self.team_buttons["BE"].setEnabled(be_ok)
            self.team_buttons["BE"].setVisible(be_ok)
            self.team_buttons["NF"].setEnabled(nf_ok)
            self.team_buttons["NF"].setVisible(nf_ok)

    def _on_submode_clicked(self, mode_id: str) -> None:
        if self._syncing:
            return
        sub = self._submode_specs.get(mode_id)
        if sub is None:
            return
        if mode_id == "base":
            preferred = EditorTool.NF_BASE if self._active_team == "NF" else EditorTool.BE_BASE
            other = EditorTool.BE_BASE if preferred is EditorTool.NF_BASE else EditorTool.NF_BASE
            target = (
                preferred
                if is_tool_available(preferred, self._allowed_tools, self._visible_tools)
                else (other if is_tool_available(other, self._allowed_tools, self._visible_tools) else None)
            )
        else:
            target = next(
                (t for t in sub.tools if is_tool_available(t, self._allowed_tools, self._visible_tools)),
                None,
            )
        if target is not None:
            self.tool_selected.emit(target)

    def _on_vmf_building_clicked(self, slug: str) -> None:
        if self._syncing:
            return
        prefix = "nf" if self._active_team == "NF" else "imp"
        entry_id = f"bldg:emp_building_{prefix}_{slug}"
        self.set_active_vmf_building(entry_id)
        self.vmf_building_requested.emit(entry_id)

    def _on_team_clicked(self, team: str) -> None:
        if self._syncing:
            return
        normalized = "NF" if str(team).strip().upper() == "NF" else "BE"
        self.set_active_team(normalized)
        self.team_changed.emit(normalized)
        if self._vmf_mode and self._active_vmf_building_slug is not None:
            prefix = "nf" if normalized == "NF" else "imp"
            self.vmf_building_requested.emit(f"bldg:emp_building_{prefix}_{self._active_vmf_building_slug}")
            return
        if self._current_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE):
            target = EditorTool.NF_BASE if normalized == "NF" else EditorTool.BE_BASE
            if is_tool_available(target, self._allowed_tools, self._visible_tools):
                self.tool_selected.emit(target)


class ToolRailFlyoutPopup(QFrame):
    """Compact studio flyout opened beside a multi-tool tile in collapsed 48px icon-rail mode."""

    tool_selected = Signal(object)
    team_changed = Signal(str)
    vmf_building_requested = Signal(str)

    def __init__(self, spec: ToolGroupSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.spec = spec
        self.setObjectName("toolRailFlyout")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(164)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        header = QLabel(spec.label, self)
        header.setObjectName("toolRailFlyoutHeader")
        header.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(header)

        sep = QFrame(self)
        sep.setObjectName("mapOverlaySeparator")
        sep.setFixedHeight(1)
        layout.addWidget(sep)

        self.drawer = ToolRailSubmodeDrawer(spec, self, in_flyout=True)
        self.drawer.setVisible(True)
        self.drawer.tool_selected.connect(self._on_tool_picked)
        self.drawer.team_changed.connect(self.team_changed)
        self.drawer.vmf_building_requested.connect(self._on_vmf_building_picked)
        layout.addWidget(self.drawer)

    def _on_tool_picked(self, tool: EditorTool) -> None:
        self.tool_selected.emit(tool)
        self.hide()

    def _on_vmf_building_picked(self, entry_id: str) -> None:
        self.vmf_building_requested.emit(entry_id)
        self.hide()


__all__ = [
    "ToolRailFlyoutPopup",
    "ToolRailSubmodeDrawer",
    "chevron_pixmap",
    "tool_icon",
]
