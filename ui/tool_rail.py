"""Docked 8-group left tool rail with independent expandable groups & icon-rail flyout (AP 15b).

Extracted from ``ui/map_overlay.py`` to keep all view helpers cleanly below 1,000 lines
with zero ``source.*`` or ``tools.*`` dependencies.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .branding import ui_icon
from .tool_groups import (
    TOOL_GROUPS,
    TOOL_GROUP_BY_ID,
    ToolGroupId,
    ToolGroupMemory,
    escape_qt_mnemonic,
    is_group_available,
    is_tool_available,
    submode_for_tool,
    tool_group_for,
)
from .tool_submode_bar import (
    ToolRailFlyoutPopup,
    ToolRailSubmodeDrawer,
    chevron_pixmap,
    tool_icon,
)
from .tools import EditorTool


def _format_group_tooltip(spec, *, active_sub_tool: EditorTool | None = None) -> str:
    safe_label = spec.label.replace("&", "&amp;")
    if not spec.is_multi_tool:
        return (
            f"<b>{safe_label}</b> &nbsp;<span style='color:#93a3ad'>({spec.shortcut})</span>"
            f"<br>{spec.description}"
        )
    active_line = ""
    if active_sub_tool is not None:
        sub = submode_for_tool(active_sub_tool)
        if sub is not None:
            if active_sub_tool is EditorTool.BE_BASE:
                sub_title = "BE Base (B)"
            elif active_sub_tool is EditorTool.NF_BASE:
                sub_title = "NF Base (N)"
            else:
                sub_title = f"{sub.label} ({sub.shortcut})"
            active_line = f"<br><span style='color:#8ec5ff'>Active: <b>{sub_title}</b></span>"
    return f"<b>{safe_label}</b>{active_line}<br>{spec.description}"


class MapToolPalette(QFrame):
    """Vertical 8-group core tool palette: floating icon strip or docked expandable rail."""

    tool_selected = Signal(object)
    collapsed_changed = Signal(bool)
    vmf_building_requested = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        labeled: bool = False,
        collapsible: bool = False,
    ):
        super().__init__(parent)
        self.setObjectName("toolRail" if labeled else "mapOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._labeled = bool(labeled)
        self._collapsible = bool(collapsible)
        self._collapsed = not self._labeled
        self._memory = ToolGroupMemory()
        self._active_group: ToolGroupId | None = ToolGroupId.SELECT
        self._current_tool: EditorTool = EditorTool.SELECT
        # Multi-open set: users can keep 0, 1, 2, or all 3 groups open simultaneously (no auto-close).
        self._expanded_groups: set[ToolGroupId] = set()
        self._allowed_tools: frozenset[EditorTool] | None = None
        self._visible_tools: frozenset[EditorTool] | None = None
        self._category_labels: list[QLabel] = []
        self.key_labels: dict[ToolGroupId, QLabel] = {}
        self.chevron_buttons: dict[ToolGroupId, QToolButton] = {}
        self.chevron_labels: dict[ToolGroupId, QToolButton] = self.chevron_buttons
        self._header_icon_tools: dict[ToolGroupId, EditorTool] = {}
        self._header_title: QLabel | None = None
        self.collapse_button: QToolButton | None = None
        self.submode_drawers: dict[ToolGroupId, ToolRailSubmodeDrawer] = {}
        self.submode_buttons: dict[str, QToolButton] = {}
        self.team_buttons: dict[str, QToolButton] = {}
        self.vmf_building_buttons: dict[str, QToolButton] = {}
        self._vmf_mode: bool = False
        self._flyouts: dict[ToolGroupId, ToolRailFlyoutPopup] = {}
        self.active_flyout: ToolRailFlyoutPopup | None = None

        outer_layout = QVBoxLayout(self)
        margin = 6 if self._labeled else 4
        outer_layout.setContentsMargins(margin, margin, margin, margin)
        outer_layout.setSpacing(2)

        if self._labeled:
            header = QHBoxLayout()
            header.setContentsMargins(4, 2, 2, 6)
            header.setSpacing(4)
            self._header_title = QLabel("TOOLS", self)
            self._header_title.setObjectName("toolRailHeader")
            header.addWidget(self._header_title, 1)
            if self._collapsible:
                btn = QToolButton(self)
                btn.setObjectName("toolRailToggle")
                btn.setIcon(ui_icon("collapse_left", 14))
                btn.setIconSize(QSize(14, 14))
                btn.setFixedSize(24, 24)
                btn.setToolTip("Collapse tool rail to icons only")
                btn.clicked.connect(lambda: self.set_collapsed(not self._collapsed))
                header.addWidget(btn)
                self.collapse_button = btn
            outer_layout.addLayout(header)
            header_sep = QFrame(self)
            header_sep.setObjectName("mapOverlaySeparator")
            header_sep.setFixedHeight(1)
            outer_layout.addWidget(header_sep)

            scroll = QScrollArea(self)
            scroll.setObjectName("toolRailScroll")
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            body = QWidget(scroll)
            layout = QVBoxLayout(body)
            layout.setContentsMargins(0, 2, 0, 2)
            layout.setSpacing(2)
            scroll.setWidget(body)
            outer_layout.addWidget(scroll, 1)
            item_parent: QWidget = body
        else:
            layout = outer_layout
            item_parent = self

        self.group_buttons: dict[ToolGroupId, QToolButton] = {}
        self.buttons: dict[ToolGroupId, QToolButton] = self.group_buttons
        group = QButtonGroup(self)
        group.setExclusive(True)

        for spec in TOOL_GROUPS:
            if self._labeled and spec.category is not None:
                sep = QFrame(item_parent)
                sep.setObjectName("mapOverlaySeparator")
                sep.setFixedHeight(1)
                layout.addWidget(sep)
                cat = QLabel(spec.category, item_parent)
                cat.setObjectName("toolCategoryLabel")
                layout.addWidget(cat)
                self._category_labels.append(cat)
            elif not self._labeled and spec.category is not None:
                separator = QFrame(item_parent)
                separator.setObjectName("mapOverlaySeparator")
                separator.setFixedHeight(1)
                layout.addWidget(separator)

            button = QToolButton(item_parent)
            button.setObjectName("mapToolRailButton" if self._labeled else "mapToolButton")
            button.setAccessibleName(spec.label)
            button.setIcon(tool_icon(spec.default_tool, 16 if self._labeled else 20))
            button.setIconSize(QSize(16 if self._labeled else 20, 16 if self._labeled else 20))
            button.setCheckable(True)
            button.setToolTip(_format_group_tooltip(spec))
            button.clicked.connect(lambda _checked=False, gid=spec.group_id: self._on_group_clicked(gid))
            self._header_icon_tools[spec.group_id] = spec.default_tool

            if self._labeled:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setText(f" {escape_qt_mnemonic(spec.label)}")
                button.setMinimumHeight(30)
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                btn_layout = QHBoxLayout(button)
                btn_layout.setContentsMargins(0, 0, 2 if spec.is_multi_tool else 6, 0)
                btn_layout.addStretch(1)
                if spec.is_multi_tool:
                    chev = QToolButton(button)
                    chev.setObjectName("toolRailChevron")
                    chev.setAutoRaise(True)
                    chev.setFixedSize(16, 18)
                    chev.setIcon(QIcon(chevron_pixmap(False, 12)))
                    chev.setIconSize(QSize(12, 12))
                    chev.setToolTip(f"Expand or collapse {spec.label} sub-tools")
                    chev.setProperty("expanded", False)
                    chev.setProperty("chevron", "›")
                    chev.clicked.connect(lambda _c=False, gid=spec.group_id: self.toggle_group_expanded(gid))
                    btn_layout.addWidget(chev)
                    self.chevron_buttons[spec.group_id] = chev
                else:
                    key_lbl = QLabel(spec.shortcut, button)
                    key_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
                    key_lbl.setStyleSheet(
                        "color: #666c78; font-family: monospace; font-size: 8.5pt; background: transparent;"
                    )
                    btn_layout.addWidget(key_lbl)
                    self.key_labels[spec.group_id] = key_lbl
            else:
                button.setFixedSize(34, 34)

            group.addButton(button)
            layout.addWidget(button)
            self.group_buttons[spec.group_id] = button

            if spec.is_multi_tool:
                drawer = ToolRailSubmodeDrawer(spec, item_parent)
                drawer.tool_selected.connect(self.tool_selected)
                drawer.vmf_building_requested.connect(self.vmf_building_requested)
                if self._labeled:
                    layout.addWidget(drawer)
                self.submode_drawers[spec.group_id] = drawer
                self.submode_buttons.update(drawer.submode_buttons)
                if drawer.team_buttons:
                    self.team_buttons.update(drawer.team_buttons)
                if drawer.vmf_building_buttons:
                    self.vmf_building_buttons.update(drawer.vmf_building_buttons)

        if self._labeled:
            layout.addStretch(1)
            self.set_collapsed(False)
        else:
            self.adjustSize()
        self.set_current(EditorTool.SELECT)

    # ------------------------------------------------------------ Interaction

    def toggle_group_expanded(self, group_id: ToolGroupId) -> bool:
        """Independently toggle *group_id*'s inline drawer without affecting other groups or active tool."""
        spec = TOOL_GROUP_BY_ID[group_id]
        if not spec.is_multi_tool or not self._labeled or self._collapsed:
            return False
        if group_id in self._expanded_groups:
            self._expanded_groups.remove(group_id)
        else:
            self._expanded_groups.add(group_id)
        self._sync_group_visuals()
        return group_id in self._expanded_groups

    def set_group_expanded(self, group_id: ToolGroupId, expanded: bool) -> None:
        """Explicitly expand or collapse *group_id*'s inline drawer without affecting other groups."""
        if not TOOL_GROUP_BY_ID[group_id].is_multi_tool:
            return
        if expanded:
            self._expanded_groups.add(group_id)
        else:
            self._expanded_groups.discard(group_id)
        self._sync_group_visuals()

    def _on_group_clicked(self, group_id: ToolGroupId) -> None:
        spec = TOOL_GROUP_BY_ID[group_id]

        # Collapsed 48px icon rail: clicking a multi-tool tile activates/keeps group & opens flyout
        if self._labeled and self._collapsed and spec.is_multi_tool:
            if group_id is not self._active_group:
                target = self._memory.resolve_tool_for_group(group_id, self._allowed_tools, self._visible_tools)
                if target is not None:
                    self.tool_selected.emit(target)
            self.open_flyout_for_group(group_id)
            return

        # Expanded rail: second click on ALREADY-ACTIVE multi-tool group toggles ONLY this group
        if self._labeled and not self._collapsed and spec.is_multi_tool and group_id is self._active_group:
            self.toggle_group_expanded(group_id)
            return

        # Switching to an inactive multi-tool group opens it WITHOUT closing other open groups
        if spec.is_multi_tool and self._labeled and not self._collapsed:
            self._expanded_groups.add(group_id)

        target = self._memory.resolve_tool_for_group(group_id, self._allowed_tools, self._visible_tools)
        if target is not None:
            self.tool_selected.emit(target)
        self._sync_group_visuals()

    def open_flyout_for_group(self, group_id: ToolGroupId) -> ToolRailFlyoutPopup | None:
        """Open the right-side flyout popup for *group_id* (used in 48px icon-only rail mode)."""
        spec = TOOL_GROUP_BY_ID[group_id]
        if not spec.is_multi_tool:
            return None
        drawer = self.submode_drawers.get(group_id)
        if drawer is None or not drawer.has_available_submodes():
            return None
        popup = self._flyouts.get(group_id)
        if popup is None:
            popup = ToolRailFlyoutPopup(spec, self)
            popup.tool_selected.connect(self.tool_selected)
            popup.team_changed.connect(drawer.set_active_team)
            popup.vmf_building_requested.connect(self.vmf_building_requested)
            self._flyouts[group_id] = popup
        popup.drawer.set_vmf_mode(self._vmf_mode)
        popup.drawer.set_allowed_tools(self._allowed_tools, visible=self._visible_tools)
        popup.drawer.set_active_team(drawer.active_team)
        sync_tool = self._current_tool if group_id is self._active_group else self._memory.remembered_tool(group_id)
        popup.drawer.sync_for_tool(sync_tool)
        popup.adjustSize()

        anchor = self.group_buttons[group_id]
        pos = anchor.mapToGlobal(QPoint(anchor.width() + 6, 0))
        popup.move(pos)
        popup.show()
        self.active_flyout = popup
        return popup

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        if not self._labeled:
            return
        self._collapsed = bool(collapsed)
        if self.active_flyout is not None and not self._collapsed:
            self.active_flyout.hide()
        if self._header_title is not None:
            self._header_title.setVisible(not self._collapsed)
        if self.collapse_button is not None:
            self.collapse_button.setIcon(ui_icon("collapse_right" if self._collapsed else "collapse_left", 14))
            self.collapse_button.setToolTip(
                "Expand tool rail with tool names" if self._collapsed else "Collapse tool rail to icons only"
            )
        for cat in self._category_labels:
            cat.setVisible(not self._collapsed)
        for gid, button in self.group_buttons.items():
            key_lbl = self.key_labels.get(gid)
            chev_btn = self.chevron_buttons.get(gid)
            if self._collapsed:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                button.setText("")
                button.setFixedSize(34, 30)
                if key_lbl is not None:
                    key_lbl.setVisible(False)
                if chev_btn is not None:
                    chev_btn.setVisible(False)
            else:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setText(f" {escape_qt_mnemonic(TOOL_GROUP_BY_ID[gid].label)}")
                button.setMinimumSize(148, 29)
                button.setMaximumSize(16777215, 30)
                if key_lbl is not None:
                    key_lbl.setVisible(True)
                if chev_btn is not None:
                    chev_btn.setVisible(True)
        self._sync_group_visuals()
        self.setFixedWidth(48 if self._collapsed else 168)
        self.collapsed_changed.emit(self._collapsed)

    # ------------------------------------------------------------ State & visual sync

    def _sync_group_visuals(self) -> None:
        """Keep independent drawers, chevrons, parent→child QSS properties, and mirrored icons in sync."""
        icon_px = 16 if self._labeled else 20
        for spec in TOOL_GROUPS:
            gid = spec.group_id
            btn = self.group_buttons[gid]
            drawer = self.submode_drawers.get(gid)
            is_active = gid is self._active_group
            can_expand = (
                self._labeled
                and not self._collapsed
                and drawer is not None
                and drawer.has_available_submodes()
            )
            is_expanded = bool(can_expand and gid in self._expanded_groups)

            if drawer is not None:
                drawer.setVisible(is_expanded)
                if is_active:
                    drawer.sync_for_tool(self._current_tool)
                else:
                    drawer.clear_selection(keep_vmf_building=(self._current_tool is EditorTool.PROP))

            # Parent header uses subtle left-stripe highlight when active & expanded (no double blue pill)
            expanded_parent = bool(is_active and is_expanded)
            if btn.property("expandedParent") != expanded_parent:
                btn.setProperty("expandedParent", expanded_parent)
                btn.style().unpolish(btn)
                btn.style().polish(btn)

            # Mirror active sub-tool icon + tooltip on header whenever an active multi-tool group is collapsed
            if spec.is_multi_tool and is_active and not is_expanded:
                icon_tool = self._current_tool
                btn.setToolTip(_format_group_tooltip(spec, active_sub_tool=self._current_tool))
            else:
                icon_tool = spec.default_tool
                btn.setToolTip(_format_group_tooltip(spec, active_sub_tool=self._current_tool if is_active else None))

            if self._header_icon_tools.get(gid) is not icon_tool:
                btn.setIcon(tool_icon(icon_tool, icon_px))
                self._header_icon_tools[gid] = icon_tool

            chev = self.chevron_buttons.get(gid)
            if chev is not None:
                chev.setIcon(QIcon(chevron_pixmap(is_expanded, 12, active=is_active)))
                chev.setProperty("expanded", is_expanded)
                chev.setProperty("chevron", "⌄" if is_expanded else "›")
                chev.setAccessibleName("Expanded" if is_expanded else "Collapsed")

    def is_group_expanded(self, group_id: ToolGroupId) -> bool:
        drawer = self.submode_drawers.get(group_id)
        return bool(drawer is not None and drawer.isVisible())

    def header_icon_tool(self, group_id: ToolGroupId) -> EditorTool:
        """Return which ``EditorTool`` icon is currently rendered on *group_id*'s header."""
        return self._header_icon_tools.get(group_id, TOOL_GROUP_BY_ID[group_id].default_tool)

    def is_submode_enabled(self, tool: EditorTool) -> bool:
        gid = tool_group_for(tool)
        if gid is not None and gid in self.submode_drawers:
            return self.submode_drawers[gid].is_tool_enabled(tool)
        return is_tool_available(tool, self._allowed_tools, self._visible_tools)

    def active_submode_drawer(self) -> ToolRailSubmodeDrawer | None:
        if self._active_group is None:
            return None
        drawer = self.submode_drawers.get(self._active_group)
        return drawer if (drawer is not None and drawer.isVisible()) else None

    def button_for_group(self, group_id: ToolGroupId) -> QToolButton:
        return self.group_buttons[group_id]

    def button_for_tool(self, tool: EditorTool) -> QToolButton | None:
        gid = tool_group_for(tool)
        return self.group_buttons.get(gid) if gid is not None else None

    def active_group(self) -> ToolGroupId | None:
        for gid, btn in self.group_buttons.items():
            if btn.isChecked():
                return gid
        return None

    def remembered_tool(self, group_id: ToolGroupId) -> EditorTool:
        return self._memory.remembered_tool(group_id)

    def resolve_fallback_tool(self, current_tool: EditorTool) -> EditorTool:
        return self._memory.resolve_active_tool_after_gating_change(
            current_tool,
            self._allowed_tools,
            self._visible_tools,
        )

    def set_current(self, tool: EditorTool) -> None:
        prev_group = self._active_group
        gid = self._memory.record_tool(tool)
        self._current_tool = tool
        self._active_group = gid

        # Entering a different multi-tool group opens it WITHOUT auto-closing any other open groups
        if gid is not prev_group and gid is not None:
            if TOOL_GROUP_BY_ID[gid].is_multi_tool and self._labeled and not self._collapsed:
                self._expanded_groups.add(gid)

        btn = self.group_buttons.get(gid) if gid is not None else None
        if btn is not None:
            was = btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(was)

        self._sync_group_visuals()

    def set_vmf_mode(self, enabled: bool) -> None:
        self._vmf_mode = bool(enabled)
        for drawer in self.submode_drawers.values():
            drawer.set_vmf_mode(self._vmf_mode)
        for popup in self._flyouts.values():
            popup.drawer.set_vmf_mode(self._vmf_mode)
        self._sync_group_visuals()

    def set_active_vmf_building(self, entry_id: str | None) -> None:
        drawer = self.submode_drawers.get(ToolGroupId.BASES_BUILDINGS)
        if drawer is not None:
            drawer.set_active_vmf_building(entry_id)
        popup = self._flyouts.get(ToolGroupId.BASES_BUILDINGS)
        if popup is not None:
            popup.drawer.set_active_vmf_building(entry_id)

    def set_enabled_tools(
        self,
        allowed: frozenset[EditorTool] | None,
        *,
        visible: frozenset[EditorTool] | None = None,
    ) -> None:
        """Enable/show each of the 8 core tool groups iff at least one sub-mode is available."""
        self._allowed_tools = allowed
        self._visible_tools = visible
        for gid, button in self.group_buttons.items():
            enabled = is_group_available(gid, allowed, visible)
            shown = is_group_available(gid, None, visible)
            button.setEnabled(enabled)
            button.setVisible(shown)
        for drawer in self.submode_drawers.values():
            drawer.set_allowed_tools(allowed, visible=visible)
        for popup in self._flyouts.values():
            popup.drawer.set_allowed_tools(allowed, visible=visible)
        self._sync_group_visuals()


__all__ = ["MapToolPalette"]
