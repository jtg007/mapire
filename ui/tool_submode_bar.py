"""Inline accordion sub-mode and team drawer for grouped left-rail tools (AP 15b).

Mounted directly beneath each multi-tool group button (``Bases & Buildings``,
``Routes``, ``Inspect``) inside :class:`~ui.map_overlay.MapToolPalette`.  Only the
currently active group expands its drawer; all inactive groups stay collapsed.

Contains zero ``source.*`` or ``tools.*`` imports and performs zero disk I/O.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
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

from .branding import BE_BLUE, NF_RED
from .tool_groups import (
    ToolGroupId,
    ToolGroupSpec,
    ToolSubModeSpec,
    escape_qt_mnemonic,
    is_submode_available,
    is_tool_available,
    submode_for_tool,
)
from .tool_option_icons import paint_swatch_icon, segment_group_frame
from .tools import EditorTool


class ToolRailSubmodeDrawer(QFrame):
    """Indented inline sub-mode list (+ BE/NF team toggle for Bases & Buildings) inside the left rail."""

    tool_selected = Signal(object)
    team_changed = Signal(str)

    def __init__(self, spec: ToolGroupSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.setObjectName("toolRailSubDrawer")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._current_tool: EditorTool = spec.default_tool
        self._allowed_tools: frozenset[EditorTool] | None = None
        self._visible_tools: frozenset[EditorTool] | None = None
        self._active_team: str = "BE"
        self._syncing: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 2, 2, 4)
        layout.setSpacing(2)

        self.submode_buttons: dict[str, QToolButton] = {}
        self._submode_specs: dict[str, ToolSubModeSpec] = {}
        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)

        self.team_frame: QFrame | None = None
        self.team_buttons: dict[str, QToolButton] = {}
        self._team_group: QButtonGroup | None = None

        if spec.group_id is ToolGroupId.BASES_BUILDINGS:
            self.team_frame, team_layout = segment_group_frame(self)
            self.team_frame.setObjectName("toolRailTeamSegment")
            team_layout.setContentsMargins(2, 2, 2, 2)
            team_layout.setSpacing(2)
            self._team_group = QButtonGroup(self)
            self._team_group.setExclusive(True)
            for team_key, swatch_hex, tip in (
                ("BE", BE_BLUE, "Brenodi Empire (BE) team — switches Starter Base to BE Base (B)."),
                ("NF", NF_RED, "Northern Faction (NF) team — switches Starter Base to NF Base (N)."),
            ):
                tbtn = QToolButton(self.team_frame)
                tbtn.setObjectName("mapToolTeamButton")
                tbtn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                tbtn.setIcon(paint_swatch_icon(swatch_hex, 9))
                tbtn.setIconSize(QSize(9, 9))
                tbtn.setText(escape_qt_mnemonic(team_key))
                tbtn.setToolTip(tip)
                tbtn.setCheckable(True)
                tbtn.setFixedHeight(22)
                tbtn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                tbtn.clicked.connect(lambda _c=False, tk=team_key: self._on_team_clicked(tk))
                self._team_group.addButton(tbtn)
                team_layout.addWidget(tbtn, 1)
                self.team_buttons[team_key] = tbtn
            self.team_buttons["BE"].setChecked(True)
            layout.addWidget(self.team_frame)

        for sub in spec.submodes:
            btn = QToolButton(self)
            btn.setObjectName("mapToolSubButton")
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            btn.setText(escape_qt_mnemonic(sub.label))
            btn.setAccessibleName(sub.label)
            btn.setToolTip(f"<b>{sub.label}</b> ({sub.shortcut})<br>{sub.tooltip}")
            btn.setCheckable(True)
            btn.setFixedHeight(24)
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

        self.setVisible(False)

    # ------------------------------------------------------------ Accessors & gating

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

    def sync_for_tool(self, tool: EditorTool) -> None:
        """Synchronize checked sub-mode and BE/NF team toggle without signal loops."""
        self._syncing = True
        try:
            self._current_tool = tool
            if tool is EditorTool.BE_BASE:
                self._active_team = "BE"
            elif tool is EditorTool.NF_BASE:
                self._active_team = "NF"

            self._apply_button_availability()

            active_sub = submode_for_tool(tool)
            if active_sub is not None and active_sub.mode_id in self.submode_buttons:
                sbtn = self.submode_buttons[active_sub.mode_id]
                was = sbtn.blockSignals(True)
                sbtn.setChecked(True)
                sbtn.blockSignals(was)

            if self.team_frame is not None:
                is_base = active_sub is not None and active_sub.mode_id == "base"
                is_struct = active_sub is not None and active_sub.mode_id == "structures"
                show_team = is_base or is_struct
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

    def _on_team_clicked(self, team: str) -> None:
        if self._syncing:
            return
        normalized = "NF" if str(team).strip().upper() == "NF" else "BE"
        self._active_team = normalized
        self.team_changed.emit(normalized)
        if self._current_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE):
            target = EditorTool.NF_BASE if normalized == "NF" else EditorTool.BE_BASE
            if is_tool_available(target, self._allowed_tools, self._visible_tools):
                self.tool_selected.emit(target)


__all__ = ["ToolRailSubmodeDrawer"]
