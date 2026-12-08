"""Contextual sub-mode and team switcher strip for grouped left-rail tools (AP 15b).

Mounted at the leading edge of :class:`~ui.tool_options_bar.MapToolOptionsBar` in both
2D and 3D viewports whenever a multi-tool core group (``Bases & Buildings``,
``Routes``, or ``Inspect``) is active.

Contains zero ``source.*`` or ``tools.*`` imports and performs zero disk I/O.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QSizePolicy, QToolButton, QWidget

from .branding import BE_BLUE, NF_RED
from .tool_groups import (
    TOOL_GROUPS,
    ToolGroupId,
    ToolSubModeSpec,
    is_submode_available,
    is_tool_available,
    submode_for_tool,
    tool_group_for,
)
from .tool_option_icons import bar_divider, paint_swatch_icon, segment_group_frame
from .tools import EditorTool


class ToolSubmodeBar(QWidget):
    """Compact bottom-bar switcher for grouped tool sub-modes and BE/NF team choice."""

    tool_selected = Signal(object)
    team_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current_tool: EditorTool = EditorTool.SELECT
        self._allowed_tools: frozenset[EditorTool] | None = None
        self._visible_tools: frozenset[EditorTool] | None = None
        self._active_team: str = "BE"
        self._syncing: bool = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.group_strips: dict[ToolGroupId, QWidget] = {}
        self.submode_buttons: dict[str, QToolButton] = {}
        self._submode_specs: dict[str, ToolSubModeSpec] = {}
        self._button_groups: dict[ToolGroupId, QButtonGroup] = {}

        self.team_divider: QFrame | None = None
        self.team_frame: QFrame | None = None
        self.team_buttons: dict[str, QToolButton] = {}
        self._team_group: QButtonGroup | None = None

        for spec in TOOL_GROUPS:
            if not spec.is_multi_tool:
                continue
            strip = QWidget(self)
            strip_layout = QHBoxLayout(strip)
            strip_layout.setContentsMargins(0, 0, 0, 0)
            strip_layout.setSpacing(6)

            seg, seg_layout = segment_group_frame(strip)
            bgroup = QButtonGroup(strip)
            bgroup.setExclusive(True)
            self._button_groups[spec.group_id] = bgroup

            for sub in spec.submodes:
                btn = QToolButton(seg)
                btn.setObjectName("toolOptionSegment")
                btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
                btn.setText(sub.label)
                btn.setToolTip(f"<b>{sub.label}</b> ({sub.shortcut})<br>{sub.tooltip}")
                btn.setCheckable(True)
                btn.setFixedHeight(24)
                btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                btn.clicked.connect(lambda _c=False, mode_id=sub.mode_id: self._on_submode_clicked(mode_id))
                bgroup.addButton(btn)
                seg_layout.addWidget(btn)
                self.submode_buttons[sub.mode_id] = btn
                self._submode_specs[sub.mode_id] = sub

            strip_layout.addWidget(seg)

            if spec.group_id is ToolGroupId.BASES_BUILDINGS:
                self.team_divider = bar_divider(strip)
                self.team_frame, team_layout = segment_group_frame(strip)
                self._team_group = QButtonGroup(strip)
                self._team_group.setExclusive(True)
                for team_key, swatch_hex, tip in (
                    ("BE", BE_BLUE, "Brenodi Empire (BE) team — switches Starter Base to BE Base (B)."),
                    ("NF", NF_RED, "Northern Faction (NF) team — switches Starter Base to NF Base (N)."),
                ):
                    tbtn = QToolButton(self.team_frame)
                    tbtn.setObjectName("toolOptionSegment")
                    tbtn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                    tbtn.setIcon(paint_swatch_icon(swatch_hex, 10))
                    tbtn.setIconSize(QSize(10, 10))
                    tbtn.setText(team_key)
                    tbtn.setToolTip(tip)
                    tbtn.setCheckable(True)
                    tbtn.setFixedHeight(24)
                    tbtn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                    tbtn.clicked.connect(lambda _c=False, tk=team_key: self._on_team_clicked(tk))
                    self._team_group.addButton(tbtn)
                    team_layout.addWidget(tbtn)
                    self.team_buttons[team_key] = tbtn
                self.team_buttons["BE"].setChecked(True)
                strip_layout.addWidget(self.team_divider)
                strip_layout.addWidget(self.team_frame)

            strip.setVisible(False)
            self.group_strips[spec.group_id] = strip
            layout.addWidget(strip, 0, Qt.AlignmentFlag.AlignVCenter)

        self.trailing_divider = bar_divider(self)
        self.trailing_divider.setVisible(False)
        layout.addWidget(self.trailing_divider, 0, Qt.AlignmentFlag.AlignVCenter)

        self.setVisible(False)

    # ------------------------------------------------------------ Accessors & gating

    @property
    def active_team(self) -> str:
        return self._active_team

    def set_active_team(self, team: str) -> None:
        """Silently synchronize the BE/NF toggle (e.g. when switching between 2D and 3D)."""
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
        """Apply declarative workspace tool gating to all sub-mode and team buttons."""
        self._allowed_tools = allowed
        self._visible_tools = visible
        self._apply_button_availability()

    def is_tool_enabled(self, tool: EditorTool) -> bool:
        """Return whether *tool*'s sub-mode/team control is currently enabled."""
        if tool is EditorTool.BE_BASE:
            return self.team_buttons["BE"].isEnabled() and self.submode_buttons["base"].isEnabled()
        if tool is EditorTool.NF_BASE:
            return self.team_buttons["NF"].isEnabled() and self.submode_buttons["base"].isEnabled()
        sub = submode_for_tool(tool)
        if sub is None:
            return is_tool_available(tool, self._allowed_tools, self._visible_tools)
        btn = self.submode_buttons.get(sub.mode_id)
        return bool(btn.isEnabled()) if btn is not None else False

    def button_for_tool(self, tool: EditorTool) -> QToolButton | None:
        """Return the sub-mode button owning *tool* (or ``None`` for single-tool groups)."""
        sub = submode_for_tool(tool)
        return self.submode_buttons.get(sub.mode_id) if sub is not None else None

    def has_visible_strip(self, tool: EditorTool | None = None) -> bool:
        """Return ``True`` when *tool* belongs to a multi-tool group with an active sub-mode strip."""
        check = self._current_tool if tool is None else tool
        gid = tool_group_for(check)
        if gid is None or gid not in self.group_strips:
            return False
        return any(
            is_submode_available(sub, self._allowed_tools, self._visible_tools)
            for sub in self._submodes_for_group(gid)
        )

    def sync_for_tool(self, tool: EditorTool, *, has_trailing_controls: bool = False) -> bool:
        """Synchronize visible strip, checked sub-mode, and BE/NF toggle without signal loops."""
        self._syncing = True
        try:
            self._current_tool = tool
            if tool is EditorTool.BE_BASE:
                self._active_team = "BE"
            elif tool is EditorTool.NF_BASE:
                self._active_team = "NF"

            self._apply_button_availability()

            active_gid = tool_group_for(tool)
            active_sub = submode_for_tool(tool)
            show_bar = active_gid in self.group_strips and self.has_visible_strip(tool)

            for gid, strip in self.group_strips.items():
                strip.setVisible(show_bar and gid is active_gid)

            if active_sub is not None:
                sbtn = self.submode_buttons.get(active_sub.mode_id)
                if sbtn is not None:
                    was = sbtn.blockSignals(True)
                    sbtn.setChecked(True)
                    sbtn.blockSignals(was)

            if active_gid is ToolGroupId.BASES_BUILDINGS and self.team_frame is not None and self.team_divider is not None:
                is_base_mode = active_sub is not None and active_sub.mode_id == "base"
                is_struct_mode = active_sub is not None and active_sub.mode_id == "structures"
                show_team = show_bar and (is_base_mode or is_struct_mode)
                if is_base_mode:
                    be_ok = is_tool_available(EditorTool.BE_BASE, self._allowed_tools, self._visible_tools)
                    nf_ok = is_tool_available(EditorTool.NF_BASE, self._allowed_tools, self._visible_tools)
                    self.team_buttons["BE"].setEnabled(be_ok)
                    self.team_buttons["BE"].setVisible(be_ok)
                    self.team_buttons["NF"].setEnabled(nf_ok)
                    self.team_buttons["NF"].setVisible(nf_ok)
                    show_team = show_team and (be_ok or nf_ok)
                elif is_struct_mode:
                    struct_ok = is_tool_available(EditorTool.STRUCTURE, self._allowed_tools, self._visible_tools)
                    for tbtn in self.team_buttons.values():
                        tbtn.setEnabled(struct_ok)
                        tbtn.setVisible(struct_ok)
                    show_team = show_team and struct_ok
                self.team_divider.setVisible(show_team)
                self.team_frame.setVisible(show_team)
                tbtn = self.team_buttons.get(self._active_team)
                if tbtn is not None:
                    was = tbtn.blockSignals(True)
                    tbtn.setChecked(True)
                    tbtn.blockSignals(was)

            self.trailing_divider.setVisible(show_bar and has_trailing_controls)
            self.setVisible(show_bar)
            return show_bar
        finally:
            self._syncing = False

    # ------------------------------------------------------------ Internal helpers

    def _submodes_for_group(self, gid: ToolGroupId) -> tuple[ToolSubModeSpec, ...]:
        for spec in TOOL_GROUPS:
            if spec.group_id is gid:
                return spec.submodes
        return ()

    def _apply_button_availability(self) -> None:
        for mode_id, sub in self._submode_specs.items():
            ok = is_submode_available(sub, self._allowed_tools, self._visible_tools)
            btn = self.submode_buttons[mode_id]
            btn.setEnabled(ok)
            btn.setVisible(ok)
        be_ok = is_tool_available(EditorTool.BE_BASE, self._allowed_tools, self._visible_tools)
        nf_ok = is_tool_available(EditorTool.NF_BASE, self._allowed_tools, self._visible_tools)
        if self._current_tool is not EditorTool.STRUCTURE:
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


__all__ = ["ToolSubmodeBar"]
