"""Event-driven MCP Live HUD & collapsible Mini-Feed for the Studio top bar (Etappe 3C).

100 % signal-/event-driven via ``StudioLiveBridge`` — **zero polling timers** and **zero**
``source.*``, ``tools.*``, ``srctools``, or ``mapire_native`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QPoint, QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .studio_live_bridge_handlers import (
    MAX_MCP_FEED_ENTRIES,
    McpFeedEntry,
    compute_focus_camera_target,
    focus_window_on_feed_entry,
)

if TYPE_CHECKING:
    from .main_window import MainWindow
    from .studio_live_bridge import StudioLiveBridge


_HUD_STYLE_BASE = (
    "QFrame#mcpLiveHud { background: #131519; border: 1px solid #2b303a; border-radius: 5px; }"
    "QToolButton#mcpStatusPill { border-radius: 4px; padding: 2px 8px; font-size: 8.4pt; font-weight: 600; }"
    "QToolButton#mcpLockButton { background: #1a1d24; border: 1px solid #303642; border-radius: 4px; padding: 2px 7px; color: #c8d0dc; font-size: 8.3pt; font-weight: 600; }"
    "QToolButton#mcpLockButton:hover { background: #232833; border-color: #4b5568; }"
    "QToolButton#mcpLockButton:checked { background: #231f42; border: 1px solid #6366f1; color: #dbe4ff; }"
    "QToolButton#mcpSaveIndicator { border-radius: 4px; padding: 2px 7px; font-size: 8.2pt; font-weight: 600; }"
)

_STATUS_PILL_STYLES: dict[str, str] = {
    "inactive": "QToolButton#mcpStatusPill { background: #191c22; border: 1px solid #323741; color: #9ca3af; } QToolButton#mcpStatusPill:hover { background: #22262f; }",
    "ready": "QToolButton#mcpStatusPill { background: #122620; border: 1px solid #22604b; color: #86efac; } QToolButton#mcpStatusPill:hover { background: #17332a; }",
    "busy": "QToolButton#mcpStatusPill { background: #2d2111; border: 1px solid #9a631b; color: #fcd34d; } QToolButton#mcpStatusPill:hover { background: #382915; }",
    "locked": "QToolButton#mcpStatusPill { background: #1e1b38; border: 1px solid #5b5bd6; color: #c7d2fe; } QToolButton#mcpStatusPill:hover { background: #27234a; }",
}

_SAVE_STYLES: dict[bool, str] = {
    False: "QToolButton#mcpSaveIndicator { background: #171d1b; border: 1px solid #2b3f37; color: #9ecbb6; } QToolButton#mcpSaveIndicator:hover { background: #1e2824; border-color: #3d5d50; }",
    True: "QToolButton#mcpSaveIndicator { background: #2a1e11; border: 1px solid #a16207; color: #fdba74; } QToolButton#mcpSaveIndicator:hover { background: #382817; border-color: #d97706; }",
}

_POPUP_STYLE = (
    "QFrame#mcpMiniFeedPopup { background: #15181e; border: 1px solid #353c4a; border-radius: 6px; }"
    "QLabel#mcpFeedHeaderTitle { color: #e2e8f0; font-size: 8.8pt; font-weight: 600; }"
    "QLabel#mcpFeedEmpty { color: #8b95a5; font-size: 8.3pt; padding: 8px 4px; }"
    "QToolButton#mcpTracesToggle { background: #1c212b; border: 1px solid #333b4a; border-radius: 4px; padding: 2px 8px; color: #9ca7b8; font-size: 8.1pt; font-weight: 600; }"
    "QToolButton#mcpTracesToggle:checked { background: #162a33; border-color: #0e7490; color: #67e8f9; }"
    "QFrame#mcpFeedRow { background: #1a1e26; border: 1px solid #282e3a; border-radius: 4px; }"
    "QFrame#mcpFeedRow:hover { background: #202633; border-color: #0ea5e9; }"
    "QLabel#mcpRowRev { color: #94a3b8; font-size: 8.0pt; font-weight: 600; }"
    "QLabel#mcpRowLabel { color: #e5ecf6; font-size: 8.3pt; font-weight: 500; }"
    "QLabel#mcpRowDuration { color: #9aa4b2; font-size: 7.9pt; }"
    "QLabel#mcpRowCacheBadge { background: #122d36; border: 1px solid #0e7490; border-radius: 3px; color: #67e8f9; font-size: 7.5pt; font-weight: 700; padding: 1px 4px; }"
    "QToolButton#mcpRowActionBtn { background: #232834; border: 1px solid #384152; border-radius: 3px; padding: 2px 6px; color: #dbe4f0; font-size: 7.9pt; font-weight: 600; }"
    "QToolButton#mcpRowActionBtn:hover { background: #2c3445; border-color: #5b7294; }"
    "QToolButton#mcpRowActionBtn:disabled { background: #171a20; border-color: #262b35; color: #5b6472; }"
)

_OUTCOME_STYLES: dict[str, str] = {
    "PASS": "background: #12291f; border: 1px solid #22604b; border-radius: 3px; color: #86efac; font-size: 7.5pt; font-weight: 700; padding: 1px 4px;",
    "ROLLBACK": "background: #331919; border: 1px solid #8f2d2d; border-radius: 3px; color: #fca5a5; font-size: 7.5pt; font-weight: 700; padding: 1px 4px;",
    "LOCKED": "background: #1f1b3a; border: 1px solid #5b5bd6; border-radius: 3px; color: #c7d2fe; font-size: 7.5pt; font-weight: 700; padding: 1px 4px;",
    "FAIL": "background: #331d14; border: 1px solid #9a4419; border-radius: 3px; color: #fdba74; font-size: 7.5pt; font-weight: 700; padding: 1px 4px;",
}


class _McpFeedRowWidget(QFrame):
    """Single compact action row in the collapsible MCP Mini-Feed."""

    def __init__(
        self,
        entry: McpFeedEntry,
        *,
        can_undo: bool,
        on_focus: Callable[[McpFeedEntry], None],
        on_undo: Callable[[McpFeedEntry], None],
        on_hover: Callable[[tuple[float, float, float, float, float, float] | None], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.entry = entry
        self._on_hover = on_hover
        self.setObjectName("mcpFeedRow")
        self.setMouseTracking(True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(6)

        rev_lbl = QLabel(f"Rev {entry.revision}", self)
        rev_lbl.setObjectName("mcpRowRev")
        rev_lbl.setMinimumWidth(42)
        lay.addWidget(rev_lbl)

        name_lbl = QLabel(entry.display_label, self)
        name_lbl.setObjectName("mcpRowLabel")
        name_lbl.setToolTip(f"{entry.tool_name}" + (f" ({entry.error_code})" if entry.error_code else ""))
        name_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        lay.addWidget(name_lbl, 1)

        ms_txt = "<1 ms" if entry.elapsed_ms < 1.0 else f"{int(round(entry.elapsed_ms))} ms"
        dur_lbl = QLabel(ms_txt, self)
        dur_lbl.setObjectName("mcpRowDuration")
        lay.addWidget(dur_lbl)

        if entry.cache_hit:
            cache_lbl = QLabel("CACHE", self)
            cache_lbl.setObjectName("mcpRowCacheBadge")
            lay.addWidget(cache_lbl)

        out_lbl = QLabel(entry.outcome, self)
        out_lbl.setStyleSheet(_OUTCOME_STYLES.get(entry.outcome, _OUTCOME_STYLES["PASS"]))
        lay.addWidget(out_lbl)

        self.focus_button = QToolButton(self)
        self.focus_button.setObjectName("mcpRowActionBtn")
        self.focus_button.setText("Kamera hin")
        self.focus_button.setEnabled(compute_focus_camera_target(entry) is not None)
        self.focus_button.setToolTip("3D-Kamera direkt auf geänderte Bounds bzw. Stuck-/Engpass-Punkt schwenken.")
        self.focus_button.clicked.connect(lambda: on_focus(entry))
        lay.addWidget(self.focus_button)

        self.undo_button = QToolButton(self)
        self.undo_button.setObjectName("mcpRowActionBtn")
        self.undo_button.setText("Undo")
        self.undo_button.setEnabled(bool(can_undo))
        self.undo_button.setToolTip("Reguläres atomares EditorSession-Undo auslösen (Ctrl+Z).")
        self.undo_button.clicked.connect(lambda: on_undo(entry))
        lay.addWidget(self.undo_button)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._on_hover(self.entry.focus_bounds_hu)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._on_hover(None)
        super().leaveEvent(event)


class McpMiniFeedPopup(QFrame):
    """Collapsible popup displaying the last 8 live-MCP actions + trace/chalk toggle."""

    def __init__(
        self,
        *,
        on_focus: Callable[[McpFeedEntry], None],
        on_undo: Callable[[McpFeedEntry], None],
        on_hover: Callable[[tuple[float, float, float, float, float, float] | None], None],
        on_traces_toggled: Callable[[bool], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("mcpMiniFeedPopup")
        self.setStyleSheet(_POPUP_STYLE)
        self.setMinimumWidth(470)
        self._on_focus = on_focus
        self._on_undo = on_undo
        self._on_hover = on_hover
        self._rows: list[_McpFeedRowWidget] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(8)
        self.header_title = QLabel(f"Live-MCP Verlauf (0/{MAX_MCP_FEED_ENTRIES})", self)
        self.header_title.setObjectName("mcpFeedHeaderTitle")
        hdr.addWidget(self.header_title, 1)

        self.traces_toggle_button = QToolButton(self)
        self.traces_toggle_button.setObjectName("mcpTracesToggle")
        self.traces_toggle_button.setText("Spuren/Kreide")
        self.traces_toggle_button.setCheckable(True)
        self.traces_toggle_button.setChecked(True)
        self.traces_toggle_button.setToolTip(
            "Diagnose-Fahrspuren, Clearance-Marker und Kreide-Overlay im 3D-Viewport ein- oder ausblenden."
        )
        self.traces_toggle_button.toggled.connect(on_traces_toggled)
        hdr.addWidget(self.traces_toggle_button)
        root.addLayout(hdr)

        self._rows_container = QWidget(self)
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(4)
        root.addWidget(self._rows_container)

        self._empty_label = QLabel("Noch keine Live-MCP-Aktionen in dieser Sitzung.", self._rows_container)
        self._empty_label.setObjectName("mcpFeedEmpty")
        self._rows_layout.addWidget(self._empty_label)

    @property
    def row_widgets(self) -> tuple[_McpFeedRowWidget, ...]:
        return tuple(self._rows)

    def rebuild(self, entries: tuple[McpFeedEntry, ...], *, can_undo: bool) -> None:
        for row in self._rows:
            self._rows_layout.removeWidget(row)
            row.deleteLater()
        self._rows.clear()
        clipped = entries[:MAX_MCP_FEED_ENTRIES]
        self.header_title.setText(f"Live-MCP Verlauf ({len(clipped)}/{MAX_MCP_FEED_ENTRIES})")
        self._empty_label.setVisible(not clipped)
        for entry in clipped:
            row = _McpFeedRowWidget(
                entry,
                can_undo=can_undo,
                on_focus=self._on_focus,
                on_undo=self._on_undo,
                on_hover=self._on_hover,
                parent=self._rows_container,
            )
            self._rows.append(row)
            self._rows_layout.addWidget(row)
        self.adjustSize()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._on_hover(None)
        super().hideEvent(event)


class McpLiveHudWidget(QFrame):
    """Compact event-driven top-bar MCP status pill, [Lock] switch, RAM/SSD indicator & Mini-Feed."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("mcpLiveHud")
        self.setStyleSheet(_HUD_STYLE_BASE)

        self._bridge: StudioLiveBridge | None = None
        self._window: MainWindow | None = None
        self._status_state: str = "inactive"
        self._active_tool: str = ""
        self._timeout_class: str = ""
        self._wine_bake_hint: bool = False
        self._has_unsaved_changes: bool = False
        self._scene_revision: int = 0
        self._last_saved_revision: int | None = None
        self._entries: list[McpFeedEntry] = []
        self._traces_visible: bool = True

        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(5)

        self.status_pill = QToolButton(self)
        self.status_pill.setObjectName("mcpStatusPill")
        self.status_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status_pill.clicked.connect(self.toggle_feed)
        lay.addWidget(self.status_pill)

        self.lock_button = QToolButton(self)
        self.lock_button.setObjectName("mcpLockButton")
        self.lock_button.setText("Lock")
        self.lock_button.setCheckable(True)
        self.lock_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lock_button.setToolTip(
            "Manuelle Schreibsperre (STUDIO_LOCKED_BY_USER): pausiert schreibende MCP-RPCs, "
            "während lesende Kontext-Abfragen weiterlaufen."
        )
        self.lock_button.toggled.connect(self._on_lock_toggled)
        lay.addWidget(self.lock_button)

        self.save_button = QToolButton(self)
        self.save_button.setObjectName("mcpSaveIndicator")
        self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_button.clicked.connect(self._on_save_clicked)
        lay.addWidget(self.save_button)

        self.feed_popup = McpMiniFeedPopup(
            on_focus=self._on_focus_entry,
            on_undo=self._on_undo_entry,
            on_hover=self._on_hover_bounds,
            on_traces_toggled=self.set_traces_visible,
            parent=self,
        )
        self._apply_status_visuals()
        self._apply_save_visuals()

    # ------------------------------------------------------------------ Public Properties & Binding

    @property
    def traces_toggle_button(self) -> QToolButton:
        return self.feed_popup.traces_toggle_button

    @property
    def status_state(self) -> str:
        return self._status_state

    @property
    def has_unsaved_changes(self) -> bool:
        return self._has_unsaved_changes

    @property
    def scene_revision(self) -> int:
        return self._scene_revision

    @property
    def feed_entries(self) -> tuple[McpFeedEntry, ...]:
        return tuple(self._entries)

    @property
    def traces_visible(self) -> bool:
        return self._traces_visible

    def bind_bridge(self, bridge: StudioLiveBridge, window: MainWindow) -> None:
        """Connect purely via Qt signals to *bridge* (zero polling timers)."""

        if self._bridge is not None:
            for sig, slot in (
                (self._bridge.activity_changed, self._on_activity_changed),
                (self._bridge.lock_changed, self._on_bridge_lock_changed),
                (self._bridge.action_recorded, self._on_action_recorded),
                (self._bridge.save_state_changed, self._on_save_state_changed),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass

        self._bridge = bridge
        self._window = window
        bridge.activity_changed.connect(self._on_activity_changed)
        bridge.lock_changed.connect(self._on_bridge_lock_changed)
        bridge.action_recorded.connect(self._on_action_recorded)
        bridge.save_state_changed.connect(self._on_save_state_changed)

        self._entries = list(bridge.recent_actions[:MAX_MCP_FEED_ENTRIES])
        st, tool, tcls, wine = bridge.current_hud_status
        self._on_activity_changed(st, tool, tcls, wine)
        self._on_bridge_lock_changed(bridge.studio_locked_by_user)
        dirty, rev, saved_rev = bridge.current_save_state
        self._on_save_state_changed(dirty, rev, saved_rev)
        self._rebuild_feed()

    # ------------------------------------------------------------------ Signal Handlers

    def _on_activity_changed(self, status_state: str, tool_name: str, timeout_class: str, wine_bake_hint: bool) -> None:
        self._status_state = str(status_state or "inactive")
        self._active_tool = str(tool_name or "")
        self._timeout_class = str(timeout_class or "")
        self._wine_bake_hint = bool(wine_bake_hint)
        self._apply_status_visuals()
        if self._status_state == "inactive" and self.feed_popup.isVisible():
            self.feed_popup.hide()

    def _on_bridge_lock_changed(self, locked: bool) -> None:
        with QSignalBlocker(self.lock_button):
            self.lock_button.setChecked(bool(locked))
        self.lock_button.setText("Locked" if locked else "Lock")

    def _on_lock_toggled(self, checked: bool) -> None:
        self.lock_button.setText("Locked" if checked else "Lock")
        if self._bridge is not None:
            self._bridge.set_studio_locked(bool(checked))

    def _on_save_state_changed(self, has_unsaved: bool, scene_revision: int, last_saved_revision: object) -> None:
        self._has_unsaved_changes = bool(has_unsaved)
        self._scene_revision = int(scene_revision)
        self._last_saved_revision = int(last_saved_revision) if isinstance(last_saved_revision, int) else None
        self._apply_save_visuals()
        self._rebuild_feed()

    def _on_action_recorded(self, entry: object) -> None:
        if not isinstance(entry, McpFeedEntry):
            return
        self._entries.insert(0, entry)
        del self._entries[MAX_MCP_FEED_ENTRIES:]
        self._apply_status_visuals()
        self._rebuild_feed()

    # ------------------------------------------------------------------ UI Updates & Actions

    def _apply_status_visuals(self) -> None:
        st = self._status_state if self._status_state in _STATUS_PILL_STYLES else "inactive"
        count_tag = f" ({len(self._entries)})" if self._entries else ""
        if st == "busy":
            wine_note = " · Wine-Bake" if self._wine_bake_hint else ""
            t_tag = f", {self._timeout_class}" if self._timeout_class else ""
            text = f"● Agent arbeitet ({self._active_tool}{t_tag}{wine_note}) — Maus loslassen"
            tip = "Live-MCP-Operation aktiv — bitte während der Änderung kurz Maus/Drag ruhen lassen."
        elif st == "locked":
            text = f"● Manuell gesperrt ([Lock] aktiv){count_tag} ▾"
            tip = "Schreibende MCP-Operationen sind pausiert (STUDIO_LOCKED_BY_USER). Klicken für Mini-Feed."
        elif st == "ready":
            text = f"● MCP Bereit — Maus frei{count_tag} ▾"
            tip = "Live-MCP-Bridge aktiv und bereit. Klicken für die letzten 8 Agenten-Aktionen."
        else:
            text = f"● MCP Inaktiv{count_tag} ▾"
            tip = "Live-MCP-Bridge inaktiv / kein lokaler Listener aktiv."
        self.status_pill.setText(text)
        self.status_pill.setToolTip(tip)
        self.status_pill.setStyleSheet(_STATUS_PILL_STYLES[st])

    def _apply_save_visuals(self) -> None:
        rev = self._scene_revision
        if self._has_unsaved_changes:
            self.save_button.setText(f"● Ungespeichert im RAM (Rev {rev})")
            self.save_button.setToolTip("Ungesicherte Änderungen im RAM — klicken zum sofortigen Speichern (Ctrl+S).")
        else:
            self.save_button.setText(f"Gesichert Rev {rev}")
            self.save_button.setToolTip("Alle Änderungen sind sicher auf Platte gespeichert.")
        self.save_button.setStyleSheet(_SAVE_STYLES[self._has_unsaved_changes])

    def _rebuild_feed(self) -> None:
        can_undo = bool(self._window is not None and self._window.session.can_undo)
        self.feed_popup.rebuild(tuple(self._entries), can_undo=can_undo)

    def toggle_feed(self) -> None:
        if self.feed_popup.isVisible():
            self.feed_popup.hide()
            return
        self._rebuild_feed()
        anchor = self.mapToGlobal(QPoint(0, self.height() + 4))
        self.feed_popup.move(anchor)
        self.feed_popup.show()

    def _on_save_clicked(self) -> None:
        if self._window is not None:
            self._window._save_project()

    def _on_focus_entry(self, entry: McpFeedEntry) -> None:
        if self._window is not None:
            focus_window_on_feed_entry(self._window, entry)
        self.feed_popup.hide()

    def _on_undo_entry(self, _entry: McpFeedEntry) -> None:
        if self._window is not None:
            self._window._undo()
        self._rebuild_feed()

    def _on_hover_bounds(self, bounds_hu: tuple[float, float, float, float, float, float] | None) -> None:
        if self._window is None or self._window.viewport_3d is None:
            return
        self._window.viewport_3d.canvas._collab_overlay_3d.set_hover_bounds(bounds_hu)

    def set_traces_visible(self, visible: bool) -> None:
        self._traces_visible = bool(visible)
        with QSignalBlocker(self.traces_toggle_button):
            self.traces_toggle_button.setChecked(self._traces_visible)
        if self._window is not None and self._window.viewport_3d is not None:
            ov = self._window.viewport_3d.canvas._collab_overlay_3d
            ov.show_traces = self._traces_visible
            ov.show_chalk = self._traces_visible
            self._window.viewport_3d.canvas.update()


__all__ = [
    "McpFeedEntry",
    "McpLiveHudWidget",
    "McpMiniFeedPopup",
    "compute_focus_camera_target",
    "focus_window_on_feed_entry",
]
