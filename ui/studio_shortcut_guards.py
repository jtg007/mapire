"""Window shortcut conflict inspection and active-drag shortcut guard filter.

Pure structural extraction from ``ui/studio_workspace_tabs.py`` to preserve
headroom under the 1,000-line ratchet with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from .studio_workspace_tabs import StudioWorkspaceTabsController


_PURE_MODIFIER_KEYS = frozenset(
    {
        Qt.Key.Key_Shift,
        Qt.Key.Key_Control,
        Qt.Key.Key_Alt,
        Qt.Key.Key_Meta,
        Qt.Key.Key_AltGr,
        Qt.Key.Key_Super_L,
        Qt.Key.Key_Super_R,
    }
)

_COMMAND_MODIFIERS = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)

_PLAYTEST_PASSTHROUGH_KEYS = frozenset(
    {
        Qt.Key.Key_Space,
        Qt.Key.Key_Tab,
        Qt.Key.Key_C,
        Qt.Key.Key_F,
        Qt.Key.Key_R,
        Qt.Key.Key_BracketLeft,
        Qt.Key.Key_BracketRight,
    }
)

_CAMERA_NAV_DRAG_MODES = frozenset({"look", "orbit", "pan", "playtest_look"})


def find_ambiguous_window_shortcuts(window: QWidget) -> list[tuple[str, tuple[str, ...]]]:
    """Inspect all enabled ``QAction`` and ``QShortcut`` bindings on ``window`` for collisions."""
    entries_by_key: dict[str, list[tuple[int, QWidget | None, Qt.ShortcutContext, str]]] = {}

    def _record(
        obj_id: int,
        owner: QWidget | None,
        ctx: Qt.ShortcutContext,
        seq: QKeySequence,
        label: str,
    ) -> None:
        text = seq.toString(QKeySequence.SequenceFormat.PortableText).strip()
        if not text:
            return
        bucket = entries_by_key.setdefault(text, [])
        if any(existing[0] == obj_id for existing in bucket):
            return
        bucket.append((obj_id, owner, ctx, label))

    for widget in [window, *window.findChildren(QWidget)]:
        for act in widget.actions():
            if not act.isEnabled():
                continue
            label = f"QAction:{(act.text() or act.objectName() or 'unnamed').replace('&', '')}"
            ctx = act.shortcutContext()
            for seq in act.shortcuts():
                _record(id(act), widget, ctx, seq, label)

    for sc in window.findChildren(QShortcut):
        if not sc.isEnabled():
            continue
        parent = sc.parent()
        owner = parent if isinstance(parent, QWidget) else None
        key_txt = sc.key().toString(QKeySequence.SequenceFormat.PortableText)
        label = f"QShortcut:{sc.objectName() or key_txt}"
        _record(id(sc), owner, sc.context(), sc.key(), label)

    global_ctxs = (Qt.ShortcutContext.WindowShortcut, Qt.ShortcutContext.ApplicationShortcut)

    def _conflicts(
        a: tuple[int, QWidget | None, Qt.ShortcutContext, str],
        b: tuple[int, QWidget | None, Qt.ShortcutContext, str],
    ) -> bool:
        if a[2] in global_ctxs or b[2] in global_ctxs:
            return True
        if a[1] is None or b[1] is None:
            return True
        return a[1] is b[1] or a[1].isAncestorOf(b[1]) or b[1].isAncestorOf(a[1])

    conflicts: list[tuple[str, tuple[str, ...]]] = []
    for key_text, items in sorted(entries_by_key.items()):
        if len(items) < 2:
            continue
        involved: list[str] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if _conflicts(items[i], items[j]):
                    if items[i][3] not in involved:
                        involved.append(items[i][3])
                    if items[j][3] not in involved:
                        involved.append(items[j][3])
        if len(involved) >= 2:
            conflicts.append((key_text, tuple(involved)))
    return conflicts


class ActiveDragShortcutFilter(QObject):
    """Blocks edit/navigation shortcuts deterministically while a 2D/3D viewport drag is active."""

    def __init__(self, controller: "StudioWorkspaceTabsController", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._ctrl = controller

    def _handle_3d_camera_nav_key(
        self, obj: QObject, event: QEvent, etype: QEvent.Type
    ) -> bool | None:
        """Allow 3D WASD/QE/Arrow fly & playtest keys while right-click looking or orbiting/panning."""
        w = self._ctrl._win
        vp = w._viewport_3d
        if vp is None or w.map_stack.currentWidget() is not vp:
            return None
        drag_mode = getattr(vp.canvas, "_drag_mode", None)
        if drag_mode not in _CAMERA_NAV_DRAG_MODES:
            return None
        if self._ctrl.has_active_edit_drag_gesture():
            return None
        mods = event.modifiers()  # type: ignore[attr-defined]
        if mods & _COMMAND_MODIFIERS:
            return None
        from .viewport_3d import resolve_fly_action_for_key_event

        is_fly_key = resolve_fly_action_for_key_event(event) is not None
        is_playtest_key = bool(
            getattr(vp.canvas, "_playtest_active", False)
            and (is_fly_key or event.key() in _PLAYTEST_PASSTHROUGH_KEYS)  # type: ignore[attr-defined]
        )
        if not (is_fly_key or is_playtest_key):
            return None
        if etype == QEvent.Type.ShortcutOverride:
            # Suppress competing WindowShortcuts (e.g. 'S' Side Route, AZERTY 'Z' Zones) so KeyPress reaches canvas.
            event.accept()
            return True
        if obj is vp.canvas or obj is vp:
            return False
        if obj is w and self._ctrl._active_text_focus_widget() is None:
            vp.canvas.setFocus()
            vp.canvas.keyPressEvent(event)
            event.accept()
            return True
        return None

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        etype = event.type()
        if etype not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            return False
        w = self._ctrl._win
        vp = w._viewport_3d
        if (
            vp is not None
            and w.map_stack.currentWidget() is vp
            and self._ctrl._active_text_focus_widget() is None
            and getattr(vp, "_chalk_controller", None) is not None
            and (
                not self._ctrl.has_active_edit_drag_gesture()
                or (vp._chalk_controller.is_dragging and event.key() == Qt.Key.Key_Escape)  # type: ignore[attr-defined]
            )
        ):
            if vp._chalk_controller.handle_3d_key_event(event, etype=etype):
                return True
        if not self._ctrl.has_active_drag_gesture():
            return False
        key = event.key()  # type: ignore[attr-defined]
        if key in _PURE_MODIFIER_KEYS:
            return False
        if key == Qt.Key.Key_Escape:
            if etype == QEvent.Type.KeyPress and obj is self._ctrl._win:
                w = self._ctrl._win
                if w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d:
                    w._viewport_3d.handle_escape()
                else:
                    w.map_editor.handle_escape()
                event.accept()
                return True
            return False
        cam_decision = self._handle_3d_camera_nav_key(obj, event, etype)
        if cam_decision is not None:
            return cam_decision
        event.accept()
        return True


__all__ = [
    "ActiveDragShortcutFilter",
    "find_ambiguous_window_shortcuts",
]
