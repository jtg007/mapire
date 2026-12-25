"""Qt-free EditorSession synchronizer for :class:`core.chalk_annotations.ChalkAnnotationStore`.

Subscribes to ``EditorSession`` notifications (zero fields added to ``EditorSession`` or
``ProjectController``) so that chalk annotations consumed by ``mapire_apply_scene_batch``
automatically reappear when that exact batch is undone via ``Ctrl+Z`` and re-archive on
``Ctrl+Y`` redo.

Zero Qt, OpenGL, ``tools/``, or widget imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from core.chalk_annotations import ChalkAnnotationStore

if TYPE_CHECKING:
    from .editor_session import EditorSession


class SessionChalkSync:
    """Headless bridge connecting ``EditorSession`` Undo/Redo to :class:`ChalkAnnotationStore`."""

    def __init__(self, session: "EditorSession", store: ChalkAnnotationStore | None = None) -> None:
        self._session = session
        self._store = store if store is not None else ChalkAnnotationStore()
        self._last_scene_id: tuple[str, int] = self._scene_identity()
        session.subscribe(self.on_session_changed)

    @property
    def store(self) -> ChalkAnnotationStore:
        return self._store

    def dispose(self) -> None:
        self._session.unsubscribe(self.on_session_changed)

    def _scene_identity(self) -> tuple[str, int]:
        s = self._session
        if s.is_vmf_overlay_mode and s.scene_controller.vmf_backend is not None:
            return ("vmf_overlay", id(s.scene_controller.vmf_backend.base_data))
        return ("procedural", int(s.project_controller.document_revision))

    def current_history_cursor(self) -> tuple[str, int, int]:
        """Return ``(scene_mode, current_history_rev, undo_depth)`` for the active timeline."""

        s = self._session
        if s.is_vmf_overlay_mode and s.scene_controller.vmf_backend is not None:
            hist = s.scene_controller.vmf_backend.history
            return ("vmf_overlay", int(hist.current_rev), int(hist.undo_depth))
        hist_p = s.project_controller.history
        return ("procedural", int(hist_p.state_revision), int(hist_p.undo_depth))

    def consume_for_batch(
        self,
        selector: bool | Sequence[str] | None,
        *,
        before_cursor: tuple[str, int, int],
    ) -> list[str]:
        """Archive chalk marks consumed by a committed scene batch (restorable on Ctrl+Z)."""

        if not selector:
            return []
        after_mode, after_rev, after_depth = self.current_history_cursor()
        before_mode, before_rev, _before_depth = before_cursor
        if after_mode != before_mode or after_rev == before_rev:
            # No scene undo step was pushed (e.g. chalk-only clear op): use local clear.
            return self._store.clear(selector)
        return self._store.consume_for_scene_batch(
            selector,
            scene_mode=after_mode,
            before_history_rev=before_rev,
            after_history_rev=after_rev,
            after_undo_depth=after_depth,
        )

    def on_session_changed(self, _session: "EditorSession") -> None:
        scene_id = self._scene_identity()
        if scene_id != self._last_scene_id:
            self._last_scene_id = scene_id
            self._store.reset_for_new_scene()
            return
        mode, rev, depth = self.current_history_cursor()
        self._store.sync_to_scene_history(
            scene_mode=mode,
            current_history_rev=rev,
            undo_depth=depth,
        )


__all__ = ["SessionChalkSync"]
