"""Undo/redo history independent from any UI framework."""

from __future__ import annotations

from dataclasses import dataclass

from .commands import Command
from .project_state import ProjectState
from .validation import ensure_valid


DEFAULT_MAX_HISTORY_DEPTH = 200


@dataclass(frozen=True)
class HistoryEntry:
    command: Command
    before: ProjectState
    after: ProjectState


class History:
    """A depth-bounded linear command history with an explicit redo branch."""

    def __init__(
        self,
        initial_state: ProjectState,
        *,
        max_depth: int | None = DEFAULT_MAX_HISTORY_DEPTH,
    ):
        if max_depth is not None and (isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1):
            raise ValueError("max_depth must be a positive integer or None")
        self._state = ensure_valid(initial_state)
        self._max_depth = max_depth
        self._undo_stack: list[HistoryEntry] = []
        self._redo_stack: list[HistoryEntry] = []

    @property
    def max_depth(self) -> int | None:
        return self._max_depth

    @property
    def state(self) -> ProjectState:
        return self._state

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def execute(self, command: Command) -> ProjectState:
        """Apply one command atomically, cap undo depth, and discard redo only on success."""

        before = self._state
        after = command.apply(before)
        entry = HistoryEntry(command=command, before=before, after=after)
        self._state = after
        self._undo_stack.append(entry)
        if self._max_depth is not None and len(self._undo_stack) > self._max_depth:
            del self._undo_stack[: -self._max_depth]
        self._redo_stack.clear()
        return self._state

    def undo(self) -> ProjectState:
        if not self._undo_stack:
            return self._state
        entry = self._undo_stack.pop()
        self._state = entry.before
        self._redo_stack.append(entry)
        return self._state

    def redo(self) -> ProjectState:
        if not self._redo_stack:
            return self._state
        entry = self._redo_stack.pop()
        self._state = entry.after
        self._undo_stack.append(entry)
        return self._state
