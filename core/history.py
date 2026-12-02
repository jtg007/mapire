"""Undo/redo history independent from any UI framework."""

from __future__ import annotations

from dataclasses import dataclass

from .commands import Command
from .project_state import ProjectState
from .validation import ensure_valid


@dataclass(frozen=True)
class HistoryEntry:
    command: Command
    before: ProjectState
    after: ProjectState


class History:
    """A linear command history with an explicit redo branch."""

    def __init__(self, initial_state: ProjectState):
        self._state = ensure_valid(initial_state)
        self._undo_stack: list[HistoryEntry] = []
        self._redo_stack: list[HistoryEntry] = []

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
        """Apply one command atomically and discard redo only on success."""

        before = self._state
        after = command.apply(before)
        entry = HistoryEntry(command=command, before=before, after=after)
        self._state = after
        self._undo_stack.append(entry)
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
