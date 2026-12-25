"""Undo/redo history independent from any UI framework."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .commands import Command, ReplaceTerrain
from .project_state import ProjectState, generation_inputs
from .terrain.results import TerrainResult
from .validation import ensure_valid


DEFAULT_MAX_HISTORY_DEPTH = 200


def _validate_max_depth(max_depth: int | None) -> int | None:
    if max_depth is not None and (
        isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1
    ):
        raise ValueError("max_depth must be a positive integer or None")
    return max_depth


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
        self._max_depth = _validate_max_depth(max_depth)
        self._state = ensure_valid(initial_state)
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


@dataclass(frozen=True)
class ProjectHistorySnapshot:
    """One immutable node on the authoritative single-stack project timeline."""

    state: ProjectState
    state_revision: int
    generation_revision: int


@dataclass(frozen=True)
class ProjectHistoryEntry:
    """One atomic command transition on :class:`ProjectHistory`."""

    command: Command
    before: ProjectHistorySnapshot
    after: ProjectHistorySnapshot


class ProjectHistory:
    """Single-stack undo/redo timeline with explicit ``generation_inputs`` revisions.

    All user commands—both terrain-generating and non-generating—operate on one
    authoritative :class:`ProjectState` stack.  ``generation_revision`` advances
    only when :func:`generation_inputs` actually change, allowing asynchronous
    :class:`TerrainResult` deliveries to bind onto the current state (and any
    contiguous snapshots sharing the same ``generation_revision``) without
    creating an extra undo step, while silently discarding stale worker results.
    """

    def __init__(
        self,
        initial_state: ProjectState,
        *,
        max_depth: int | None = DEFAULT_MAX_HISTORY_DEPTH,
    ):
        self._max_depth = _validate_max_depth(max_depth)
        valid = ensure_valid(initial_state)
        self._state_rev_seq = 0
        self._gen_rev_seq = 0
        self._current = ProjectHistorySnapshot(
            state=valid,
            state_revision=0,
            generation_revision=0,
        )
        self._undo_stack: list[ProjectHistoryEntry] = []
        self._redo_stack: list[ProjectHistoryEntry] = []
        self._preview_base: ProjectHistorySnapshot | None = None
        self._preview_key: str | None = None
        self._preview_last_command: Command | None = None
        self._last_saved_revision: int | None = None

    @property
    def max_depth(self) -> int | None:
        return self._max_depth

    @property
    def snapshot(self) -> ProjectHistorySnapshot:
        return self._current

    @property
    def state(self) -> ProjectState:
        return self._current.state

    @property
    def state_revision(self) -> int:
        return self._current.state_revision

    @property
    def last_saved_revision(self) -> int | None:
        return self._last_saved_revision

    def mark_saved(self, revision: int | None = None) -> None:
        self._last_saved_revision = int(self._current.state_revision) if revision is None else int(revision)

    def clear_saved_revision(self) -> None:
        self._last_saved_revision = None

    @property
    def generation_revision(self) -> int:
        return self._current.generation_revision

    @property
    def current_generation_inputs(self) -> tuple[object, ...]:
        return generation_inputs(self._current.state)

    @property
    def has_active_preview(self) -> bool:
        return self._preview_base is not None

    @property
    def active_preview_key(self) -> str | None:
        return self._preview_key

    @property
    def undo_depth(self) -> int:
        pending = (
            1
            if (self._preview_base is not None and self._current.state != self._preview_base.state)
            else 0
        )
        return len(self._undo_stack) + pending

    @property
    def redo_depth(self) -> int:
        return 0 if self._preview_base is not None else len(self._redo_stack)

    @property
    def can_undo(self) -> bool:
        return self.undo_depth > 0

    @property
    def can_redo(self) -> bool:
        return self._preview_base is None and bool(self._redo_stack)

    def _build_next_snapshot(
        self,
        before: ProjectHistorySnapshot,
        command: Command,
    ) -> ProjectHistorySnapshot:
        candidate = command.apply(before.state)
        inputs_changed = generation_inputs(candidate) != generation_inputs(before.state)
        if inputs_changed:
            if (
                candidate.terrain_result is not None
                and candidate.terrain_result is before.state.terrain_result
            ):
                candidate = replace(candidate, terrain_result=None)
        elif (
            not isinstance(command, ReplaceTerrain)
            and candidate.terrain_result is None
            and before.state.terrain_result is not None
        ):
            candidate = replace(candidate, terrain_result=before.state.terrain_result)
        after_state = ensure_valid(candidate)

        self._state_rev_seq += 1
        next_state_rev = self._state_rev_seq
        if inputs_changed:
            self._gen_rev_seq += 1
            next_gen_rev = self._gen_rev_seq
        else:
            next_gen_rev = before.generation_revision

        return ProjectHistorySnapshot(
            state=after_state,
            state_revision=next_state_rev,
            generation_revision=next_gen_rev,
        )

    def preview(
        self,
        command: Command,
        *,
        transaction_key: str | None = None,
    ) -> ProjectState:
        """Apply an interactive live-preview command without pushing intermediate undo steps."""

        if (
            self._preview_base is not None
            and self._preview_key is not None
            and transaction_key is not None
            and transaction_key != self._preview_key
        ):
            self.commit_preview()
        if self._preview_base is None:
            self._preview_base = self._current
            self._preview_key = transaction_key
        elif self._preview_key is None and transaction_key is not None:
            self._preview_key = transaction_key
        self._current = self._build_next_snapshot(self._current, command)
        self._preview_last_command = command
        return self._current.state

    def commit_preview(
        self,
        command: Command | None = None,
        *,
        transaction_key: str | None = None,
    ) -> ProjectState:
        """Finalize any active live-preview transaction into a single atomic undo step."""

        if command is None:
            if self._preview_base is None:
                return self._current.state
            base = self._preview_base
            target = self._current
            last_cmd = self._preview_last_command
            self._preview_base = None
            self._preview_key = None
            self._preview_last_command = None
            if target.state == base.state or last_cmd is None:
                self._current = base
                return self._current.state
            self._undo_stack.append(
                ProjectHistoryEntry(command=last_cmd, before=base, after=target)
            )
            if self._max_depth is not None and len(self._undo_stack) > self._max_depth:
                del self._undo_stack[: -self._max_depth]
            self._redo_stack.clear()
            return self._current.state

        if self._preview_base is not None:
            if self._preview_key is not None and transaction_key != self._preview_key:
                self.commit_preview()
                return self.execute(command)
            base = self._preview_base
            self._preview_base = None
            self._preview_key = None
            self._preview_last_command = None
            after = self._build_next_snapshot(self._current, command)
            if after.state == base.state:
                self._current = base
                return self._current.state
            self._undo_stack.append(
                ProjectHistoryEntry(command=command, before=base, after=after)
            )
            if self._max_depth is not None and len(self._undo_stack) > self._max_depth:
                del self._undo_stack[: -self._max_depth]
            self._redo_stack.clear()
            self._current = after
            return self._current.state
        return self.execute(command)

    def cancel_preview(self) -> ProjectState | None:
        """Discard an uncommitted live preview and restore the pre-interaction snapshot."""

        if self._preview_base is None:
            return None
        base = self._preview_base
        self._preview_base = None
        self._preview_key = None
        self._preview_last_command = None
        self._current = base
        return self._current.state

    def execute(self, command: Command) -> ProjectState:
        """Apply one command on the single timeline and update state/generation revisions."""

        if self._preview_base is not None:
            self.commit_preview()
        before = self._current
        after = self._build_next_snapshot(before, command)
        self._undo_stack.append(
            ProjectHistoryEntry(command=command, before=before, after=after)
        )
        if self._max_depth is not None and len(self._undo_stack) > self._max_depth:
            del self._undo_stack[: -self._max_depth]
        self._redo_stack.clear()
        self._current = after
        return self._current.state

    def undo(self) -> ProjectState:
        if self._preview_base is not None:
            self.commit_preview()
        if not self._undo_stack:
            return self._current.state
        entry = self._undo_stack.pop()
        self._current = entry.before
        self._redo_stack.append(entry)
        return self._current.state

    def redo(self) -> ProjectState:
        if self._preview_base is not None or not self._redo_stack:
            return self._current.state
        entry = self._redo_stack.pop()
        self._current = entry.after
        self._undo_stack.append(entry)
        return self._current.state

    def attach_terrain_result(
        self,
        terrain_result: TerrainResult,
        *,
        generation_revision: int | None = None,
        expected_generation_inputs: tuple[object, ...] | None = None,
    ) -> bool:
        """Bind an asynchronous :class:`TerrainResult` without adding an undo step.

        Returns ``True`` when the result matches the current ``generation_revision``
        (and/or ``expected_generation_inputs``) and was bound onto the timeline.
        Returns ``False`` without mutating history when the result belongs to an
        outdated generation revision.
        """

        if generation_revision is None and expected_generation_inputs is None:
            raise ValueError(
                "generation_revision or expected_generation_inputs is required to attach terrain"
            )
        if not isinstance(terrain_result, TerrainResult):
            ReplaceTerrain(terrain_result).apply(self._current.state)

        current_gen_rev = self._current.generation_revision
        current_inputs = generation_inputs(self._current.state)
        if generation_revision is not None and generation_revision != current_gen_rev:
            return False
        if expected_generation_inputs is not None and expected_generation_inputs != current_inputs:
            return False

        # Validate every affected snapshot before mutating timeline state so a
        # malformed TerrainResult leaves history untouched.
        candidates_by_state_rev: dict[int, ProjectState] = {}

        def _stage(snap: ProjectHistorySnapshot) -> None:
            if snap.generation_revision != current_gen_rev:
                return
            if snap.state_revision in candidates_by_state_rev:
                return
            if generation_inputs(snap.state) != current_inputs:
                return
            candidates_by_state_rev[snap.state_revision] = ensure_valid(
                replace(snap.state, terrain_result=terrain_result)
            )

        _stage(self._current)
        if self._preview_base is not None:
            _stage(self._preview_base)
        for entry in self._undo_stack:
            _stage(entry.before)
            _stage(entry.after)
        for entry in self._redo_stack:
            _stage(entry.before)
            _stage(entry.after)

        remapped: dict[int, ProjectHistorySnapshot] = {}
        for old_state_rev, updated_state in candidates_by_state_rev.items():
            self._state_rev_seq += 1
            remapped[old_state_rev] = ProjectHistorySnapshot(
                state=updated_state,
                state_revision=self._state_rev_seq,
                generation_revision=current_gen_rev,
            )

        self._current = remapped.get(self._current.state_revision, self._current)
        if self._preview_base is not None:
            self._preview_base = remapped.get(self._preview_base.state_revision, self._preview_base)
        self._undo_stack = [
            ProjectHistoryEntry(
                command=entry.command,
                before=remapped.get(entry.before.state_revision, entry.before),
                after=remapped.get(entry.after.state_revision, entry.after),
            )
            for entry in self._undo_stack
        ]
        self._redo_stack = [
            ProjectHistoryEntry(
                command=entry.command,
                before=remapped.get(entry.before.state_revision, entry.before),
                after=remapped.get(entry.after.state_revision, entry.after),
            )
            for entry in self._redo_stack
        ]
        return True

    def refresh_mprefab_definition_in_place(self, definition: Any) -> bool:
        """Update an external ``.mprefab`` definition across current/undo/redo snapshots without pushing Undo."""

        from .mprefab import MprefabDefinition

        if not isinstance(definition, MprefabDefinition):
            raise TypeError(f"Expected MprefabDefinition, got {type(definition).__name__}")
        aid = definition.asset_id

        def _upsert_defs(state: ProjectState, *, insert_if_missing: bool) -> ProjectState | None:
            cur = state.mprefab_definitions
            found = False
            out: list[MprefabDefinition] = []
            for d in cur:
                if d.asset_id == aid:
                    found = True
                    out.append(definition)
                else:
                    out.append(d)
            if not found:
                if not insert_if_missing:
                    return None
                out.append(definition)
            out.sort(key=lambda d: d.asset_id)
            new_defs = tuple(out)
            if new_defs == cur:
                return None
            return ensure_valid(replace(state, mprefab_definitions=new_defs))

        remapped: dict[int, ProjectHistorySnapshot] = {}

        def _remap(snap: ProjectHistorySnapshot, *, insert_if_missing: bool) -> ProjectHistorySnapshot:
            if snap.state_revision in remapped:
                return remapped[snap.state_revision]
            updated = _upsert_defs(snap.state, insert_if_missing=insert_if_missing)
            if updated is None:
                return snap
            self._state_rev_seq += 1
            new_snap = ProjectHistorySnapshot(
                state=updated,
                state_revision=self._state_rev_seq,
                generation_revision=snap.generation_revision,
            )
            remapped[snap.state_revision] = new_snap
            return new_snap

        new_current = _remap(self._current, insert_if_missing=True)
        changed = new_current is not self._current
        new_preview_base = (
            _remap(self._preview_base, insert_if_missing=False)
            if self._preview_base is not None
            else None
        )
        if new_preview_base is not self._preview_base:
            changed = True
        new_undo: list[ProjectHistoryEntry] = []
        for entry in self._undo_stack:
            nb = _remap(entry.before, insert_if_missing=False)
            na = _remap(entry.after, insert_if_missing=False)
            if nb is not entry.before or na is not entry.after:
                changed = True
            new_undo.append(ProjectHistoryEntry(command=entry.command, before=nb, after=na))
        new_redo: list[ProjectHistoryEntry] = []
        for entry in self._redo_stack:
            nb = _remap(entry.before, insert_if_missing=False)
            na = _remap(entry.after, insert_if_missing=False)
            if nb is not entry.before or na is not entry.after:
                changed = True
            new_redo.append(ProjectHistoryEntry(command=entry.command, before=nb, after=na))
        if not changed:
            return False
        self._current = new_current
        self._preview_base = new_preview_base
        self._undo_stack = new_undo
        self._redo_stack = new_redo
        return True


__all__ = [
    "DEFAULT_MAX_HISTORY_DEPTH",
    "History",
    "HistoryEntry",
    "ProjectHistory",
    "ProjectHistoryEntry",
    "ProjectHistorySnapshot",
]
