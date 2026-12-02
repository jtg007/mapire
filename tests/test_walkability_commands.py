"""D-103 walkability commands: undo/redo, atomic rejection, persistence."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from core import (
    History,
    ReplaceWalkabilityOverridesCommand,
    SetWalkabilityModeCommand,
    StateValidationError,
    WalkabilityMode,
    project_from_dict,
    project_to_dict,
)
from tests.fixtures.project import phase1_project

OVERRIDES = ((100.0, -200.0, True), (-3000.5, 2500.0, False))


def _with_mode(state, mode):
    return replace(state, terrain_settings=replace(state.terrain_settings, walkability_mode=mode))


def _with_overrides(state, overrides):
    return replace(state, terrain_settings=replace(state.terrain_settings, walkability_overrides=overrides))


def test_replace_overrides_apply_undo_redo() -> None:
    initial = phase1_project()
    history = History(initial)

    changed = history.execute(ReplaceWalkabilityOverridesCommand(OVERRIDES))
    assert changed.terrain_settings.walkability_overrides == OVERRIDES
    assert changed.terrain_result is None

    assert history.undo() == initial
    assert history.redo() == changed


def test_replace_overrides_replaces_whole_tuple() -> None:
    initial = _with_overrides(phase1_project(), OVERRIDES)
    history = History(initial)

    replaced = history.execute(ReplaceWalkabilityOverridesCommand(((5.0, 6.0, False),)))
    assert replaced.terrain_settings.walkability_overrides == ((5.0, 6.0, False),)

    assert history.undo() == initial
    assert not history.can_undo


def test_set_mode_apply_undo_redo() -> None:
    initial = phase1_project()
    history = History(initial)

    changed = history.execute(SetWalkabilityModeCommand(WalkabilityMode.AUTO))
    assert changed.terrain_settings.walkability_mode is WalkabilityMode.AUTO
    assert changed.terrain_result is None

    assert history.undo() == initial
    assert history.redo() == changed


@pytest.mark.parametrize(
    "bad_overrides",
    [
        ((1.0, 2.0, 1),),  # int is not a bool
        ((1.0, 2.0, "yes"),),
        ((math.nan, 2.0, True),),
        ((1.0, math.inf, True),),
        ([(1.0, 2.0, True)],),  # list instead of tuple
    ],
)
def test_invalid_overrides_are_rejected_atomically(bad_overrides) -> None:
    initial = _with_overrides(phase1_project(), OVERRIDES)
    history = History(initial)

    with pytest.raises(StateValidationError) as error:
        history.execute(ReplaceWalkabilityOverridesCommand(bad_overrides))

    assert any(issue.code == "invalid_walkability_override" for issue in error.value.issues)
    assert history.state == initial
    assert not history.can_undo
    assert not history.can_redo


def test_invalid_mode_type_is_rejected_atomically() -> None:
    initial = phase1_project()
    history = History(initial)

    with pytest.raises(StateValidationError):
        history.execute(SetWalkabilityModeCommand("AUTO"))  # type: ignore[arg-type]

    assert history.state == initial
    assert not history.can_undo


def test_state_with_overrides_and_mode_roundtrips() -> None:
    state = _with_mode(_with_overrides(phase1_project(), OVERRIDES), WalkabilityMode.AUTO)

    payload = json.loads(json.dumps(project_to_dict(state)))
    restored = project_from_dict(payload)

    assert restored.terrain_settings.walkability_mode is WalkabilityMode.AUTO
    assert restored.terrain_settings.walkability_overrides == OVERRIDES
    assert project_to_dict(restored) == project_to_dict(state)


def test_project_without_walkability_keys_loads_as_off_without_overrides() -> None:
    payload = project_to_dict(phase1_project())
    settings = payload["terrain_settings"]
    settings.pop("walkability_mode", None)
    settings.pop("walkability_overrides", None)

    restored = project_from_dict(payload)

    assert restored.terrain_settings.walkability_mode is WalkabilityMode.OFF
    assert restored.terrain_settings.walkability_overrides == ()
