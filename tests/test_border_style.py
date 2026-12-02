from __future__ import annotations

from dataclasses import replace

import pytest

from core import (
    BorderStyle,
    History,
    SerializationError,
    SetBorderStyle,
    generate_terrain,
    project_from_dict,
    project_to_dict,
)
from tests.fixtures.project import phase1_project


def test_border_style_command_is_undoable_and_preserves_terrain_inputs() -> None:
    initial = phase1_project()
    terrain = generate_terrain(initial)
    initial = replace(initial, terrain_result=terrain)
    history = History(initial)
    changed = history.execute(SetBorderStyle(BorderStyle.FORTIFIED_WALL))
    assert changed.border_style is BorderStyle.FORTIFIED_WALL
    assert changed.terrain_result is terrain
    assert history.undo() == initial
    assert history.redo() == changed


def test_border_style_round_trips_and_missing_field_defaults_to_rock_edge() -> None:
    state = replace(phase1_project(), border_style=BorderStyle.FORTIFIED_WALL)
    payload = project_to_dict(state)
    assert project_from_dict(payload).border_style is BorderStyle.FORTIFIED_WALL
    del payload["border_style"]
    assert project_from_dict(payload).border_style is BorderStyle.ROCK_EDGE


def test_unknown_border_style_is_rejected() -> None:
    payload = project_to_dict(phase1_project())
    payload["border_style"] = "water"
    with pytest.raises(SerializationError) as error:
        project_from_dict(payload)
    assert error.value.code == "invalid_enum"


def test_border_style_combo_uses_command_and_preview_changes_visibly() -> None:
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from ui import ProjectController
    from ui.terrain_panel import TerrainPreviewWidget, TerrainSettingsPanel

    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    panel = TerrainSettingsPanel(controller)
    panel.set_state(controller.state)
    index = panel.border_style_combo.findData(BorderStyle.FORTIFIED_WALL)
    panel.border_style_combo.setCurrentIndex(index)
    app.processEvents()
    assert controller.state.border_style is BorderStyle.FORTIFIED_WALL
    assert controller.can_undo
    assert panel.border_style_combo.currentData() is BorderStyle.FORTIFIED_WALL

    widget = TerrainPreviewWidget()
    widget.resize(320, 240)
    widget.set_project_state(controller.state)
    fortified = QImage(widget.size(), QImage.Format.Format_ARGB32)
    widget.render(fortified)
    widget.set_project_state(replace(controller.state, border_style=BorderStyle.ROCK_EDGE))
    rock = QImage(widget.size(), QImage.Format.Format_ARGB32)
    widget.render(rock)
    assert fortified != rock
