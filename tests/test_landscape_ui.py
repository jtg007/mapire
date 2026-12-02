"""D-127: every landscape setting has an editor control that round-trips into the project state."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from core import load_project
from core.terrain_settings import WallShape
from tests.test_canyon_shaping import EXAMPLE, FIELDS
from ui.project_controller import ProjectController
from ui.terrain_panel import LANDSCAPE_FIELDS, TerrainSettingsPanel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_every_setting_has_a_control():
    assert {item[0] for item in LANDSCAPE_FIELDS} == set(FIELDS)


def test_controls_show_commit_and_preset(app):
    controller = ProjectController(load_project(EXAMPLE))
    panel = TerrainSettingsPanel(controller)
    assert panel.set_state(controller.draft_state)
    stored = load_project(EXAMPLE).terrain_settings
    assert panel._settings_from_controls() == stored
    panel.landscape_spins["floor_hills_hu"].setValue(100.0)
    panel.apply_controls_to_draft()
    assert controller.draft_state.terrain_settings.floor_hills_hu == 100.0
    panel._apply_landscape_preset()
    settings = controller.draft_state.terrain_settings
    assert settings.floor_hills_hu == 220.0 and settings.wall_shape is WallShape.CLIFF
