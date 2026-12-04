"""D-127: every landscape setting has an editor control that round-trips into the project state."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from dataclasses import replace

from core import generate_terrain, load_project
from tests.test_canyon_shaping import EXAMPLE, FIELDS
from ui.project_controller import ProjectController
from ui.terrain_panel import FIELDS_WITHOUT_EFFECT, LANDSCAPE_FIELDS, VEGETATION_FIELDS, TerrainSettingsPanel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _settings(state, **changes):
    return replace(state, terrain_settings=replace(state.terrain_settings, **changes))


def test_every_setting_has_a_control(app):
    assert {item[0] for item in LANDSCAPE_FIELDS} == set(FIELDS) | set(VEGETATION_FIELDS)
    panel = TerrainSettingsPanel(ProjectController(load_project(EXAMPLE)))
    assert {name for name, _form, _spin in panel._landscape_rows} == {item[0] for item in LANDSCAPE_FIELDS}


def test_controls_show_and_commit(app):
    controller = ProjectController(load_project(EXAMPLE))
    panel = TerrainSettingsPanel(controller)
    assert panel.set_state(controller.draft_state)
    stored = load_project(EXAMPLE).terrain_settings
    assert panel._settings_from_controls() == stored
    panel.landscape_spins["floor_hills_hu"].setValue(100.0)
    panel.apply_controls_to_draft()
    assert controller.draft_state.terrain_settings.floor_hills_hu == 100.0


@pytest.mark.parametrize("style", FIELDS_WITHOUT_EFFECT)
def test_expert_mode_hides_exactly_the_wall_fields_the_landscape_ignores(app, style):
    state = _settings(load_project(EXAMPLE), style=style)
    reference = generate_terrain(state, grid_width=65, grid_height=65).heightfield.values
    for name in ("wall_roughness_hu", "wall_terrace_hu", "slope_irregularity_hu", "edge_ridge_hu"):
        changed = _settings(state, **{name: getattr(state.terrain_settings, name) + 700.0})
        same = np.array_equal(reference, generate_terrain(changed, grid_width=65, grid_height=65).heightfield.values)
        assert same is (name in FIELDS_WITHOUT_EFFECT[style]), name
    panel = TerrainSettingsPanel(ProjectController(state))
    panel.set_state(state)
    hidden = {name for name, form, spin in panel._landscape_rows if not form.isRowVisible(spin)}
    assert hidden == FIELDS_WITHOUT_EFFECT[style] | {"route_path_jitter_hu"}  # the dirt path itself is off


def test_details_of_a_switched_off_setting_are_hidden(app):
    controller = ProjectController(load_project(EXAMPLE))
    panel = TerrainSettingsPanel(controller)
    panel.set_state(controller.draft_state)
    rows = {name: (form, spin) for name, form, spin in panel._landscape_rows}
    visible = lambda name: rows[name][0].isRowVisible(rows[name][1])  # noqa: E731
    assert visible("tree_amount") and visible("floor_relief_wavelength_hu")
    panel.landscape_spins["cover_density"].setValue(0.0)
    panel.landscape_spins["floor_relief_hu"].setValue(0.0)
    panel.apply_controls_to_draft()
    assert not visible("tree_amount") and not visible("floor_relief_wavelength_hu") and visible("cover_density")


def test_only_prop_edits_ask_for_an_automatic_update(app):
    controller = ProjectController(load_project(EXAMPLE))
    panel = TerrainSettingsPanel(controller)
    panel.set_state(controller.draft_state)
    seen = []
    panel.vegetation_changed.connect(lambda: seen.append(controller.draft_state.terrain_settings.tree_amount))
    panel.landscape_spins["floor_hills_hu"].setValue(100.0)
    panel.apply_controls_to_draft()
    assert seen == []
    panel.landscape_spins["tree_amount"].setValue(0.5)
    panel.apply_controls_to_draft()
    assert seen == [0.5]
