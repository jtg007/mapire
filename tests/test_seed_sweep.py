"""Seed sweep (D-129): core measurements, Pareto front, CLI and dialog."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
import json

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication, QDialog

from core import TerrainAnalysisError, load_project
from core.analysis.seed_sweep import (
    METRIC_NAMES,
    SeedMeasurement,
    pareto_front,
    parse_seed_list,
    sweep_seeds,
)
from ui.seed_sweep_dialog import SeedSweepDialog, default_seed_text

EXAMPLE = "examples/canyon_paths.project.json"


@pytest.fixture(scope="module")
def example_state():
    return load_project(EXAMPLE)


@pytest.fixture(scope="module")
def example_sweep(example_state):
    return sweep_seeds(example_state, (1, 2, 3))


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _measurement(seed: int, connected: bool | None = True, unreachable: tuple[str, ...] = (), **values) -> SeedMeasurement:
    return SeedMeasurement(
        seed=seed,
        values=tuple((name, values.get(name)) for name in METRIC_NAMES),
        terrain_connected=connected,
        unreachable_resources=unreachable,
        bases_see_each_other=None,
    )


def test_sweep_is_deterministic_and_keeps_the_state(example_state, example_sweep):
    again = sweep_seeds(example_state, (1, 2, 3))
    assert again.measurements == example_sweep.measurements
    assert again.pareto_seeds == example_sweep.pareto_seeds
    assert load_project(EXAMPLE) == example_state


def test_seeds_change_relevant_terrain_measurements(example_sweep):
    # The question from D-129: does the seed change more than cosmetics on a fixed layout?
    assert example_sweep.spread("route_max_slope_degrees").relative_spread > 0.05
    assert example_sweep.spread("max_clear_sightline_hu").relative_spread is not None
    assert set(example_sweep.pareto_seeds) <= {1, 2, 3}
    assert example_sweep.pareto_seeds


def test_measurement_matches_a_single_seed_run(example_state, example_sweep):
    single = sweep_seeds(replace(example_state, seed=999), (2,))
    assert single.measurement(2) == example_sweep.measurement(2)


def test_pareto_front_respects_directions_and_eligibility():
    objectives = ("route_max_slope_degrees", "min_corridor_width_hu")
    a = _measurement(1, route_max_slope_degrees=10.0, min_corridor_width_hu=500.0)
    b = _measurement(2, route_max_slope_degrees=12.0, min_corridor_width_hu=400.0)  # dominated by a
    c = _measurement(3, route_max_slope_degrees=15.0, min_corridor_width_hu=800.0)  # trade-off
    d = _measurement(4, connected=False, route_max_slope_degrees=1.0, min_corridor_width_hu=900.0)
    e = _measurement(5, unreachable=("r1",), route_max_slope_degrees=1.0, min_corridor_width_hu=900.0)
    assert pareto_front((a, b, c, d, e), objectives) == (1, 3)
    assert not d.eligible and not e.eligible


def test_identical_measurements_are_both_on_the_front():
    objectives = ("route_max_slope_degrees",)
    assert pareto_front((_measurement(1, route_max_slope_degrees=5.0), _measurement(2, route_max_slope_degrees=5.0)), objectives) == (1, 2)


@pytest.mark.parametrize(
    "seeds,objectives",
    [((), None), ((1, 1), None), (tuple(range(300)), None), ((1,), ()), ((1,), ("relief_std_hu",)), ((1,), ("nope",))],
)
def test_invalid_sweeps_are_structured_errors(example_state, seeds, objectives):
    kwargs = {} if objectives is None else {"objectives": objectives}
    with pytest.raises(TerrainAnalysisError) as error:
        sweep_seeds(example_state, seeds, **kwargs)
    assert error.value.code == "invalid_seed_sweep"


def test_parse_seed_list():
    assert parse_seed_list("1-3, 9,20-21") == (1, 2, 3, 9, 20, 21)
    assert parse_seed_list("-5") == (-5,)
    for text in ("", "3-1", "1,1", "x"):
        with pytest.raises(ValueError):
            parse_seed_list(text)


def test_cli_writes_json_and_project_copy(tmp_path):
    from tools import seed_sweep as tool

    out_json = tmp_path / "sweep.json"
    out_project = tmp_path / "picked.project.json"
    assert tool.main([EXAMPLE, "--seeds", "1-2", "--json", str(out_json), "--write-project", str(out_project), "--pick", "2"]) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert [item["seed"] for item in payload["measurements"]] == [1, 2]
    picked = load_project(out_project)
    assert picked.seed == 2
    assert replace(picked, seed=0) == replace(load_project(EXAMPLE), seed=0)


def test_dialog_lists_results_and_returns_the_selected_seed(app, example_state, example_sweep):
    dialog = SeedSweepDialog(example_state)
    assert dialog.seeds_edit.text().startswith(str(example_state.seed))
    dialog.set_result(example_sweep)
    assert dialog.table.rowCount() == 3
    front_column = dialog.table.columnCount() - 1
    marks = {int(dialog.table.item(row, 0).text()): dialog.table.item(row, front_column).text() for row in range(3)}
    assert {seed for seed, mark in marks.items() if mark == "★"} == set(example_sweep.pareto_seeds)
    assert not dialog.use_button.isEnabled()
    dialog.table.selectRow(1)
    assert dialog.use_button.isEnabled()
    dialog.use_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.selected_seed == 2


def test_dialog_rejects_invalid_seed_text(app, example_state):
    dialog = SeedSweepDialog(example_state)
    dialog.seeds_edit.setText("5-1")
    assert dialog.start() is False
    assert "Invalid seed list" in dialog.status_label.text()


def test_dialog_runs_the_sweep_in_the_background(app, example_state):
    dialog = SeedSweepDialog(example_state)
    dialog.seeds_edit.setText("4")
    assert dialog.start() is True
    assert dialog.start() is False  # already running
    dialog.wait_finished()
    for _ in range(20):
        QCoreApplication.processEvents()
        if not dialog.running:
            break
    assert dialog.sweep_result is not None and dialog.sweep_result.seeds == (4,)
    assert dialog.table.rowCount() == 1


def test_default_seed_text():
    assert default_seed_text(3, 4) == "3, 1, 2, 4"


def test_main_window_applies_the_chosen_seed_as_one_command(app, monkeypatch, example_state):
    import ui.main_window as main_window_module
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController

    class FakeDialog:
        def __init__(self, state, parent=None):
            self.selected_seed = 77

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "SeedSweepDialog", FakeDialog)
    controller = ProjectController(example_state)
    window = MainWindow(controller)
    assert window._compare_seeds() == 77
    assert controller.state.seed == 77
    controller.undo()
    assert controller.state.seed == example_state.seed
    window.close()
