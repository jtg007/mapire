"""The editor scenario menu loads the configured project through its controller."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from source.qa_scenarios import list_qa_scenarios
from ui import ProjectController
from ui.main_window import MainWindow
from ui.project_controller import new_project_state


def test_qa_scenario_menu_selects_config_and_generates_terrain(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(new_project_state())
    window = MainWindow(controller)
    generation_calls: list[str] = []
    monkeypatch.setattr(window, "_generate_terrain", lambda: generation_calls.append("generate"))

    expert_menu = next(action.menu() for action in window.menuBar().actions() if action.text() == "Expert")
    qa_menu = next(action.menu() for action in expert_menu.actions() if action.text() == "New QA Scenario")
    assert [action.text() for action in qa_menu.actions()] == [label for _, label in list_qa_scenarios()]

    window._open_qa_scenario("DYNAMIC_BUILDING_OBSTRUCTION")

    assert controller.state.map_name == "tg_p10nav_dynamic_building_obstruction"
    assert controller.state.nf_base is not None
    assert len(controller.state.routes) == 1
    assert generation_calls == ["generate"]
    assert "candidate" in window.statusBar().currentMessage()
    window.close()
    app.processEvents()
