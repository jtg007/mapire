from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox

from core import Faction, Point2D, RouteEndpoint, RouteType
from core import GridSampling, generate_terrain
from source.compiler import CompileResult, CompileStage
from tests.fixtures.project import phase1_project
from ui import EditorTool, ProjectController, Selection, new_project_state
from ui.main_window import MainWindow


def test_phase_3_qt_smoke() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(ProjectController(phase1_project()))
    window.show()
    app.processEvents()

    assert window.map_editor.controller.state == phase1_project()
    assert "BE ↔ NF" in window.analysis_panel.text

    window.hide()
    window.deleteLater()
    app.processEvents()


def test_route_inspector_controls_change_route_state() -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.add_route(
        RouteType.MAIN,
        (Point2D(-3000, 0), Point2D(3000, 0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        route_id="route-inspector",
    )
    window = MainWindow(controller)
    window.show()
    window.map_editor._set_selection(Selection.route("route-inspector"))
    app.processEvents()

    assert window.route_inspector.isVisible()
    combo = window.route_inspector.type_combo
    combo.setCurrentIndex(combo.findData(RouteType.SIDE.value))
    window.route_inspector.width_edit.setText("640")
    window.route_inspector._on_width_edit_finished()

    route = controller.route("route-inspector")
    assert route.route_type is RouteType.SIDE
    assert route.width_hu == 640
    assert controller.dirty
    window.hide()
    window.deleteLater()
    app.processEvents()


def test_ux_junction_016_offscreen_route_branch_workflow() -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(new_project_state(map_width_hu=8192, map_height_hu=4096))
    controller.set_base(Faction.BE, -3000, 0)
    controller.set_base(Faction.NF, 3000, 0)
    controller.add_resource(0, 1000, "resource-branch")
    window = MainWindow(controller)
    window.show()
    app.processEvents()
    editor = window.map_editor

    assert "JUNCTION" not in [tool.value for tool in EditorTool]

    editor.set_tool(EditorTool.MAIN_ROUTE)
    editor._route_click(editor.transform.world_to_screen(Point2D(-3000, 0)), Point2D(-3000, 0))
    editor._route_click(editor.transform.world_to_screen(Point2D(3000, 0)), Point2D(3000, 0))
    assert len(controller.state.routes) == 1

    state_before_branch = controller.state
    editor.set_tool(EditorTool.SIDE_ROUTE)
    editor._route_click(editor.transform.world_to_screen(Point2D(0, 0)), Point2D(0, 0))
    editor._route_click(editor.transform.world_to_screen(Point2D(0, 1000)), Point2D(0, 1000))

    assert len(controller.state.junctions) == 1
    assert controller.analysis.connectivity.base_connectivity
    state_after_branch = controller.state
    assert controller.undo() == state_before_branch
    assert controller.redo() == state_after_branch

    window.hide()
    window.deleteLater()
    app.processEvents()


def test_close_prompt_accepts_qt_button_values_by_equality(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.add_resource(1, 2, "dirty")
    window = MainWindow(controller)
    window.show()
    app.processEvents()

    discarded_value = QMessageBox.StandardButton(int(QMessageBox.StandardButton.Discard))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: discarded_value))

    assert window._confirm_discard_if_dirty()

    window.hide()
    window.deleteLater()
    app.processEvents()


def test_successful_terrain_export_refreshes_compile_action_immediately(monkeypatch, tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.replace_terrain(generate_terrain(controller.state, sampling=GridSampling(9, 5)))
    window = MainWindow(controller)
    window.show()
    app.processEvents()

    export_path = tmp_path / "terrain.vmf"
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(export_path), "VMF map (*.vmf)")),
    )

    assert not window._actions["compile_vmf"].isEnabled()
    assert not window.terrain_workflow_panel.compile_button.isEnabled()
    window._export_terrain_vmf()
    window.wait_for_pending_io()

    assert export_path.is_file()
    assert window.session.artifacts.terrain_vmf_path == export_path
    assert window._actions["compile_vmf"].isEnabled()
    assert window.terrain_workflow_panel.compile_button.isEnabled()
    assert str(export_path) in window.artifacts_panel.paths_text

    window.hide()
    window.deleteLater()
    app.processEvents()


def test_pending_generation_keeps_terrain_and_marks_derived_artifacts_stale(monkeypatch, tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.replace_terrain(generate_terrain(controller.state, sampling=GridSampling(9, 5)))
    window = MainWindow(controller)
    window.show()
    app.processEvents()

    export_path = tmp_path / "terrain.vmf"
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(export_path), "VMF map (*.vmf)")),
    )
    window._export_terrain_vmf()
    window.wait_for_pending_io()
    retained = controller.terrain_result

    controller.set_seed(controller.state.seed + 1)
    app.processEvents()

    assert controller.terrain_result is retained
    assert controller.terrain_generation_pending
    assert window.terrain_workflow_panel.status_label.text() == "Terrain settings changed — generate again to apply them."
    assert not window.terrain_workflow_panel.export_vmf_button.isEnabled()
    assert not window.terrain_workflow_panel.compile_button.isEnabled()
    assert not window._actions["compile_vmf"].isEnabled()
    assert "stale — generate again" in window.artifacts_panel.paths_text
    assert window._actions["open_vmf_scene"].isEnabled()
    assert "analyze_vmf_geometry" not in window._actions

    controller.undo()
    app.processEvents()
    assert not controller.terrain_generation_pending
    assert window._actions["compile_vmf"].isEnabled()

    window.hide()
    window.deleteLater()
    app.processEvents()


def test_failed_terrain_export_keeps_compile_unavailable_and_registers_no_path(monkeypatch, tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.replace_terrain(generate_terrain(controller.state, sampling=GridSampling(9, 5)))
    window = MainWindow(controller)
    window.show()
    app.processEvents()

    export_path = tmp_path / "failed.vmf"
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(export_path), "VMF map (*.vmf)")),
    )
    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("source.export_and_compile_service.write_vmf_file", fail_write)
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args, **kwargs: None))

    window._export_terrain_vmf()
    window.wait_for_pending_io()

    assert not export_path.exists()
    assert window.session.artifacts.terrain_vmf_path is None
    assert not window._actions["compile_vmf"].isEnabled()
    assert not window.terrain_workflow_panel.compile_button.isEnabled()

    window.hide()
    window.deleteLater()
    app.processEvents()


def _prepare_exported_window(monkeypatch, tmp_path, *, host_platform="Linux", wine_executable=None):
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.replace_terrain(generate_terrain(controller.state, sampling=GridSampling(9, 5)))
    window = MainWindow(
        controller,
        host_platform=host_platform,
        wine_executable=wine_executable,
    )
    window.show()
    app.processEvents()
    export_path = tmp_path / "terrain.with.dots.vmf"
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(export_path), "VMF map (*.vmf)")),
    )
    window._export_terrain_vmf()
    window.wait_for_pending_io()
    assert export_path.is_file()
    return app, window, export_path


def _wait_for_compile(app, window) -> None:
    import time

    deadline = time.monotonic() + 10.0
    while window.session.compile_state.running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not window.session.compile_state.running


def test_public_gui_linux_windows_vbsp_snapshots_wine_into_worker_request(monkeypatch, tmp_path) -> None:
    wine = tmp_path / "wine launcher"
    wine.write_text("#!/bin/sh\n", encoding="utf-8")
    compiler = tmp_path / "compiler.with.dots.exe"
    compiler.write_bytes(b"MZ fake PE")
    game = tmp_path / "Empires game with spaces"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    app, window, export_path = _prepare_exported_window(
        monkeypatch,
        tmp_path,
        wine_executable=wine,
    )
    requests = []

    class ControlledService:
        def compile(self, request):
            requests.append(request)
            request.output_bsp_path.write_bytes(b"GUI BSP\x00")
            return CompileResult(
                success=True,
                stage=CompileStage.OUTPUT_VALIDATION,
                return_code=0,
                command=request.command,
                stdout="controlled success",
                stderr="",
                output_bsp_path=request.output_bsp_path,
                duration_seconds=0.01,
                diagnostics=(),
            )

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", ControlledService)
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(compiler), "Executables (*.exe)")),
    )
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(game)),
    )
    raw_bytes = export_path.read_bytes()

    try:
        window._compile_vmf()
        assert window.session.compile_state.running
        assert window.terrain_workflow_panel.compiler_execution_label.text() == f"Compiler execution: Wine — {wine}"
        _wait_for_compile(app, window)

        assert len(requests) == 1
        request = requests[0]
        assert request.launcher == (str(wine),)
        assert request.command == (
            str(wine),
            str(compiler),
            "-game",
            str(game),
            str(request.input_vmf_path),
        )
        assert window.session.artifacts.bsp_path == request.output_bsp_path
        assert window.session.artifacts.compile_result.output_bsp_path == request.output_bsp_path
        assert window.artifacts_panel.details_text.startswith("Compile succeeded")
        assert f"Compiler execution: Wine — {wine}" in window.artifacts_panel.details_text
        assert export_path.read_bytes() == raw_bytes
        assert request.input_vmf_path.read_bytes() == window.session.artifacts.compile_input_vmf_path.read_bytes()
    finally:
        window.hide()
        window.deleteLater()
        app.processEvents()


def test_public_gui_native_compiler_on_linux_snapshots_empty_launcher(monkeypatch, tmp_path) -> None:
    compiler = tmp_path / "native.vbsp"
    compiler.write_bytes(b"\x7fELF native")
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    app, window, _ = _prepare_exported_window(monkeypatch, tmp_path, wine_executable=tmp_path / "missing-wine")
    requests = []

    class ControlledService:
        def compile(self, request):
            requests.append(request)
            request.output_bsp_path.write_bytes(b"native BSP\x00")
            return CompileResult(
                success=True,
                stage=CompileStage.OUTPUT_VALIDATION,
                return_code=0,
                command=request.command,
                stdout="",
                stderr="",
                output_bsp_path=request.output_bsp_path,
                duration_seconds=0.0,
                diagnostics=(),
            )

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", ControlledService)
    monkeypatch.setattr("ui.main_window.QFileDialog.getOpenFileName", staticmethod(lambda *args, **kwargs: (str(compiler), "")))
    monkeypatch.setattr("ui.main_window.QFileDialog.getExistingDirectory", staticmethod(lambda *args, **kwargs: str(game)))
    try:
        window._compile_vmf()
        _wait_for_compile(app, window)
        assert requests[0].launcher == ()
        assert window.terrain_workflow_panel.compiler_execution_label.text() == "Compiler execution: Native"
    finally:
        window.hide()
        window.deleteLater()
        app.processEvents()


def test_public_gui_missing_wine_blocks_worker_and_shows_actionable_preflight(monkeypatch, tmp_path) -> None:
    compiler = tmp_path / "windows-vbsp.exe"
    compiler.write_bytes(b"MZ fake PE")
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    app, window, export_path = _prepare_exported_window(monkeypatch, tmp_path, wine_executable=tmp_path / "missing-wine")
    started = []
    messages = []
    monkeypatch.setattr("ui.main_window.CompileWorker", lambda *args, **kwargs: started.append(args))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args, **kwargs: messages.append(args[2])))
    monkeypatch.setattr("ui.main_window.QFileDialog.getOpenFileName", staticmethod(lambda *args, **kwargs: (str(compiler), "")))
    monkeypatch.setattr("ui.main_window.QFileDialog.getExistingDirectory", staticmethod(lambda *args, **kwargs: str(game)))
    try:
        window._compile_vmf()
        app.processEvents()
        assert started == []
        assert window._compile_thread is None
        assert not window.session.compile_state.running
        assert not window._actions["compile_vmf"].isEnabled()
        assert not window.terrain_workflow_panel.compile_button.isEnabled()
        assert "Compiler execution unavailable" in window.terrain_workflow_panel.compiler_execution_label.text()
        assert "no Wine launcher was found" in window.terrain_workflow_panel.compiler_execution_label.text()
        assert messages and "install Wine or select a native compiler" in messages[-1]
        assert not export_path.with_name(f"{export_path.stem}.compile-smoke.vmf").exists()
    finally:
        window.hide()
        window.deleteLater()
        app.processEvents()
