from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import threading
import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QThread, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from tests.test_imported_geometry_panel import (
    _capture_errors,
    _set_tolerances,
    _valid_vmf,
    _wait_for_analysis,
    _write_vmf,
)
from ui.imported_geometry_panel import ImportedMapGeometryPanel
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
import ui.imported_geometry_worker as worker_module


def _pump_events(qt_app: QApplication, milliseconds: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()
    qt_app.processEvents()


@pytest.fixture
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(qt_app: QApplication):
    widget = ImportedMapGeometryPanel()
    yield widget
    widget.wait_for_analysis_shutdown()
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def test_analysis_starts_async_and_gui_heartbeat_runs(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    panel.set_vmf_path(path)
    _set_tolerances(panel)
    real_analyzer = worker_module.analyze_imported_map_geometry
    entered = threading.Event()
    release = threading.Event()

    def analyzer(scene, *, config):
        entered.set()
        assert release.wait(2.0)
        return real_analyzer(scene, config=config)

    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)
    heartbeat_count = 0

    def heartbeat() -> None:
        nonlocal heartbeat_count
        heartbeat_count += 1

    heartbeat_timer = QTimer()
    heartbeat_timer.setInterval(5)
    heartbeat_timer.timeout.connect(heartbeat)
    heartbeat_timer.start()
    try:
        started_at = time.perf_counter()
        assert panel.analyze_selected_file()
        start_elapsed = time.perf_counter() - started_at
        assert start_elapsed < 0.2
        assert panel.analysis_running
        assert entered.wait(1.0)
        baseline_heartbeats = heartbeat_count
        _pump_events(qt_app, 60)
        assert heartbeat_count > baseline_heartbeats
        assert panel._analysis_status.text() == "Analyzing…"
        assert not panel.analyze_button.isEnabled()
        assert not panel._browse_button.isEnabled()
        assert all(not edit.isEnabled() for edit in panel.tolerance_edits.values())
    finally:
        release.set()
        _wait_for_analysis(panel, qt_app)
        heartbeat_timer.stop()

    assert not panel.analysis_running
    assert panel._analysis_status.text() == "Ready"
    assert panel.analyze_button.isEnabled()
    assert panel.state is not None


def test_pipeline_is_ordered_once_off_gui_thread_and_uses_snapshot(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first_path = tmp_path / "first.vmf"
    second_path = tmp_path / "second.vmf"
    _write_vmf(first_path, _valid_vmf())
    _write_vmf(second_path, _valid_vmf())
    panel.set_vmf_path(first_path)
    values = {
        "determinant_epsilon": "-0.125",
        "classification_epsilon": "0.25",
        "position_epsilon": "-0.375",
        "polygon_epsilon": "0.5",
        "volume_epsilon": "-0.625",
    }
    _set_tolerances(panel, values)
    real_loader = worker_module.read_imported_map_file_document
    real_analyzer = worker_module.analyze_imported_map_geometry
    real_builder = worker_module.build_imported_map_geometry_findings
    entered = threading.Event()
    release = threading.Event()
    order: list[str] = []
    paths: list[Path] = []
    file_documents = []
    configs = []
    worker_threads: list[QThread] = []
    results = []
    started_requests = []
    gui_thread = QThread.currentThread()

    def loader(input_path: Path):
        order.append("reader")
        paths.append(input_path)
        worker_threads.append(QThread.currentThread())
        entered.set()
        assert release.wait(2.0)
        document = real_loader(input_path)
        file_documents.append(document)
        return document

    def analyzer(scene, *, config):
        order.append("c5b")
        configs.append(config)
        worker_threads.append(QThread.currentThread())
        return real_analyzer(scene, config=config)

    def builder(map_analysis):
        order.append("c6a")
        worker_threads.append(QThread.currentThread())
        return real_builder(map_analysis)

    monkeypatch.setattr(worker_module, "read_imported_map_file_document", loader)
    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)
    monkeypatch.setattr(worker_module, "build_imported_map_geometry_findings", builder)
    panel.analysis_started.connect(started_requests.append)
    panel.analysis_succeeded.connect(results.append)

    assert panel.analyze_selected_file()
    try:
        assert entered.wait(1.0)
        panel.set_vmf_path(second_path)
        for edit in panel.tolerance_edits.values():
            edit.setText("99.0")
        assert not panel.analyze_selected_file()
        release.set()
        _wait_for_analysis(panel, qt_app)
    finally:
        release.set()
        _wait_for_analysis(panel, qt_app)

    assert order == ["reader", "c5b", "c6a"]
    assert paths == [first_path]
    assert len(file_documents) == 1
    assert len(started_requests) == 1
    request = started_requests[0]
    assert request.vmf_path == first_path
    assert configs == [request.config]
    assert request.config.determinant_epsilon == -0.125
    assert request.config.classification_epsilon == 0.25
    assert request.config.position_epsilon == -0.375
    assert request.config.polygon_epsilon == 0.5
    assert request.config.volume_epsilon == -0.625
    assert len(results) == 1
    assert panel.state is not None
    assert panel.state.map_analysis is results[0].map_analysis
    assert panel.state.findings is results[0].findings
    assert results[0].source_document is file_documents[0].source_document
    assert panel.state.source_document is results[0].source_document
    assert results[0].map_analysis.imported_scene is file_documents[0].imported_scene
    assert panel.state.config is request.config
    assert panel.state.vmf_path == first_path
    assert all(thread != gui_thread for thread in worker_threads)
    assert panel._analysis_thread is None
    assert panel._analysis_worker is None
    assert panel._retired_threads == []
    assert panel.analysis_running is False


def test_success_and_failure_handlers_run_on_gui_thread_and_failure_preserves_state(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    panel.set_vmf_path(path)
    _set_tolerances(panel)
    gui_thread = QThread.currentThread()
    success_threads: list[QThread] = []
    failure_threads: list[QThread] = []
    finished_threads: list[QThread] = []
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda _parent, title, message: messages.append((title, message))),
    )
    panel.analysis_succeeded.connect(lambda _result: success_threads.append(QThread.currentThread()))
    panel.analysis_failed.connect(lambda _failure: failure_threads.append(QThread.currentThread()))
    panel.analysis_finished.connect(lambda: finished_threads.append(QThread.currentThread()))

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)
    previous_state = panel.state
    previous_summary = panel.summary_text

    def fail_analysis(_scene, *, config):
        del config
        raise RuntimeError("controlled worker failure")

    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", fail_analysis)
    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)

    assert success_threads == [gui_thread]
    assert failure_threads == [gui_thread]
    assert finished_threads == [gui_thread, gui_thread]
    assert messages == [
        ("Geometry analysis failed", "Geometry analysis failed: controlled worker failure")
    ]
    assert "Traceback" not in messages[0][1]
    assert panel.state is previous_state
    assert panel.summary_text == previous_summary
    assert panel.analyze_button.isEnabled()
    assert panel.analysis_running is False
    assert panel._analysis_status.text() == "Ready"


def test_previous_result_remains_visible_while_later_success_replaces_it(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first_path = tmp_path / "first.vmf"
    second_path = tmp_path / "second.vmf"
    _write_vmf(first_path, _valid_vmf())
    _write_vmf(second_path, _valid_vmf())
    panel.set_vmf_path(first_path)
    _set_tolerances(panel)
    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)
    previous_state = panel.state
    previous_summary = panel.summary_text
    previous_details = panel.details_text

    entered = threading.Event()
    release = threading.Event()
    real_analyzer = worker_module.analyze_imported_map_geometry

    def analyzer(scene, *, config):
        entered.set()
        assert release.wait(2.0)
        return real_analyzer(scene, config=config)

    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)
    panel.set_vmf_path(second_path)
    assert panel.analyze_selected_file()
    try:
        assert entered.wait(1.0)
        assert panel.state is previous_state
        assert panel.summary_text == previous_summary
        assert panel.details_text == previous_details
        assert panel.analysis_running
    finally:
        release.set()
        _wait_for_analysis(panel, qt_app)

    assert panel.state is not previous_state
    assert panel.state is not None
    assert panel.state.vmf_path == second_path


def test_missing_file_still_calls_reader_once_before_returning_failure(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing.vmf"
    panel.set_vmf_path(path)
    _set_tolerances(panel)
    _capture_errors(monkeypatch)
    real_loader = worker_module.read_imported_map_file_document
    calls = 0

    def loader(input_path: Path):
        nonlocal calls
        calls += 1
        return real_loader(input_path)

    monkeypatch.setattr(worker_module, "read_imported_map_file_document", loader)
    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)
    assert calls == 1
    assert panel.last_error_message == (
        f"Unable to read VMF: input file does not exist: {path}"
    )


def test_main_window_action_and_shutdown_wait_for_active_analysis(
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    window = MainWindow(ProjectController(new_project_state()))
    window.show()
    qt_app.processEvents()
    panel = window.imported_geometry_panel
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    panel.set_vmf_path(path)
    _set_tolerances(panel)
    entered = threading.Event()
    release = threading.Event()
    real_analyzer = worker_module.analyze_imported_map_geometry

    def analyzer(scene, *, config):
        entered.set()
        assert release.wait(2.0)
        return real_analyzer(scene, config=config)

    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)
    assert panel.analyze_selected_file()
    try:
        assert entered.wait(1.0)
        assert not window._actions["analyze_vmf_geometry"].isEnabled()
        threading.Timer(0.05, release.set).start()
        assert window.close()
        assert not panel.analysis_running
        assert window._actions["analyze_vmf_geometry"].isEnabled()
    finally:
        release.set()
        panel.wait_for_analysis_shutdown()
        window.deleteLater()
        qt_app.processEvents()


def test_hidden_panel_is_reused_without_starting_a_second_request(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    panel.set_vmf_path(path)
    _set_tolerances(panel)
    entered = threading.Event()
    release = threading.Event()
    calls = 0
    real_analyzer = worker_module.analyze_imported_map_geometry

    def analyzer(scene, *, config):
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(2.0)
        return real_analyzer(scene, config=config)

    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)
    assert panel.analyze_selected_file()
    try:
        assert entered.wait(1.0)
        panel.close()
        panel.focus_workflow()
        assert panel.isVisible()
        assert panel.analysis_running
        assert not panel.analyze_selected_file()
        release.set()
        _wait_for_analysis(panel, qt_app)
    finally:
        release.set()
        _wait_for_analysis(panel, qt_app)
    assert calls == 1


def test_worker_coordinates_authoritative_stages_without_widget_or_lower_stage_access() -> None:
    source = Path(worker_module.__file__).read_text(encoding="utf-8")
    assert "PySide6.QtWidgets" not in source
    assert "ImportedMapGeometryPanel" not in source
    for forbidden in (
        "analyze_imported_solid_geometry",
        "parse_imported_solid_planes",
        "intersect_three_planes",
        "classify_point_against_plane",
        "evaluate_candidate_positive_halfspace_containment",
        "validate_imported_solid_face_candidates",
        "validate_imported_solid_shell_topology",
        "validate_imported_solid_convexity_and_volume",
        "compute_imported_solid_spatial_summary",
    ):
        assert forbidden not in source
