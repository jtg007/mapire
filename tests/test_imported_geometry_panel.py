from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
from pathlib import Path
import threading

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox
from PySide6.QtCore import QEventLoop, QTimer

from core.imported_map import (
    AxisAlignedBounds3D,
    IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED,
    Point3D,
    Vector3D,
    format_imported_map_geometry_finding_owner,
)
from tests.test_imported_solid_geometry_analysis import CUBE_PLANE_VALUES
from ui.imported_geometry_panel import ImportedMapGeometryPanel
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
import ui.imported_geometry_panel as panel_module
import ui.imported_geometry_worker as worker_module


REPO_ROOT = Path(__file__).resolve().parents[1]
TOLERANCES = {
    "determinant_epsilon": "0.0",
    "classification_epsilon": "1e-9",
    "position_epsilon": "1e-9",
    "polygon_epsilon": "1e-9",
    "volume_epsilon": "1e-9",
}


def _append_solid(lines: list[str], values: tuple[str, ...], *, indent: str, solid_id: str) -> None:
    lines.extend((f"{indent}solid", f"{indent}{{", f'{indent}    "id" "{solid_id}"'))
    for side_index, value in enumerate(values, start=100):
        lines.extend(
            (
                f"{indent}    side",
                f"{indent}    {{",
                f'{indent}        "id" "{side_index}"',
                f'{indent}        "plane" "{value}"',
                f"{indent}    }}",
            )
        )
    lines.append(f"{indent}}}")


def _vmf_with_solids(
    world_solids: tuple[tuple[str, ...], ...] = (),
    entity_solids: tuple[tuple[str, ...], ...] = (),
) -> str:
    lines = ["world", "{", '    "id" "1"']
    for solid_index, values in enumerate(world_solids, start=10):
        _append_solid(lines, values, indent="    ", solid_id=str(solid_index))
    lines.extend(("}",))
    if entity_solids:
        lines.extend(("entity", "{", '    "id" "2"', '    "classname" "func_brush"'))
        for solid_index, values in enumerate(entity_solids, start=20):
            _append_solid(lines, values, indent="    ", solid_id=str(solid_index))
        lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _valid_vmf() -> str:
    return _vmf_with_solids((CUBE_PLANE_VALUES,))


def _open_vmf() -> str:
    return _vmf_with_solids((CUBE_PLANE_VALUES[:-1],))


def _invalid_plane_vmf() -> str:
    return _vmf_with_solids((("not-a-plane", *CUBE_PLANE_VALUES[1:]),))


def _write_vmf(path: Path, content: str) -> bytes:
    path.write_text(content, encoding="utf-8", newline="\n")
    return path.read_bytes()


def _set_tolerances(panel: ImportedMapGeometryPanel, values: dict[str, str] | None = None) -> None:
    for field_name, value in (values or TOLERANCES).items():
        panel.tolerance_edits[field_name].setText(value)


def _prepare_panel(panel: ImportedMapGeometryPanel, path: Path) -> None:
    panel.set_vmf_path(path)
    _set_tolerances(panel)


def _capture_errors(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []

    def critical(_parent, title: str, message: str):
        messages.append((title, message))

    monkeypatch.setattr(QMessageBox, "critical", staticmethod(critical))
    return messages


def _wait_for_analysis(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    *,
    timeout_ms: int = 2000,
) -> None:
    if not panel.analysis_running:
        qt_app.processEvents()
        return
    loop = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    panel.analysis_finished.connect(loop.quit)
    timeout.timeout.connect(loop.quit)
    timeout.start(timeout_ms)
    loop.exec()
    timeout.stop()
    qt_app.processEvents()
    assert not panel.analysis_running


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


def test_main_window_exposes_one_action_and_focuses_the_existing_workflow(
    qt_app: QApplication,
) -> None:
    window = MainWindow(ProjectController(new_project_state()), expert_mode=True)
    window.show()
    qt_app.processEvents()

    analysis_menu = next(
        menu
        for menu in window.menuBar().findChildren(QMenu)
        if menu.title() == "Expert"
    )
    matching_actions = [
        action
        for action in analysis_menu.actions()
        if action.text() == "Analyze VMF Geometry…"
    ]
    assert len(matching_actions) == 1
    assert window._actions["analyze_vmf_geometry"] is matching_actions[0]

    window._actions["analyze_vmf_geometry"].trigger()
    qt_app.processEvents()
    assert window.imported_geometry_panel.isVisible()
    assert window.imported_geometry_panel is not None
    window.imported_geometry_panel._set_busy(True)
    assert not window._actions["analyze_vmf_geometry"].isEnabled()
    window.imported_geometry_panel._set_busy(False)
    assert window._actions["analyze_vmf_geometry"].isEnabled()

    window.hide()
    window.deleteLater()
    qt_app.processEvents()


def test_panel_starts_empty_and_analyze_requires_all_finite_inputs(
    panel: ImportedMapGeometryPanel,
    tmp_path: Path,
) -> None:
    assert panel.vmf_path_edit.text() == ""
    assert not panel.analyze_button.isEnabled()
    assert all(edit.text() == "" for edit in panel.tolerance_edits.values())

    panel.set_vmf_path(tmp_path / "map.vmf")
    _set_tolerances(panel)
    assert panel.analyze_button.isEnabled()

    for invalid in ("nan", "inf", "-inf"):
        panel.tolerance_edits["polygon_epsilon"].setText(invalid)
        assert not panel.analyze_button.isEnabled()
        panel.tolerance_edits["polygon_epsilon"].setText(TOLERANCES["polygon_epsilon"])


def test_file_dialog_sets_one_selected_vmf_path(
    panel: ImportedMapGeometryPanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "selected.vmf"
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(path), "VMF files (*.vmf)")),
    )

    panel._choose_vmf()

    assert panel.vmf_path_edit.text() == str(path)


def test_malformed_float_is_rejected_without_analysis(
    panel: ImportedMapGeometryPanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "map.vmf"
    _write_vmf(path, _valid_vmf())
    _prepare_panel(panel, path)
    panel.tolerance_edits["polygon_epsilon"].setText("not-a-float")
    messages = _capture_errors(monkeypatch)

    assert not panel.analyze_selected_file()
    assert messages == [
        ("Geometry analysis failed", "Enter a finite value for polygon epsilon.")
    ]


def test_reader_c5b_and_c6a_are_each_called_once_with_exact_config(
    panel: ImportedMapGeometryPanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    _prepare_panel(
        panel,
        path,
    )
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
    calls = {"loader": 0, "analyzer": 0, "builder": 0}
    configs = []

    def loader(input_path: Path):
        calls["loader"] += 1
        return real_loader(input_path)

    def analyzer(scene, *, config):
        calls["analyzer"] += 1
        configs.append(config)
        return real_analyzer(scene, config=config)

    def builder(map_analysis):
        calls["builder"] += 1
        return real_builder(map_analysis)

    monkeypatch.setattr(worker_module, "read_imported_map_file_document", loader)
    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)
    monkeypatch.setattr(worker_module, "build_imported_map_geometry_findings", builder)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    assert calls == {"loader": 1, "analyzer": 1, "builder": 1}
    assert configs[0].determinant_epsilon == -0.125
    assert configs[0].classification_epsilon == 0.25
    assert configs[0].position_epsilon == -0.375
    assert configs[0].polygon_epsilon == 0.5
    assert configs[0].volume_epsilon == -0.625


def test_valid_map_shows_no_findings_summary_and_complete_bounds(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.vmf"
    before = _write_vmf(path, _valid_vmf())
    _prepare_panel(panel, path)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)

    assert panel.state is not None
    assert panel.state.map_analysis.solid_count == 1
    assert panel.findings == ()
    assert panel.findings_state_label.text() == "No imported geometry findings."
    assert "VMF: " + str(path) in panel.summary_text
    assert "Solids: 1" in panel.summary_text
    assert "Errors: 0" in panel.summary_text
    assert "Warnings: 0" in panel.summary_text
    assert "Affected solids: 0" in panel.summary_text
    assert "Bounds coverage: complete (1 of 1 solids)" in panel.summary_text
    assert "Minimum: (0, 0, 0)" in panel.summary_text
    assert "Maximum: (128, 128, 128)" in panel.summary_text
    assert "Size: (128, 128, 128)" in panel.summary_text
    assert panel.details_text == "No imported geometry findings."
    assert path.read_bytes() == before


def test_displacement_warning_flows_through_async_c6c_display(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "displacement.vmf"
    displacement_block = (
        "        dispinfo\n"
        "        {\n"
        '            "opaque_payload" "not interpreted"\n'
        "        }\n"
    )
    content = _valid_vmf().replace(
        f'        "plane" "{CUBE_PLANE_VALUES[0]}"\n',
        f'        "plane" "{CUBE_PLANE_VALUES[0]}"\n{displacement_block}',
        1,
    )
    before = _write_vmf(path, content)
    _prepare_panel(panel, path)
    messages = _capture_errors(monkeypatch)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)

    assert messages == []
    assert panel.state is not None
    assert panel.state.map_analysis.coverage.displacement_side_count == 1
    assert panel.state.map_analysis.coverage.displacement_affected_solid_count == 1
    assert panel.state.findings.error_count == 0
    assert panel.state.findings.warning_count == 1
    assert panel.state.findings.affected_solid_count == 0
    assert panel.findings_table.rowCount() == 1
    assert panel.findings_table.item(0, 0).text() == "WARNING"
    assert panel.findings_table.item(0, 1).text() == "Map"
    assert panel.findings_table.item(0, 2).text() == (
        "Displacement surfaces were not validated"
    )
    assert panel.findings_table.item(0, 3).text() == (
        IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED
    )
    assert "Displacements: 1 definitions across 1 solids" in panel.summary_text
    assert "surface geometry not validated" in panel.summary_text
    assert "Bounds coverage: complete (1 of 1 solids)" in panel.summary_text

    panel.findings_table.selectRow(0)
    qt_app.processEvents()
    assert "Location: Map" in panel.details_text
    assert "Base brush planes were analyzed" in panel.details_text
    assert (
        "displacement mesh vertices, seams, and surface shape were not validated"
        in panel.details_text
    )
    assert "Inspect displacement surfaces in Hammer or the game" in panel.details_text
    assert "Technical diagnostic:" not in panel.details_text
    assert (
        "No single source location is available for this map-level finding."
        in panel.details_text
    )
    assert panel.source_context is None
    assert panel.source_context_text == ""
    assert panel.source_excerpt_widget.isReadOnly()
    assert path.read_bytes() == before


def test_empty_map_shows_zero_solids_and_no_solids_bounds_state(
    panel: ImportedMapGeometryPanel,
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.vmf"
    _write_vmf(path, _vmf_with_solids())
    _prepare_panel(panel, path)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())

    assert "Solids: 0" in panel.summary_text
    assert "Bounds coverage: no solids" in panel.summary_text
    assert panel.findings == ()
    assert panel.findings_table.rowCount() == 0
    assert panel.findings_state_label.text() == "No imported geometry findings."


def test_unavailable_bounds_are_distinguished_from_empty_map(
    panel: ImportedMapGeometryPanel,
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid-plane.vmf"
    _write_vmf(path, _invalid_plane_vmf())
    _prepare_panel(panel, path)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())

    assert "Solids: 1" in panel.summary_text
    assert "Bounds coverage: unavailable" in panel.summary_text


def test_mixed_findings_preserve_order_and_show_solid_and_map_details(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    path = tmp_path / "mixed.vmf"
    _write_vmf(path, _vmf_with_solids((CUBE_PLANE_VALUES, CUBE_PLANE_VALUES[:-1])))
    _prepare_panel(panel, path)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)

    assert panel.findings_table.rowCount() == len(panel.findings)
    assert [
        (
            panel.findings_table.item(row, 0).text(),
            panel.findings_table.item(row, 1).text(),
            panel.findings_table.item(row, 2).text(),
            panel.findings_table.item(row, 3).text(),
        )
        for row in range(panel.findings_table.rowCount())
    ] == [
        (
            finding.severity.value.upper(),
            format_imported_map_geometry_finding_owner(finding),
            finding.title,
            finding.code,
        )
        for finding in panel.findings
    ]
    assert all(
        panel.findings_table.item(row, 0).text() == "ERROR"
        and panel.findings_table.item(row, 1).text() == "World solid 1"
        for row in range(panel.findings_table.rowCount() - 1)
    )
    assert panel.findings_table.item(panel.findings_table.rowCount() - 1, 0).text() == "WARNING"
    assert panel.findings_table.item(panel.findings_table.rowCount() - 1, 1).text() == "Map"
    assert any(
        panel.findings_table.item(row, 3).text()
        == "VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES"
        for row in range(panel.findings_table.rowCount() - 1)
    )
    last_row = panel.findings_table.rowCount() - 1
    assert panel.findings_table.item(last_row, 2).text() == "Map bounds are only partial"
    assert panel.findings_table.item(last_row, 3).text() == "IMPORTED_MAP_GEOMETRY_BOUNDS_PARTIAL"
    assert "Bounds coverage: partial (1 of 2 solids)" in panel.summary_text
    assert f"Errors: {panel.state.findings.error_count}" in panel.summary_text
    assert f"Warnings: {panel.state.findings.warning_count}" in panel.summary_text
    assert f"Affected solids: {panel.state.findings.affected_solid_count}" in panel.summary_text

    open_row = next(
        row
        for row in range(last_row)
        if panel.findings_table.item(row, 3).text()
        == "VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES"
    )
    panel.findings_table.selectRow(open_row)
    qt_app.processEvents()
    assert "Severity: ERROR" in panel.details_text
    assert "Location: World solid 1" in panel.details_text
    assert "One or more edges belong to only one face." in panel.details_text
    assert "Close the missing side or rebuild the brush." in panel.details_text
    assert "Technical diagnostic:" in panel.details_text
    assert panel.source_context is not None
    assert panel.source_location_text == "Lines 38:5–66:6"
    assert "side" in panel.source_context_text
    assert '"id" "104"' in panel.source_context_text
    assert "|" in panel.source_context_text
    assert panel.source_excerpt_widget.isReadOnly()
    assert panel.source_excerpt_widget.extraSelections()

    panel.findings_table.selectRow(last_row)
    qt_app.processEvents()
    assert "Location: Map" in panel.details_text
    assert "The aggregate bounds include 1 of 2 solids" in panel.details_text
    assert "Resolve excluded solid findings" in panel.details_text
    assert "Technical diagnostic:" not in panel.details_text
    assert panel.source_context is None
    assert panel.source_context_text == ""


def test_entity_owner_label_is_taken_from_c6a_policy(
    panel: ImportedMapGeometryPanel,
    tmp_path: Path,
) -> None:
    path = tmp_path / "entity.vmf"
    _write_vmf(path, _vmf_with_solids(entity_solids=(("not-a-plane", *CUBE_PLANE_VALUES[1:]),)))
    _prepare_panel(panel, path)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())

    assert panel.findings_table.rowCount() == 2
    assert panel.findings_table.item(0, 1).text() == "Entity 0, solid 0"


def test_map_bounds_are_displayed_from_c5b_without_recalculation(
    panel: ImportedMapGeometryPanel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    _prepare_panel(panel, path)
    real_analyzer = worker_module.analyze_imported_map_geometry
    sentinel_bounds = AxisAlignedBounds3D(
        minimum=Point3D(10, 20, 30),
        maximum=Point3D(40, 50, 60),
        size=Vector3D(30, 30, 30),
        center=Point3D(25, 35, 45),
        half_extents=Vector3D(15, 15, 15),
        diagonal_length=3**0.5 * 30,
        volume=27000,
    )

    def analyzer(scene, *, config):
        result = real_analyzer(scene, config=config)
        return replace(result, map_bounds=sentinel_bounds)

    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    assert "Minimum: (10, 20, 30)" in panel.summary_text
    assert "Maximum: (40, 50, 60)" in panel.summary_text
    assert "Size: (30, 30, 30)" in panel.summary_text


def test_file_failure_preserves_previous_successful_display(
    panel: ImportedMapGeometryPanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    valid_path = tmp_path / "valid.vmf"
    _write_vmf(valid_path, _valid_vmf())
    _prepare_panel(panel, valid_path)
    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    previous_state = panel.state
    previous_summary = panel.summary_text
    previous_details = panel.details_text
    previous_rows = [
        [panel.findings_table.item(row, column).text() for column in range(4)]
        for row in range(panel.findings_table.rowCount())
    ]

    missing_path = tmp_path / "missing.vmf"
    panel.set_vmf_path(missing_path)
    _capture_errors(monkeypatch)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    assert panel.state is previous_state
    assert panel.summary_text == previous_summary
    assert panel.details_text == previous_details
    assert [
        [panel.findings_table.item(row, column).text() for column in range(4)]
        for row in range(panel.findings_table.rowCount())
    ] == previous_rows
    assert panel.last_error_message == (
        f"Unable to read VMF: input file does not exist: {missing_path}"
    )


def test_reader_failure_uses_application_error_presentation(
    panel: ImportedMapGeometryPanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "unreadable.vmf"
    _write_vmf(path, _valid_vmf())
    _prepare_panel(panel, path)
    messages = _capture_errors(monkeypatch)

    def fail_reader(_path: Path):
        raise PermissionError("permission denied")

    monkeypatch.setattr(worker_module, "read_imported_map_file_document", fail_reader)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    assert messages == [
        ("Geometry analysis failed", "Unable to read VMF: permission denied")
    ]
    assert panel.state is None


def test_structural_value_error_uses_error_presentation_and_preserves_result(
    panel: ImportedMapGeometryPanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    _prepare_panel(panel, path)
    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    previous_state = panel.state
    messages = _capture_errors(monkeypatch)

    def fail_analysis(_scene, *, config):
        del config
        raise ValueError("structural corruption")

    monkeypatch.setattr(
        worker_module,
        "analyze_imported_map_geometry",
        fail_analysis,
    )

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    assert panel.state is previous_state
    assert messages == [
        ("Geometry analysis failed", "Geometry analysis failed: structural corruption")
    ]


def test_normal_geometry_findings_do_not_show_application_error(
    panel: ImportedMapGeometryPanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "open.vmf"
    _write_vmf(path, _open_vmf())
    _prepare_panel(panel, path)
    messages = _capture_errors(monkeypatch)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    assert messages == []
    assert panel.findings_table.rowCount() >= 1


def test_busy_state_blocks_nested_analysis_and_restores_controls(
    panel: ImportedMapGeometryPanel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    _prepare_panel(panel, path)
    real_analyzer = worker_module.analyze_imported_map_geometry
    entered = threading.Event()
    release = threading.Event()

    def analyzer(scene, *, config):
        entered.set()
        assert release.wait(2.0)
        return real_analyzer(scene, config=config)

    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", analyzer)

    assert panel.analyze_selected_file()
    assert entered.wait(1.0)
    assert not panel.analyze_selected_file()
    assert not panel.analyze_button.isEnabled()
    release.set()
    _wait_for_analysis(panel, QApplication.instance())
    assert panel.analyze_button.isEnabled()


def test_repeated_rendering_is_deterministic_and_has_no_memory_addresses(
    panel: ImportedMapGeometryPanel,
    tmp_path: Path,
) -> None:
    path = tmp_path / "open.vmf"
    _write_vmf(path, _open_vmf())
    _prepare_panel(panel, path)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    first_summary = panel.summary_text
    first_details = panel.details_text
    first_rows = [
        [panel.findings_table.item(row, column).text() for column in range(4)]
        for row in range(panel.findings_table.rowCount())
    ]
    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, QApplication.instance())
    second_rows = [
        [panel.findings_table.item(row, column).text() for column in range(4)]
        for row in range(panel.findings_table.rowCount())
    ]

    assert panel.summary_text == first_summary
    assert panel.details_text == first_details
    assert second_rows == first_rows
    assert "0x" not in panel.summary_text
    assert "0x" not in panel.details_text
    assert all("0x" not in value for row in second_rows for value in row)


def test_source_selection_uses_the_retained_snapshot_without_read_or_analysis(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "snapshot.vmf"
    original = _open_vmf()
    _write_vmf(path, original)
    _prepare_panel(panel, path)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)
    first_source = panel.source_context_text
    first_location = panel.source_location_text
    assert first_source

    calls = {"reader": 0, "analysis": 0}

    def unexpected_reader(_path):
        calls["reader"] += 1
        raise AssertionError("finding selection reread the VMF")

    def unexpected_analysis(*args, **kwargs):
        calls["analysis"] += 1
        raise AssertionError("finding selection reran geometry analysis")

    monkeypatch.setattr(worker_module, "read_imported_map_file_document", unexpected_reader)
    monkeypatch.setattr(worker_module, "analyze_imported_map_geometry", unexpected_analysis)
    path.write_text("world { \"id\" \"changed-on-disk\" }", encoding="utf-8")

    panel.findings_table.selectRow(1)
    panel.findings_table.selectRow(0)
    qt_app.processEvents()

    assert panel.source_context_text == first_source
    assert panel.source_location_text == first_location
    assert calls == {"reader": 0, "analysis": 0}


def test_malformed_selected_source_context_is_details_only_failure(
    panel: ImportedMapGeometryPanel,
    qt_app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "malformed-context.vmf"
    _write_vmf(path, _open_vmf())
    _prepare_panel(panel, path)
    messages = _capture_errors(monkeypatch)

    assert panel.analyze_selected_file()
    _wait_for_analysis(panel, qt_app)
    previous_state = panel.state

    def fail_context(*args, **kwargs):
        raise ValueError("invalid retained source span")

    monkeypatch.setattr(panel_module, "build_imported_vmf_source_context", fail_context)
    panel.findings_table.selectRow(1)
    panel.findings_table.selectRow(0)
    qt_app.processEvents()

    assert panel.state is previous_state
    assert "Source context is unavailable for this finding." in panel.details_text
    assert panel.source_context is None
    assert panel.source_context_text == ""
    assert messages == []


def test_panel_does_not_call_lower_geometry_stages_directly() -> None:
    source = Path(panel_module.__file__).read_text(encoding="utf-8")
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

    for core_path in (REPO_ROOT / "core").rglob("*.py"):
        core_source = core_path.read_text(encoding="utf-8")
        assert "from source" not in core_source
        assert "import source" not in core_source
        assert "from ui" not in core_source
        assert "import ui" not in core_source
