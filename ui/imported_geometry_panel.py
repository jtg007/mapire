"""Asynchronous UI workflow for imported-map geometry findings."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.imported_map import (
    ImportedMapGeometryAnalysisResult,
    ImportedMapGeometryFinding,
    ImportedMapGeometryFindingScope,
    ImportedMapGeometryFindings,
    ImportedSolidGeometryAnalysisConfig,
    format_imported_map_geometry_finding_owner,
    resolve_imported_map_geometry_finding_source_ref,
)
from source.vmf_import import (
    ImportedVMFSourceContext,
    ImportedVMFSourceDocument,
    build_imported_vmf_source_context,
)

from .imported_geometry_worker import (
    ImportedMapGeometryAnalysisRequest,
    ImportedMapGeometryWorker,
    ImportedMapGeometryWorkerFailure,
    ImportedMapGeometryWorkerResult,
)


@dataclass(frozen=True)
class ImportedMapGeometryPanelState:
    """The last successful immutable imported-map analysis displayed by the UI."""

    vmf_path: Path
    config: ImportedSolidGeometryAnalysisConfig
    source_document: ImportedVMFSourceDocument
    map_analysis: ImportedMapGeometryAnalysisResult
    findings: ImportedMapGeometryFindings


_TOLERANCE_FIELDS: tuple[tuple[str, str], ...] = (
    ("determinant_epsilon", "Determinant epsilon"),
    ("classification_epsilon", "Classification epsilon"),
    ("position_epsilon", "Position epsilon"),
    ("polygon_epsilon", "Polygon epsilon"),
    ("volume_epsilon", "Volume epsilon"),
)


class ImportedMapGeometryPanel(QDialog):
    """Read-only imported VMF analysis workflow integrated with the desktop UI."""

    busy_changed = Signal(bool)
    analysis_started = Signal(object)
    analysis_succeeded = Signal(object)
    analysis_failed = Signal(object)
    analysis_finished = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Imported VMF Geometry Findings")
        self.setModal(False)
        self.resize(980, 760)
        self._state: ImportedMapGeometryPanelState | None = None
        self._displayed_findings: tuple[ImportedMapGeometryFinding, ...] = ()
        self._source_context: ImportedVMFSourceContext | None = None
        self._analysis_running = False
        self._last_error_message: str | None = None
        self._active_request: ImportedMapGeometryAnalysisRequest | None = None
        self._analysis_thread: QThread | None = None
        self._analysis_worker: ImportedMapGeometryWorker | None = None
        self._retired_threads: list[QThread] = []
        self._shutdown_requested = False
        self._build_ui()
        self._update_analyze_enabled()

    @property
    def state(self) -> ImportedMapGeometryPanelState | None:
        """Return the last successful result without copying its Core models."""

        return self._state

    @property
    def last_error_message(self) -> str | None:
        return self._last_error_message

    @property
    def analysis_running(self) -> bool:
        """Whether this panel currently owns one active worker request."""

        return self._analysis_running

    @property
    def summary_text(self) -> str:
        return self._summary.toPlainText()

    @property
    def details_text(self) -> str:
        return self._details.toPlainText()

    @property
    def source_location_text(self) -> str:
        return self._source_location.text()

    @property
    def source_context_text(self) -> str:
        return self._source_excerpt.toPlainText()

    @property
    def source_excerpt_widget(self) -> QPlainTextEdit:
        return self._source_excerpt

    @property
    def source_context(self) -> ImportedVMFSourceContext | None:
        return self._source_context

    @property
    def findings(self) -> tuple[ImportedMapGeometryFinding, ...]:
        return self._displayed_findings

    @property
    def vmf_path_edit(self) -> QLineEdit:
        return self._path_edit

    @property
    def tolerance_edits(self) -> dict[str, QLineEdit]:
        return dict(self._tolerance_edits)

    @property
    def analyze_button(self) -> QPushButton:
        return self._analyze_button

    @property
    def findings_table(self) -> QTableWidget:
        return self._findings_table

    @property
    def findings_state_label(self) -> QLabel:
        return self._findings_state

    def focus_workflow(self) -> None:
        """Show this modeless workflow and bring it to the foreground."""

        self.show()
        self.raise_()
        self.activateWindow()

    def set_vmf_path(self, path: str | Path) -> None:
        """Set the selected VMF path without reading or modifying the file."""

        self._path_edit.setText(str(path))

    def analyze_selected_file(self) -> bool:
        """Start one asynchronous read-only reader → C5B → C6A request.

        ``True`` means the request was accepted and a worker was started;
        completion is reported through ``analysis_succeeded``,
        ``analysis_failed``, and ``analysis_finished``.
        """

        if self._analysis_running:
            return False

        try:
            config = self._read_config()
        except ValueError as error:
            self._show_error(str(error))
            return False

        request = ImportedMapGeometryAnalysisRequest(
            vmf_path=Path(self._path_edit.text().strip()),
            config=config,
        )
        self._start_analysis(request)
        return True

    def wait_for_analysis_shutdown(self) -> None:
        """Wait for active finite work before application-owned destruction."""

        self._shutdown_requested = True
        thread = self._analysis_thread
        if thread is None:
            return
        if thread.isRunning():
            thread.wait()
        if self._analysis_thread is thread:
            self._release_analysis_references(emit_finished=False)

    def _start_analysis(self, request: ImportedMapGeometryAnalysisRequest) -> None:
        self._active_request = request
        self._set_busy(True)
        worker = ImportedMapGeometryWorker(request)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.succeeded.connect(self._worker_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._worker_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # No worker.deleteLater: Python owns the worker; dropping the reference in the
        # finished handler deletes it once. Both together double-deleted it (segfault).
        thread.finished.connect(self._thread_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._analysis_worker = worker
        self._analysis_thread = thread
        self.analysis_started.emit(request)
        thread.start()

    def _worker_succeeded(self, result: ImportedMapGeometryWorkerResult) -> None:
        if self._shutdown_requested or result.request is not self._active_request:
            return
        new_state = ImportedMapGeometryPanelState(
            vmf_path=result.request.vmf_path,
            config=result.request.config,
            source_document=result.source_document,
            map_analysis=result.map_analysis,
            findings=result.findings,
        )
        self._last_error_message = None
        self._state = new_state
        self._render_state(new_state)
        self.analysis_succeeded.emit(result)

    def _worker_failed(self, failure: ImportedMapGeometryWorkerFailure) -> None:
        if self._shutdown_requested or failure.request is not self._active_request:
            return
        self._show_error(failure.message)
        self.analysis_failed.emit(failure)

    def _thread_finished(self) -> None:
        thread = self._analysis_thread
        if thread is None:
            return
        self._retired_threads.append(thread)
        thread.destroyed.connect(lambda: self._forget_retired_thread(thread))
        self._release_analysis_references(emit_finished=not self._shutdown_requested)
        thread.deleteLater()

    def _release_analysis_references(self, *, emit_finished: bool) -> None:
        self._analysis_worker = None
        self._analysis_thread = None
        self._active_request = None
        self._set_busy(False)
        if emit_finished:
            self.analysis_finished.emit()

    def _forget_retired_thread(self, thread: QThread) -> None:
        self._retired_threads[:] = [
            candidate for candidate in self._retired_threads if candidate is not thread
        ]

    def _build_ui(self) -> None:
        path_group = QGroupBox("VMF input", self)
        path_layout = QHBoxLayout(path_group)
        self._path_edit = QLineEdit(path_group)
        self._path_edit.setObjectName("vmfPathEdit")
        self._path_edit.setReadOnly(True)
        self._path_edit.setPlaceholderText("Choose one .vmf file")
        self._browse_button = QPushButton("Browse…", path_group)
        self._browse_button.setObjectName("browseVmfButton")
        self._browse_button.clicked.connect(self._choose_vmf)
        path_layout.addWidget(self._path_edit, 1)
        path_layout.addWidget(self._browse_button)

        tolerance_group = QGroupBox("Analysis tolerances (all five required)", self)
        tolerance_layout = QFormLayout(tolerance_group)
        self._tolerance_edits: dict[str, QLineEdit] = {}
        for field_name, label in _TOLERANCE_FIELDS:
            edit = QLineEdit(tolerance_group)
            edit.setObjectName(f"{field_name}Edit")
            edit.setPlaceholderText("finite float")
            edit.textChanged.connect(self._update_analyze_enabled)
            self._tolerance_edits[field_name] = edit
            tolerance_layout.addRow(label + ":", edit)

        self._analyze_button = QPushButton("Analyze", self)
        self._analyze_button.setObjectName("analyzeImportedGeometryButton")
        self._analyze_button.clicked.connect(self.analyze_selected_file)
        self._path_edit.textChanged.connect(self._update_analyze_enabled)

        self._analysis_status = QLabel("Ready", self)
        self._analysis_status.setObjectName("importedGeometryAnalysisStatus")

        input_layout = QVBoxLayout()
        input_layout.addWidget(path_group)
        input_layout.addWidget(tolerance_group)
        input_layout.addWidget(self._analyze_button)
        input_layout.addWidget(self._analysis_status)

        summary_group = QGroupBox("Summary", self)
        summary_layout = QVBoxLayout(summary_group)
        self._summary = QPlainTextEdit(summary_group)
        self._summary.setObjectName("importedGeometrySummary")
        self._summary.setReadOnly(True)
        self._summary.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._summary.setPlaceholderText("A successful analysis summary will appear here.")
        summary_layout.addWidget(self._summary)

        findings_group = QGroupBox("Findings", self)
        findings_layout = QVBoxLayout(findings_group)
        self._findings_state = QLabel(
            "Choose a VMF file and enter all five finite tolerances.",
            findings_group,
        )
        self._findings_state.setObjectName("importedGeometryFindingsState")
        self._findings_table = QTableWidget(0, 4, findings_group)
        self._findings_table.setObjectName("importedGeometryFindingsTable")
        self._findings_table.setHorizontalHeaderLabels(("Severity", "Location", "Finding", "Code"))
        self._findings_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._findings_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._findings_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._findings_table.setSortingEnabled(False)
        self._findings_table.verticalHeader().setVisible(False)
        self._findings_table.horizontalHeader().setStretchLastSection(True)
        self._findings_table.setColumnWidth(0, 90)
        self._findings_table.setColumnWidth(1, 180)
        self._findings_table.setColumnWidth(2, 300)
        self._findings_table.itemSelectionChanged.connect(self._finding_selection_changed)
        findings_layout.addWidget(self._findings_state)
        findings_layout.addWidget(self._findings_table, 1)

        details_group = QGroupBox("Selected finding details", self)
        details_layout = QVBoxLayout(details_group)
        self._details = QPlainTextEdit(details_group)
        self._details.setObjectName("importedGeometryFindingDetails")
        self._details.setReadOnly(True)
        self._details.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._details.setPlaceholderText("Select a finding to inspect its details.")
        details_layout.addWidget(self._details)

        source_group = QGroupBox("VMF source context", details_group)
        source_layout = QVBoxLayout(source_group)
        self._source_location = QLabel("No source context selected.", source_group)
        self._source_location.setObjectName("importedGeometrySourceLocation")
        source_layout.addWidget(self._source_location)
        self._source_excerpt = QPlainTextEdit(source_group)
        self._source_excerpt.setObjectName("importedGeometrySourceExcerpt")
        self._source_excerpt.setReadOnly(True)
        self._source_excerpt.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        source_font = self._source_excerpt.font()
        source_font.setStyleHint(QFont.StyleHint.Monospace)
        source_font.setFamily("Monospace")
        self._source_excerpt.setFont(source_font)
        self._source_excerpt.setPlaceholderText(
            "Select a geometry finding with retained VMF provenance."
        )
        source_layout.addWidget(self._source_excerpt, 1)
        details_layout.addWidget(source_group, 1)

        layout = QVBoxLayout(self)
        layout.addLayout(input_layout)
        layout.addWidget(summary_group)
        layout.addWidget(findings_group, 2)
        layout.addWidget(details_group, 1)

    def _choose_vmf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose VMF for Geometry Analysis",
            "",
            "VMF files (*.vmf);;All files (*)",
        )
        if path:
            self.set_vmf_path(path)

    def _read_config(self) -> ImportedSolidGeometryAnalysisConfig:
        values: dict[str, float] = {}
        for field_name, label in _TOLERANCE_FIELDS:
            raw_value = self._tolerance_edits[field_name].text().strip()
            try:
                value = float(raw_value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Enter a finite value for {label.lower()}.") from error
            if not isfinite(value):
                raise ValueError(f"Enter a finite value for {label.lower()}.")
            values[field_name] = value
        return ImportedSolidGeometryAnalysisConfig(**values)

    def _inputs_are_valid(self) -> bool:
        if not self._path_edit.text().strip():
            return False
        for edit in self._tolerance_edits.values():
            try:
                value = float(edit.text().strip())
            except (TypeError, ValueError):
                return False
            if not isfinite(value):
                return False
        return True

    def _update_analyze_enabled(self) -> None:
        self._analyze_button.setEnabled(
            not self._analysis_running and self._inputs_are_valid()
        )

    def _set_busy(self, busy: bool) -> None:
        self._analysis_running = busy
        self._path_edit.setEnabled(not busy)
        self._browse_button.setEnabled(not busy)
        for edit in self._tolerance_edits.values():
            edit.setEnabled(not busy)
        self._analysis_status.setText("Analyzing…" if busy else "Ready")
        self._update_analyze_enabled()
        self.busy_changed.emit(busy)

    def _render_state(self, state: ImportedMapGeometryPanelState) -> None:
        self._summary.setPlainText(self._summary_text(state))
        self._displayed_findings = state.findings.findings
        self._clear_source_context()
        self._findings_table.setRowCount(0)
        self._findings_table.setRowCount(len(self._displayed_findings))
        self._findings_state.setText(
            "No imported geometry findings."
            if not self._displayed_findings
            else "Select a finding to inspect its details."
        )
        for row, finding in enumerate(self._displayed_findings):
            owner = format_imported_map_geometry_finding_owner(finding)
            cells = (
                finding.severity.value.upper(),
                owner,
                finding.title,
                finding.code,
            )
            for column, value in enumerate(cells):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, finding.finding_index)
                self._findings_table.setItem(row, column, item)
        self._details.clear()
        if self._displayed_findings:
            self._findings_table.selectRow(0)
        else:
            self._details.setPlainText("No imported geometry findings.")

    def _finding_selection_changed(self) -> None:
        row = self._findings_table.currentRow()
        if row < 0 or row >= len(self._displayed_findings):
            self._details.clear()
            self._clear_source_context()
            return
        finding = self._displayed_findings[row]
        self._clear_source_context()
        details = self._details_text(finding)
        source_ref = resolve_imported_map_geometry_finding_source_ref(finding)
        if source_ref is None:
            if finding.scope is ImportedMapGeometryFindingScope.MAP:
                details += (
                    "\nSource location: No single source location is available "
                    "for this map-level finding."
                )
            else:
                details += "\nSource location: Source context is unavailable for this finding."
        else:
            source_document = self._state.source_document if self._state is not None else None
            if source_document is None:
                details += "\nSource location: Source context is unavailable for this finding."
            else:
                try:
                    context = build_imported_vmf_source_context(
                        source_document,
                        source_ref,
                    )
                except ValueError:
                    details += "\nSource location: Source context is unavailable for this finding."
                else:
                    self._render_source_context(context)
                    details += "\nSource location: " + self._source_location_range(context)
        self._details.setPlainText(details)

    def _clear_source_context(self) -> None:
        self._source_context = None
        self._source_location.setText("No source context selected.")
        self._source_excerpt.clear()

    def _render_source_context(self, context: ImportedVMFSourceContext) -> None:
        self._source_context = context
        self._source_location.setText(self._source_location_range(context))
        line_number_width = len(str(context.excerpt_end_line))
        rendered_lines = tuple(
            f"{line.line_number:>{line_number_width}} | {line.text}"
            for line in context.lines
        )
        self._source_excerpt.setPlainText("\n".join(rendered_lines))

        selections: list[QTextEdit.ExtraSelection] = []
        highlight_format = QTextCharFormat()
        highlight_format.setBackground(QColor("#5a4520"))
        highlight_format.setForeground(QColor("#ffe2b0"))
        prefix_lengths = {
            line.line_number: self._qt_text_length(
                f"{line.line_number:>{line_number_width}} | "
            )
            for line in context.lines
        }
        for line_index, line in enumerate(context.lines):
            if (
                line.highlight_start_column is None
                or line.highlight_end_column is None
            ):
                continue
            block = self._source_excerpt.document().findBlockByNumber(line_index)
            cursor = QTextCursor(self._source_excerpt.document())
            content_start = block.position() + prefix_lengths[line.line_number]
            start = content_start + self._qt_text_length(
                line.text[: line.highlight_start_column - 1]
            )
            end = content_start + self._qt_text_length(
                line.text[: line.highlight_end_column - 1]
            )
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            selection = QTextEdit.ExtraSelection()
            selection.cursor = cursor
            selection.format = highlight_format
            selections.append(selection)
        self._source_excerpt.setExtraSelections(selections)
        if selections:
            cursor = QTextCursor(self._source_excerpt.document())
            cursor.setPosition(selections[0].cursor.selectionStart())
            self._source_excerpt.setTextCursor(cursor)
            self._source_excerpt.ensureCursorVisible()

    @staticmethod
    def _source_location_range(context: ImportedVMFSourceContext) -> str:
        return (
            f"Lines {context.start_line}:{context.start_column}–"
            f"{context.end_line}:{context.end_column}"
        )

    @staticmethod
    def _qt_text_length(value: str) -> int:
        """Return Qt's UTF-16 position width for a Python string."""

        return len(value.encode("utf-16-le")) // 2

    @staticmethod
    def _summary_text(state: ImportedMapGeometryPanelState) -> str:
        source = state.map_analysis
        findings = state.findings
        lines = [
            f"VMF: {state.vmf_path}",
            f"Solids: {source.solid_count}",
            f"Errors: {findings.error_count}",
            f"Warnings: {findings.warning_count}",
            f"Affected solids: {findings.affected_solid_count}",
        ]
        if source.solid_count == 0:
            coverage = "no solids"
        elif source.bounds_contributing_solid_count == 0:
            coverage = "unavailable"
        elif source.bounds_cover_all_solids:
            coverage = (
                f"complete ({source.bounds_contributing_solid_count} of "
                f"{source.solid_count} solids)"
            )
        else:
            coverage = (
                f"partial ({source.bounds_contributing_solid_count} of "
                f"{source.solid_count} solids)"
            )
        lines.append(f"Bounds coverage: {coverage}")
        if source.coverage.displacement_side_count:
            lines.append(
                "Displacements: "
                f"{source.coverage.displacement_side_count} definitions across "
                f"{source.coverage.displacement_affected_solid_count} solids — "
                "surface geometry not validated"
            )

        bounds = source.map_bounds
        if bounds is not None:
            lines.extend(
                (
                    "Map bounds (HU):",
                    f"  Minimum: {ImportedMapGeometryPanel._point_text(bounds.minimum)}",
                    f"  Maximum: {ImportedMapGeometryPanel._point_text(bounds.maximum)}",
                    f"  Size: {ImportedMapGeometryPanel._vector_text(bounds.size)}",
                )
            )
        return "\n".join(lines)

    @staticmethod
    def _details_text(finding: ImportedMapGeometryFinding) -> str:
        lines = [
            f"Severity: {finding.severity.value.upper()}",
            f"Location: {format_imported_map_geometry_finding_owner(finding)}",
            f"Title: {finding.title}",
            "Explanation:",
            finding.explanation,
        ]
        if finding.suggested_action is not None:
            lines.extend(("Suggested action:", finding.suggested_action))
        lines.append(f"Code: {finding.code}")
        if finding.diagnostic is not None:
            lines.extend(("Technical diagnostic:", finding.diagnostic.message))
        return "\n".join(lines)

    @staticmethod
    def _point_text(point) -> str:
        return "(" + ", ".join(
            ImportedMapGeometryPanel._scalar_text(value)
            for value in (point.x, point.y, point.z)
        ) + ")"

    @staticmethod
    def _vector_text(vector) -> str:
        return "(" + ", ".join(
            ImportedMapGeometryPanel._scalar_text(value)
            for value in (vector.x, vector.y, vector.z)
        ) + ")"

    @staticmethod
    def _scalar_text(value: float) -> str:
        return "0" if value == 0 else f"{value:g}"

    def _show_error(self, message: str) -> None:
        self._last_error_message = message
        QMessageBox.critical(self, "Geometry analysis failed", message)


__all__ = [
    "ImportedMapGeometryPanel",
    "ImportedMapGeometryPanelState",
]
