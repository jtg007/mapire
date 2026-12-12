"""Compare seeds of the current layout by terrain measurements (D-129).

Runs ``core.analysis.seed_sweep.sweep_seeds`` in a background thread on an immutable state snapshot and
shows one row per seed. Rows on the Pareto front are marked; there is no combined score. "Use seed"
returns the chosen seed to the caller, which applies it as one undoable command.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core import ProjectState
from core.analysis.seed_sweep import METRICS, METRIC_NAMES, SeedSweepResult, parse_seed_list, sweep_seeds

COLUMN_TITLES = {
    "route_max_slope_degrees": "Route max °",
    "route_mean_slope_degrees": "Route mean °",
    "min_corridor_width_hu": "Min corridor HU",
    "relief_std_hu": "Relief σ HU",
    "min_base_build_side_hu": "Base square HU",
    "min_resource_build_side_hu": "Resource square HU",
    "max_clear_sightline_hu": "Longest sightline HU",
    "route_visible_area_fraction": "Seen from routes %",
    "track_cross_slope_p95_degrees": "Track tilt p95 °",
    "track_grade_max_degrees": "Track grade max °",
    "slope_band_fraction": "Slope band 22°–nav %",
    "footprints_missing": "Buildings missing",
}


def default_seed_text(current_seed: int, count: int = 12) -> str:
    """The current seed first, then ``1..count`` without it."""

    others = [seed for seed in range(1, count + 1) if seed != current_seed]
    return ", ".join([str(current_seed)] + [str(seed) for seed in others])


class _SweepWorker(QObject):
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, state: ProjectState, seeds: tuple[int, ...]):
        super().__init__()
        self._state = state
        self._seeds = seeds

    @Slot()
    def run(self) -> None:
        try:
            try:
                result = sweep_seeds(self._state, self._seeds)
            except (ValueError, ArithmeticError) as error:  # CoreError subclasses ValueError
                self.failed.emit(str(error) or error.__class__.__name__)
                return
            self.succeeded.emit(result)
        finally:
            self.finished.emit()


class SeedSweepDialog(QDialog):
    """Measure several seeds of one state snapshot; ``selected_seed`` is set when the user picks one."""

    def __init__(self, state: ProjectState, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Compare Seeds")
        self.resize(1280, 480)
        self._state = state
        self._thread: QThread | None = None
        self._worker: _SweepWorker | None = None
        self._result: SeedSweepResult | None = None
        self.selected_seed: int | None = None

        self.seeds_edit = QLineEdit(default_seed_text(int(state.seed)), self)
        self.seeds_edit.setToolTip('Seeds to measure, e.g. "1-20" or "3, 7, 100-110" (at most 256).')
        self.run_button = QPushButton("Measure", self)
        self.run_button.clicked.connect(self.start)
        self.status_label = QLabel(
            "Same layout, different seeds. Measurements only (terrain; props are not included). "
            "★ = Pareto front: no other seed is better on every objective "
            "(route max slope, min corridor, longest sightline, seen from routes).",
            self,
        )
        self.status_label.setWordWrap(True)
        self.table = QTableWidget(0, len(METRIC_NAMES) + 4, self)
        self.table.setHorizontalHeaderLabels(
            ["Seed"] + [COLUMN_TITLES[name] for name in METRIC_NAMES] + ["Connected", "Bases see each other", "Front"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.use_button = QPushButton("Use Seed", self)
        self.use_button.setEnabled(False)
        self.use_button.clicked.connect(self._use_selected)
        close_button = QPushButton("Close", self)
        close_button.clicked.connect(self.reject)

        top = QHBoxLayout()
        top.addWidget(QLabel("Seeds:", self))
        top.addWidget(self.seeds_edit, 1)
        top.addWidget(self.run_button)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(self.use_button)
        bottom.addWidget(close_button)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.status_label)
        layout.addWidget(self.table, 1)
        layout.addLayout(bottom)

    @property
    def sweep_result(self) -> SeedSweepResult | None:
        return self._result

    @property
    def running(self) -> bool:
        return self._thread is not None

    def start(self) -> bool:
        """Parse the seed list and start the background sweep; ``False`` on invalid input or while running."""

        if self._thread is not None:
            return False
        try:
            seeds = parse_seed_list(self.seeds_edit.text())
        except ValueError as error:
            self.status_label.setText(f"Invalid seed list: {error}")
            return False
        self.run_button.setEnabled(False)
        self.use_button.setEnabled(False)
        self.status_label.setText(f"Measuring {len(seeds)} seed(s)…")
        worker = _SweepWorker(self._state, seeds)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.succeeded.connect(self.set_result, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # No worker.deleteLater: Python owns the worker; dropping the reference in the
        # finished handler deletes it once. Both together double-deleted it (segfault).
        thread.finished.connect(self._finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker, self._thread = worker, thread
        thread.start()
        return True

    def wait_finished(self) -> None:
        """Block until a running sweep has ended (tests, closing the dialog)."""

        if self._thread is not None:
            self._thread.wait()

    @Slot(object)
    def set_result(self, result: SeedSweepResult) -> None:
        self._result = result
        front = set(result.pareto_seeds)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(result.measurements))
        for row, item in enumerate(result.measurements):
            cells = [str(item.seed)]
            for name in METRIC_NAMES:
                value = item.value(name)
                if value is None:
                    cells.append("–")
                elif name in ("route_visible_area_fraction", "slope_band_fraction"):
                    cells.append(f"{value * 100.0:.1f}")
                elif name.endswith("_degrees"):
                    cells.append(f"{value:.1f}")
                else:
                    cells.append(f"{value:.0f}")
            connected = "–" if item.terrain_connected is None else "yes" if item.terrain_connected else "NO"
            if item.unreachable_resources:
                connected = f"NO ({len(item.unreachable_resources)} resource(s))"
            sees = "–" if item.bases_see_each_other is None else "yes" if item.bases_see_each_other else "no"
            cells += [connected, sees, "★" if item.seed in front else ""]
            for column, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                cell.setData(Qt.ItemDataRole.UserRole, item.seed)
                self.table.setItem(row, column, cell)
        self.table.resizeColumnsToContents()
        spreads = ", ".join(
            f"{COLUMN_TITLES[spread.name]} {spread.relative_spread * 100.0:.0f}%"
            for spread in result.spreads
            if spread.relative_spread is not None and next(m for m in METRICS if m.name == spread.name).prefer
        )
        self.status_label.setText(
            f"{len(result.measurements)} seed(s) measured; front: {', '.join(map(str, result.pareto_seeds)) or 'none'}. "
            f"Spread over seeds (max−min)/|mean|: {spreads or 'n/a'}."
        )

    @Slot(str)
    def _failed(self, message: str) -> None:
        self.status_label.setText(f"Seed sweep failed: {message}")

    @Slot()
    def _finished(self) -> None:
        thread = self._thread
        self._thread = None
        self._worker = None
        if thread is not None:
            thread.deleteLater()
        self.run_button.setEnabled(True)
        self._selection_changed()

    def _selection_changed(self) -> None:
        self.use_button.setEnabled(self._thread is None and self.current_seed() is not None)

    def current_seed(self) -> int | None:
        items = self.table.selectedItems()
        if not items:
            return None
        return int(items[0].data(Qt.ItemDataRole.UserRole))

    def _use_selected(self) -> None:
        seed = self.current_seed()
        if seed is None:
            return
        self.selected_seed = seed
        self.accept()

    def done(self, result: int) -> None:  # noqa: D401 - Qt override
        self.wait_finished()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.wait_finished()
        super().closeEvent(event)


__all__ = ["SeedSweepDialog", "default_seed_text"]
