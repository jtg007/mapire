"""Compact dialog for configuring weighted prop cluster ratios (Spray & Prop Zones)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.prop_zones import PropMixEntry
from core.props import PROP_KINDS


class PropMixDialog(QDialog):
    """Edit a weighted list of ``PropMixEntry`` items with live percentage ratios."""

    def __init__(
        self,
        entries: Sequence[PropMixEntry] = (),
        *,
        game_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._game_dir = game_dir
        self.setWindowTitle("Prop Cluster Mix & Ratios")
        self.resize(560, 340)

        layout = QVBoxLayout(self)
        hint = QLabel(
            "Define multiple prop kinds or specific VPK models with relative weights. "
            "Spray and Prop Zones distribute instances using these ratios and randomized 0–360° angles.",
            self,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(["Kind", "Model (blank = biome auto)", "Weight", "Share"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)

        btn_row = QHBoxLayout()
        self.add_btn = QPushButton("+ Add Entry", self)
        self.add_btn.clicked.connect(lambda: self._add_row(PropMixEntry("tree", None, 1.0)))
        self.pick_btn = QPushButton("Pick 3D Model…", self)
        self.pick_btn.clicked.connect(self._pick_model_for_current)
        self.remove_btn = QPushButton("Remove", self)
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn = QPushButton("Clear Mix", self)
        self.clear_btn.clicked.connect(self._clear_all)
        for b in (self.add_btn, self.pick_btn, self.remove_btn, self.clear_btn):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        for entry in entries:
            self._add_row(entry)
        self._refresh_shares()

    def _add_row(self, entry: PropMixEntry) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)

        kind_combo = QComboBox(self.table)
        for k in PROP_KINDS:
            kind_combo.addItem(k, k)
        idx = kind_combo.findData(entry.kind_id)
        if idx >= 0:
            kind_combo.setCurrentIndex(idx)
        self.table.setCellWidget(row, 0, kind_combo)

        model_item = QTableWidgetItem(entry.model_path or "")
        self.table.setItem(row, 1, model_item)

        weight_spin = QDoubleSpinBox(self.table)
        weight_spin.setRange(0.1, 100.0)
        weight_spin.setDecimals(2)
        weight_spin.setSingleStep(0.5)
        weight_spin.setValue(max(0.1, float(entry.weight)))
        weight_spin.valueChanged.connect(self._refresh_shares)
        self.table.setCellWidget(row, 2, weight_spin)

        share_item = QTableWidgetItem("100%")
        share_item.setFlags(share_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(row, 3, share_item)
        self._refresh_shares()

    def _pick_model_for_current(self) -> None:
        from .prop_picker_dialog import PropPickerDialog

        row = self.table.currentRow()
        if row < 0:
            self._add_row(PropMixEntry("tree", None, 1.0))
            row = self.table.rowCount() - 1
        dlg = PropPickerDialog(game_dir=self._game_dir, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_entry is not None:
            spec = dlg.selected_entry
            assert spec is not None
            combo = self.table.cellWidget(row, 0)
            if isinstance(combo, QComboBox):
                idx = combo.findData(spec.kind_id)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            item = self.table.item(row, 1)
            if item is not None:
                item.setText(spec.model_path)

    def _remove_selected(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)
            self._refresh_shares()

    def _clear_all(self) -> None:
        self.table.setRowCount(0)

    def _refresh_shares(self) -> None:
        weights: list[float] = []
        for r in range(self.table.rowCount()):
            w = self.table.cellWidget(r, 2)
            weights.append(float(w.value()) if isinstance(w, QDoubleSpinBox) else 1.0)
        total = sum(weights)
        for r, val in enumerate(weights):
            pct = (val / total * 100.0) if total > 0.0 else 0.0
            item = self.table.item(r, 3)
            if item is not None:
                item.setText(f"{pct:.0f}%")

    def mix_entries(self) -> tuple[PropMixEntry, ...]:
        out: list[PropMixEntry] = []
        for r in range(self.table.rowCount()):
            combo = self.table.cellWidget(r, 0)
            kind_id = str(combo.currentData()) if isinstance(combo, QComboBox) else "tree"
            item = self.table.item(r, 1)
            raw_model = item.text().strip() if item is not None else ""
            w = self.table.cellWidget(r, 2)
            weight = float(w.value()) if isinstance(w, QDoubleSpinBox) else 1.0
            out.append(PropMixEntry(kind_id=kind_id, model_path=raw_model or None, weight=weight))
        return tuple(out)


__all__ = ["PropMixDialog"]
