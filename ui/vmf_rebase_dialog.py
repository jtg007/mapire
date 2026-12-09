"""Interactive Hammer++ Smart Rebase dialog for ``VMF_SHA256_MISMATCH`` & orphaned IDs (VMF 6d).

Zero ``source.*`` or ``tools.*`` imports. Operates strictly on pure-core
:class:`core.scene.VmfRebasePlan` DTOs and emits confirmed re-match / discard / SHA-256 update
decisions for atomic 1-Undo execution.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.scene import RebaseOrphanProposal, VmfRebasePlan


class VmfRebaseDialog(QDialog):
    """Interactive dialog for re-matching orphaned Hammer IDs after Hammer++ edits."""

    rescan_requested = Signal(float, bool, bool)         # (radius_hu, require_classname, require_model)
    apply_rebase_requested = Signal(object, bool)        # (dict[int, int | str], update_sha256)
    focus_position_requested = Signal(float, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hammer++ Smart Rebase (Orphaned Hammer-ID Re-Match)")
        self.resize(900, 560)
        self._plan: VmfRebasePlan | None = None
        self._combos: dict[int, QComboBox] = {}
        self._row_proposals: tuple[RebaseOrphanProposal, ...] = ()

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        self.sha_banner = QLabel("No VMF scene loaded.", self)
        self.sha_banner.setWordWrap(True)
        root.addWidget(self.sha_banner)

        # Matching options bar
        opts = QHBoxLayout()
        opts.setSpacing(8)
        opts.addWidget(QLabel("Search radius:", self))
        self.radius_spin = QDoubleSpinBox(self)
        self.radius_spin.setRange(4.0, 2048.0)
        self.radius_spin.setSingleStep(8.0)
        self.radius_spin.setValue(32.0)
        self.radius_spin.setSuffix(" HU")
        opts.addWidget(self.radius_spin)

        self.req_class_cb = QCheckBox("Require classname match", self)
        self.req_class_cb.setChecked(True)
        self.req_model_cb = QCheckBox("Require model match", self)
        self.req_model_cb.setChecked(False)
        opts.addWidget(self.req_class_cb)
        opts.addWidget(self.req_model_cb)

        self.rescan_btn = QPushButton("Re-Scan Matches", self)
        self.rescan_btn.clicked.connect(self._emit_rescan)
        opts.addWidget(self.rescan_btn)
        opts.addStretch(1)
        root.addLayout(opts)

        self.summary_label = QLabel("", self)
        self.summary_label.setObjectName("hintLabel")
        root.addWidget(self.summary_label)

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(
            ["Old Hammer ID", "Ops", "Original Entity / Model", "Original Origin", "Rebase Action / Target"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        root.addWidget(self.table, 1)

        bulk = QHBoxLayout()
        self.accept_suggested_btn = QPushButton("Accept All Suggested", self)
        self.accept_suggested_btn.clicked.connect(self.accept_all_suggested)
        self.discard_unmatched_btn = QPushButton("Discard Unmatched", self)
        self.discard_unmatched_btn.clicked.connect(self.discard_unmatched)
        self.update_sha_cb = QCheckBox("Update sidecar SHA-256 to current Base VMF", self)
        self.update_sha_cb.setChecked(True)
        bulk.addWidget(self.accept_suggested_btn)
        bulk.addWidget(self.discard_unmatched_btn)
        bulk.addSpacing(12)
        bulk.addWidget(self.update_sha_cb)
        bulk.addStretch(1)
        root.addLayout(bulk)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.apply_btn = QPushButton("Apply Rebase (1-Undo)", self)
        self.apply_btn.setObjectName("primaryButton")
        self.apply_btn.clicked.connect(self._emit_apply)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.close)
        footer.addWidget(self.apply_btn)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def set_plan(self, plan: VmfRebasePlan | None) -> None:
        self._plan = plan
        self._combos.clear()
        self.table.setRowCount(0)
        if plan is None:
            self._row_proposals = ()
            self.sha_banner.setText("No VMF scene loaded.")
            self.summary_label.setText("")
            self.apply_btn.setEnabled(False)
            return

        exp = plan.expected_sha256[:12] + "…" if plan.expected_sha256 else "(none)"
        act = plan.actual_sha256[:12] + "…" if plan.actual_sha256 else "(none)"
        if plan.sha256_matches:
            self.sha_banner.setText(f"<b>Base VMF SHA-256 matches sidecar</b> (<code>{act}</code>).")
        else:
            self.sha_banner.setText(
                f"<b style='color:#f2b84b;'>VMF_SHA256_MISMATCH:</b> sidecar expects <code>{exp}</code>, "
                f"loaded VMF is <code>{act}</code>. Review proposed Hammer-ID re-matches below."
            )
        self.summary_label.setText(plan.format_summary())
        self._row_proposals = plan.proposals
        self.table.setRowCount(len(plan.proposals))

        for row, prop in enumerate(plan.proposals):
            fp = prop.fingerprint
            self.table.setItem(row, 0, QTableWidgetItem(f"#{prop.old_hammer_id}"))
            self.table.setItem(row, 1, QTableWidgetItem(", ".join(prop.ops)))
            desc_parts = [fp.classname or "(unknown class)"]
            if fp.model:
                desc_parts.append(fp.model.rsplit("/", 1)[-1])
            if fp.targetname:
                desc_parts.append(f"name={fp.targetname}")
            self.table.setItem(row, 2, QTableWidgetItem(" · ".join(desc_parts)))
            orig_txt = (
                f"({fp.origin[0]:.0f}, {fp.origin[1]:.0f}, {fp.origin[2]:.0f})"
                if fp.origin is not None
                else "(unknown)"
            )
            self.table.setItem(row, 3, QTableWidgetItem(orig_txt))

            combo = QComboBox(self.table)
            for cand in prop.candidates:
                mdl_short = cand.model.rsplit("/", 1)[-1] if cand.model else ""
                mdl_tag = f" · {mdl_short}" if mdl_short else ""
                combo.addItem(
                    f"Re-match → #{cand.new_hammer_id} ({cand.classname}{mdl_tag} · {cand.distance_hu:.1f} HU · {cand.confidence * 100:.0f}%)",
                    int(cand.new_hammer_id),
                )
            combo.addItem("Discard orphaned override", "discard")
            combo.addItem("Keep orphaned (skip on export)", "keep")

            if prop.suggested_hammer_id is not None:
                idx = combo.findData(int(prop.suggested_hammer_id))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            else:
                idx = combo.findData("discard")
                if idx >= 0:
                    combo.setCurrentIndex(idx)

            self._combos[prop.old_hammer_id] = combo
            self.table.setCellWidget(row, 4, combo)

        self.apply_btn.setEnabled(bool(plan.proposals or not plan.sha256_matches))

    def collect_decisions(self) -> dict[int, int | str]:
        decisions: dict[int, int | str] = {}
        for old_hid, combo in self._combos.items():
            data = combo.currentData()
            decisions[old_hid] = int(data) if isinstance(data, int) else str(data or "keep")
        return decisions

    def accept_all_suggested(self) -> None:
        if self._plan is None:
            return
        for prop in self._plan.proposals:
            combo = self._combos.get(prop.old_hammer_id)
            if combo is None:
                continue
            target = int(prop.suggested_hammer_id) if prop.suggested_hammer_id is not None else "keep"
            idx = combo.findData(target)
            if idx >= 0:
                combo.setCurrentIndex(idx)

    def discard_unmatched(self) -> None:
        if self._plan is None:
            return
        for prop in self._plan.proposals:
            if prop.suggested_hammer_id is None:
                combo = self._combos.get(prop.old_hammer_id)
                if combo is not None:
                    idx = combo.findData("discard")
                    if idx >= 0:
                        combo.setCurrentIndex(idx)

    def _emit_rescan(self) -> None:
        self.rescan_requested.emit(
            float(self.radius_spin.value()),
            bool(self.req_class_cb.isChecked()),
            bool(self.req_model_cb.isChecked()),
        )

    def _emit_apply(self) -> None:
        self.apply_rebase_requested.emit(
            self.collect_decisions(),
            bool(self.update_sha_cb.isChecked()),
        )

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        if not (0 <= row < len(self._row_proposals)):
            return
        prop = self._row_proposals[row]
        combo = self._combos.get(prop.old_hammer_id)
        data = combo.currentData() if combo is not None else None
        if isinstance(data, int):
            cand = next((c for c in prop.candidates if c.new_hammer_id == data), None)
            if cand is not None:
                self.focus_position_requested.emit(*cand.origin)
                return
        if prop.fingerprint.origin is not None:
            self.focus_position_requested.emit(*prop.fingerprint.origin)


__all__ = ["VmfRebaseDialog"]
