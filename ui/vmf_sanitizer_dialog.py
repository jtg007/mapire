"""Non-destructive 1-Click BSPSource-Decompile-Sanitizer dialog with Dry-Run preview (VMF 6c).

Zero ``source.*`` or ``tools.*`` imports. Rules are persisted in ``VmfOverlayDocument.sanitizer_ops``
and applied strictly during non-destructive VMF export (original ``.vmf`` stays untouched).
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.scene import (
    VmfSanitizerConfig,
    VmfSanitizerDryRunReport,
    VmfSanitizerFinding,
)

_SEVERITY_COLORS: dict[str, str] = {
    "error": "#f06a6a",
    "warning": "#f2b84b",
    "info": "#6bc5f8",
}


class VmfSanitizerDialog(QDialog):
    """Configurable BSPSource-Decompile-Sanitizer dialog with off-main-thread dry-run table."""

    dry_run_requested = Signal(object)             # VmfSanitizerConfig
    save_rules_requested = Signal(object, object)  # (VmfSanitizerConfig, tuple[tuple[int, float], ...] | None)
    clear_rules_requested = Signal()
    focus_position_requested = Signal(float, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("BSPSource Decompile Sanitizer (Non-Destructive)")
        self.resize(820, 620)
        self._last_report: VmfSanitizerDryRunReport | None = None
        self._findings: tuple[VmfSanitizerFinding, ...] = ()

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        intro = QLabel(
            "Configure non-destructive BSPSource cleanup rules. Rules are saved in "
            "<code>*.mapire.json</code> and applied strictly during <b>Export VMF</b> "
            "(the original base VMF is never modified).",
            self,
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        # Rules group
        rules_box = QGroupBox("Sanitizer Rules", self)
        grid = QGridLayout(rules_box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        self.power4_cb = QCheckBox("Downsample Power-4 displacements → Power-3 (9×9, seam-safe)", rules_box)
        self.power4_cb.setToolTip(
            "Eliminates Empires 2.39.4 vphysics/qhull crashes & LUMP_PHYSDISP disablement."
        )
        grid.addWidget(self.power4_cb, 0, 0, 1, 4)

        self.banned_cb = QCheckBox("Fix audited banned props (lighttree04*, palms*, spruce*, bigbush1a)", rules_box)
        self.banned_action_combo = QComboBox(rules_box)
        self.banned_action_combo.addItem("Replace with verified Empires model", "replace")
        self.banned_action_combo.addItem("Delete banned prop on export", "delete")
        grid.addWidget(self.banned_cb, 1, 0, 1, 2)
        grid.addWidget(self.banned_action_combo, 1, 2, 1, 2)

        self.rockcliff_cb = QCheckBox("Patch rockcliff_cluster* skin 0 ($ssbump fix) → Safe skin:", rules_box)
        self.rockcliff_skin_spin = QSpinBox(rules_box)
        self.rockcliff_skin_spin.setRange(1, 15)
        self.rockcliff_skin_spin.setValue(2)
        grid.addWidget(self.rockcliff_cb, 2, 0, 1, 2)
        grid.addWidget(self.rockcliff_skin_spin, 2, 2, 1, 1)

        self.snap_cb = QCheckBox("Snap floating / buried prop_static onto 3D surface", rules_box)
        grid.addWidget(self.snap_cb, 3, 0, 1, 4)

        self.float_spin = QDoubleSpinBox(rules_box)
        self.float_spin.setRange(1.0, 512.0)
        self.float_spin.setValue(12.0)
        self.float_spin.setSuffix(" HU")
        self.buried_spin = QDoubleSpinBox(rules_box)
        self.buried_spin.setRange(1.0, 512.0)
        self.buried_spin.setValue(24.0)
        self.buried_spin.setSuffix(" HU")
        self.max_snap_spin = QDoubleSpinBox(rules_box)
        self.max_snap_spin.setRange(16.0, 2048.0)
        self.max_snap_spin.setValue(192.0)
        self.max_snap_spin.setSuffix(" HU")
        snap_params = QHBoxLayout()
        snap_params.addWidget(QLabel("Float >", rules_box))
        snap_params.addWidget(self.float_spin)
        snap_params.addWidget(QLabel("Buried >", rules_box))
        snap_params.addWidget(self.buried_spin)
        snap_params.addWidget(QLabel("Max snap", rules_box))
        snap_params.addWidget(self.max_snap_spin)
        snap_params.addStretch(1)
        grid.addLayout(snap_params, 4, 0, 1, 4)

        self.micro_cb = QCheckBox("Filter micro-brushes smaller than:", rules_box)
        self.micro_spin = QDoubleSpinBox(rules_box)
        self.micro_spin.setRange(0.1, 16.0)
        self.micro_spin.setSingleStep(0.25)
        self.micro_spin.setDecimals(2)
        self.micro_spin.setValue(1.0)
        self.micro_spin.setSuffix(" HU")
        self.degen_cb = QCheckBox("Filter degenerate / collinear solids", rules_box)
        grid.addWidget(self.micro_cb, 5, 0, 1, 1)
        grid.addWidget(self.micro_spin, 5, 1, 1, 1)
        grid.addWidget(self.degen_cb, 5, 2, 1, 2)

        root.addWidget(rules_box)

        # Action row
        act_row = QHBoxLayout()
        self.dry_run_btn = QPushButton("Run Dry-Run Preview", self)
        self.dry_run_btn.setObjectName("primaryButton")
        self.dry_run_btn.clicked.connect(lambda: self.dry_run_requested.emit(self.build_config()))
        self.save_rules_btn = QPushButton("Save Rules to Overlay (Export-Time)", self)
        self.save_rules_btn.clicked.connect(self._on_save_clicked)
        self.clear_rules_btn = QPushButton("Disable / Reset Rules", self)
        self.clear_rules_btn.clicked.connect(self.clear_rules_requested.emit)
        act_row.addWidget(self.dry_run_btn)
        act_row.addWidget(self.save_rules_btn)
        act_row.addWidget(self.clear_rules_btn)
        act_row.addStretch(1)
        root.addLayout(act_row)

        self.active_state_label = QLabel("Sidecar sanitizer: inactive", self)
        self.active_state_label.setObjectName("hintLabel")
        root.addWidget(self.active_state_label)

        self.summary_label = QLabel("Click 'Run Dry-Run Preview' to inspect matching VMF cleanup actions.", self)
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        self.findings_table = QTableWidget(0, 4, self)
        self.findings_table.setHorizontalHeaderLabels(["Rule", "Target", "Proposed Action", "Details"])
        self.findings_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.findings_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.findings_table.verticalHeader().setVisible(False)
        hdr = self.findings_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.findings_table.cellDoubleClicked.connect(self._on_finding_double_clicked)
        root.addWidget(self.findings_table, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.close)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)

    def load_config(self, config: VmfSanitizerConfig | None, *, saved_in_sidecar: bool = False) -> None:
        cfg = config if config is not None else VmfSanitizerConfig()
        self.power4_cb.setChecked(cfg.downsample_power4_displacements)
        self.banned_cb.setChecked(cfg.replace_banned_props)
        idx = self.banned_action_combo.findData(cfg.banned_prop_action)
        if idx >= 0:
            self.banned_action_combo.setCurrentIndex(idx)
        self.rockcliff_cb.setChecked(cfg.patch_rockcliff_skin0)
        self.rockcliff_skin_spin.setValue(int(cfg.rockcliff_safe_skin))
        self.snap_cb.setChecked(cfg.snap_floating_buried_props)
        self.float_spin.setValue(float(cfg.float_threshold_hu))
        self.buried_spin.setValue(float(cfg.buried_threshold_hu))
        self.max_snap_spin.setValue(float(cfg.max_snap_distance_hu))
        self.micro_cb.setChecked(cfg.filter_micro_brushes)
        self.micro_spin.setValue(float(cfg.micro_brush_threshold_hu))
        self.degen_cb.setChecked(cfg.filter_degenerate_faces)

        if saved_in_sidecar and config is not None and not config.is_empty:
            self.active_state_label.setText(
                f"Sidecar sanitizer: ACTIVE ({config.active_rule_count()} rule(s) armed for next VMF export)"
            )
        else:
            self.active_state_label.setText("Sidecar sanitizer: inactive (not yet saved to overlay)")

    def build_config(self) -> VmfSanitizerConfig:
        snap_targets = (
            self._last_report.computed_snap_targets
            if (self._last_report is not None and self.snap_cb.isChecked())
            else ()
        )
        return VmfSanitizerConfig(
            downsample_power4_displacements=self.power4_cb.isChecked(),
            replace_banned_props=self.banned_cb.isChecked(),
            banned_prop_action=str(self.banned_action_combo.currentData() or "replace"),  # type: ignore[arg-type]
            patch_rockcliff_skin0=self.rockcliff_cb.isChecked(),
            rockcliff_safe_skin=int(self.rockcliff_skin_spin.value()),
            snap_floating_buried_props=self.snap_cb.isChecked(),
            float_threshold_hu=float(self.float_spin.value()),
            buried_threshold_hu=float(self.buried_spin.value()),
            max_snap_distance_hu=float(self.max_snap_spin.value()),
            filter_micro_brushes=self.micro_cb.isChecked(),
            micro_brush_threshold_hu=float(self.micro_spin.value()),
            filter_degenerate_faces=self.degen_cb.isChecked(),
            snap_targets=snap_targets,
        )

    def set_busy(self, busy: bool, message: str = "") -> None:
        self.dry_run_btn.setEnabled(not busy)
        self.save_rules_btn.setEnabled(not busy)
        if message:
            self.summary_label.setText(message)

    def set_report(self, report: VmfSanitizerDryRunReport | None) -> None:
        self._last_report = report
        self.dry_run_btn.setEnabled(True)
        self.save_rules_btn.setEnabled(True)
        self.findings_table.setRowCount(0)
        if report is None:
            self._findings = ()
            self.summary_label.setText("No dry-run results.")
            return
        self._findings = report.findings
        self.summary_label.setText(report.format_summary())
        self.findings_table.setRowCount(len(report.findings))
        for row, f in enumerate(report.findings):
            rule_it = QTableWidgetItem(f.rule)
            col_hex = _SEVERITY_COLORS.get(f.severity, "#d0d7e2")
            rule_it.setForeground(QColor(col_hex))
            self.findings_table.setItem(row, 0, rule_it)
            self.findings_table.setItem(row, 1, QTableWidgetItem(f.target_id))
            self.findings_table.setItem(row, 2, QTableWidgetItem(f.summary))
            self.findings_table.setItem(row, 3, QTableWidgetItem(f.detail))

    def _on_save_clicked(self) -> None:
        cfg = self.build_config()
        snaps = self._last_report.computed_snap_targets if self._last_report is not None else None
        self.save_rules_requested.emit(cfg, snaps)

    def _on_finding_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._findings):
            pos = self._findings[row].position
            if pos is not None:
                self.focus_position_requested.emit(float(pos[0]), float(pos[1]), float(pos[2]))


__all__ = ["VmfSanitizerDialog"]
