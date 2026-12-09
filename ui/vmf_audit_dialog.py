"""Pre-Compile Limit Auditor & 1-Click Prop Optimizer dialog for VMF scenes (VMF 2b).

Zero ``source.*`` or ``tools.*`` imports: displays pure :class:`core.scene.VmfAuditReport`
results delivered from background worker threads and emits action signals for 1-click fixes
and entity/position camera focus.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.scene import VmfAuditIssue, VmfAuditReport

_SEVERITY_COLORS: dict[str, str] = {
    "error": "#f06a6a",
    "warning": "#e6b450",
    "info": "#7db7f0",
    "ok": "#74cc82",
}


class VmfAuditDialog(QDialog):
    """Non-destructive Pre-Compile Limit Auditor & 1-Click Prop Optimizer dialog."""

    refresh_requested = Signal()
    optimize_props_requested = Signal(object)       # PropOptimizationPlan
    fix_farz_requested = Signal()
    sync_sky_camera_fog_requested = Signal()
    fix_rockcliff_skin_requested = Signal(object)   # tuple[str, ...]
    focus_object_requested = Signal(str)            # object_id
    focus_position_requested = Signal(float, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VMF Pre-Compile Limit Audit & Prop Optimizer")
        self.resize(740, 560)
        self._report: VmfAuditReport | None = None
        self._filtered_issues: list[VmfAuditIssue] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # 1) Headline summary
        self.headline_label = QLabel("Running VMF Pre-Compile Audit…", self)
        self.headline_label.setWordWrap(True)
        self.headline_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        root.addWidget(self.headline_label)

        # 2) Budget meters grid
        meters_frame = QFrame(self)
        meters_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self._meters_grid = QGridLayout(meters_frame)
        self._meters_grid.setContentsMargins(8, 8, 8, 8)
        self._meters_grid.setHorizontalSpacing(10)
        self._meters_grid.setVerticalSpacing(6)
        self._meter_rows: dict[str, tuple[QLabel, QProgressBar, QLabel]] = {}
        for row_idx, (key, label) in enumerate(
            (
                ("brushes", "Brushes"),
                ("brush_sides", "Brush Sides"),
                ("displacements", "Displacements"),
                ("prop_static", "prop_static"),
                ("edicts", "Runtime Edicts (est.)"),
            )
        ):
            name_lbl = QLabel(label, meters_frame)
            bar = QProgressBar(meters_frame)
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedHeight(12)
            val_lbl = QLabel("—", meters_frame)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._meters_grid.addWidget(name_lbl, row_idx, 0)
            self._meters_grid.addWidget(bar, row_idx, 1)
            self._meters_grid.addWidget(val_lbl, row_idx, 2)
            self._meter_rows[key] = (name_lbl, bar, val_lbl)
        self._meters_grid.setColumnStretch(1, 1)
        root.addWidget(meters_frame)

        # 3) Filter bar + Issues list
        flt_row = QHBoxLayout()
        flt_row.setContentsMargins(0, 0, 0, 0)
        flt_row.setSpacing(8)
        self.issues_header_label = QLabel("Checks & Diagnostics", self)
        self.only_problems_cb = QCheckBox("Errors & Warnings only", self)
        self.only_problems_cb.toggled.connect(self._rebuild_issue_list)
        flt_row.addWidget(self.issues_header_label)
        flt_row.addStretch(1)
        flt_row.addWidget(self.only_problems_cb)
        root.addLayout(flt_row)

        self.issues_list = QListWidget(self)
        self.issues_list.setWordWrap(True)
        self.issues_list.currentRowChanged.connect(self._on_issue_selected)
        self.issues_list.itemDoubleClicked.connect(self._on_issue_double_clicked)
        root.addWidget(self.issues_list, 1)

        self.detail_label = QLabel("Select an audit finding to inspect details or jump to its entity.", self)
        self.detail_label.setObjectName("hintLabel")
        self.detail_label.setWordWrap(True)
        root.addWidget(self.detail_label)

        # 4) 1-Click Fix & Optimizer Bar
        fix_row = QHBoxLayout()
        fix_row.setContentsMargins(0, 0, 0, 0)
        fix_row.setSpacing(6)
        self.optimize_props_btn = QPushButton("1-Click Optimize Props (Fade + Foliage)", self)
        self.optimize_props_btn.setObjectName("primaryButton")
        self.optimize_props_btn.setToolTip(
            "Assign bounding-box fademindist/fademaxdist and foliage disableselfshadowing/ignorenormals "
            "as non-destructive overlay overrides (1 Undo)."
        )
        self.optimize_props_btn.clicked.connect(self._emit_optimize_props)

        self.fix_farz_btn = QPushButton("Fix farz (≥ 49152)", self)
        self.fix_farz_btn.clicked.connect(self.fix_farz_requested.emit)

        self.sync_sky_btn = QPushButton("Sync sky_camera Fog", self)
        self.sync_sky_btn.clicked.connect(self.sync_sky_camera_fog_requested.emit)

        self.fix_rockcliff_btn = QPushButton("Fix rockcliff Skin 0", self)
        self.fix_rockcliff_btn.clicked.connect(self._emit_fix_rockcliff)

        fix_row.addWidget(self.optimize_props_btn, 1)
        fix_row.addWidget(self.fix_farz_btn)
        fix_row.addWidget(self.sync_sky_btn)
        fix_row.addWidget(self.fix_rockcliff_btn)
        root.addLayout(fix_row)

        # 5) Bottom navigation & close row
        bot_row = QHBoxLayout()
        bot_row.setContentsMargins(0, 0, 0, 0)
        bot_row.setSpacing(6)
        self.jump_btn = QPushButton("Jump to Entity", self)
        self.jump_btn.setEnabled(False)
        self.jump_btn.clicked.connect(self._emit_jump_selected)
        self.refresh_btn = QPushButton("Re-run Audit", self)
        self.refresh_btn.clicked.connect(self.refresh_requested.emit)
        self.close_btn = QPushButton("Close", self)
        self.close_btn.clicked.connect(self.accept)
        bot_row.addWidget(self.jump_btn)
        bot_row.addStretch(1)
        bot_row.addWidget(self.refresh_btn)
        bot_row.addWidget(self.close_btn)
        root.addLayout(bot_row)

        self.set_loading(True)

    @property
    def report(self) -> VmfAuditReport | None:
        return self._report

    def set_loading(self, loading: bool, message: str = "Auditing VMF limits & assets off main thread…") -> None:
        if loading:
            self.headline_label.setText(message)
            self.issues_list.clear()
            self.detail_label.setText("Inspecting brushes, sides, displacements, edicts, .mdl bounds & .vmt assets…")
        for btn in (
            self.optimize_props_btn,
            self.fix_farz_btn,
            self.sync_sky_btn,
            self.fix_rockcliff_btn,
            self.jump_btn,
            self.refresh_btn,
        ):
            btn.setEnabled(not loading and self._report is not None)
        if not loading:
            self.refresh_btn.setEnabled(True)

    def set_report(self, report: VmfAuditReport) -> None:
        self._report = report
        self.set_loading(False)

        status_txt = "PASS" if report.ok else f"{report.error_count} ERROR(S)"
        status_col = _SEVERITY_COLORS["ok" if report.ok else "error"]
        self.headline_label.setText(
            f"<span style='color:{status_col};'>{status_txt}</span> · "
            f"{report.scene_name} · {report.warning_count} warning(s) · "
            f"Power-4 disps: {report.power4_displacement_count} · "
            f"Missing: {len(report.missing_models)} .mdl / {len(report.missing_materials)} .vmt"
        )

        for meter in report.meters:
            row = self._meter_rows.get(meter.key)
            if row is None:
                continue
            _name_lbl, bar, val_lbl = row
            pct_int = max(0, min(100, int(round(meter.pct))))
            bar.setValue(pct_int)
            col = _SEVERITY_COLORS.get(meter.severity, "#7db7f0")
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {col}; border-radius: 3px; }}")
            extra = f" ({meter.detail})" if meter.detail else ""
            val_lbl.setText(f"{meter.used:,} / {meter.limit:,} ({meter.pct:.1f}%){extra}")

        plan = report.optimization_plan
        self.optimize_props_btn.setText(
            f"1-Click Optimize Props ({plan.patch_count}: {plan.fade_updated_count} fade, {plan.foliage_flagged_count} foliage)"
            if plan.patch_count > 0
            else "Props Already Optimized (0)"
        )
        self.optimize_props_btn.setEnabled(plan.patch_count > 0)

        fix_actions = {iss.fix_action for iss in report.issues if iss.fix_action}
        self.fix_farz_btn.setEnabled("fix_farz" in fix_actions)
        self.sync_sky_btn.setEnabled("sync_sky_camera_fog" in fix_actions)
        self.fix_rockcliff_btn.setText(
            f"Fix rockcliff Skin 0 ({len(report.rockcliff_skin0_ids)})"
            if report.rockcliff_skin0_ids
            else "Fix rockcliff Skin 0"
        )
        self.fix_rockcliff_btn.setEnabled(bool(report.rockcliff_skin0_ids))

        self._rebuild_issue_list()

    def _rebuild_issue_list(self) -> None:
        self.issues_list.clear()
        self._filtered_issues = []
        if self._report is None:
            self.jump_btn.setEnabled(False)
            return

        only_prob = self.only_problems_cb.isChecked()
        for issue in self._report.issues:
            if only_prob and issue.severity not in ("error", "warning"):
                continue
            self._filtered_issues.append(issue)
            tag = issue.severity.upper()
            item = QListWidgetItem(f"[{tag}] [{issue.category}] {issue.title}")
            item.setForeground(QColor(_SEVERITY_COLORS.get(issue.severity, "#d0d6e0")))
            self.issues_list.addItem(item)

        if not self._filtered_issues:
            ok_item = QListWidgetItem("[OK] No blocking issues or warnings detected for this VMF.")
            ok_item.setForeground(QColor(_SEVERITY_COLORS["ok"]))
            self.issues_list.addItem(ok_item)
            self.detail_label.setText("All Source/Empires budget and Hard-Rule checks passed.")
            self.jump_btn.setEnabled(False)
            return

        self.issues_list.setCurrentRow(0)

    def _selected_issue(self) -> VmfAuditIssue | None:
        row = self.issues_list.currentRow()
        if 0 <= row < len(self._filtered_issues):
            return self._filtered_issues[row]
        return None

    def _on_issue_selected(self, _row: int) -> None:
        issue = self._selected_issue()
        if issue is None:
            self.jump_btn.setEnabled(False)
            return
        self.detail_label.setText(issue.message)
        self.jump_btn.setEnabled(bool(issue.object_ids or issue.position is not None))

    def _on_issue_double_clicked(self, _item: QListWidgetItem) -> None:
        self._emit_jump_selected()

    def _emit_jump_selected(self) -> None:
        issue = self._selected_issue()
        if issue is None:
            return
        if issue.object_ids:
            self.focus_object_requested.emit(issue.object_ids[0])
        elif issue.position is not None:
            px, py, pz = issue.position
            self.focus_position_requested.emit(float(px), float(py), float(pz))

    def _emit_optimize_props(self) -> None:
        if self._report is not None and self._report.optimization_plan.patch_count > 0:
            self.optimize_props_requested.emit(self._report.optimization_plan)

    def _emit_fix_rockcliff(self) -> None:
        if self._report is not None and self._report.rockcliff_skin0_ids:
            self.fix_rockcliff_skin_requested.emit(self._report.rockcliff_skin0_ids)


__all__ = ["VmfAuditDialog"]
