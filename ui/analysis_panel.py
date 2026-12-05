"""Read-only presentation of typed layout and rush-timing analysis results."""

from __future__ import annotations

from math import isfinite

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core import (
    LayoutAnalysisResult,
    RushTimingResult,
    RushUnitClass,
    RushUnitTiming,
    WarningCode,
)
from core.analysis.rush_timing import RUSH_UNIT_PROFILES

from .inspector_ui import inspector_section

_GRADE_COLORS: dict[str, str] = {
    "Balanced": "#5ec285",
    "Minor Bias": "#d9a24c",
    "Imbalanced": "#e05a61",
    "Incomplete": "#8e99a8",
}

_ROLE_LABELS: dict[str, str] = {
    "contested": "Mid",
    "be_natural": "BE",
    "nf_natural": "NF",
    "assault": "Rush",
    "unreachable": "Off",
}


class AnalysisPanel(QFrame):
    """Render layout measurements, BE vs. NF rush-timing table, and balance warnings."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._summary_badge = QLabel("", self)
        self._summary_badge.setObjectName("hintLabel")
        sec, sec_layout = inspector_section(self, "LAYOUT ANALYSIS", self._summary_badge, divider=True)
        self._text = QPlainTextEdit(sec)
        self._text.setObjectName("inspectorReadout")
        self._text.setReadOnly(True)
        self._text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._text.setMinimumHeight(140)
        sec_layout.addWidget(self._text, 1)

        self._rush_badge = QLabel("—", self)
        self._rush_badge.setObjectName("hintLabel")
        rush_sec, rush_layout = inspector_section(self, "RUSH TIMING & BALANCE", self._rush_badge, divider=False)
        self._rush_meta_label = QLabel("BE vs. NF arrival times (Jeep / Heavy Tank / Infantry)", rush_sec)
        self._rush_meta_label.setObjectName("hintLabel")
        self._rush_meta_label.setWordWrap(True)
        rush_layout.addWidget(self._rush_meta_label)

        self._rush_table = QTableWidget(0, 5, rush_sec)
        self._rush_table.setHorizontalHeaderLabels(["Target", "Role", "Jeep (s)", "Heavy (s)", "Inf (s)"])
        self._rush_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._rush_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._rush_table.setAlternatingRowColors(True)
        self._rush_table.verticalHeader().setVisible(False)
        hdr = self._rush_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        for col in range(2, 5):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        self._rush_table.setMinimumHeight(140)
        rush_layout.addWidget(self._rush_table, 1)

        self._rush_warnings = QPlainTextEdit(rush_sec)
        self._rush_warnings.setObjectName("inspectorReadout")
        self._rush_warnings.setReadOnly(True)
        self._rush_warnings.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._rush_warnings.setMinimumHeight(80)
        self._rush_warnings.setMaximumHeight(150)
        rush_layout.addWidget(self._rush_warnings, 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(sec, 1)
        layout.addWidget(rush_sec, 1)
        self.setMinimumHeight(340)
        self._rush_result: RushTimingResult | None = None

    @property
    def text(self) -> str:
        return self._text.toPlainText()

    @property
    def rush_timing_result(self) -> RushTimingResult | None:
        return self._rush_result

    @property
    def rush_warnings_text(self) -> str:
        return self._rush_warnings.toPlainText()

    @property
    def rush_table(self) -> QTableWidget:
        return self._rush_table

    def set_result(self, result: LayoutAnalysisResult) -> None:
        lines = [
            "Layout Analysis",
            f"BE ↔ NF: {'Connected' if result.connectivity.base_connectivity else 'Disconnected'}",
            f"Route redundancy: {result.route_redundancy.edge_disjoint_paths_be_nf}",
            "",
            "Resources:",
        ]
        if result.resources:
            for resource in result.resources:
                lines.append(
                    "- "
                    f"{resource.resource_id}: "
                    f"BE distance {self._distance(resource.be_distance_hu)} HU; "
                    f"NF distance {self._distance(resource.nf_distance_hu)} HU; "
                    f"delta {self._distance(resource.absolute_delta_hu)} HU; "
                    f"reachable BE={'yes' if resource.be_reachable else 'no'}, "
                    f"NF={'yes' if resource.nf_reachable else 'no'}"
                )
        else:
            lines.append("- none")

        lines.extend(["", "Warnings:"])
        if result.warnings:
            lines.extend(f"- {self._warning_text(warning.code, warning.subject_id)}" for warning in result.warnings)
        else:
            lines.append("- none")

        if result.route_distances:
            lines.extend(["", "Route distances:"])
            lines.extend(
                f"- {distance.route_id}: {self._distance(distance.distance_hu)} HU"
                for distance in result.route_distances
            )
        connected = result.connectivity.base_connectivity
        self._summary_badge.setText("Connected" if connected else "Disconnected")
        self._summary_badge.setStyleSheet("color: #5ec285;" if connected else "color: #d9a24c;")
        self._text.setPlainText("\n".join(lines))

    def set_rush_timing(self, result: RushTimingResult | None) -> None:
        self._rush_result = result
        if result is None:
            self._rush_badge.setText("—")
            self._rush_badge.setStyleSheet("color: #8e99a8;")
            self._rush_meta_label.setText("No rush-timing data available.")
            self._rush_table.setRowCount(0)
            self._rush_warnings.setPlainText("")
            return

        color = _GRADE_COLORS.get(result.balance_grade, "#8e99a8")
        mode_tag = "3D Terrain" if result.terrain_aware else "2D Layout"
        self._rush_badge.setText(f"{result.balance_grade} · {mode_tag}")
        self._rush_badge.setStyleSheet(f"color: {color};")
        self._rush_meta_label.setText(
            f"BE/NF arrival times in seconds (hover for Δ & slope) · Max contested Δ: {result.max_contested_delta_s:.1f}s"
        )

        rows: list[tuple[str, str, str, tuple[RushUnitTiming, ...]]] = [
            (target.label, target.role, _ROLE_LABELS.get(target.role, target.role), target.timings)
            for target in result.targets
        ]
        if result.base_to_base:
            rows.append(("BE ↔ NF Base", "assault", _ROLE_LABELS["assault"], result.base_to_base))

        self._rush_table.setRowCount(len(rows))
        for row_idx, (label, raw_role, role_label, timings) in enumerate(rows):
            by_unit = {item.unit: item for item in timings}
            name_item = QTableWidgetItem(label)
            name_item.setToolTip(label)
            role_item = QTableWidgetItem(role_label)
            role_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._rush_table.setItem(row_idx, 0, name_item)
            self._rush_table.setItem(row_idx, 1, role_item)
            for col_idx, unit in enumerate((RushUnitClass.JEEP, RushUnitClass.HEAVY_TANK, RushUnitClass.INFANTRY), start=2):
                item_timing = by_unit.get(unit)
                cell_text, cell_tip, cell_color = self._format_timing_cell(item_timing, raw_role)
                cell = QTableWidgetItem(cell_text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if cell_tip:
                    cell.setToolTip(cell_tip)
                if cell_color is not None:
                    cell.setForeground(cell_color)
                self._rush_table.setItem(row_idx, col_idx, cell)

        if result.warnings:
            warn_lines = ["Rush-Timing Balance Alerts:"]
            for warning in result.warnings:
                prefix = "[!]" if warning.severity == "error" else "[-]"
                warn_lines.append(f"{prefix} {warning.message}")
            self._rush_warnings.setPlainText("\n".join(warn_lines))
        else:
            self._rush_warnings.setPlainText("Rush-Timing Balance Alerts:\n- None (BE and NF arrival timings are balanced).")

    @staticmethod
    def _format_timing_cell(timing: RushUnitTiming | None, role: str = "contested") -> tuple[str, str, QColor | None]:
        if timing is None:
            return "—", "", None
        be_s = f"{timing.be_time_s:.1f}" if timing.be_time_s is not None else "×"
        nf_s = f"{timing.nf_time_s:.1f}" if timing.nf_time_s is not None else "×"
        text = f"{be_s} / {nf_s}"
        delta_line = (
            f"Delta (BE − NF): {timing.delta_s:+.2f}s ({timing.advantage})"
            if timing.delta_s is not None
            else f"Advantage: {timing.advantage}"
        )
        tip_parts = [
            f"BE: {be_s}s" + (f" ({timing.be_distance_hu:.0f} HU, max {timing.be_max_slope_deg:.0f}°)" if timing.be_distance_hu is not None and timing.be_max_slope_deg is not None else ""),
            f"NF: {nf_s}s" + (f" ({timing.nf_distance_hu:.0f} HU, max {timing.nf_max_slope_deg:.0f}°)" if timing.nf_distance_hu is not None and timing.nf_max_slope_deg is not None else ""),
            delta_line,
        ]
        color: QColor | None = None
        if timing.advantage == "unreachable" or (timing.be_time_s is None) != (timing.nf_time_s is None):
            color = QColor("#e05a61")
        elif role in ("contested", "assault"):
            prof = RUSH_UNIT_PROFILES[timing.unit]
            abs_d = timing.abs_delta_s or 0.0
            rel_d = timing.relative_delta or 0.0
            if abs_d > prof.contested_error_delta_s and rel_d > 0.12:
                color = QColor("#e05a61")
            elif abs_d > prof.contested_warn_delta_s and rel_d > 0.08:
                color = QColor("#d9a24c")
            else:
                color = QColor("#5ec285")
        return text, "\n".join(tip_parts), color

    @staticmethod
    def _distance(value: float | None) -> str:
        if value is None or not isfinite(value):
            return "unreachable"
        return f"{value:.1f}"

    @staticmethod
    def _warning_text(code: WarningCode, subject_id: str | None) -> str:
        subject = f" ({subject_id})" if subject_id else ""
        return {
            WarningCode.BASES_DISCONNECTED: "BE and NF are disconnected",
            WarningCode.RESOURCE_UNREACHABLE: "resource is unreachable",
            WarningCode.RESOURCE_ONE_SIDED: "resource is reachable from only one base",
            WarningCode.ISOLATED_ROUTE_COMPONENT: "route is in an isolated component",
            WarningCode.SINGLE_ROUTE_DEPENDENCY: "BE ↔ NF has redundancy 1",
        }[code] + subject
