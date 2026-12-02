"""Read-only presentation of the typed Phase-2 analysis result."""

from __future__ import annotations

from math import isfinite

from PySide6.QtWidgets import QFrame, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from core import LayoutAnalysisResult, WarningCode

from .inspector_ui import inspector_section


class AnalysisPanel(QFrame):
    """Render measurements and warnings without adding UI heuristics."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._summary_badge = QLabel("", self)
        self._summary_badge.setObjectName("hintLabel")
        sec, sec_layout = inspector_section(self, "LAYOUT ANALYSIS", self._summary_badge, divider=False)
        self._text = QPlainTextEdit(sec)
        self._text.setObjectName("inspectorReadout")
        self._text.setReadOnly(True)
        self._text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        sec_layout.addWidget(self._text, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(sec, 1)
        self.setMinimumHeight(150)

    @property
    def text(self) -> str:
        return self._text.toPlainText()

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
