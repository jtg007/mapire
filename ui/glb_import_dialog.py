"""Slim Studio Direct ``.glb`` Import Dialog (unit preset, 3-way collision choice & live diagnosis).

Runs 100% off-main-thread inspection via :class:`ui.glb_import_worker.GlbImportRunner`.
Zero ``source.*`` or ``tools.*`` imports (< 1,000 lines).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Slot
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.collision_validation import (
    DEFAULT_GLB_SCALE_PRESET,
    MAX_GLB_ASSET_ID_LEN,
    derive_glb_asset_id,
)
from core.mprefab import PLAYER_HEIGHT_HU, TANK_HEIGHT_HU

from .glb_import_worker import GlbImportRunner
from .mprefab_service import GlbInspectionReport, MprefabLibraryService

_SCALE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("52.49 HU/m — Source / Empires (Default)", "source_52"),
    ("48.00 HU/m — Grid 48", "grid48"),
    ("40.00 HU/m — Grid 40", "grid40"),
    ("39.37 HU/m — Exact Metric (1 HU = 1 in)", "metric"),
    ("64.00 HU/m — Grid 64", "grid64"),
    ("1.00 HU/unit — Already Hammer Units", "hu"),
)

_COLLISION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Auto (UCX_/COL_ Hulls or Auto-Convex)", "auto"),
    ("Explicit Convex Hulls (UCX_* / COL_*)", "explicit_hulls"),
    ("Auto-Convex Single Hull (Simple Props)", "auto_convex"),
    ("Not Solid (VIS / VMF Clip Architecture)", "nonsolid"),
)

_SURFACEPROP_OPTIONS: tuple[str, ...] = (
    "concrete",
    "metal",
    "wood",
    "rock",
    "brick",
    "dirt",
    "glass",
    "default",
)


@dataclass(frozen=True)
class GlbImportOptions:
    """User-confirmed options returned by :class:`GlbImportDialog`."""

    glb_path: Path
    asset_id: str
    scale_preset: str
    collision_mode: str
    surfaceprop: str


class GlbImportDialog(QDialog):
    """Calm Studio import dialog for Direct ``.glb`` assets with live off-thread collision audit."""

    def __init__(
        self,
        glb_path: str | Path,
        *,
        service: MprefabLibraryService | None = None,
        auto_inspect: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._glb_path = Path(glb_path).resolve()
        self._service = service or MprefabLibraryService()
        self._runner = GlbImportRunner(self._service, self)
        self._runner.inspect_completed.connect(self._on_inspect_completed)
        self._last_report: GlbInspectionReport | None = None
        self._closed = False

        self.setWindowTitle(f"Import 3D Model (.glb) — {self._glb_path.name}")
        self.setMinimumWidth(520)
        self._build_ui()
        if auto_inspect:
            self.trigger_inspect()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QLabel(f"<b>Source:</b> {self._glb_path.name}", self)
        header.setWordWrap(True)
        root.addWidget(header)

        form = QFormLayout()
        form.setSpacing(8)

        self.asset_id_edit = QLineEdit(derive_glb_asset_id(self._glb_path), self)
        self.asset_id_edit.setMaxLength(MAX_GLB_ASSET_ID_LEN)
        self.asset_id_edit.setToolTip(
            f"Lowercase ASCII asset ID (<= {MAX_GLB_ASSET_ID_LEN} chars to fit Source's 63-byte $modelname limit)."
        )
        form.addRow("Asset ID:", self.asset_id_edit)

        self.scale_combo = QComboBox(self)
        for label, key in _SCALE_OPTIONS:
            self.scale_combo.addItem(label, key)
        self.scale_combo.setCurrentIndex(0)
        self.scale_combo.currentIndexChanged.connect(lambda _i: self.trigger_inspect())
        form.addRow("Units / Scale:", self.scale_combo)

        self.collision_combo = QComboBox(self)
        for label, key in _COLLISION_OPTIONS:
            self.collision_combo.addItem(label, key)
        self.collision_combo.setCurrentIndex(0)
        self.collision_combo.currentIndexChanged.connect(lambda _i: self.trigger_inspect())
        form.addRow("Collision:", self.collision_combo)

        self.surfaceprop_combo = QComboBox(self)
        for sp in _SURFACEPROP_OPTIONS:
            self.surfaceprop_combo.addItem(sp, sp)
        form.addRow("Surfaceprop:", self.surfaceprop_combo)

        root.addLayout(form)

        # Live audit diagnosis frame
        diag_frame = QFrame(self)
        diag_frame.setFrameShape(QFrame.Shape.StyledPanel)
        dl = QVBoxLayout(diag_frame)
        dl.setContentsMargins(10, 10, 10, 10)
        dl.setSpacing(6)

        self.metrics_label = QLabel("Auditing .glb geometry and collision hulls…", diag_frame)
        self.metrics_label.setWordWrap(True)
        dl.addWidget(self.metrics_label)

        self.collision_diag_label = QLabel("", diag_frame)
        self.collision_diag_label.setWordWrap(True)
        dl.addWidget(self.collision_diag_label)
        root.addWidget(diag_frame)

        # Action row
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.reject)
        self.import_button = QPushButton("Import && Bake .mprefab", self)
        self.import_button.setObjectName("toolOptionPrimary")
        self.import_button.setEnabled(False)
        self.import_button.clicked.connect(self.accept)
        btn_row.addWidget(self.cancel_button)
        btn_row.addWidget(self.import_button)
        root.addLayout(btn_row)

    def selected_options(self) -> GlbImportOptions:
        raw_id = self.asset_id_edit.text().strip() or self._glb_path.stem
        return GlbImportOptions(
            glb_path=self._glb_path,
            asset_id=derive_glb_asset_id(raw_id),
            scale_preset=str(self.scale_combo.currentData() or DEFAULT_GLB_SCALE_PRESET),
            collision_mode=str(self.collision_combo.currentData() or "auto"),
            surfaceprop=str(self.surfaceprop_combo.currentData() or "concrete"),
        )

    @property
    def last_report(self) -> GlbInspectionReport | None:
        return self._last_report

    def trigger_inspect(self) -> None:
        if self._closed:
            return
        self.import_button.setEnabled(False)
        self.metrics_label.setText("Auditing .glb geometry and collision hulls…")
        self.collision_diag_label.setText("")
        opts = self.selected_options()
        self._runner.start_inspect(
            self._glb_path,
            asset_id=opts.asset_id,
            scale_preset=opts.scale_preset,
            collision_mode=opts.collision_mode,
        )

    @Slot(object, str)
    def _on_inspect_completed(self, report: Any, err: str) -> None:
        if self._closed:
            return
        if err or report is None:
            self._last_report = None
            self.metrics_label.setText("Failed to read .glb model.")
            self.collision_diag_label.setStyleSheet("color: #f87171;")
            self.collision_diag_label.setText(err or "Unknown .glb parse error.")
            self.import_button.setEnabled(False)
            return

        self._last_report = report
        sx, sy, sz = report.size_hu
        soldiers = sz / PLAYER_HEIGHT_HU
        tanks = sz / TANK_HEIGHT_HU
        self.metrics_label.setText(
            f"Size: {sx:.0f} × {sy:.0f} × {sz:.0f} HU ({soldiers:.1f}× Soldier H · {tanks:.1f}× Tank H)\n"
            f"Geometry: {report.triangle_count:,} tris · {len(report.material_names)} material(s) · "
            f"UCX/COL nodes: {len(report.explicit_hull_names)} · VIS: {report.vis_blocker_count} · Zones: {report.zone_count}"
        )

        if not report.collision_ok:
            self.collision_diag_label.setStyleSheet("color: #f87171;")
            self.collision_diag_label.setText(
                f"Collision Rejected [{report.collision_error_code}]: {report.collision_error_message}"
            )
            self.import_button.setEnabled(False)
            return

        assert report.collision is not None
        if report.collision.warnings:
            self.collision_diag_label.setStyleSheet("color: #fbbf24;")
            w_text = "\n".join(f"Warning: {w.reason}" for w in report.collision.warnings)
            self.collision_diag_label.setText(w_text)
        else:
            self.collision_diag_label.setStyleSheet("color: #4ade80;")
            self.collision_diag_label.setText(
                f"Collision OK: {report.collision.resolved_mode} ({report.collision.solid_count} solid(s))."
            )
        self.import_button.setEnabled(True)

    def wait_for_workers(self, timeout_ms: int = 5000) -> None:
        self._runner.wait_for_idle(timeout_ms)

    def shutdown(self) -> None:
        self._closed = True
        self._runner.shutdown()

    def done(self, result: int) -> None:  # noqa: N802 - Qt API name
        self.shutdown()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.shutdown()
        super().closeEvent(event)


__all__ = ["GlbImportDialog", "GlbImportOptions"]
