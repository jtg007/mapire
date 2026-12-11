"""VMF Check Studio Tab widget: Empires Balance, Pre-Compile Audit, Sanitizer, Rebase & Warnings.

Extracted from ``ui/vmf_inspector_panel.py`` in Etappe 0 with zero ``source.*`` or ``tools.*``
imports and zero behavioral change.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.analysis import SceneAnalysisReport
from core.scene import VmfBspRescueReport, VmfOverlaySceneBackend

from .collapsible_drawer import CollapsibleAdvancedSection
from .inspector_ui import inspector_section
from .vmf_empires_panel import VmfEmpiresPanel


class VmfCheckTabWidget(QWidget):
    """Tab 3 (Check) widget for Empires balance, Source Engine audit, sanitizer, rebase, and warnings."""

    audit_vmf_requested = Signal()
    sanitizer_requested = Signal()
    rebase_requested = Signal()
    bsp_rescue_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1-Click BSP-Rescue & Empires Hard-Rule Banner (Etappe 3)
        self.bsp_rescue_banner = QFrame(self)
        self.bsp_rescue_banner.setObjectName("vmfBspRescueBanner")
        self.bsp_rescue_banner.setStyleSheet(
            "QFrame#vmfBspRescueBanner {"
            " background: #3b2d14; border: 1px solid #d99b26; border-radius: 6px; margin: 6px 10px 2px 10px;"
            "}"
        )
        br_lay = QHBoxLayout(self.bsp_rescue_banner)
        br_lay.setContentsMargins(10, 6, 10, 6)
        br_lay.setSpacing(8)
        self.bsp_rescue_label = QLabel("", self.bsp_rescue_banner)
        self.bsp_rescue_label.setWordWrap(True)
        self.bsp_rescue_label.setStyleSheet("color: #ffe3a3; font-weight: 600;")
        self.bsp_rescue_btn = QPushButton("1-Click Empires-Repair", self.bsp_rescue_banner)
        self.bsp_rescue_btn.setObjectName("vmfBspRescueButton")
        self.bsp_rescue_btn.setToolTip(
            "Apply Power-4→Power-3, banned-prop swap, rockcliff skin fix, farz >= 49152, "
            "1:1 sky_camera fog, and +8 HU spawn Auto-Unstick in 1 atomic Undo step."
        )
        self.bsp_rescue_btn.clicked.connect(self.bsp_rescue_requested.emit)
        br_lay.addWidget(self.bsp_rescue_label, 1)
        br_lay.addWidget(self.bsp_rescue_btn, 0)
        self.bsp_rescue_banner.setVisible(False)
        root.addWidget(self.bsp_rescue_banner)

        # Prominent Rebase Warning Banner (visible on SHA-256 mismatch or Hammer ID conflicts)
        self.rebase_banner = QFrame(self)
        self.rebase_banner.setObjectName("vmfRebaseBanner")
        self.rebase_banner.setStyleSheet(
            "QFrame#vmfRebaseBanner {"
            " background: #3d3118; border: 1px solid #c9982c; border-radius: 6px; margin: 6px 10px 2px 10px;"
            "}"
        )
        rb_lay = QHBoxLayout(self.rebase_banner)
        rb_lay.setContentsMargins(10, 6, 10, 6)
        rb_lay.setSpacing(8)
        self.rebase_banner_label = QLabel("", self.rebase_banner)
        self.rebase_banner_label.setWordWrap(True)
        self.rebase_banner_label.setStyleSheet("color: #f4d68c; font-weight: 600;")
        self.rebase_banner_btn = QPushButton("Smart Rebase…", self.rebase_banner)
        self.rebase_banner_btn.clicked.connect(self.rebase_requested.emit)
        rb_lay.addWidget(self.rebase_banner_label, 1)
        rb_lay.addWidget(self.rebase_banner_btn, 0)
        self.rebase_banner.setVisible(False)
        root.addWidget(self.rebase_banner)

        # Empires Balance Audit & Mirror Symmetry + Source Engine Audit Tools
        emp_hint = QLabel("32v32 · Mirror · Pre-Compile", self)
        emp_hint.setObjectName("hintLabel")
        emp_box, emp_layout = inspector_section(self, "BALANCE & PRE-COMPILE CHECKS", emp_hint)
        self.empires_panel = VmfEmpiresPanel(emp_box, split_sections=True)
        emp_layout.addWidget(self.empires_panel)

        wf_row = QHBoxLayout()
        wf_row.setContentsMargins(0, 4, 0, 0)
        wf_row.setSpacing(6)
        self.audit_btn = QPushButton("Pre-Compile Audit…", emp_box)
        self.audit_btn.setToolTip(
            "Check brushes, sides, displacements, Power-4, edicts (/2048), missing assets, farz/sky_camera rules, and 1-Click Prop Optimizer."
        )
        self.audit_btn.clicked.connect(self.audit_vmf_requested.emit)
        self.sanitizer_btn = QPushButton("Sanitizer…", emp_box)
        self.sanitizer_btn.setToolTip(
            "Non-destructive BSPSource Decompile Sanitizer (Power-4→Power-3, banned props, micro-brushes)."
        )
        self.sanitizer_btn.clicked.connect(self.sanitizer_requested.emit)
        self.rebase_btn = QPushButton("Rebase…", emp_box)
        self.rebase_btn.setToolTip(
            "Hammer++ Smart Rebase: auto-match orphaned Hammer IDs after VMF_SHA256_MISMATCH."
        )
        self.rebase_btn.clicked.connect(self.rebase_requested.emit)
        wf_row.addWidget(self.audit_btn, 1)
        wf_row.addWidget(self.sanitizer_btn, 1)
        wf_row.addWidget(self.rebase_btn, 1)
        emp_layout.addLayout(wf_row)
        root.addWidget(emp_box)

        # Measured Scene Analysis + Load Warnings (Progressive-Disclosure Drawer)
        self.analysis_drawer = CollapsibleAdvancedSection(
            "Scene Analysis && Load Warnings",
            self,
            settings=settings,
            settings_key="studio/adv_vmf_scene_analysis",
            default_expanded=False,
        )
        an_box = self.analysis_drawer.body_widget
        an_layout = self.analysis_drawer.content_layout
        self.analysis_label = QLabel("—", an_box)
        self.analysis_label.setObjectName("hintLabel")
        self.analysis_label.setWordWrap(True)
        an_layout.addWidget(self.analysis_label)

        warn_hdr = QLabel("<b>Conflicts & Load Warnings</b>", an_box)
        an_layout.addWidget(warn_hdr)
        self.warnings_list = QListWidget(an_box)
        self.warnings_list.setMaximumHeight(160)
        self.warnings_list.setWordWrap(True)
        self.warnings_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        an_layout.addWidget(self.warnings_list)
        root.addWidget(self.analysis_drawer)
        root.addStretch(1)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def set_expert_mode(self, expert: bool) -> None:
        self.analysis_drawer.set_expanded(bool(expert), persist=False, emit=False)

    def set_bsp_rescue_report(self, report: VmfBspRescueReport | None) -> None:
        if report is None or not report.needs_repair:
            self.bsp_rescue_label.setText("")
            self.bsp_rescue_banner.setToolTip("")
            self.bsp_rescue_banner.setVisible(False)
            return
        self.bsp_rescue_label.setText(report.format_banner_summary())
        tip = report.format_tooltip()
        self.bsp_rescue_banner.setToolTip(tip)
        self.bsp_rescue_btn.setToolTip(tip)
        self.bsp_rescue_banner.setVisible(True)

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        report: SceneAnalysisReport | None,
    ) -> None:
        if backend is None:
            self.analysis_label.setText("—")
            self.warnings_list.clear()
            self.analysis_drawer.set_modified(False)
            self.bsp_rescue_banner.setVisible(False)
            self.rebase_banner.setVisible(False)
            self.audit_btn.setEnabled(False)
            self.sanitizer_btn.setEnabled(False)
            self.rebase_btn.setEnabled(False)
            self.rebase_btn.setText("Rebase…")
            return

        self.audit_btn.setEnabled(True)
        self.sanitizer_btn.setEnabled(True)
        self.rebase_btn.setEnabled(True)
        rec = backend.reconciliation
        needs_rebase = bool(rec.conflicts or not rec.sha256_matches)
        self.rebase_btn.setText(f"Rebase ({len(rec.conflicts)}!)…" if needs_rebase else "Rebase…")
        if needs_rebase:
            reason = (
                f"{len(rec.conflicts)} Hammer ID conflict(s)"
                if rec.conflicts
                else "Base VMF changed outside Mapire (SHA-256 mismatch)"
            )
            self.rebase_banner_label.setText(f"Overlay needs rebase: {reason}")
            self.rebase_banner.setVisible(True)
        else:
            self.rebase_banner.setVisible(False)

        if report is not None:
            c = report.corridors
            ba = report.build_areas
            sl = report.sightlines
            p90 = dict(report.slope.percentile_slope_degrees).get(90.0, 0.0)
            bases_txt = ", ".join(f"{area.label}: {area.side_hu:.0f} HU" for area in ba.bases) or "none"
            fair_txt = f"{ba.base_fairness:.2f}" if ba.base_fairness is not None else "n/a"
            self.analysis_label.setText(
                f"Relief: {report.relief.min_height_hu:.0f}..{report.relief.max_height_hu:.0f} HU "
                f"(Δ {report.relief.elevation_range_hu:.0f} HU)<br>"
                f"Slope: mean {report.slope.mean_slope_degrees:.1f}° · p90 {p90:.1f}° · max {report.slope.max_slope_degrees:.1f}°<br>"
                f"Corridors (≤{c.max_slope_degrees:.0f}°): {c.traversable_fraction * 100:.1f}% walkable · "
                f"bases connected: {c.bases_connected}<br>"
                f"Build areas (≤{ba.max_slope_degrees:.0f}°, {report.comm_restrict_cell_count} emp_comm_restrict excluded): "
                f"{bases_txt} (fairness {fair_txt})<br>"
                f"Sightlines (3D BVH): {len(sl.observers)} observers · max clear {sl.max_clear_distance_hu:.0f} HU"
            )
        else:
            self.analysis_label.setText("Analysis unavailable.")

        self.warnings_list.clear()
        warns = backend.load_warnings()
        conflicts = backend.conflicts
        if not warns and not conflicts:
            self.warnings_list.addItem(QListWidgetItem("[ok] No conflicts or load warnings."))
            self.analysis_drawer.set_modified(False)
        else:
            for c_item in conflicts:
                self.warnings_list.addItem(
                    QListWidgetItem(f"[CONFLICT] #{c_item.hammer_id} ({c_item.op}): {c_item.reason}")
                )
            for w in warns:
                self.warnings_list.addItem(QListWidgetItem(f"[{w.severity.upper()}] {w.code}: {w.message}"))
            self.analysis_drawer.set_modified(
                True,
                tooltip=f"{len(conflicts)} conflict(s), {len(warns)} load warning(s)",
            )


__all__ = ["VmfCheckTabWidget"]
