"""VMF Check Studio Tab widget: Health Hero Card, BSP Rescue, Rebase, Balance Audit & Warnings.

Strictly free of ``source.*`` or ``tools.*`` imports.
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
from .studio_controls import SelectionContextBanner, studio_hero_card
from .studio_guardians_card import StudioGuardiansCard
from .vmf_empires_panel import VmfEmpiresPanel


class VmfCheckTabWidget(QWidget):
    """Tab 3 (Check) widget with Health Hero Card, balance audit, sanitizer, rebase, and collapsible warnings."""

    inspect_selection_requested = Signal()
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
        self._has_scene = False
        self._rescue_count = 0
        self._conflict_count = 0
        self._warning_count = 0
        self._needs_rebase = False

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 10)
        root.setSpacing(8)

        self.selection_banner = SelectionContextBanner(self)
        self.selection_banner.inspect_requested.connect(self.inspect_selection_requested.emit)
        root.addWidget(self.selection_banner, 0)

        # ---- Top Health Hero Card (traffic-light summary + 1-Click CTA)
        self.health_badge = QLabel("No Scene", self)
        self.health_badge.setObjectName("drawerStatusBadge")
        self.health_hero_card, hero_lay, self.health_title_label, self.health_subtitle_label = studio_hero_card(
            self,
            "Scene Health",
            subtitle="Open a VMF or BSP scene to inspect Empires balance, limits & warnings.",
            tone="neutral",
            right_widget=self.health_badge,
        )
        self.health_cta_btn = QPushButton("Run Pre-Compile Audit…", self.health_hero_card)
        self.health_cta_btn.setObjectName("primaryButton")
        self.health_cta_btn.setEnabled(False)
        self.health_cta_btn.clicked.connect(self._on_health_cta_clicked)
        # 1-Click BSP-Rescue & Empires Hard-Rule strip integrated inside the Health Hero Card
        self.bsp_rescue_banner = QFrame(self.health_hero_card)
        self.bsp_rescue_banner.setObjectName("vmfBspRescueBanner")
        self.bsp_rescue_banner.setStyleSheet(
            "QFrame#vmfBspRescueBanner { background: transparent; border: none; }"
        )
        br_lay = QVBoxLayout(self.bsp_rescue_banner)
        br_lay.setContentsMargins(0, 2, 0, 0)
        br_lay.setSpacing(6)
        self.bsp_rescue_label = QLabel("", self.bsp_rescue_banner)
        self.bsp_rescue_label.setWordWrap(True)
        self.bsp_rescue_label.setStyleSheet("color: #f3d08b; font-size: 8.3pt;")
        self.bsp_rescue_btn = QPushButton("1-Click Empires-Repair", self.bsp_rescue_banner)
        self.bsp_rescue_btn.setObjectName("primaryButton")
        self.bsp_rescue_btn.setToolTip(
            "Apply Power-4→Power-3, banned-prop swap, rockcliff skin fix, farz >= 49152, "
            "1:1 sky_camera fog, and +8 HU spawn Auto-Unstick in 1 atomic Undo step."
        )
        self.bsp_rescue_btn.clicked.connect(self.bsp_rescue_requested.emit)
        br_lay.addWidget(self.bsp_rescue_label)
        br_lay.addWidget(self.bsp_rescue_btn)
        self.bsp_rescue_banner.setVisible(False)
        hero_lay.addWidget(self.bsp_rescue_banner)
        hero_lay.addWidget(self.health_cta_btn)
        root.addWidget(self.health_hero_card)

        # Prominent Rebase Warning Banner (visible on SHA-256 mismatch or Hammer ID conflicts)
        self.rebase_banner = QFrame(self)
        self.rebase_banner.setObjectName("vmfRebaseBanner")
        self.rebase_banner.setStyleSheet(
            "QFrame#vmfRebaseBanner {"
            " background: #3d3118; border: 1px solid #c9982c; border-radius: 6px;"
            "}"
        )
        rb_lay = QHBoxLayout(self.rebase_banner)
        rb_lay.setContentsMargins(10, 7, 10, 7)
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

        # Real-Time Compiler & Gameplay Guardians (Leak Radar, VIS Splitters, Areaportals & Tank Gauge)
        self.guardians_card = StudioGuardiansCard(
            self,
            settings=settings,
            settings_key="studio/adv_vmf_compiler_guardians",
        )
        root.addWidget(self.guardians_card)

        # Measured Scene Analysis + Load Warnings (Progressive-Disclosure Drawer)
        self.analysis_drawer = CollapsibleAdvancedSection(
            "Scene Analysis && Load Warnings",
            self,
            settings=settings,
            settings_key="studio/adv_vmf_scene_analysis",
            default_expanded=False,
            subtitle="Relief, slopes, build areas, 3D BVH sightlines & load diagnostics",
            badge="0 issues",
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
        self.guardians_card.set_expanded(bool(expert), persist=False)
        self.analysis_drawer.set_expanded(bool(expert), persist=False, emit=False)

    def _on_health_cta_clicked(self) -> None:
        if self._rescue_count > 0:
            self.bsp_rescue_requested.emit()
        elif self._needs_rebase:
            self.rebase_requested.emit()
        else:
            self.audit_vmf_requested.emit()

    def _refresh_health_hero(self) -> None:
        if not self._has_scene:
            tone, badge_tone, badge_txt = "neutral", "neutral", "No Scene"
            title = "Scene Health"
            sub = "Open a VMF or BSP scene to inspect Empires balance, limits & warnings."
            cta = "Run Pre-Compile Audit…"
        elif self._rescue_count > 0:
            tone, badge_tone, badge_txt = "warn", "warn", f"{self._rescue_count} fixable"
            title = "Empires Hard-Rule Issues Found"
            sub = f"{self._rescue_count} fixable issue(s) · {self._conflict_count} conflict(s) · {self._warning_count} notice(s)."
            cta = f"1-Click Empires-Repair ({self._rescue_count})"
        elif self._needs_rebase:
            tone, badge_tone, badge_txt = "warn", "warn", "Rebase needed"
            title = "Base VMF Changed Outside Mapire"
            sub = f"{self._conflict_count} Hammer ID conflict(s) detected — run Smart Rebase to re-match."
            cta = "Open Smart Rebase…"
        elif self._warning_count > 0:
            tone, badge_tone, badge_txt = "warn", "warn", f"{self._warning_count} notices"
            title = "Ready with Load Notices"
            sub = f"{self._warning_count} load notice(s) — expand diagnostics below or run full Pre-Compile Audit."
            cta = "Run Pre-Compile Audit…"
        else:
            tone, badge_tone, badge_txt = "ok", "accent", "Healthy"
            title = "Scene Ready for Compile"
            sub = "0 hard-rule issues · 0 conflicts · 0 load warnings."
            cta = "Run Pre-Compile Audit…"

        self.health_hero_card.setProperty("tone", tone)
        self.health_hero_card.style().unpolish(self.health_hero_card)
        self.health_hero_card.style().polish(self.health_hero_card)
        self.health_badge.setText(badge_txt)
        self.health_badge.setProperty("tone", badge_tone)
        self.health_badge.style().unpolish(self.health_badge)
        self.health_badge.style().polish(self.health_badge)
        self.health_title_label.setText(title)
        self.health_subtitle_label.setText(sub)
        self.health_cta_btn.setText(cta)
        self.health_cta_btn.setEnabled(self._has_scene)
        show_rescue = self._has_scene and self._rescue_count > 0
        self.health_cta_btn.setVisible(not show_rescue)
        if show_rescue:
            self.bsp_rescue_btn.setText(f"1-Click Empires-Repair ({self._rescue_count})")

    def set_bsp_rescue_report(self, report: VmfBspRescueReport | None) -> None:
        if report is None or not report.needs_repair:
            self._rescue_count = 0
            self.bsp_rescue_label.setText("")
            self.bsp_rescue_banner.setToolTip("")
            self.bsp_rescue_banner.setVisible(False)
            self._refresh_health_hero()
            return
        self._rescue_count = int(report.finding_count)
        self.bsp_rescue_label.setText(report.format_banner_summary())
        tip = report.format_tooltip()
        self.bsp_rescue_banner.setToolTip(tip)
        self.bsp_rescue_btn.setToolTip(tip)
        self.bsp_rescue_banner.setVisible(True)
        self._refresh_health_hero()

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        report: SceneAnalysisReport | None,
    ) -> None:
        self._has_scene = backend is not None
        if backend is None:
            self._rescue_count = 0
            self._conflict_count = 0
            self._warning_count = 0
            self._needs_rebase = False
            self.analysis_label.setText("—")
            self.warnings_list.clear()
            self.analysis_drawer.set_modified(False)
            self.analysis_drawer.set_badge("0 issues", tone="neutral")
            self.bsp_rescue_banner.setVisible(False)
            self.rebase_banner.setVisible(False)
            self.audit_btn.setEnabled(False)
            self.sanitizer_btn.setEnabled(False)
            self.rebase_btn.setEnabled(False)
            self.rebase_btn.setText("Rebase…")
            self._refresh_health_hero()
            return

        self.audit_btn.setEnabled(True)
        self.sanitizer_btn.setEnabled(True)
        self.rebase_btn.setEnabled(True)
        rec = backend.reconciliation
        needs_rebase = bool(rec.conflicts or not rec.sha256_matches)
        self._needs_rebase = needs_rebase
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
        self._conflict_count = len(conflicts)
        self._warning_count = len(warns)
        if not warns and not conflicts:
            self.warnings_list.addItem(QListWidgetItem("[ok] No conflicts or load warnings."))
            self.analysis_drawer.set_modified(False)
            self.analysis_drawer.set_badge("0 issues", tone="neutral")
        else:
            for c_item in conflicts:
                self.warnings_list.addItem(
                    QListWidgetItem(f"[CONFLICT] #{c_item.hammer_id} ({c_item.op}): {c_item.reason}")
                )
            for w in warns:
                self.warnings_list.addItem(QListWidgetItem(f"[{w.severity.upper()}] {w.code}: {w.message}"))
            total_iss = len(conflicts) + len(warns)
            self.analysis_drawer.set_modified(
                True,
                tooltip=f"{len(conflicts)} conflict(s), {len(warns)} load warning(s)",
            )
            self.analysis_drawer.set_badge(f"{total_iss} issues", tone="danger" if conflicts else "warn")
        self._refresh_health_hero()


__all__ = ["VmfCheckTabWidget"]
