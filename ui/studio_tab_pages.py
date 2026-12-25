"""Unified 4-Tab Studio right-sidebar pages and compact VMF mode banner (Precision Studio).

Strictly pure Qt view composition with zero domain state and zero ``source.*`` or
``tools.*`` imports.  Provides the 4 canonical Studio tabs shared across Procedural
and VMF/BSP modes:

- Tab 0: ``Map`` (Procedural) / ``Scene`` (VMF/BSP)
- Tab 1: ``World & Style`` (Segmented ``Textures | Sky & Light`` / VMF Atmosphere, Materials & Visibility)
- Tab 2: ``Check`` (Health Hero Card + Map Check + Collapsible Telemetry / VMF Empires Balance & Audit)
- Tab 3: ``Build`` (Build Hero Card + Config & Cubemaps / VMF Export, Cordon & Leaks)
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, QSize, Qt, Signal
from PySide6.QtGui import QAction, QFontMetrics
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .collapsible_drawer import ActivePageStack, CollapsibleAdvancedSection
from .studio_controls import SelectionContextBanner, StudioSegmentedBar, studio_hero_card
from .studio_guardians_card import StudioGuardiansCard
from .weather_controls_drawer import OutdoorWeatherDrawer

STUDIO_DEFAULT_SIDEBAR_WIDTH_PX = 440
STUDIO_MIN_SIDEBAR_WIDTH_PX = 380

STUDIO_TAB_LABELS_PROCEDURAL: tuple[str, str, str, str] = (
    "Map",
    "World && Style",
    "Check",
    "Build",
)
STUDIO_TAB_LABELS_VMF: tuple[str, str, str, str] = (
    "Scene",
    "World && Style",
    "Check",
    "Build",
)


class VmfOverlayModeBanner(QFrame):
    """Compact top-right overlay mode badge with optional 1-Click BSP-Rescue pill and exit button."""

    close_requested = Signal()
    bsp_rescue_requested = Signal()
    quick_unhide_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("vmfModeBanner")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QFrame#vmfModeBanner { background: #1d3247; border: 1px solid #3c6991; border-radius: 4px; }"
            "QLabel#vmfModeBannerLabel { color: #d8ecff; font-weight: 600; padding: 0 4px; }"
            "QPushButton#vmfBspRescuePill {"
            " background: #5a4217; color: #ffe5a6; border: 1px solid #d99b26; border-radius: 3px;"
            " padding: 1px 7px; font-weight: 600;"
            "}"
            "QPushButton#vmfBspRescuePill:hover { background: #74551d; }"
            "QPushButton#vmfQuickHidePill {"
            " background: #29364a; color: #cfe6ff; border: 1px solid #5a8bc0; border-radius: 3px;"
            " padding: 1px 7px; font-weight: 600;"
            "}"
            "QPushButton#vmfQuickHidePill:hover { background: #344660; }"
        )

        row = QHBoxLayout(self)
        row.setContentsMargins(6, 2, 4, 2)
        row.setSpacing(6)

        self.scene_label = QLabel("VMF Overlay", self)
        self.scene_label.setObjectName("vmfModeBannerLabel")
        self.scene_label.setMaximumWidth(self._banner_elide_width() + 16)
        row.addWidget(self.scene_label, 0)

        self.quick_hide_button = QPushButton("Hidden · Alt+H", self)
        self.quick_hide_button.setObjectName("vmfQuickHidePill")
        self.quick_hide_button.setToolTip("Quick-Hide is active (view-only). Click or press Alt+H to reveal all.")
        self.quick_hide_button.clicked.connect(self.quick_unhide_requested.emit)
        self.quick_hide_button.setVisible(False)
        row.addWidget(self.quick_hide_button, 0)

        self.bsp_rescue_button = QPushButton("1-Click Empires-Repair", self)
        self.bsp_rescue_button.setObjectName("vmfBspRescuePill")
        self.bsp_rescue_button.clicked.connect(self.bsp_rescue_requested.emit)
        self.bsp_rescue_button.setVisible(False)
        row.addWidget(self.bsp_rescue_button, 0)

        self.close_button = QPushButton("✕ Back to Project", self)
        self.close_button.setObjectName("vmfModeBannerClose")
        self.close_button.setToolTip("Close the non-destructive VMF overlay and return to Procedural Project mode.")
        self.close_button.clicked.connect(self.close_requested.emit)
        row.addWidget(self.close_button, 0)

        self._active = False
        self._raw_scene_name = ""
        self._rescue_issue_count = 0
        self._quick_hide_label = ""
        self._toolbar_action: QAction | None = None
        self.setVisible(False)

    def bind_toolbar_action(self, action: QAction) -> None:
        self._toolbar_action = action
        action.setEnabled(True)
        action.setVisible(self._active)
        self.setEnabled(True)
        self.setVisible(self._active)

    def _banner_elide_width(self) -> int:
        fm = QFontMetrics(self.scene_label.font())
        return max(264, int(fm.horizontalAdvance("VMF · emp_00000000000000000000000000")))

    def set_vmf_active(self, active: bool, scene_name: str = "") -> None:
        flag = bool(active)
        self._active = flag
        if flag:
            name = (scene_name or "VMF Scene").strip()
            new_text = f"VMF · {name}"
            if self._raw_scene_name != new_text:
                self._quick_hide_label = ""
                self._raw_scene_name = new_text
            elide_width = self._banner_elide_width()
            self.scene_label.setMaximumWidth(elide_width + 16)
            elided = QFontMetrics(self.scene_label.font()).elidedText(
                new_text, Qt.TextElideMode.ElideRight, elide_width
            )
            self.scene_label.setText(elided)
            self.scene_label.setToolTip(f"Active non-destructive VMF overlay: {name}")
        else:
            self._raw_scene_name = ""
            self.scene_label.setText("VMF Overlay")
            self.scene_label.setToolTip("")
            self._rescue_issue_count = 0
            self._quick_hide_label = ""
            self.bsp_rescue_button.setVisible(False)
            self.bsp_rescue_button.setToolTip("")
            self.quick_hide_button.setVisible(False)
        if self._toolbar_action is not None:
            self._toolbar_action.setEnabled(True)
            self._toolbar_action.setVisible(flag)
        self.setEnabled(True)
        self.setVisible(flag)
        self.bsp_rescue_button.setVisible(flag and self._rescue_issue_count > 0)
        self.quick_hide_button.setVisible(flag and bool(self._quick_hide_label))

    def set_quick_hide_status(self, label: str) -> None:
        txt = str(label or "").strip()
        self._quick_hide_label = txt
        if txt:
            self.quick_hide_button.setText(txt)
        self.quick_hide_button.setVisible(self._active and bool(txt))

    def set_bsp_rescue_status(self, issue_count: int, tooltip: str = "") -> None:
        cnt = max(0, int(issue_count))
        self._rescue_issue_count = cnt
        if cnt > 0:
            self.bsp_rescue_button.setText(f"1-Click Empires-Repair ({cnt})")
            self.bsp_rescue_button.setToolTip(tooltip)
        else:
            self.bsp_rescue_button.setText("1-Click Empires-Repair")
            self.bsp_rescue_button.setToolTip("")
        self.bsp_rescue_button.setVisible(self._active and cnt > 0)


class ProceduralWorldStyleTabWidget(QWidget):
    """Tab 1 (World & Style) for Procedural mode: Segmented ``Textures | Sky & Light`` over ActivePageStack."""

    inspect_selection_requested = Signal()

    _SECTION_KEYS: tuple[str, ...] = ("textures", "sky")

    def __init__(
        self,
        textures_panel: QWidget,
        skybox_panel: QWidget,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.textures_panel = textures_panel
        self.skybox_panel = skybox_panel

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 10)
        root.setSpacing(8)

        self.selection_banner = SelectionContextBanner(self)
        self.selection_banner.inspect_requested.connect(self.inspect_selection_requested.emit)
        root.addWidget(self.selection_banner, 0)

        self.style_segmented_bar = StudioSegmentedBar(
            (("textures", "Textures"), ("sky", "Sky && Light")),
            self,
        )
        self.style_segmented_bar.keyChanged.connect(self.set_active_section)
        root.addWidget(self.style_segmented_bar, 0)

        self.style_stack = ActivePageStack(self)
        self.style_stack.addWidget(textures_panel)
        self._sky_page = QWidget(self.style_stack)
        sky_lay = QVBoxLayout(self._sky_page)
        sky_lay.setContentsMargins(0, 0, 0, 0)
        sky_lay.setSpacing(8)
        sky_lay.addWidget(skybox_panel, 0)
        self.weather_drawer = OutdoorWeatherDrawer(
            self._sky_page,
            settings_key="studio/adv_proc_outdoor_weather",
        )
        sky_lay.addWidget(self.weather_drawer, 0)
        self.style_stack.addWidget(self._sky_page)
        self.style_stack.setCurrentIndex(0)
        root.addWidget(self.style_stack, 0)
        root.addStretch(1)

    @property
    def active_section(self) -> str:
        return self.style_segmented_bar.current_key()

    def set_active_section(self, key: str) -> None:
        k = str(key) if str(key) in self._SECTION_KEYS else "textures"
        self.style_segmented_bar.set_current_key(k, emit=False)
        self.style_stack.setCurrentIndex(self._SECTION_KEYS.index(k))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))


class ProceduralCheckTabWidget(QWidget):
    """Tab 2 (Check) for Procedural mode: Health Hero Card + Map Check + collapsible raw telemetry."""

    inspect_selection_requested = Signal()
    generate_terrain_requested = Signal()
    fix_symmetry_requested = Signal()

    def __init__(
        self,
        map_check_panel: QWidget,
        analysis_panel: QWidget,
        terrain_analysis_panel: QWidget,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self.map_check_panel = map_check_panel
        self.analysis_panel = analysis_panel
        self.terrain_analysis_panel = terrain_analysis_panel
        self._terrain_stale = False

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 10)
        root.setSpacing(8)

        self.selection_banner = SelectionContextBanner(self)
        self.selection_banner.inspect_requested.connect(self.inspect_selection_requested.emit)
        root.addWidget(self.selection_banner, 0)

        # Top Playability Health Hero Card
        self.health_badge = QLabel("Ready", self)
        self.health_badge.setObjectName("drawerStatusBadge")
        self.health_hero_card, hero_lay, self.health_title_label, self.health_subtitle_label = studio_hero_card(
            self,
            "Map Health",
            subtitle="Generate terrain or place bases to evaluate playability & balance.",
            tone="neutral",
            right_widget=self.health_badge,
        )
        cta_row = QHBoxLayout()
        cta_row.setContentsMargins(0, 2, 0, 0)
        cta_row.setSpacing(6)
        self.health_primary_btn = QPushButton("Generate Terrain", self.health_hero_card)
        self.health_primary_btn.setObjectName("primaryButton")
        self.health_primary_btn.clicked.connect(self.generate_terrain_requested.emit)
        self.health_fix_sym_btn = QPushButton("Fix Symmetry", self.health_hero_card)
        self.health_fix_sym_btn.setObjectName("subtleButton")
        self.health_fix_sym_btn.clicked.connect(self.fix_symmetry_requested.emit)
        cta_row.addWidget(self.health_primary_btn, 1)
        cta_row.addWidget(self.health_fix_sym_btn, 0)
        hero_lay.addLayout(cta_row)
        root.addWidget(self.health_hero_card, 0)

        root.addWidget(map_check_panel, 0)

        self.guardians_card = StudioGuardiansCard(
            self,
            settings=settings,
            settings_key="studio/adv_proc_compiler_guardians",
        )
        root.addWidget(self.guardians_card, 0)

        self.layout_telemetry_drawer = CollapsibleAdvancedSection(
            "Detailed Layout & Rush-Timing Telemetry",
            self,
            settings=settings,
            settings_key="studio/adv_layout_telemetry",
            subtitle="Rush distances, base fairness & route graph metrics",
            badge="Advanced",
        )
        self.layout_telemetry_drawer.add_widget(analysis_panel)
        root.addWidget(self.layout_telemetry_drawer, 0)

        self.terrain_telemetry_drawer = CollapsibleAdvancedSection(
            "Detailed Terrain & Sightline Telemetry",
            self,
            settings=settings,
            settings_key="studio/adv_terrain_telemetry",
            subtitle="Slope distribution, traversability & 3D sightlines",
            badge="Advanced",
        )
        self.terrain_telemetry_drawer.add_widget(terrain_analysis_panel)
        root.addWidget(self.terrain_telemetry_drawer, 0)
        root.addStretch(1)

    def update_health_summary(
        self,
        check_items: list[tuple[str, str, str]],
        *,
        has_terrain: bool,
        terrain_stale: bool = False,
    ) -> None:
        self._terrain_stale = bool(terrain_stale)
        warns = sum(1 for _sec, lvl, _txt in check_items if lvl in ("warn", "error"))
        oks = sum(1 for _sec, lvl, _txt in check_items if lvl == "ok")
        if not has_terrain:
            tone, b_tone, b_txt = "neutral", "neutral", "No Terrain"
            title = "Terrain Not Generated"
            sub = "Generate terrain to run traversability, slope, build-area & sightline checks."
            self.health_primary_btn.setVisible(True)
            self.health_primary_btn.setText("Generate Terrain")
        elif terrain_stale:
            tone, b_tone, b_txt = "warn", "warn", "Stale"
            title = "Layout Changed Since Last Build"
            sub = f"{warns} notice(s) · Regenerate terrain to refresh all checks."
            self.health_primary_btn.setVisible(True)
            self.health_primary_btn.setText("Regenerate Terrain")
        elif warns > 0:
            tone, b_tone, b_txt = "warn", "warn", f"{warns} notice{'s' if warns != 1 else ''}"
            title = "Playability Notices Found"
            sub = f"{oks} passed · {warns} item(s) need review below."
            self.health_primary_btn.setVisible(False)
        else:
            tone, b_tone, b_txt = "ok", "accent", "All Clear"
            title = "Playability Checks Passed"
            sub = f"{oks} passed · 0 warnings · Ready for export & compile."
            self.health_primary_btn.setVisible(False)

        self.health_hero_card.setProperty("tone", tone)
        self.health_hero_card.style().unpolish(self.health_hero_card)
        self.health_hero_card.style().polish(self.health_hero_card)
        self.health_badge.setText(b_txt)
        self.health_badge.setProperty("tone", b_tone)
        self.health_badge.style().unpolish(self.health_badge)
        self.health_badge.style().polish(self.health_badge)
        self.health_title_label.setText(title)
        self.health_subtitle_label.setText(sub)

    @property
    def advanced_drawers(self) -> tuple[CollapsibleAdvancedSection, ...]:
        return (self.guardians_card.drawer, self.layout_telemetry_drawer, self.terrain_telemetry_drawer)

    def set_expert_mode(self, expert: bool) -> None:
        for drawer in self.advanced_drawers:
            drawer.set_expanded(bool(expert), persist=False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))


class ProceduralBuildTabWidget(QWidget):
    """Tab 3 (Build) for Procedural mode: single Export, Compile, Launch, Config & Cubemaps hub."""

    inspect_selection_requested = Signal()

    def __init__(
        self,
        build_controls_widget: QWidget,
        artifacts_panel: QWidget,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.build_controls_widget = build_controls_widget
        self.artifacts_panel = artifacts_panel

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 10)
        root.setSpacing(8)

        self.selection_banner = SelectionContextBanner(self)
        self.selection_banner.inspect_requested.connect(self.inspect_selection_requested.emit)
        root.addWidget(self.selection_banner, 0)

        root.addWidget(build_controls_widget, 0)
        root.addWidget(artifacts_panel, 0)
        root.addStretch(1)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))


__all__ = [
    "ActivePageStack",
    "ProceduralBuildTabWidget",
    "ProceduralCheckTabWidget",
    "ProceduralWorldStyleTabWidget",
    "STUDIO_DEFAULT_SIDEBAR_WIDTH_PX",
    "STUDIO_MIN_SIDEBAR_WIDTH_PX",
    "STUDIO_TAB_LABELS_PROCEDURAL",
    "STUDIO_TAB_LABELS_VMF",
    "VmfOverlayModeBanner",
]
