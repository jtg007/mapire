"""Unified 4-Tab Studio right-sidebar pages and compact VMF mode banner (Etappe 1).

Strictly pure Qt view composition with zero domain state and zero ``source.*`` or
``tools.*`` imports.  Provides the 4 canonical Studio tabs shared across Procedural
and VMF/BSP modes:

- Tab 0: ``Map`` (Procedural) / ``Scene`` (VMF/BSP)
- Tab 1: ``World & Style`` (Textures + Sky & Light / VMF Atmosphere, Materials & Visibility)
- Tab 2: ``Check`` (Map Check + Collapsible Telemetry / VMF Empires Balance & Audit)
- Tab 3: ``Build`` (Unified Export, Compile, Launch, Config & Cubemaps / VMF Export & Leaks)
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
        """Bind the ``QToolBar`` wrapper action so visibility toggles cleanly without disabling the widget."""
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
        """Show or hide the clickable Quick-Hide restore pill (``Alt+H``)."""
        txt = str(label or "").strip()
        self._quick_hide_label = txt
        if txt:
            self.quick_hide_button.setText(txt)
        self.quick_hide_button.setVisible(self._active and bool(txt))

    def set_bsp_rescue_status(self, issue_count: int, tooltip: str = "") -> None:
        """Show or hide the subtle top-bar 1-Click Empires-Repair pill."""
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
    """Tab 1 (World & Style) for Procedural mode: unifies Textures and Sky & Light."""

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
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(textures_panel, 0)
        root.addWidget(skybox_panel, 0)
        root.addStretch(1)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))


class ProceduralCheckTabWidget(QWidget):
    """Tab 2 (Check) for Procedural mode: plain-language Map Check + collapsible raw telemetry."""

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

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(map_check_panel, 0)

        self.layout_telemetry_drawer = CollapsibleAdvancedSection(
            "Detailed Layout & Rush-Timing Telemetry",
            self,
            settings=settings,
            settings_key="studio/adv_layout_telemetry",
        )
        self.layout_telemetry_drawer.add_widget(analysis_panel)
        root.addWidget(self.layout_telemetry_drawer, 0)

        self.terrain_telemetry_drawer = CollapsibleAdvancedSection(
            "Detailed Terrain & Sightline Telemetry",
            self,
            settings=settings,
            settings_key="studio/adv_terrain_telemetry",
        )
        self.terrain_telemetry_drawer.add_widget(terrain_analysis_panel)
        root.addWidget(self.terrain_telemetry_drawer, 0)
        root.addStretch(1)

    @property
    def advanced_drawers(self) -> tuple[CollapsibleAdvancedSection, ...]:
        return (self.layout_telemetry_drawer, self.terrain_telemetry_drawer)

    def set_expert_mode(self, expert: bool) -> None:
        for drawer in self.advanced_drawers:
            drawer.set_expanded(bool(expert), persist=False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))


class ProceduralBuildTabWidget(QWidget):
    """Tab 3 (Build) for Procedural mode: single Export, Compile, Launch, Config & Cubemaps hub."""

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
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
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
