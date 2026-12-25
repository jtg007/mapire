"""Compact Check-tab Compiler & Gameplay Guardians card (Etappe 4b.4).

Design invariants:
- Strictly 0 px sidebar width drift across all 4 Studio tabs (``minimumSizeHint().width() == 0``).
- Pure Qt view widget with zero domain caches and zero ``source.*`` or ``tools.*`` imports.
- Shared cleanly by both ``ProceduralCheckTabWidget`` and ``VmfCheckTabWidget``.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import QSettings, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.clearance_gauge import CLEARANCE_GAUGE_PRESETS, resolve_clearance_profile

from .collapsible_drawer import CollapsibleAdvancedSection

_BUILD_CHECK_OPTIONS: tuple[tuple[str, str], ...] = (
    ("off", "Build Check: Off"),
    ("refinery", "Build: Refinery"),
    ("barracks", "Build: Barracks"),
    ("vehicle_factory", "Build: Vehicle Factory"),
)


class StudioGuardiansCard(QWidget):
    """Compact Compiler & Gameplay Guardians section for the Studio ``Check`` tab."""

    scan_requested = Signal()
    fix_vis_splitters_requested = Signal()
    jump_to_finding_requested = Signal(float, float, float, str)
    clearance_gauge_toggled = Signal(bool)
    clearance_vehicle_changed = Signal(str)
    clearance_build_check_changed = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
        settings_key: str = "studio/adv_compiler_guardians",
    ) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.drawer = CollapsibleAdvancedSection(
            "Compiler && Gameplay Guardians",
            self,
            settings=settings,
            settings_key=settings_key,
            default_expanded=False,
            subtitle="Live Leak Radar · VIS Splitters · Areaportals · Tank Gauge",
            badge="Ready",
        )
        body = self.drawer.body_widget
        lay = self.drawer.content_layout

        # Row 1: Instant Scan + 1-Click VIS-Splitter Heal (1x Ctrl+Z)
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)

        self.scan_btn = QPushButton("Scan Leaks, VIS && Portals", body)
        self.scan_btn.setObjectName("primaryButton")
        self.scan_btn.setToolTip(
            "Run instant Live Leak Radar, VIS-Splitter scan, and pre-compile func_areaportal seal check (no vbsp.exe needed)."
        )
        self.scan_btn.clicked.connect(self.scan_requested.emit)
        btn_row.addWidget(self.scan_btn, 1)

        self.fix_vis_btn = QPushButton("Fix VIS -> func_detail", body)
        self.fix_vis_btn.setObjectName("subtleButton")
        self.fix_vis_btn.setEnabled(False)
        self.fix_vis_btn.setToolTip(
            "Convert all flagged interior worldspawn VIS-splitters to func_detail in 1 atomic Undo step (Ctrl+Z). "
            "Skybox hulls, nodraw VIS sealers & areaportal frames remain 100% protected."
        )
        self.fix_vis_btn.clicked.connect(self.fix_vis_splitters_requested.emit)
        btn_row.addWidget(self.fix_vis_btn, 0)
        lay.addLayout(btn_row)

        self.summary_label = QLabel("Run scan to inspect leaks, VIS splitters & areaportal seals.", body)
        self.summary_label.setObjectName("hintLabel")
        self.summary_label.setWordWrap(True)
        lay.addWidget(self.summary_label)

        # Clickable Findings List (jumps 3D camera straight to leak gap / VIS splitter / areaportal bypass)
        self.findings_list = QListWidget(body)
        self.findings_list.setObjectName("guardiansFindingsList")
        self.findings_list.setMaximumHeight(128)
        self.findings_list.setWordWrap(True)
        self.findings_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.findings_list.itemClicked.connect(self._on_finding_clicked)
        self.findings_list.itemActivated.connect(self._on_finding_clicked)
        self.findings_list.setVisible(False)
        lay.addWidget(self.findings_list)

        # Row 2: Live Vehicle Clearance & Slope Gauge Controls
        gauge_row = QHBoxLayout()
        gauge_row.setContentsMargins(0, 2, 0, 0)
        gauge_row.setSpacing(6)

        self.gauge_toggle_btn = QToolButton(body)
        self.gauge_toggle_btn.setObjectName("toolOptionSegment")
        self.gauge_toggle_btn.setText("Clearance Gauge")
        self.gauge_toggle_btn.setCheckable(True)
        self.gauge_toggle_btn.setChecked(False)
        self.gauge_toggle_btn.setFixedHeight(24)
        self.gauge_toggle_btn.setToolTip(
            "Toggle live 160-FPS 3D Vehicle Clearance, Ramp Slope & Gate Envelope overlay (0% overhead when off)."
        )
        self.gauge_toggle_btn.toggled.connect(self.clearance_gauge_toggled.emit)
        gauge_row.addWidget(self.gauge_toggle_btn, 0)

        self.vehicle_combo = QComboBox(body)
        self.vehicle_combo.setObjectName("toolOptionCombo")
        self.vehicle_combo.setFixedHeight(24)
        self.vehicle_combo.setMinimumWidth(96)
        for pid in CLEARANCE_GAUGE_PRESETS:
            spec = resolve_clearance_profile(pid)
            self.vehicle_combo.addItem(spec.short_label, pid)
        self.vehicle_combo.currentIndexChanged.connect(self._on_vehicle_changed)
        gauge_row.addWidget(self.vehicle_combo, 1)

        self.build_combo = QComboBox(body)
        self.build_combo.setObjectName("toolOptionCombo")
        self.build_combo.setFixedHeight(24)
        self.build_combo.setMinimumWidth(96)
        for key, label in _BUILD_CHECK_OPTIONS:
            self.build_combo.addItem(label, key)
        self.build_combo.currentIndexChanged.connect(self._on_build_changed)
        gauge_row.addWidget(self.build_combo, 1)
        lay.addLayout(gauge_row)

        root.addWidget(self.drawer)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def set_expanded(self, expanded: bool, *, persist: bool = False) -> None:
        self.drawer.set_expanded(bool(expanded), persist=persist, emit=False)

    def _on_vehicle_changed(self, _idx: int) -> None:
        val = str(self.vehicle_combo.currentData() or "nf_heavy")
        self.clearance_vehicle_changed.emit(val)

    def _on_build_changed(self, _idx: int) -> None:
        val = str(self.build_combo.currentData() or "off")
        self.clearance_build_check_changed.emit(val)

    def _on_finding_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and len(data) == 4:
            self.jump_to_finding_requested.emit(float(data[0]), float(data[1]), float(data[2]), str(data[3]))

    def sync_gauge_controls(
        self,
        *,
        enabled: bool,
        vehicle_id: str,
        build_check: str | None = None,
    ) -> None:
        self.gauge_toggle_btn.blockSignals(True)
        self.gauge_toggle_btn.setChecked(bool(enabled))
        self.gauge_toggle_btn.blockSignals(False)

        v_idx = self.vehicle_combo.findData(str(vehicle_id or "nf_heavy").lower())
        if v_idx >= 0 and v_idx != self.vehicle_combo.currentIndex():
            self.vehicle_combo.blockSignals(True)
            self.vehicle_combo.setCurrentIndex(v_idx)
            self.vehicle_combo.blockSignals(False)

        b_key = str(build_check or "off").lower()
        b_idx = self.build_combo.findData(b_key)
        if b_idx >= 0 and b_idx != self.build_combo.currentIndex():
            self.build_combo.blockSignals(True)
            self.build_combo.setCurrentIndex(b_idx)
            self.build_combo.blockSignals(False)

    def set_scan_results(
        self,
        *,
        summary_text: str,
        badge_text: str,
        badge_tone: str,
        vis_splitter_count: int,
        rows: Sequence[tuple[str, tuple[float, float, float] | None, str]],
    ) -> None:
        """Populate card badge, 1-click VIS fix state, and clickable finding list."""
        self.summary_label.setText(summary_text)
        self.drawer.set_badge(badge_text, tone=badge_tone)
        self.drawer.set_modified(badge_tone in ("warn", "danger"))
        self.fix_vis_btn.setEnabled(int(vis_splitter_count) > 0)
        self.fix_vis_btn.setText(
            f"Fix VIS ({int(vis_splitter_count)}) -> func_detail"
            if int(vis_splitter_count) > 0
            else "Fix VIS -> func_detail"
        )
        self.findings_list.clear()
        for text, xyz, label in rows:
            item = QListWidgetItem(text)
            if xyz is not None:
                item.setData(
                    Qt.ItemDataRole.UserRole,
                    (float(xyz[0]), float(xyz[1]), float(xyz[2]), str(label)),
                )
                item.setToolTip(f"Click to focus camera on {label} ({xyz[0]:.0f}, {xyz[1]:.0f}, {xyz[2]:.0f})")
            self.findings_list.addItem(item)
        self.findings_list.setVisible(bool(rows))


__all__ = ["StudioGuardiansCard"]
