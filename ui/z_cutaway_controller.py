"""Synchronized 2D & 3D Z-Cutaway (Roof Slice) header control and controller (Etappe 3).

Provides a compact 28 px ``Z-Cut`` studio dropdown button with a live Z-height slider
popover shared identically between the 2D ``MapEditor`` and 3D ``TerrainViewport3D``
header bars. Strictly view-only (never alters VMF export or terrain heights) and
free of ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from .viewport_header_style import (
    HEADER_CONTROL_HEIGHT,
    StudioDropdownButton,
    apply_header_control_height,
)

DEFAULT_CUTAWAY_STEP_HU: float = 64.0
_MIN_SPAN_HU: float = 64.0


@dataclass(frozen=True)
class ZCutawayState:
    """Immutable view-only Z-Cutaway plane state shared across 2D and 3D viewports."""

    enabled: bool = False
    cut_z_hu: float = 512.0
    min_z_hu: float = -256.0
    max_z_hu: float = 2048.0

    def __post_init__(self) -> None:
        lo = float(self.min_z_hu)
        hi = float(self.max_z_hu)
        if not math.isfinite(lo):
            lo = -256.0
        if not math.isfinite(hi):
            hi = lo + 2048.0
        if hi < lo + _MIN_SPAN_HU:
            hi = lo + _MIN_SPAN_HU
        cz = float(self.cut_z_hu)
        if not math.isfinite(cz):
            cz = lo + (hi - lo) * 0.65
        cz = max(lo, min(hi, cz))
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "min_z_hu", round(lo, 2))
        object.__setattr__(self, "max_z_hu", round(hi, 2))
        object.__setattr__(self, "cut_z_hu", round(cz, 2))

    def effective_cut_z(self) -> float | None:
        """Return active Z cut plane in Hammer Units, or ``None`` when disabled."""
        return float(self.cut_z_hu) if self.enabled else None

    @classmethod
    def for_bounds(
        cls,
        min_z: float,
        max_z: float,
        *,
        enabled: bool = False,
        fraction: float = 0.65,
    ) -> "ZCutawayState":
        lo_raw = float(min_z) if math.isfinite(float(min_z)) else -256.0
        hi_raw = float(max_z) if math.isfinite(float(max_z)) else lo_raw + 1024.0
        if hi_raw < lo_raw:
            lo_raw, hi_raw = hi_raw, lo_raw
        span = max(_MIN_SPAN_HU, hi_raw - lo_raw)
        lo = math.floor((lo_raw - 32.0) / 16.0) * 16.0
        hi = math.ceil((hi_raw + 32.0) / 16.0) * 16.0
        if hi < lo + _MIN_SPAN_HU:
            hi = lo + _MIN_SPAN_HU
        frac = max(0.05, min(0.95, float(fraction)))
        default_z = round((lo_raw + span * frac) / 16.0) * 16.0
        return cls(enabled=enabled, cut_z_hu=default_z, min_z_hu=lo, max_z_hu=hi)

    def with_bounds(
        self,
        min_z: float,
        max_z: float,
        *,
        reset_enabled: bool = False,
    ) -> "ZCutawayState":
        fresh = ZCutawayState.for_bounds(min_z, max_z, enabled=False if reset_enabled else self.enabled)
        if not reset_enabled and self.enabled:
            clamped = max(fresh.min_z_hu, min(fresh.max_z_hu, self.cut_z_hu))
            return replace(fresh, cut_z_hu=clamped)
        return fresh

    def with_enabled(self, enabled: bool) -> "ZCutawayState":
        return replace(self, enabled=bool(enabled))

    def with_cut_z(self, cut_z_hu: float, *, auto_enable: bool = True) -> "ZCutawayState":
        return ZCutawayState(
            enabled=True if auto_enable else self.enabled,
            cut_z_hu=float(cut_z_hu),
            min_z_hu=self.min_z_hu,
            max_z_hu=self.max_z_hu,
        )

    def nudged(self, delta_hu: float) -> "ZCutawayState":
        return self.with_cut_z(self.cut_z_hu + float(delta_hu), auto_enable=True)

    def reset(self) -> "ZCutawayState":
        return replace(self, enabled=False)


class ZCutawayHeaderButton(StudioDropdownButton):
    """Compact 28 px ``Z-Cut`` viewport header button with live Z-height slider popover."""

    state_changed = Signal(object)  # ZCutawayState

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        apply_header_control_height(self, HEADER_CONTROL_HEIGHT)
        self._state = ZCutawayState()
        self._syncing = False

        self.cutaway_menu = QMenu(self)
        panel = QWidget(self.cutaway_menu)
        panel.setMinimumWidth(236)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        title = QLabel("Z-CUTAWAY (ROOF SLICE)", panel)
        title.setStyleSheet("color: #9ba5b6; font-size: 8.0pt; font-weight: 700; letter-spacing: 0.5px;")
        lay.addWidget(title)

        self.enable_checkbox = QCheckBox("Slice geometry above Z height", panel)
        self.enable_checkbox.toggled.connect(self._on_enable_toggled)
        lay.addWidget(self.enable_checkbox)

        slider_row = QHBoxLayout()
        slider_row.setContentsMargins(0, 0, 0, 0)
        slider_row.setSpacing(6)

        self.z_slider = QSlider(Qt.Orientation.Horizontal, panel)
        self.z_slider.setSingleStep(16)
        self.z_slider.setPageStep(64)
        self.z_slider.valueChanged.connect(self._on_slider_changed)
        slider_row.addWidget(self.z_slider, 1)

        self.z_spin = QSpinBox(panel)
        self.z_spin.setSuffix(" HU")
        self.z_spin.setSingleStep(32)
        self.z_spin.setMinimumWidth(78)
        self.z_spin.valueChanged.connect(self._on_spin_changed)
        slider_row.addWidget(self.z_spin, 0)
        lay.addLayout(slider_row)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(4)

        self.step_down_button = QPushButton("-64", panel)
        self.step_down_button.setToolTip("Lower Z-Cutaway plane by 64 HU.")
        self.step_down_button.clicked.connect(lambda: self.nudge(-DEFAULT_CUTAWAY_STEP_HU))
        btn_row.addWidget(self.step_down_button)

        self.step_up_button = QPushButton("+64", panel)
        self.step_up_button.setToolTip("Raise Z-Cutaway plane by 64 HU.")
        self.step_up_button.clicked.connect(lambda: self.nudge(DEFAULT_CUTAWAY_STEP_HU))
        btn_row.addWidget(self.step_up_button)

        self.mid_button = QPushButton("Mid", panel)
        self.mid_button.setToolTip("Slice at mid-elevation of the current map.")
        self.mid_button.clicked.connect(self._on_mid_clicked)
        btn_row.addWidget(self.mid_button)

        self.reset_button = QPushButton("Off", panel)
        self.reset_button.setToolTip("Disable Z-Cutaway and restore full roof visibility.")
        self.reset_button.clicked.connect(lambda: self.set_state(self._state.reset(), emit=True))
        btn_row.addWidget(self.reset_button)
        lay.addLayout(btn_row)

        note = QLabel("View-only — does not alter VMF export.", panel)
        note.setStyleSheet("color: #848e9e; font-size: 8.0pt;")
        lay.addWidget(note)

        action = QWidgetAction(self.cutaway_menu)
        action.setDefaultWidget(panel)
        self.cutaway_menu.addAction(action)
        self.setMenu(self.cutaway_menu)
        self.cutaway_menu.aboutToHide.connect(self._sync_checked_visual)

        self._apply_ui_from_state()

    @property
    def state(self) -> ZCutawayState:
        return self._state

    def set_state(self, state: ZCutawayState, *, emit: bool = False) -> None:
        if state == self._state:
            self._sync_checked_visual()
            return
        self._state = state
        self._apply_ui_from_state()
        if emit:
            self.state_changed.emit(self._state)

    def set_enabled_cutaway(self, enabled: bool, *, emit: bool = True) -> None:
        self.set_state(self._state.with_enabled(enabled), emit=emit)

    def set_cut_z(self, z_hu: float, *, auto_enable: bool = True, emit: bool = True) -> None:
        self.set_state(self._state.with_cut_z(z_hu, auto_enable=auto_enable), emit=emit)

    def nudge(self, delta_hu: float, *, emit: bool = True) -> None:
        self.set_state(self._state.nudged(delta_hu), emit=emit)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt API name
        delta = event.angleDelta().y()
        if delta != 0:
            step = DEFAULT_CUTAWAY_STEP_HU if delta > 0 else -DEFAULT_CUTAWAY_STEP_HU
            self.nudge(step, emit=True)
            event.accept()
            return
        super().wheelEvent(event)

    def _sync_checked_visual(self) -> None:
        self.blockSignals(True)
        self.setChecked(self._state.enabled)
        self.blockSignals(False)

    def _apply_ui_from_state(self) -> None:
        self._syncing = True
        try:
            s = self._state
            lo_i = int(math.floor(s.min_z_hu))
            hi_i = int(math.ceil(s.max_z_hu))
            val_i = int(round(s.cut_z_hu))
            self.z_slider.setRange(lo_i, hi_i)
            self.z_slider.setValue(val_i)
            self.z_spin.setRange(lo_i, hi_i)
            self.z_spin.setValue(val_i)
            self.enable_checkbox.setChecked(s.enabled)
            self.reset_button.setEnabled(s.enabled)
            if s.enabled:
                self.setText(f"Z-Cut {val_i}")
                self.setToolTip(
                    f"Z-Cutaway active: hiding geometry above Z = {val_i} HU in 2D & 3D "
                    "(scroll wheel to adjust ±64 HU; view-only, export unchanged)."
                )
            else:
                self.setText("Z-Cut")
                self.setToolTip(
                    "Z-Cutaway roof slicer: slice ceilings/roofs above a chosen Z height in 2D & 3D "
                    "(view-only, does not alter export)."
                )
            self._sync_checked_visual()
        finally:
            self._syncing = False

    def _on_enable_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self.set_state(self._state.with_enabled(checked), emit=True)

    def _on_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        self.set_state(self._state.with_cut_z(float(value), auto_enable=True), emit=True)

    def _on_spin_changed(self, value: int) -> None:
        if self._syncing:
            return
        self.set_state(self._state.with_cut_z(float(value), auto_enable=True), emit=True)

    def _on_mid_clicked(self) -> None:
        mid = 0.5 * (self._state.min_z_hu + self._state.max_z_hu)
        self.set_state(self._state.with_cut_z(mid, auto_enable=True), emit=True)


class ZCutawayController(QObject):
    """Keeps 2D ``MapEditor`` and 3D ``TerrainViewport3D`` Z-Cutaway state 1:1 synchronized."""

    state_changed = Signal(object)  # ZCutawayState

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = ZCutawayState()
        self._map_editor: Any = None
        self._viewport_3d: Any = None
        self._syncing = False

    @property
    def state(self) -> ZCutawayState:
        return self._state

    @property
    def effective_cut_z(self) -> float | None:
        return self._state.effective_cut_z()

    def attach_2d(self, map_editor: Any) -> None:
        self._map_editor = map_editor
        map_editor.z_cutaway_changed.connect(self._on_view_state_changed)
        map_editor.set_z_cutaway_state(self._state, emit=False)

    def attach_3d(self, viewport_3d: Any) -> None:
        self._viewport_3d = viewport_3d
        viewport_3d.z_cutaway_changed.connect(self._on_view_state_changed)
        viewport_3d.set_z_cutaway_state(self._state, emit=False)

    def set_state(self, state: ZCutawayState) -> None:
        if state == self._state:
            return
        self._syncing = True
        try:
            self._state = state
            if self._map_editor is not None:
                self._map_editor.set_z_cutaway_state(state, emit=False)
            if self._viewport_3d is not None:
                self._viewport_3d.set_z_cutaway_state(state, emit=False)
        finally:
            self._syncing = False
        self.state_changed.emit(self._state)

    def set_scene_bounds(
        self,
        min_z: float,
        max_z: float,
        *,
        reset_enabled: bool = True,
    ) -> None:
        self.set_state(self._state.with_bounds(min_z, max_z, reset_enabled=reset_enabled))

    def reset(self) -> None:
        self.set_state(self._state.reset())

    def _on_view_state_changed(self, state: object) -> None:
        if self._syncing or not isinstance(state, ZCutawayState):
            return
        self.set_state(state)


from .vmf_topdown_cpu import rasterize_cutaway_heightfield_cpu


def mount_z_cutaway_button_3d(viewport: Any, bar_layout: Any) -> ZCutawayHeaderButton:
    """Create and mount the 28 px ``Z-Cut`` header button onto a 3D viewport's controls bar."""
    btn = ZCutawayHeaderButton(viewport.controls_bar)
    btn.state_changed.connect(lambda st: viewport.set_z_cutaway_state(st, emit=True))
    bar_layout.addWidget(btn)
    return btn


__all__ = [
    "DEFAULT_CUTAWAY_STEP_HU",
    "ZCutawayController",
    "ZCutawayHeaderButton",
    "ZCutawayState",
    "mount_z_cutaway_button_3d",
    "rasterize_cutaway_heightfield_cpu",
]
