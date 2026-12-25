"""Studio inline selection editor & active placement chip for Blender ``.mprefab`` objects.

Mounted inside :class:`~ui.selection_context_bar.SelectionContextBar` (when one
``SelectionKind.MPREFAB`` is selected) and :class:`~ui.tool_options_bar.MapToolOptionsBar`
(when placing an ``.mprefab`` in 2D/3D).

Zero ``source.*``, ``srctools``, or ``tools.*`` imports.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core import (
    MPREFAB_SCALE_DEFAULT,
    MPREFAB_SCALE_MAX,
    MPREFAB_SCALE_MIN,
    MPREFAB_SCALE_STEP,
    MprefabDefinition,
    MprefabInstance,
    quantize_mprefab_scale,
)

from .tool_option_icons import bar_divider, make_scrub_slider


class MprefabInlineEditor(QWidget):
    """Compact bottom-bar inline editor for a selected placed ``.mprefab`` instance."""

    yaw_changed = Signal(float)
    z_offset_changed = Signal(float)
    scale_previewed = Signal(float)
    scale_committed = Signal(float)
    scale_cancelled = Signal()
    solid_toggled = Signal(bool)
    vis_toggled = Signal(bool)
    zones_toggled = Signal(bool)
    carve_pocket_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._syncing = False
        self._current_instance_id: str | None = None
        self._current_definition: MprefabDefinition | None = None
        self._yaw_degrees: float = 0.0
        self._z_offset_hu: float = 0.0
        self._scale: float = MPREFAB_SCALE_DEFAULT

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.dims_label = QLabel("", self)
        self.dims_label.setObjectName("toolOptionMuted")
        self.dims_label.setToolTip("Prefab footprint dimensions in Hammer Units (X × Y × Z).")

        self.rot_m15_btn = QToolButton(self)
        self.rot_m15_btn.setObjectName("toolOptionChip")
        self.rot_m15_btn.setText("-15°")
        self.rot_m15_btn.setFixedHeight(26)
        self.rot_m15_btn.setToolTip("Rotate prefab -15° ([).")
        self.rot_m15_btn.clicked.connect(lambda: self._nudge_yaw(-15.0))

        self.yaw_slider = make_scrub_slider(
            self,
            minimum=0,
            maximum=23,
            value=0,
            width=78,
            tooltip="Prefab yaw orientation in 15° increments (drag, scroll, or [ / ]).",
            default_value=0,
        )
        self.yaw_slider.valueChanged.connect(self._on_yaw_slider_changed)

        self.rot_p15_btn = QToolButton(self)
        self.rot_p15_btn.setObjectName("toolOptionChip")
        self.rot_p15_btn.setText("+15°")
        self.rot_p15_btn.setFixedHeight(26)
        self.rot_p15_btn.setToolTip("Rotate prefab +15° (]).")
        self.rot_p15_btn.clicked.connect(lambda: self._nudge_yaw(15.0))

        self.z_slider = make_scrub_slider(
            self,
            minimum=-16,
            maximum=32,
            value=0,
            width=76,
            tooltip="Vertical Z-offset relative to terrain ground in 16 HU steps.",
            default_value=0,
        )
        self.z_slider.valueChanged.connect(self._on_z_slider_changed)

        self.ground_btn = QToolButton(self)
        self.ground_btn.setObjectName("toolOptionChip")
        self.ground_btn.setText("Z=0")
        self.ground_btn.setFixedHeight(26)
        self.ground_btn.setToolTip("Reset Z-offset to terrain ground (0 HU).")
        self.ground_btn.clicked.connect(self._reset_ground)

        self.scale_slider = make_scrub_slider(
            self,
            minimum=int(round(MPREFAB_SCALE_MIN / MPREFAB_SCALE_STEP)),
            maximum=int(round(MPREFAB_SCALE_MAX / MPREFAB_SCALE_STEP)),
            value=int(round(MPREFAB_SCALE_DEFAULT / MPREFAB_SCALE_STEP)),
            width=84,
            tooltip="True uniform scale (0.05 grid, 0.25×–4.00×; drag previews live, release commits 1 Undo, Esc cancels).",
            default_value=int(round(MPREFAB_SCALE_DEFAULT / MPREFAB_SCALE_STEP)),
        )
        self.scale_slider.set_numeric_mapping(MPREFAB_SCALE_STEP, offset=0.0, decimals=2)
        self.scale_slider.valueChanged.connect(self._on_scale_slider_changed)
        self.scale_slider.sliderReleased.connect(self._on_scale_slider_released)
        self.scale_slider.sliderCancelled.connect(self._on_scale_slider_cancelled)

        self.scale_reset_btn = QToolButton(self)
        self.scale_reset_btn.setObjectName("toolOptionChip")
        self.scale_reset_btn.setText("1.0×")
        self.scale_reset_btn.setFixedHeight(26)
        self.scale_reset_btn.setToolTip("Reset .mprefab scale to 1.00× (zero-overhead fast-path).")
        self.scale_reset_btn.clicked.connect(self._reset_scale)

        self.solid_btn = self._make_toggle_chip("Solid", "Export solid VPhysics collision and register as Empires build obstacle.")
        self.solid_btn.toggled.connect(self._on_solid_toggled)

        self.vis_btn = self._make_toggle_chip("VIS", "Export inscribed tools/toolsnodraw VIS blockers (mapire_mprefab_vis).")
        self.vis_btn.toggled.connect(self._on_vis_toggled)

        self.zones_btn = self._make_toggle_chip("Zones", "Export manifest Empires gameplay / clip / nav zones.")
        self.zones_btn.toggled.connect(self._on_zones_toggled)

        self.carve_pocket_button = QPushButton("Carve Cliff Pocket", self)
        self.carve_pocket_button.setObjectName("toolOptionAction")
        self.carve_pocket_button.setFixedHeight(26)
        self.carve_pocket_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.carve_pocket_button.setToolTip(
            "Flatten a clean Z=0 pad under this prefab and carve a U-shaped cliff pocket into steep slopes (1 Undo step)."
        )
        self.carve_pocket_button.clicked.connect(self.carve_pocket_requested)

        for widget in (
            self.dims_label,
            bar_divider(self),
            self.rot_m15_btn,
            self.yaw_slider,
            self.rot_p15_btn,
            bar_divider(self),
            self.z_slider,
            self.ground_btn,
            bar_divider(self),
            self.scale_slider,
            self.scale_reset_btn,
            bar_divider(self),
            self.solid_btn,
            self.vis_btn,
            self.zones_btn,
            bar_divider(self),
            self.carve_pocket_button,
        ):
            layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)

        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setVisible(False)
        self._refresh_slider_labels()

    def _make_toggle_chip(self, label: str, tip: str) -> QToolButton:
        btn = QToolButton(self)
        btn.setObjectName("toolOptionChip")
        btn.setText(label)
        btn.setCheckable(True)
        btn.setChecked(True)
        btn.setFixedHeight(26)
        btn.setToolTip(tip)
        return btn

    def set_mprefab(
        self,
        instance: MprefabInstance | None,
        definition: MprefabDefinition | None = None,
        *,
        can_carve_pocket: bool = True,
    ) -> bool:
        if instance is None:
            self._current_instance_id = None
            self._current_definition = None
            self.setVisible(False)
            return False
        self._syncing = True
        try:
            self._current_instance_id = instance.instance_id
            self._current_definition = definition
            self._yaw_degrees = float(instance.yaw_degrees) % 360.0
            self._z_offset_hu = float(instance.z_offset_hu)
            self._scale = quantize_mprefab_scale(getattr(instance, "scale", 1.0))
            if definition is not None:
                self.vis_btn.setEnabled(bool(definition.vis_blockers))
                self.zones_btn.setEnabled(bool(definition.zones))
            else:
                self.dims_label.setText(instance.asset_id)
                self.vis_btn.setEnabled(True)
                self.zones_btn.setEnabled(True)
            yaw_step = int(round(self._yaw_degrees / 15.0)) % 24
            z_step = max(-16, min(32, int(round(self._z_offset_hu / 16.0))))
            scale_tick = int(round(self._scale / MPREFAB_SCALE_STEP))
            self.yaw_slider.setValue(yaw_step)
            self.z_slider.setValue(z_step)
            self.scale_slider.setValue(scale_tick)
            self.solid_btn.setChecked(bool(instance.solid))
            self.vis_btn.setChecked(bool(instance.emit_vis_blockers))
            self.zones_btn.setChecked(bool(instance.emit_zones))
            self.carve_pocket_button.setVisible(bool(can_carve_pocket))
            self._refresh_slider_labels()
        finally:
            self._syncing = False
        self.setVisible(True)
        return True

    def _refresh_slider_labels(self) -> None:
        self.yaw_slider.set_display_text("Yaw", f"{self._yaw_degrees:.0f}°")
        self.z_slider.set_display_text("Z", f"{self._z_offset_hu:+.0f}")
        self.scale_slider.set_display_text("Scale", f"{self._scale:.2f}×")
        if self._current_definition is not None:
            sx, sy, sz = self._current_definition.size_hu
            s = self._scale
            self.dims_label.setText(f"{sx * s:.0f}×{sy * s:.0f}×{sz * s:.0f} HU")

    def _nudge_yaw(self, delta_deg: float) -> None:
        if self._current_instance_id is None:
            return
        self._yaw_degrees = (self._yaw_degrees + float(delta_deg)) % 360.0
        self._syncing = True
        try:
            self.yaw_slider.setValue(int(round(self._yaw_degrees / 15.0)) % 24)
            self._refresh_slider_labels()
        finally:
            self._syncing = False
        self.yaw_changed.emit(self._yaw_degrees)

    def _on_yaw_slider_changed(self, step: int) -> None:
        if self._syncing:
            return
        self._yaw_degrees = (float(step) * 15.0) % 360.0
        self._refresh_slider_labels()
        self.yaw_changed.emit(self._yaw_degrees)

    def _on_z_slider_changed(self, step: int) -> None:
        if self._syncing:
            return
        self._z_offset_hu = float(step) * 16.0
        self._refresh_slider_labels()
        self.z_offset_changed.emit(self._z_offset_hu)

    def _reset_ground(self) -> None:
        if self._current_instance_id is None:
            return
        self._z_offset_hu = 0.0
        self._syncing = True
        try:
            self.z_slider.setValue(0)
            self._refresh_slider_labels()
        finally:
            self._syncing = False
        self.z_offset_changed.emit(0.0)

    def _on_scale_slider_changed(self, tick: int) -> None:
        if self._syncing:
            return
        self._scale = quantize_mprefab_scale(float(tick) * MPREFAB_SCALE_STEP)
        self._refresh_slider_labels()
        if self.scale_slider.isSliderDown():
            self.scale_previewed.emit(self._scale)
        else:
            self.scale_committed.emit(self._scale)

    def _on_scale_slider_released(self) -> None:
        if self._syncing or self._current_instance_id is None:
            return
        self._scale = quantize_mprefab_scale(float(self.scale_slider.value()) * MPREFAB_SCALE_STEP)
        self._refresh_slider_labels()
        self.scale_committed.emit(self._scale)

    def _on_scale_slider_cancelled(self, tick: int) -> None:
        self._scale = quantize_mprefab_scale(float(tick) * MPREFAB_SCALE_STEP)
        self._refresh_slider_labels()
        self.scale_cancelled.emit()

    def _reset_scale(self) -> None:
        if self._current_instance_id is None:
            return
        self._scale = MPREFAB_SCALE_DEFAULT
        self._syncing = True
        try:
            self.scale_slider.setValue(int(round(MPREFAB_SCALE_DEFAULT / MPREFAB_SCALE_STEP)))
            self._refresh_slider_labels()
        finally:
            self._syncing = False
        self.scale_committed.emit(MPREFAB_SCALE_DEFAULT)

    def _on_solid_toggled(self, checked: bool) -> None:
        if not self._syncing:
            self.solid_toggled.emit(bool(checked))

    def _on_vis_toggled(self, checked: bool) -> None:
        if not self._syncing:
            self.vis_toggled.emit(bool(checked))

    def _on_zones_toggled(self, checked: bool) -> None:
        if not self._syncing:
            self.zones_toggled.emit(bool(checked))


class MprefabPlacementChip(QWidget):
    """Compact studio banner shown inside ``MapToolOptionsBar`` while placing a Blender ``.mprefab``."""

    yaw_changed = Signal(float)
    z_offset_changed = Signal(float)
    scale_changed = Signal(float)
    line_mode_toggled = Signal(bool)
    library_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._syncing = False
        self._asset_id: str | None = None
        self._yaw_degrees: float = 0.0
        self._z_offset_hu: float = 0.0
        self._scale: float = MPREFAB_SCALE_DEFAULT

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.name_label = QLabel("Prefab", self)
        self.name_label.setObjectName("toolOptionChip")
        self.name_label.setFixedHeight(26)
        self.name_label.setStyleSheet(
            "padding: 0 8px; border-radius: 5px; background: rgba(56, 189, 248, 0.16); "
            "border: 1px solid rgba(56, 189, 248, 0.45); color: #e2f5ff; font-weight: 600;"
        )

        self.rot_m15_btn = QToolButton(self)
        self.rot_m15_btn.setObjectName("toolOptionChip")
        self.rot_m15_btn.setText("-15°")
        self.rot_m15_btn.setFixedHeight(26)
        self.rot_m15_btn.clicked.connect(lambda: self.nudge_yaw(-15.0))

        self.yaw_slider = make_scrub_slider(
            self,
            minimum=0,
            maximum=23,
            value=0,
            width=74,
            tooltip="Placement yaw in 15° steps ([ / ]).",
            default_value=0,
        )
        self.yaw_slider.valueChanged.connect(self._on_yaw_changed)

        self.rot_p15_btn = QToolButton(self)
        self.rot_p15_btn.setObjectName("toolOptionChip")
        self.rot_p15_btn.setText("+15°")
        self.rot_p15_btn.setFixedHeight(26)
        self.rot_p15_btn.clicked.connect(lambda: self.nudge_yaw(15.0))

        self.rot_90_btn = QToolButton(self)
        self.rot_90_btn.setObjectName("toolOptionChip")
        self.rot_90_btn.setText("+90°")
        self.rot_90_btn.setFixedHeight(26)
        self.rot_90_btn.setToolTip("Quick 90° turn for walls & L-corners (R / Shift+R).")
        self.rot_90_btn.clicked.connect(lambda: self.nudge_yaw(90.0))

        self.line_mode_btn = QToolButton(self)
        self.line_mode_btn.setObjectName("toolOptionChip")
        self.line_mode_btn.setText("Line")
        self.line_mode_btn.setCheckable(True)
        self.line_mode_btn.setFixedHeight(26)
        self.line_mode_btn.setToolTip("Row/Wall build mode: click start, move mouse, click end to place a flush row in 1 Undo step.")
        self.line_mode_btn.toggled.connect(self.line_mode_toggled)

        self.z_slider = make_scrub_slider(
            self,
            minimum=-16,
            maximum=32,
            value=0,
            width=70,
            tooltip="Placement vertical Z-offset in 16 HU steps (PgUp / PgDn).",
            default_value=0,
        )
        self.z_slider.valueChanged.connect(self._on_z_changed)

        self.scale_slider = make_scrub_slider(
            self,
            minimum=int(round(MPREFAB_SCALE_MIN / MPREFAB_SCALE_STEP)),
            maximum=int(round(MPREFAB_SCALE_MAX / MPREFAB_SCALE_STEP)),
            value=int(round(MPREFAB_SCALE_DEFAULT / MPREFAB_SCALE_STEP)),
            width=82,
            tooltip="Live placement ghost scale (0.05 steps, 0.25×–4.00×).",
            default_value=int(round(MPREFAB_SCALE_DEFAULT / MPREFAB_SCALE_STEP)),
        )
        self.scale_slider.set_numeric_mapping(MPREFAB_SCALE_STEP, offset=0.0, decimals=2)
        self.scale_slider.valueChanged.connect(self._on_scale_changed)

        self.scale_reset_btn = QToolButton(self)
        self.scale_reset_btn.setObjectName("toolOptionChip")
        self.scale_reset_btn.setText("1.0×")
        self.scale_reset_btn.setFixedHeight(26)
        self.scale_reset_btn.setToolTip("Reset placement scale to 1.00×.")
        self.scale_reset_btn.clicked.connect(lambda: self.set_scale(MPREFAB_SCALE_DEFAULT, emit=True))

        self.library_button = QPushButton("Change…", self)
        self.library_button.setObjectName("toolOptionAction")
        self.library_button.setFixedHeight(26)
        self.library_button.clicked.connect(self.library_requested)

        self.done_button = QToolButton(self)
        self.done_button.setObjectName("toolOptionChip")
        self.done_button.setText("Done")
        self.done_button.setFixedHeight(26)
        self.done_button.setToolTip("Exit Blender Prefab placement mode (Esc).")
        self.done_button.clicked.connect(self.cancel_requested)

        for w in (
            self.name_label,
            self.rot_m15_btn,
            self.yaw_slider,
            self.rot_p15_btn,
            self.rot_90_btn,
            self.line_mode_btn,
            self.z_slider,
            self.scale_slider,
            self.scale_reset_btn,
            self.library_button,
            self.done_button,
        ):
            layout.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)

        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setVisible(False)
        self._refresh_labels()

    @property
    def active_asset_id(self) -> str | None:
        return self._asset_id

    @property
    def yaw_degrees(self) -> float:
        return self._yaw_degrees

    @property
    def z_offset_hu(self) -> float:
        return self._z_offset_hu

    @property
    def scale_factor(self) -> float:
        return self._scale

    def set_scale(self, scale: float, *, emit: bool = False) -> float:
        q_scale = quantize_mprefab_scale(scale)
        self._scale = q_scale
        self._syncing = True
        try:
            self.scale_slider.setValue(int(round(q_scale / MPREFAB_SCALE_STEP)))
            self._refresh_labels()
        finally:
            self._syncing = False
        if emit:
            self.scale_changed.emit(q_scale)
        return q_scale

    def set_active_prefab(
        self,
        asset_id: str | None,
        *,
        yaw_degrees: float | None = None,
        z_offset_hu: float | None = None,
        scale: float | None = None,
    ) -> None:
        self._syncing = True
        try:
            self._asset_id = asset_id or None
            if yaw_degrees is not None:
                self._yaw_degrees = float(yaw_degrees) % 360.0
                self.yaw_slider.setValue(int(round(self._yaw_degrees / 15.0)) % 24)
            if z_offset_hu is not None:
                self._z_offset_hu = float(z_offset_hu)
                self.z_slider.setValue(max(-16, min(32, int(round(self._z_offset_hu / 16.0)))))
            if scale is not None:
                self._scale = quantize_mprefab_scale(scale)
                self.scale_slider.setValue(int(round(self._scale / MPREFAB_SCALE_STEP)))
            if self._asset_id:
                short = self._asset_id if len(self._asset_id) <= 20 else f"{self._asset_id[:19]}…"
                self.name_label.setText(f"Prefab: {short}")
                self.name_label.setToolTip(f"Click in 2D/3D viewport to place {self._asset_id} ([ / ] rotate, Esc cancel).")
            self._refresh_labels()
        finally:
            self._syncing = False
        self.setVisible(self._asset_id is not None)

    def nudge_yaw(self, delta_deg: float) -> float:
        self._yaw_degrees = (self._yaw_degrees + float(delta_deg)) % 360.0
        self._syncing = True
        try:
            self.yaw_slider.setValue(int(round(self._yaw_degrees / 15.0)) % 24)
            self._refresh_labels()
        finally:
            self._syncing = False
        self.yaw_changed.emit(self._yaw_degrees)
        return self._yaw_degrees

    def nudge_z_offset(self, delta_hu: float) -> float:
        self._z_offset_hu = max(-512.0, min(2048.0, self._z_offset_hu + float(delta_hu)))
        self._syncing = True
        try:
            self.z_slider.setValue(max(-16, min(32, int(round(self._z_offset_hu / 16.0)))))
            self._refresh_labels()
        finally:
            self._syncing = False
        self.z_offset_changed.emit(self._z_offset_hu)
        return self._z_offset_hu

    def _refresh_labels(self) -> None:
        self.yaw_slider.set_display_text("Yaw", f"{self._yaw_degrees:.0f}°")
        self.z_slider.set_display_text("Z", f"{self._z_offset_hu:+.0f}")
        self.scale_slider.set_display_text("Scale", f"{self._scale:.2f}×")

    def _on_yaw_changed(self, step: int) -> None:
        if self._syncing:
            return
        self._yaw_degrees = (float(step) * 15.0) % 360.0
        self._refresh_labels()
        self.yaw_changed.emit(self._yaw_degrees)

    def _on_z_changed(self, step: int) -> None:
        if self._syncing:
            return
        self._z_offset_hu = float(step) * 16.0
        self._refresh_labels()
        self.z_offset_changed.emit(self._z_offset_hu)

    def _on_scale_changed(self, tick: int) -> None:
        if self._syncing:
            return
        self._scale = quantize_mprefab_scale(float(tick) * MPREFAB_SCALE_STEP)
        self._refresh_labels()
        self.scale_changed.emit(self._scale)


__all__ = [
    "MprefabInlineEditor",
    "MprefabPlacementChip",
]
