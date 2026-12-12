"""Live Atmosphere, Skybox, Fog & Tonemap Override panel for VMF scenes (VMF 2a).

Zero ``source.*`` or ``tools.*`` imports: works strictly with pure core DTOs
(:class:`core.scene.ResolvedVmfAtmosphere`, :class:`core.scene.VmfWorldOverrides`)
and emits Qt signals handled by :class:`ui.vmf_tools_presenter.VmfToolsPresenter`.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.scene import (
    COMMON_VMF_SKYBOXES,
    DEFAULT_SAFE_FARZ_HU,
    ResolvedVmfAtmosphere,
    VmfWorldOverrides,
    parse_source_color_quad,
    validate_skyname,
)

from .inspector_ui import inspector_field_label
from .studio_controls import StudioColorSwatch


class VmfAtmospherePanel(QWidget):
    """Compact non-destructive atmosphere/skybox/fog/tonemap editor for VMF mode (zero-Apply)."""

    world_overrides_changed = Signal(object, bool)  # (VmfWorldOverrides, record_history)
    fix_farz_requested = Signal()
    sync_sky_camera_fog_requested = Signal()
    reset_atmosphere_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._resolved: ResolvedVmfAtmosphere | None = None
        self._updating = False
        self._live_dirty = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.status_label = QLabel("No VMF scene loaded.", self)
        self.status_label.setObjectName("hintLabel")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)

        # Row 0: Skybox
        self.skyname_combo = QComboBox(self)
        self.skyname_combo.setEditable(True)
        for sky in COMMON_VMF_SKYBOXES:
            self.skyname_combo.addItem(sky)
        self.skyname_combo.setToolTip("world.skyname override (e.g. empsky_day3_, sky20, sky_day01_01)")
        grid.addWidget(inspector_field_label(self, "Skybox", min_width=0), 0, 0)
        grid.addWidget(self.skyname_combo, 0, 1, 1, 3)

        # Row 1: Sun Pitch / Yaw
        self.sun_pitch_spin = QDoubleSpinBox(self)
        self.sun_pitch_spin.setRange(-89.0, 0.0)
        self.sun_pitch_spin.setSingleStep(2.0)
        self.sun_pitch_spin.setDecimals(1)
        self.sun_pitch_spin.setSuffix("°")
        self.sun_pitch_spin.setValue(-46.0)
        self.sun_yaw_spin = QDoubleSpinBox(self)
        self.sun_yaw_spin.setRange(0.0, 359.9)
        self.sun_yaw_spin.setSingleStep(5.0)
        self.sun_yaw_spin.setDecimals(1)
        self.sun_yaw_spin.setSuffix("°")
        self.sun_yaw_spin.setValue(142.0)
        grid.addWidget(inspector_field_label(self, "Sun Pitch", min_width=0), 1, 0)
        grid.addWidget(self.sun_pitch_spin, 1, 1)
        grid.addWidget(inspector_field_label(self, "Sun Yaw", min_width=0), 1, 2)
        grid.addWidget(self.sun_yaw_spin, 1, 3)

        # Row 2: Sun _light StudioColorSwatch
        self.sun_light_color = StudioColorSwatch(include_intensity=True, show_text=True, parent=self)
        self.sun_light_color.text_edit.setPlaceholderText("255 222 170 450")
        self.sun_light_edit = self.sun_light_color.text_edit
        self.sun_light_swatch = self.sun_light_color.swatch_button
        grid.addWidget(inspector_field_label(self, "Sun _light", min_width=0), 2, 0)
        grid.addWidget(self.sun_light_color, 2, 1, 1, 3)

        # Row 3: Ambient _ambient StudioColorSwatch
        self.ambient_color = StudioColorSwatch(include_intensity=True, show_text=True, parent=self)
        self.ambient_color.text_edit.setPlaceholderText("142 174 210 220")
        self.ambient_edit = self.ambient_color.text_edit
        self.ambient_swatch = self.ambient_color.swatch_button
        grid.addWidget(inspector_field_label(self, "Ambient", min_width=0), 3, 0)
        grid.addWidget(self.ambient_color, 3, 1, 1, 3)

        # Row 4: env_sun toggle + StudioColorSwatch
        self.env_sun_cb = QCheckBox("env_sun", self)
        self.env_sun_color_widget = StudioColorSwatch(include_intensity=False, show_text=True, parent=self)
        self.env_sun_color_widget.text_edit.setPlaceholderText("244 214 166")
        self.env_sun_color_edit = self.env_sun_color_widget.text_edit
        self.env_sun_swatch = self.env_sun_color_widget.swatch_button
        grid.addWidget(self.env_sun_cb, 4, 0)
        grid.addWidget(self.env_sun_color_widget, 4, 1, 1, 3)

        # Row 5: Fog enable + Master + fogcolor
        fog_flags_row = QHBoxLayout()
        fog_flags_row.setContentsMargins(0, 0, 0, 0)
        fog_flags_row.setSpacing(8)
        self.fog_enable_cb = QCheckBox("Fog On", self)
        self.fog_master_cb = QCheckBox("Master (sf=1)", self)
        self.fog_master_cb.setToolTip("Hard Source Engine Rule: env_fog_controller must set spawnflags=1 (Master).")
        self.sky_cam_sync_cb = QCheckBox("Sync sky_camera", self)
        self.sky_cam_sync_cb.setToolTip("Keep sky_camera fog distances 1:1 unscaled with env_fog_controller.")
        fog_flags_row.addWidget(self.fog_enable_cb)
        fog_flags_row.addWidget(self.fog_master_cb)
        fog_flags_row.addWidget(self.sky_cam_sync_cb)
        fog_flags_row.addStretch(1)
        grid.addLayout(fog_flags_row, 5, 0, 1, 4)

        # Row 6: Fog color StudioColorSwatch
        self.fog_color_widget = StudioColorSwatch(include_intensity=False, show_text=True, parent=self)
        self.fog_color_widget.text_edit.setPlaceholderText("174 202 230")
        self.fog_color_edit = self.fog_color_widget.text_edit
        self.fog_swatch = self.fog_color_widget.swatch_button
        grid.addWidget(inspector_field_label(self, "Fog RGB", min_width=0), 6, 0)
        grid.addWidget(self.fog_color_widget, 6, 1, 1, 3)

        # Row 7: Fog Start / End
        self.fog_start_spin = QDoubleSpinBox(self)
        self.fog_start_spin.setRange(0.0, 100000.0)
        self.fog_start_spin.setSingleStep(500.0)
        self.fog_start_spin.setDecimals(0)
        self.fog_start_spin.setSuffix(" HU")
        self.fog_end_spin = QDoubleSpinBox(self)
        self.fog_end_spin.setRange(256.0, 150000.0)
        self.fog_end_spin.setSingleStep(1000.0)
        self.fog_end_spin.setDecimals(0)
        self.fog_end_spin.setSuffix(" HU")
        grid.addWidget(inspector_field_label(self, "Fog Start", min_width=0), 7, 0)
        grid.addWidget(self.fog_start_spin, 7, 1)
        grid.addWidget(inspector_field_label(self, "Fog End", min_width=0), 7, 2)
        grid.addWidget(self.fog_end_spin, 7, 3)

        # Row 8: Fog density + farz
        self.fog_density_spin = QDoubleSpinBox(self)
        self.fog_density_spin.setRange(0.0, 1.0)
        self.fog_density_spin.setSingleStep(0.05)
        self.fog_density_spin.setDecimals(2)
        self.fog_density_spin.setValue(0.82)
        self.farz_spin = QSpinBox(self)
        self.farz_spin.setRange(-1, 262144)
        self.farz_spin.setSingleStep(4096)
        self.farz_spin.setSuffix(" HU")
        self.farz_spin.setToolTip(
            "Hard Source Engine Rule: must be >= 49152 HU (never -1, which clips large Empires maps to black)."
        )
        grid.addWidget(inspector_field_label(self, "Max Dens.", min_width=0), 8, 0)
        grid.addWidget(self.fog_density_spin, 8, 1)
        grid.addWidget(inspector_field_label(self, "Far-Z", min_width=0), 8, 2)
        grid.addWidget(self.farz_spin, 8, 3)

        # Row 9: Tonemap (Min/Max Exposure + Bloom)
        tm_row = QHBoxLayout()
        tm_row.setContentsMargins(0, 0, 0, 0)
        tm_row.setSpacing(4)
        self.tm_min_spin = QDoubleSpinBox(self)
        self.tm_min_spin.setRange(0.1, 4.0)
        self.tm_min_spin.setSingleStep(0.05)
        self.tm_min_spin.setDecimals(2)
        self.tm_min_spin.setPrefix("Min ")
        self.tm_max_spin = QDoubleSpinBox(self)
        self.tm_max_spin.setRange(0.1, 4.0)
        self.tm_max_spin.setSingleStep(0.05)
        self.tm_max_spin.setDecimals(2)
        self.tm_max_spin.setPrefix("Max ")
        self.tm_bloom_spin = QDoubleSpinBox(self)
        self.tm_bloom_spin.setRange(0.0, 2.0)
        self.tm_bloom_spin.setSingleStep(0.05)
        self.tm_bloom_spin.setDecimals(2)
        self.tm_bloom_spin.setPrefix("Blm ")
        tm_row.addWidget(self.tm_min_spin)
        tm_row.addWidget(self.tm_max_spin)
        tm_row.addWidget(self.tm_bloom_spin)
        grid.addWidget(inspector_field_label(self, "Tonemap", min_width=0), 9, 0)
        grid.addLayout(tm_row, 9, 1, 1, 3)

        root.addLayout(grid)

        # 1-Click Hard Source Engine Rule buttons
        fix_row = QHBoxLayout()
        fix_row.setContentsMargins(0, 0, 0, 0)
        fix_row.setSpacing(6)
        self.fix_farz_btn = QPushButton("Fix farz (≥ 49152 HU)", self)
        self.fix_farz_btn.setToolTip(
            "Set fogenable=1, Master spawnflags=1, and safe farz >= max(49152, 3D diagonal + 8192 HU)."
        )
        self.fix_farz_btn.clicked.connect(self.fix_farz_requested.emit)
        self.sync_sky_cam_btn = QPushButton("Sync sky_camera Fog (1:1)", self)
        self.sync_sky_cam_btn.setToolTip(
            "Lock sky_camera fog distances to exact undivided world-unit env_fog_controller values (never /16)."
        )
        self.sync_sky_cam_btn.clicked.connect(self.sync_sky_camera_fog_requested.emit)
        fix_row.addWidget(self.fix_farz_btn, 1)
        fix_row.addWidget(self.sync_sky_cam_btn, 1)
        root.addLayout(fix_row)

        # Reset button (zero Apply button: every edit previews live and commits 1 Undo on finish)
        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 0, 0, 0)
        act_row.setSpacing(6)
        self.reset_btn = QPushButton("Reset Atmosphere", self)
        self.reset_btn.setToolTip("Revert world_overrides back to untouched base VMF atmosphere.")
        self.reset_btn.clicked.connect(self.reset_atmosphere_requested.emit)
        act_row.addWidget(self.reset_btn, 1)
        root.addLayout(act_row)

        self._connect_live_signals()
        self.set_atmosphere(None)

    def _connect_live_signals(self) -> None:
        self.skyname_combo.activated.connect(lambda _idx: self._emit_change(record_history=True))
        if self.skyname_combo.lineEdit() is not None:
            self.skyname_combo.lineEdit().editingFinished.connect(
                lambda: self._emit_change(record_history=True)
            )
        for spin in (
            self.sun_pitch_spin,
            self.sun_yaw_spin,
            self.fog_start_spin,
            self.fog_end_spin,
            self.fog_density_spin,
            self.farz_spin,
            self.tm_min_spin,
            self.tm_max_spin,
            self.tm_bloom_spin,
        ):
            spin.valueChanged.connect(self._on_spin_live_changed)
            spin.editingFinished.connect(self._on_spin_editing_finished)
        for cb in (self.env_sun_cb, self.fog_enable_cb, self.fog_master_cb, self.sky_cam_sync_cb):
            cb.toggled.connect(lambda _checked: self._emit_change(record_history=True))
        for sw in (
            self.sun_light_color,
            self.ambient_color,
            self.env_sun_color_widget,
            self.fog_color_widget,
        ):
            sw.colorPreviewed.connect(self._on_color_previewed)
            sw.colorCommitted.connect(self._on_color_committed)
            sw.text_edit.textEdited.connect(self._on_color_text_edited)

    def _on_spin_live_changed(self, _value: object) -> None:
        if self._updating or self._resolved is None:
            return
        self._live_dirty = True
        self._emit_change(record_history=False)

    def _on_spin_editing_finished(self) -> None:
        if self._updating or self._resolved is None or not self._live_dirty:
            return
        self._live_dirty = False
        self._emit_change(record_history=True)

    def _on_color_previewed(self, _text: str) -> None:
        if self._updating or self._resolved is None:
            return
        self._live_dirty = True
        self._emit_change(record_history=False)

    def _on_color_committed(self, _text: str) -> None:
        if self._updating or self._resolved is None:
            return
        self._live_dirty = False
        self._emit_change(record_history=True)

    def _on_color_text_edited(self, text: str) -> None:
        if self._updating or self._resolved is None:
            return
        if parse_source_color_quad(text) is not None:
            self._live_dirty = True
            self._emit_change(record_history=False)

    def set_atmosphere(self, resolved: ResolvedVmfAtmosphere | None) -> None:
        self._resolved = resolved
        self._live_dirty = False
        enabled = resolved is not None
        for w in (
            self.skyname_combo,
            self.sun_pitch_spin,
            self.sun_yaw_spin,
            self.sun_light_color,
            self.ambient_color,
            self.env_sun_cb,
            self.env_sun_color_widget,
            self.fog_enable_cb,
            self.fog_master_cb,
            self.sky_cam_sync_cb,
            self.fog_color_widget,
            self.fog_start_spin,
            self.fog_end_spin,
            self.fog_density_spin,
            self.farz_spin,
            self.tm_min_spin,
            self.tm_max_spin,
            self.tm_bloom_spin,
            self.fix_farz_btn,
            self.sync_sky_cam_btn,
        ):
            w.setEnabled(enabled)
        self.reset_btn.setEnabled(bool(resolved is not None and resolved.has_overrides))

        if resolved is None:
            self.status_label.setText("No VMF scene loaded.")
            return

        self._updating = True
        try:
            idx = self.skyname_combo.findText(resolved.skyname)
            if idx >= 0:
                self.skyname_combo.setCurrentIndex(idx)
            else:
                self.skyname_combo.setEditText(resolved.skyname)
            self.sun_pitch_spin.setValue(float(resolved.sun_pitch))
            self.sun_yaw_spin.setValue(float(resolved.sun_yaw) % 360.0)
            self.sun_light_color.set_color_string(resolved.sun_light)
            self.ambient_color.set_color_string(resolved.ambient_light)
            self.env_sun_cb.setChecked(bool(resolved.env_sun_enabled))
            self.env_sun_color_widget.set_color_string(resolved.env_sun_color)
            self.fog_enable_cb.setChecked(bool(resolved.fog_enabled))
            self.fog_master_cb.setChecked(bool(resolved.fog_master))
            self.sky_cam_sync_cb.setChecked(bool(resolved.sync_sky_camera_fog))
            self.fog_color_widget.set_color_string(resolved.fog_color)
            self.fog_start_spin.setValue(float(resolved.fog_start_hu))
            self.fog_end_spin.setValue(float(resolved.fog_end_hu))
            self.fog_density_spin.setValue(float(resolved.fog_max_density))
            self.farz_spin.setValue(int(resolved.farz_hu) if resolved.farz_hu is not None else -1)
            self.tm_min_spin.setValue(float(resolved.tonemap_min_exposure))
            self.tm_max_spin.setValue(float(resolved.tonemap_max_exposure))
            self.tm_bloom_spin.setValue(float(resolved.tonemap_bloom_scale))
        finally:
            self._updating = False

        safe_min = max(DEFAULT_SAFE_FARZ_HU, resolved.recommended_safe_farz_hu)
        self.fix_farz_btn.setText(f"Fix farz (≥ {safe_min:,} HU)")
        sky_cam_note = (
            f"3D skybox (1:{resolved.sky_camera_scale or 16:g})"
            if resolved.has_sky_camera
            else "no sky_camera"
        )
        ov_tag = " · Override active" if resolved.has_overrides else " · Base VMF"
        if resolved.farz_is_safe:
            self.status_label.setText(f"Far-Z OK ({resolved.farz_hu:,} HU) · {sky_cam_note}{ov_tag}")
        else:
            cur_fz = str(resolved.farz_hu) if resolved.farz_hu is not None else "unset"
            self.status_label.setText(
                f"⚠ Unsafe farz ({cur_fz}; need ≥ {safe_min:,} HU + Master) · {sky_cam_note}{ov_tag}"
            )

    def build_overrides(self) -> VmfWorldOverrides:
        """Build a validated :class:`VmfWorldOverrides` snapshot from the current panel controls."""

        raw_sky = self.skyname_combo.currentText().strip()
        sky = validate_skyname(raw_sky) if raw_sky else None
        f_start = float(self.fog_start_spin.value())
        f_end = max(f_start + 256.0, float(self.fog_end_spin.value()))
        return VmfWorldOverrides(
            skyname=sky,
            sun_pitch=float(self.sun_pitch_spin.value()),
            sun_yaw=float(self.sun_yaw_spin.value()),
            sun_light=self.sun_light_edit.text().strip() or None,
            ambient_light=self.ambient_edit.text().strip() or None,
            env_sun_enabled=bool(self.env_sun_cb.isChecked()),
            env_sun_color=self.env_sun_color_edit.text().strip() or None,
            fog_enabled=bool(self.fog_enable_cb.isChecked()),
            fog_master=bool(self.fog_master_cb.isChecked()),
            fog_color=self.fog_color_edit.text().strip() or None,
            fog_start=f_start,
            fog_end=f_end,
            fog_max_density=float(self.fog_density_spin.value()),
            farz=int(self.farz_spin.value()),
            sync_sky_camera_fog=bool(self.sky_cam_sync_cb.isChecked()),
            tonemap_min_exposure=float(self.tm_min_spin.value()),
            tonemap_max_exposure=float(self.tm_max_spin.value()),
            tonemap_bloom_scale=float(self.tm_bloom_spin.value()),
        )

    def _emit_change(self, *, record_history: bool) -> None:
        if self._updating or self._resolved is None:
            return
        try:
            ov = self.build_overrides()
        except ValueError as exc:
            self.status_label.setText(f"⚠ {exc}")
            return
        self.world_overrides_changed.emit(ov, bool(record_history))


__all__ = ["VmfAtmospherePanel"]
