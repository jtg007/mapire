"""VMF World & Style Studio Tab widget: Segmented Atmosphere | Materials & UV | Visibility.

Strictly free of ``source.*`` or ``tools.*`` imports. Uses Precision Studio Elevated Cards,
a Cross-Tab ``SelectionContextBanner``, and ``StudioSegmentedBar`` over ``ActivePageStack``
to eliminate endless scrolling.
"""

from __future__ import annotations

from collections import Counter

from PySide6.QtCore import QSettings, QSize, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.scene import FaceMaterialOverride, VmfOverlaySceneBackend, VmfPickedFaceInfo, resolve_vmf_atmosphere

from .collapsible_drawer import ActivePageStack, CollapsibleAdvancedSection
from .inspector_ui import inspector_field_label, inspector_section
from .studio_controls import SelectionContextBanner, StudioSegmentedBar
from .vmf_atmosphere_panel import VmfAtmospherePanel
from .vmf_visgroups_widget import VmfVisgroupsWidget
from .weather_controls_drawer import OutdoorWeatherDrawer

INSPECTION_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("playerclip", "Player Clip (toolsplayerclip)"),
    ("clip", "Clip / Invisible (toolsclip)"),
    ("blockbullets", "Block Bullets (toolsblockbullets)"),
    ("trigger", "Trigger Volumes"),
    ("comm_restrict", "Commander Restrict (emp_comm_restrict)"),
    ("eng_restrict", "Engineer Restrict (emp_eng_restrict)"),
    ("areaportal", "Areaportal (toolsareaportal)"),
    ("occluder", "Occluder (toolsoccluder)"),
    ("hint", "Hint (toolshint)"),
    ("func_instance", "Func Instance (func_instance)"),
    ("water", "Water Volumes"),
)


class VmfWorldStyleTabWidget(QWidget):
    """Tab 2 (World & Style) widget with segmented Atmosphere | Materials & UV | Visibility pages."""

    inspect_selection_requested = Signal()
    world_overrides_changed = Signal(object, bool)
    fix_farz_requested = Signal()
    sync_sky_camera_fog_requested = Signal()
    reset_atmosphere_requested = Signal()
    material_swap_requested = Signal()
    vis_lightmap_tools_requested = Signal()
    face_pick_eyedropper_toggled = Signal(bool)
    face_uv_changed = Signal(int, str, float, float, float, float, float, bool)
    face_uv_reset_requested = Signal(int, str)
    auto_slope_alpha_requested = Signal(float, float, bool)
    inspection_layers_changed = Signal(object)

    _SEGMENT_KEYS: tuple[str, ...] = ("atmosphere", "materials", "visibility")

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._picked_face: VmfPickedFaceInfo | None = None
        self._uv_updating: bool = False
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 10)
        root.setSpacing(8)

        self.selection_banner = SelectionContextBanner(self)
        self.selection_banner.inspect_requested.connect(self.inspect_selection_requested.emit)
        root.addWidget(self.selection_banner, 0)

        self.style_segmented_bar = StudioSegmentedBar(
            (("atmosphere", "Atmosphere"), ("materials", "Materials && UV"), ("visibility", "Visibility")),
            self,
        )
        self.style_segmented_bar.keyChanged.connect(self.set_active_section)
        root.addWidget(self.style_segmented_bar, 0)

        self.style_stack = ActivePageStack(self)

        # ---- Page 0: Atmosphere & Skybox
        self._atmosphere_page = QWidget(self.style_stack)
        atm_root = QVBoxLayout(self._atmosphere_page)
        atm_root.setContentsMargins(0, 0, 0, 0)
        atm_root.setSpacing(8)
        atm_hint = QLabel("Live 3D · 1-Undo", self._atmosphere_page)
        atm_hint.setObjectName("hintLabel")
        atm_box, atm_layout = inspector_section(self._atmosphere_page, "ATMOSPHERE & SKYBOX", atm_hint)
        self.atmosphere_panel = VmfAtmospherePanel(atm_box)
        self.atmosphere_panel.world_overrides_changed.connect(self.world_overrides_changed.emit)
        self.atmosphere_panel.fix_farz_requested.connect(self.fix_farz_requested.emit)
        self.atmosphere_panel.sync_sky_camera_fog_requested.connect(self.sync_sky_camera_fog_requested.emit)
        self.atmosphere_panel.reset_atmosphere_requested.connect(self.reset_atmosphere_requested.emit)
        atm_layout.addWidget(self.atmosphere_panel)
        atm_root.addWidget(atm_box)
        self.weather_drawer = OutdoorWeatherDrawer(
            self._atmosphere_page,
            settings=settings,
            settings_key="studio/adv_vmf_outdoor_weather",
        )
        atm_root.addWidget(self.weather_drawer)
        self.style_stack.addWidget(self._atmosphere_page)

        # ---- Page 1: Materials, Lightmaps, 3D Face UV & Auto Slope Blend
        self._materials_page = QWidget(self.style_stack)
        mat_root = QVBoxLayout(self._materials_page)
        mat_root.setContentsMargins(0, 0, 0, 0)
        mat_root.setSpacing(8)

        mat_hint = QLabel("Non-destructive", self._materials_page)
        mat_hint.setObjectName("hintLabel")
        mat_box, mat_layout = inspector_section(
            self._materials_page,
            "MATERIALS & OPTIMIZATION",
            mat_hint,
            subtitle="Swap brush/displacement VMTs, tune lightmapscale & VIS helpers.",
        )
        opt_row = QHBoxLayout()
        opt_row.setContentsMargins(0, 0, 0, 0)
        opt_row.setSpacing(6)
        self.material_swap_btn = QPushButton("Materials && Swap…", mat_box)
        self.material_swap_btn.setToolTip(
            "Inventory VMF materials (MISSING check), Find & Replace globally or per-3D face, and live preview."
        )
        self.material_swap_btn.clicked.connect(self.material_swap_requested.emit)
        self.vis_lightmap_btn = QPushButton("Lightmaps && VIS…", mat_box)
        self.vis_lightmap_btn.setToolTip(
            "Optimize displacement lightmapscale (16/32/64 + 126-luxel guard), VIS helper volumes & Auto-env_cubemaps."
        )
        self.vis_lightmap_btn.clicked.connect(self.vis_lightmap_tools_requested.emit)
        opt_row.addWidget(self.material_swap_btn, 1)
        opt_row.addWidget(self.vis_lightmap_btn, 1)
        mat_layout.addLayout(opt_row)
        mat_root.addWidget(mat_box)

        self.face_uv_drawer = CollapsibleAdvancedSection(
            "3D Face Eyedropper & UV Align",
            self._materials_page,
            settings=settings,
            settings_key="studio/adv_vmf_face_uv",
            default_expanded=True,
            subtitle="Pick any brush face in 3D to shift, scale, or rotate texture UVs",
        )
        uv_box = self.face_uv_drawer.body_widget
        uv_layout = self.face_uv_drawer.content_layout
        uv_top = QHBoxLayout()
        uv_top.setContentsMargins(0, 0, 0, 0)
        uv_top.setSpacing(6)
        self.face_pick_btn = QPushButton("Pick 3D Face", uv_box)
        self.face_pick_btn.setCheckable(True)
        self.face_pick_btn.setToolTip("Click any brush face in 3D to inspect and fix skewed UV shift, scale, or rotation.")
        self.face_pick_btn.toggled.connect(self.face_pick_eyedropper_toggled.emit)
        self.face_uv_reset_btn = QPushButton("Reset UV", uv_box)
        self.face_uv_reset_btn.setObjectName("subtleButton")
        self.face_uv_reset_btn.setEnabled(False)
        self.face_uv_reset_btn.clicked.connect(self._on_uv_reset_clicked)
        uv_top.addWidget(self.face_pick_btn, 1)
        uv_top.addWidget(self.face_uv_reset_btn)
        uv_layout.addLayout(uv_top)

        self.picked_face_label = QLabel("No face picked — click 'Pick 3D Face' then click a brush in 3D.", uv_box)
        self.picked_face_label.setObjectName("hintLabel")
        self.picked_face_label.setWordWrap(True)
        uv_layout.addWidget(self.picked_face_label)

        uv_grid = QGridLayout()
        uv_grid.setContentsMargins(0, 0, 0, 0)
        uv_grid.setHorizontalSpacing(6)
        uv_grid.setVerticalSpacing(5)
        self.uv_shift_u_spin = self._make_uv_spin(uv_box, -2048.0, 2048.0, 16.0, 1, 0.0, " px")
        self.uv_shift_v_spin = self._make_uv_spin(uv_box, -2048.0, 2048.0, 16.0, 1, 0.0, " px")
        self.uv_scale_u_spin = self._make_uv_spin(uv_box, 0.05, 8.0, 0.05, 2, 0.25, "")
        self.uv_scale_v_spin = self._make_uv_spin(uv_box, 0.05, 8.0, 0.05, 2, 0.25, "")
        self.uv_rot_spin = self._make_uv_spin(uv_box, -180.0, 180.0, 5.0, 1, 0.0, "°")
        uv_grid.addWidget(inspector_field_label(uv_box, "Shift U", min_width=0), 0, 0)
        uv_grid.addWidget(self.uv_shift_u_spin, 0, 1)
        uv_grid.addWidget(inspector_field_label(uv_box, "Shift V", min_width=0), 0, 2)
        uv_grid.addWidget(self.uv_shift_v_spin, 0, 3)
        uv_grid.addWidget(inspector_field_label(uv_box, "Scale U", min_width=0), 1, 0)
        uv_grid.addWidget(self.uv_scale_u_spin, 1, 1)
        uv_grid.addWidget(inspector_field_label(uv_box, "Scale V", min_width=0), 1, 2)
        uv_grid.addWidget(self.uv_scale_v_spin, 1, 3)
        uv_grid.addWidget(inspector_field_label(uv_box, "Rotate", min_width=0), 2, 0)
        uv_grid.addWidget(self.uv_rot_spin, 2, 1)
        uv_layout.addLayout(uv_grid)
        self._uv_spins = (
            self.uv_shift_u_spin,
            self.uv_shift_v_spin,
            self.uv_scale_u_spin,
            self.uv_scale_v_spin,
            self.uv_rot_spin,
        )
        for sp in self._uv_spins:
            sp.setEnabled(False)
            sp.valueChanged.connect(lambda _v: self._emit_uv_change(record_history=False))
            sp.editingFinished.connect(lambda: self._emit_uv_change(record_history=True))
        mat_root.addWidget(self.face_uv_drawer)

        self.slope_alpha_drawer = CollapsibleAdvancedSection(
            "Auto Blend Alpha by Slope",
            self._materials_page,
            settings=settings,
            settings_key="studio/adv_vmf_slope_alpha",
            default_expanded=False,
            subtitle="Paint rock/cliff displacement alpha automatically on steep slopes",
        )
        alpha_box = self.slope_alpha_drawer.body_widget
        alpha_layout = self.slope_alpha_drawer.content_layout
        alpha_grid = QGridLayout()
        alpha_grid.setContentsMargins(0, 0, 0, 0)
        alpha_grid.setHorizontalSpacing(8)
        alpha_grid.setVerticalSpacing(6)
        self.slope_start_spin = self._make_uv_spin(alpha_box, 0.0, 85.0, 2.0, 1, 22.0, "°")
        self.slope_full_spin = self._make_uv_spin(alpha_box, 1.0, 89.0, 2.0, 1, 42.0, "°")
        alpha_grid.addWidget(inspector_field_label(alpha_box, "Slope start", min_width=0), 0, 0)
        alpha_grid.addWidget(self.slope_start_spin, 0, 1)
        alpha_grid.addWidget(inspector_field_label(alpha_box, "Slope full", min_width=0), 0, 2)
        alpha_grid.addWidget(self.slope_full_spin, 0, 3)
        alpha_layout.addLayout(alpha_grid)

        alpha_row = QHBoxLayout()
        alpha_row.setContentsMargins(0, 0, 0, 0)
        alpha_row.setSpacing(6)
        self.slope_invert_cb = QCheckBox("Invert", alpha_box)
        self.auto_slope_apply_btn = QPushButton("Paint Slope Blend", alpha_box)
        self.auto_slope_apply_btn.setToolTip(
            "Automatically paint displacement blend alpha from surface slope (Undoable)."
        )
        self.auto_slope_apply_btn.clicked.connect(
            lambda: self.auto_slope_alpha_requested.emit(
                float(self.slope_start_spin.value()),
                float(self.slope_full_spin.value()),
                bool(self.slope_invert_cb.isChecked()),
            )
        )
        alpha_row.addWidget(self.slope_invert_cb)
        alpha_row.addWidget(self.auto_slope_apply_btn, 1)
        alpha_layout.addLayout(alpha_row)
        mat_root.addWidget(self.slope_alpha_drawer)
        self.style_stack.addWidget(self._materials_page)

        # ---- Page 2: Visibility (Base Hammer Visgroups & Inspection Layers)
        self._visibility_page = QWidget(self.style_stack)
        vis_root = QVBoxLayout(self._visibility_page)
        vis_root.setContentsMargins(0, 0, 0, 0)
        vis_root.setSpacing(8)

        vg_hint = QLabel("View-only · Export intact", self._visibility_page)
        vg_hint.setObjectName("hintLabel")
        vg_box, vg_layout = inspector_section(self._visibility_page, "BASE VISGROUPS", vg_hint)
        self.visgroups_widget = VmfVisgroupsWidget(vg_box)
        vg_layout.addWidget(self.visgroups_widget)
        vis_root.addWidget(vg_box)

        self.inspection_layers_drawer = CollapsibleAdvancedSection(
            "Inspection Layers (Clip / Triggers / VIS)",
            self._visibility_page,
            settings=settings,
            settings_key="studio/adv_vmf_inspection_layers",
            default_expanded=True,
            subtitle="Toggle tool brushes, triggers, clips & VIS helper volumes",
        )
        layers_box = self.inspection_layers_drawer.body_widget
        layers_layout = self.inspection_layers_drawer.content_layout
        self._layer_checks: dict[str, QCheckBox] = {}
        for cat_id, label in INSPECTION_CATEGORIES:
            cb = QCheckBox(label, layers_box)
            cb.setChecked(False)
            cb.toggled.connect(self._emit_layers)
            self._layer_checks[cat_id] = cb
            layers_layout.addWidget(cb)
        vis_root.addWidget(self.inspection_layers_drawer)
        self.style_stack.addWidget(self._visibility_page)

        root.addWidget(self.style_stack, 0)
        root.addStretch(1)
        self.set_active_section("atmosphere")

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    @property
    def active_section(self) -> str:
        return self.style_segmented_bar.current_key()

    def set_active_section(self, key: str) -> None:
        k = str(key) if str(key) in self._SEGMENT_KEYS else "atmosphere"
        self.style_segmented_bar.set_current_key(k, emit=False)
        self.style_stack.setCurrentIndex(self._SEGMENT_KEYS.index(k))

    @staticmethod
    def _make_uv_spin(
        parent: QWidget, lo: float, hi: float, step: float, decimals: int, val: float, suffix: str
    ) -> QDoubleSpinBox:
        sp = QDoubleSpinBox(parent)
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setDecimals(decimals)
        sp.setValue(val)
        if suffix:
            sp.setSuffix(suffix)
        return sp

    def set_face_pick_active(self, active: bool) -> None:
        self.face_pick_btn.blockSignals(True)
        self.face_pick_btn.setChecked(bool(active))
        self.face_pick_btn.blockSignals(False)

    def set_picked_face_uv(
        self, info: VmfPickedFaceInfo | None, override: FaceMaterialOverride | None = None
    ) -> None:
        self._picked_face = info
        self._uv_updating = True
        try:
            has_face = info is not None
            for sp in self._uv_spins:
                sp.setEnabled(has_face)
            self.face_uv_reset_btn.setEnabled(has_face)
            if info is None:
                self.picked_face_label.setText("No face picked — click 'Pick 3D Face' then click a brush in 3D.")
                self.uv_shift_u_spin.setValue(0.0)
                self.uv_shift_v_spin.setValue(0.0)
                self.uv_scale_u_spin.setValue(0.25)
                self.uv_scale_v_spin.setValue(0.25)
                self.uv_rot_spin.setValue(0.0)
                self.face_uv_drawer.set_modified(False)
                return
            self.set_active_section("materials")
            self.face_uv_drawer.set_expanded(True, persist=False, emit=False)
            self.picked_face_label.setText(f"Side #{info.side_id} · {info.effective_material}")
            self.uv_shift_u_spin.setValue(float(override.u_shift) if (override and override.u_shift is not None) else 0.0)
            self.uv_shift_v_spin.setValue(float(override.v_shift) if (override and override.v_shift is not None) else 0.0)
            self.uv_scale_u_spin.setValue(float(override.u_scale) if (override and override.u_scale is not None) else 0.25)
            self.uv_scale_v_spin.setValue(float(override.v_scale) if (override and override.v_scale is not None) else 0.25)
            self.uv_rot_spin.setValue(float(override.rotation_deg) if (override and override.rotation_deg is not None) else 0.0)
            self.face_uv_drawer.set_modified(bool(override and override.has_uv_override))
        finally:
            self._uv_updating = False

    def _emit_uv_change(self, *, record_history: bool) -> None:
        if self._uv_updating or self._picked_face is None:
            return
        u_shift = float(self.uv_shift_u_spin.value())
        v_shift = float(self.uv_shift_v_spin.value())
        u_scale = float(self.uv_scale_u_spin.value())
        v_scale = float(self.uv_scale_v_spin.value())
        rot = float(self.uv_rot_spin.value())
        has_uv = (
            abs(u_shift) > 1e-6
            or abs(v_shift) > 1e-6
            or abs(u_scale - 0.25) > 1e-6
            or abs(v_scale - 0.25) > 1e-6
            or abs(rot) > 1e-6
        )
        self.face_uv_drawer.set_modified(has_uv)
        self.face_uv_changed.emit(
            int(self._picked_face.side_id),
            str(self._picked_face.base_material),
            u_shift,
            v_shift,
            u_scale,
            v_scale,
            rot,
            bool(record_history),
        )

    def _on_uv_reset_clicked(self) -> None:
        if self._picked_face is not None:
            self.face_uv_reset_requested.emit(int(self._picked_face.side_id), str(self._picked_face.base_material))

    def set_expert_mode(self, expert: bool) -> None:
        flag = bool(expert)
        self.face_uv_drawer.set_expanded(flag, persist=False, emit=False)
        self.slope_alpha_drawer.set_expanded(flag, persist=False, emit=False)
        self.inspection_layers_drawer.set_expanded(flag, persist=False, emit=False)

    def _emit_layers(self) -> None:
        enabled = frozenset(cat for cat, cb in self._layer_checks.items() if cb.isChecked())
        self.inspection_layers_drawer.set_modified(
            bool(enabled),
            tooltip=f"{len(enabled)} inspection layer(s) visible",
        )
        self.inspection_layers_drawer.set_badge(f"{len(enabled)} on" if enabled else "", tone="accent")
        self.inspection_layers_changed.emit(enabled)

    def set_scene(self, backend: VmfOverlaySceneBackend | None) -> None:
        if backend is None:
            self.atmosphere_panel.set_atmosphere(None)
            self.weather_drawer.sync_from_brush_entities((), (), enabled=False)
            self.visgroups_widget.set_visgroups(None)
            self.material_swap_btn.setEnabled(False)
            self.vis_lightmap_btn.setEnabled(False)
            self.face_pick_btn.setEnabled(False)
            self.set_face_pick_active(False)
            self.set_picked_face_uv(None, None)
            self.auto_slope_apply_btn.setEnabled(False)
            self.inspection_layers_drawer.set_modified(False)
            for cat_id, label in INSPECTION_CATEGORIES:
                cb = self._layer_checks[cat_id]
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.setText(f"{label} (0)")
                cb.setEnabled(False)
                cb.blockSignals(False)
            return

        self.material_swap_btn.setEnabled(True)
        self.vis_lightmap_btn.setEnabled(True)
        self.face_pick_btn.setEnabled(True)
        self.auto_slope_apply_btn.setEnabled(bool(backend.base_data.stats.displacements > 0))
        self.atmosphere_panel.set_atmosphere(resolve_vmf_atmosphere(backend))
        self.weather_drawer.sync_from_brush_entities(
            backend.overlay.brush_entities, backend.overlay.convex_brushes, enabled=True
        )

        counts = Counter(v.category for v in backend.inspection_volumes())
        active_checked = 0
        for cat_id, label in INSPECTION_CATEGORIES:
            cnt = counts.get(cat_id, 0)
            cb = self._layer_checks[cat_id]
            cb.blockSignals(True)
            cb.setText(f"{label} ({cnt})")
            cb.setEnabled(cnt > 0)
            if cnt == 0:
                cb.setChecked(False)
            elif cb.isChecked():
                active_checked += 1
            cb.blockSignals(False)
        self.inspection_layers_drawer.set_modified(
            active_checked > 0,
            tooltip=f"{active_checked} inspection layer(s) visible",
        )
        self.inspection_layers_drawer.set_badge(f"{active_checked} on" if active_checked else "", tone="accent")


__all__ = ["INSPECTION_CATEGORIES", "VmfWorldStyleTabWidget"]
