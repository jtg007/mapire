"""VMF Build Studio Tab widget: Build Hero Card + Collapsible Cordon, Minimap & 3D Leak Drawers.

Strictly free of ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, QSize, Signal
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.scene import VmfCordonBox, VmfLeakPointfile, VmfOverlaySceneBackend

from .collapsible_drawer import CollapsibleAdvancedSection
from .studio_controls import SelectionContextBanner, studio_hero_card


class VmfBuildTabWidget(QWidget):
    """Tab 4 (Build) widget with Build Hero Card and collapsible Cordon, Minimap & Leak Viewer drawers."""

    inspect_selection_requested = Signal()
    save_sidecar_requested = Signal()
    load_sidecar_requested = Signal()
    export_vmf_requested = Signal()
    compile_vmf_requested = Signal()
    compile_cordon_requested = Signal()
    cordon_toggled = Signal(bool)
    cordon_changed = Signal(object, bool)
    cordon_fit_selection_requested = Signal()
    cordon_fit_camera_requested = Signal()
    cordon_reset_requested = Signal()
    close_vmf_requested = Signal()
    load_leak_pointfile_requested = Signal()
    jump_leak_entity_requested = Signal()
    jump_leak_void_requested = Signal()
    clear_leak_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._empires_export_widget: QWidget | None = None
        self._cordon: VmfCordonBox | None = None
        self._syncing_cordon: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 10)
        root.setSpacing(8)

        self.selection_banner = SelectionContextBanner(self)
        self.selection_banner.inspect_requested.connect(self.inspect_selection_requested.emit)
        root.addWidget(self.selection_banner, 0)

        # ---- 1) Build Hero Card (Primary Export/Compile + Overlay Save/Load)
        self.build_status_badge = QLabel("Non-destructive", self)
        self.build_status_badge.setObjectName("drawerStatusBadge")
        self.build_hero_card, hero_layout, self.build_hero_title, _hero_sub = studio_hero_card(
            self,
            "VMF Scene & Compile",
            tone="accent",
            right_widget=self.build_status_badge,
        )
        self.summary_label = QLabel("No VMF scene loaded.", self.build_hero_card)
        self.summary_label.setObjectName("hintLabel")
        self.summary_label.setWordWrap(True)
        hero_layout.addWidget(self.summary_label)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(6)
        self.export_btn = QPushButton("Export VMF…", self.build_hero_card)
        self.export_btn.setObjectName("primaryButton")
        self.export_btn.setToolTip("Deterministically merge edits & procedural zones into a new *_mapire.vmf file.")
        self.export_btn.clicked.connect(self.export_vmf_requested.emit)
        self.compile_btn = QPushButton("Compile BSP…", self.build_hero_card)
        self.compile_btn.setToolTip(
            "Export a merged temporary VMF and compile it to BSP with VBSP/VVIS/VRAD without modifying the original VMF."
        )
        self.compile_btn.clicked.connect(self.compile_vmf_requested.emit)
        btn_row.addWidget(self.export_btn, 1)
        btn_row.addWidget(self.compile_btn, 1)
        hero_layout.addLayout(btn_row)

        sidecar_row = QHBoxLayout()
        sidecar_row.setContentsMargins(0, 0, 0, 0)
        sidecar_row.setSpacing(6)
        self.save_sidecar_btn = QPushButton("Save Overlay…", self.build_hero_card)
        self.save_sidecar_btn.setToolTip("Save edits & zones into *.mapire.json without touching the original VMF.")
        self.save_sidecar_btn.clicked.connect(self.save_sidecar_requested.emit)
        self.load_sidecar_btn = QPushButton("Load Overlay…", self.build_hero_card)
        self.load_sidecar_btn.setObjectName("subtleButton")
        self.load_sidecar_btn.clicked.connect(self.load_sidecar_requested.emit)
        sidecar_row.addWidget(self.save_sidecar_btn, 1)
        sidecar_row.addWidget(self.load_sidecar_btn, 1)
        hero_layout.addLayout(sidecar_row)

        self.close_btn = QPushButton("Return to Project Mode", self.build_hero_card)
        self.close_btn.setObjectName("subtleButton")
        self.close_btn.clicked.connect(self.close_vmf_requested.emit)
        hero_layout.addWidget(self.close_btn)
        root.addWidget(self.build_hero_card)

        # ---- 2) Collapsible Region Cordon Box Drawer
        self.cordon_drawer = CollapsibleAdvancedSection(
            "Region Cordon Box",
            self,
            settings=settings,
            settings_key="studio/adv_vmf_cordon_box",
            default_expanded=False,
            subtitle="Fast ~5s sealed local slice compile for quick iteration",
            badge="Off",
        )
        cordon_box = self.cordon_drawer.body_widget
        cordon_layout = self.cordon_drawer.content_layout

        cordon_top = QHBoxLayout()
        cordon_top.setContentsMargins(0, 0, 0, 0)
        cordon_top.setSpacing(6)
        self.cordon_enabled_cb = QCheckBox("Enable Cordon Box", cordon_box)
        self.cordon_enabled_cb.setToolTip(
            "Show draggable 2D/3D amber Cordon Box to slice & seal a small sub-region for ~5s local compiles."
        )
        self.cordon_enabled_cb.toggled.connect(self._on_cordon_toggled)
        self.cordon_dims_label = QLabel("Disabled", cordon_box)
        self.cordon_dims_label.setObjectName("hintLabel")
        cordon_top.addWidget(self.cordon_enabled_cb)
        cordon_top.addStretch(1)
        cordon_top.addWidget(self.cordon_dims_label)
        cordon_layout.addLayout(cordon_top)

        cordon_fit_row = QHBoxLayout()
        cordon_fit_row.setContentsMargins(0, 0, 0, 0)
        cordon_fit_row.setSpacing(5)
        self.cordon_fit_sel_btn = QPushButton("Fit Selection", cordon_box)
        self.cordon_fit_sel_btn.clicked.connect(self.cordon_fit_selection_requested.emit)
        self.cordon_fit_cam_btn = QPushButton("Fit Camera", cordon_box)
        self.cordon_fit_cam_btn.clicked.connect(self.cordon_fit_camera_requested.emit)
        self.cordon_reset_btn = QPushButton("Reset", cordon_box)
        self.cordon_reset_btn.setObjectName("subtleButton")
        self.cordon_reset_btn.clicked.connect(self.cordon_reset_requested.emit)
        for btn in (self.cordon_fit_sel_btn, self.cordon_fit_cam_btn, self.cordon_reset_btn):
            cordon_fit_row.addWidget(btn, 1)
        cordon_layout.addLayout(cordon_fit_row)

        cordon_z_row = QHBoxLayout()
        cordon_z_row.setContentsMargins(0, 0, 0, 0)
        cordon_z_row.setSpacing(6)
        self.cordon_z_min_spin = QDoubleSpinBox(cordon_box)
        self.cordon_z_min_spin.setRange(-16000.0, 15616.0)
        self.cordon_z_min_spin.setSingleStep(64.0)
        self.cordon_z_min_spin.setDecimals(0)
        self.cordon_z_min_spin.setPrefix("Z Min ")
        self.cordon_z_min_spin.valueChanged.connect(self._on_cordon_z_edited)
        self.cordon_z_max_spin = QDoubleSpinBox(cordon_box)
        self.cordon_z_max_spin.setRange(-15616.0, 16000.0)
        self.cordon_z_max_spin.setSingleStep(64.0)
        self.cordon_z_max_spin.setDecimals(0)
        self.cordon_z_max_spin.setPrefix("Z Max ")
        self.cordon_z_max_spin.valueChanged.connect(self._on_cordon_z_edited)
        cordon_z_row.addWidget(self.cordon_z_min_spin, 1)
        cordon_z_row.addWidget(self.cordon_z_max_spin, 1)
        cordon_layout.addLayout(cordon_z_row)

        self.compile_cordon_btn = QPushButton("Fast Region Compile (Cordon)…", cordon_box)
        self.compile_cordon_btn.setObjectName("cordonCompileButton")
        self.compile_cordon_btn.setStyleSheet(
            "QPushButton#cordonCompileButton {"
            " background: #3b2c12; color: #ffe7ad; border: 1px solid #d99b26;"
            " border-radius: 5px; padding: 5px 10px; font-weight: 600;"
            "}"
            "QPushButton#cordonCompileButton:hover {"
            " background: #523d18; border-color: #fbbf24; color: #fff5d6;"
            "}"
            "QPushButton#cordonCompileButton:pressed { background: #2c200d; }"
            "QPushButton#cordonCompileButton:disabled {"
            " background: #23262d; border-color: #2f333d; color: #646c7a;"
            "}"
        )
        self.compile_cordon_btn.setToolTip(
            "Slice staged VMF to Cordon Box, seal with TOOLS/TOOLSSKYBOX + test spawns, and compile with Fast Region (Cordon)."
        )
        self.compile_cordon_btn.clicked.connect(self.compile_cordon_requested.emit)
        cordon_layout.addWidget(self.compile_cordon_btn)
        root.addWidget(self.cordon_drawer)

        # ---- 3) Collapsible Minimap & .cfg Export Drawer
        self.minimap_export_drawer = CollapsibleAdvancedSection(
            "Minimap & .cfg Export",
            self,
            settings=settings,
            settings_key="studio/adv_vmf_minimap_export",
            default_expanded=False,
            subtitle="Overview bounds, VTF minimap & Empires map config",
        )
        self._empires_export_box = self.minimap_export_drawer.body_widget
        self._empires_export_layout = self.minimap_export_drawer.content_layout
        root.addWidget(self.minimap_export_drawer)

        # ---- 4) Collapsible 3D Leak Viewer (.lin) Drawer
        self.leak_drawer = CollapsibleAdvancedSection(
            "3D Leak Viewer (.lin)",
            self,
            settings=settings,
            settings_key="studio/adv_vmf_leak_viewer",
            default_expanded=False,
            subtitle="Inspect VBSP .lin pointfile & jump to leaking entity or void breach",
        )
        lk_box = self.leak_drawer.body_widget
        lk_layout = self.leak_drawer.content_layout
        self.load_leak_btn = QPushButton("Load Leak (.lin)…", lk_box)
        self.load_leak_btn.setToolTip("Load a VBSP .lin pointfile to render the red 3D leak path in the viewport.")
        self.load_leak_btn.clicked.connect(self.load_leak_pointfile_requested.emit)
        lk_layout.addWidget(self.load_leak_btn)

        self.leak_bar = QWidget(lk_box)
        leak_layout = QVBoxLayout(self.leak_bar)
        leak_layout.setContentsMargins(0, 2, 0, 0)
        leak_layout.setSpacing(5)
        self.leak_info_label = QLabel("", self.leak_bar)
        self.leak_info_label.setObjectName("hintLabel")
        self.leak_info_label.setWordWrap(True)
        leak_layout.addWidget(self.leak_info_label)
        leak_btns = QHBoxLayout()
        leak_btns.setContentsMargins(0, 0, 0, 0)
        leak_btns.setSpacing(5)
        self.jump_leak_entity_btn = QPushButton("Jump Entity", self.leak_bar)
        self.jump_leak_entity_btn.clicked.connect(self.jump_leak_entity_requested.emit)
        self.jump_leak_void_btn = QPushButton("Jump Void", self.leak_bar)
        self.jump_leak_void_btn.clicked.connect(self.jump_leak_void_requested.emit)
        self.clear_leak_btn = QPushButton("Clear", self.leak_bar)
        self.clear_leak_btn.setObjectName("subtleButton")
        self.clear_leak_btn.clicked.connect(self.clear_leak_requested.emit)
        leak_btns.addWidget(self.jump_leak_entity_btn, 1)
        leak_btns.addWidget(self.jump_leak_void_btn, 1)
        leak_btns.addWidget(self.clear_leak_btn, 0)
        leak_layout.addLayout(leak_btns)
        self.leak_bar.setVisible(False)
        lk_layout.addWidget(self.leak_bar)
        root.addWidget(self.leak_drawer)
        root.addStretch(1)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def mount_empires_export_widget(self, widget: QWidget) -> None:
        if self._empires_export_widget is widget:
            return
        self._empires_export_widget = widget
        widget.setParent(self._empires_export_box)
        self._empires_export_layout.addWidget(widget)

    def set_expert_mode(self, expert: bool) -> None:
        flag = bool(expert)
        self.cordon_drawer.set_expanded(flag, persist=False, emit=False)
        self.minimap_export_drawer.set_expanded(flag, persist=False, emit=False)
        self.leak_drawer.set_expanded(flag or not self.leak_bar.isHidden(), persist=False, emit=False)

    def set_leak_pointfile(self, pointfile: VmfLeakPointfile | None) -> None:
        if pointfile is None:
            self.leak_info_label.setText("")
            self.leak_bar.setVisible(False)
            self.leak_drawer.set_badge("", tone="neutral")
            self.leak_drawer.set_modified(False)
            return
        ent_lbl = pointfile.entity_classname or "unknown entity"
        hid_txt = f" #{pointfile.entity_hammer_id}" if pointfile.entity_hammer_id is not None else ""
        self.leak_info_label.setText(
            f"<b style='color:#f06a6a;'>Leak active:</b> {ent_lbl}{hid_txt} · "
            f"{len(pointfile.points)} pts ({pointfile.total_length_hu:.0f} HU)"
        )
        self.leak_drawer.set_badge("Leak active", tone="danger")
        self.leak_drawer.set_modified(True, tooltip=f"Active leak from {ent_lbl}{hid_txt}")
        self.leak_drawer.set_expanded(True, persist=False, emit=False)
        self.leak_bar.setVisible(True)

    def set_cordon(self, cordon: VmfCordonBox | None) -> None:
        self._cordon = cordon
        self._syncing_cordon = True
        try:
            enabled = bool(cordon is not None and cordon.enabled)
            self.cordon_enabled_cb.setChecked(enabled)
            self.cordon_z_min_spin.setEnabled(enabled)
            self.cordon_z_max_spin.setEnabled(enabled)
            if cordon is not None:
                self.cordon_z_min_spin.setValue(float(cordon.min_xyz[2]))
                self.cordon_z_max_spin.setValue(float(cordon.max_xyz[2]))
                dims = f"{cordon.width_hu:.0f} × {cordon.depth_hu:.0f} × {cordon.height_hu:.0f} HU"
                self.cordon_dims_label.setText(dims if enabled else "Hidden (saved)")
                self.cordon_drawer.set_badge("Active" if enabled else "Saved", tone="warn" if enabled else "neutral")
                self.cordon_drawer.set_modified(enabled, tooltip=f"Cordon active ({dims})")
                if enabled:
                    self.cordon_drawer.set_expanded(True, persist=False, emit=False)
            else:
                self.cordon_dims_label.setText("Disabled")
                self.cordon_drawer.set_badge("Off", tone="neutral")
                self.cordon_drawer.set_modified(False)
        finally:
            self._syncing_cordon = False

    def _on_cordon_toggled(self, checked: bool) -> None:
        if not self._syncing_cordon:
            self.cordon_toggled.emit(bool(checked))

    def _on_cordon_z_edited(self) -> None:
        if self._syncing_cordon or self._cordon is None:
            return
        z0 = float(self.cordon_z_min_spin.value())
        z1 = float(self.cordon_z_max_spin.value())
        if z1 - z0 < 384.0:
            z1 = z0 + 384.0
        updated = VmfCordonBox(
            enabled=self._cordon.enabled,
            min_xyz=(self._cordon.min_xyz[0], self._cordon.min_xyz[1], z0),
            max_xyz=(self._cordon.max_xyz[0], self._cordon.max_xyz[1], z1),
            skybox_thickness_hu=self._cordon.skybox_thickness_hu,
        )
        self._cordon = updated
        self.cordon_changed.emit(updated, True)

    def set_scene(self, backend: VmfOverlaySceneBackend | None) -> None:
        buttons = (
            self.save_sidecar_btn,
            self.load_sidecar_btn,
            self.export_btn,
            self.compile_btn,
            self.close_btn,
            self.load_leak_btn,
            self.cordon_enabled_cb,
            self.cordon_fit_sel_btn,
            self.cordon_fit_cam_btn,
            self.cordon_reset_btn,
            self.compile_cordon_btn,
        )
        if backend is None:
            self.summary_label.setText("No VMF scene loaded.")
            self.build_hero_title.setText("VMF Scene & Compile")
            self.build_status_badge.setText("No Scene")
            self.set_leak_pointfile(None)
            self.set_cordon(None)
            for b in buttons:
                b.setEnabled(False)
            return

        for b in buttons:
            b.setEnabled(True)
        self.set_cordon(backend.overlay.cordon)
        base = backend.base_data
        st = base.stats
        b = backend.surface.bounds
        ov = backend.overlay
        proc_cnt = len(backend.evaluated_procedural_objects())
        disp_ed_cnt = len(ov.displacement_deltas)
        dirty_mark = " *" if backend.history.is_dirty else ""
        self.build_hero_title.setText(f"{base.scene_name}{dirty_mark}")
        self.build_status_badge.setText("Unsaved" if backend.history.is_dirty else "Saved")
        powers_str = ", ".join(f"P{p}:{cnt}" for p, cnt in st.displacement_powers) or "none"
        routes_txt = f" · <b>{len(ov.routes)}</b> routes" if ov.routes else ""
        opt_parts: list[str] = []
        if ov.face_material_overrides:
            opt_parts.append(f"<b>{len(ov.face_material_overrides)}</b> mat swaps")
        if ov.face_lightmap_overrides:
            opt_parts.append(f"<b>{len(ov.face_lightmap_overrides)}</b> lm overrides")
        if ov.vis_helper_volumes:
            opt_parts.append(f"<b>{len(ov.vis_helper_volumes)}</b> VIS helpers")
        if ov.structures():
            opt_parts.append(f"<b>{len(ov.structures())}</b> structs")
        if ov.prefab_instance_items():
            opt_parts.append(f"<b>{len(ov.prefab_instance_items())}</b> insts")
        if ov.sanitizer_ops is not None and not ov.sanitizer_ops.is_empty:
            opt_parts.append(f"<b>{ov.sanitizer_ops.active_rule_count()}</b> san rules")
        opt_txt = f" · {' · '.join(opt_parts)}" if opt_parts else ""
        self.summary_label.setText(
            f"SHA-256: <code>{base.source_vmf_sha256[:12]}…</code> · "
            f"<b>{len(ov.entity_overrides)}</b> ovr · <b>{len(ov.added_entities)}</b> add · "
            f"<b>{len(ov.procedural_zones)}</b> zones ({proc_cnt} props) · "
            f"<b>{disp_ed_cnt}</b> disps{routes_txt}{opt_txt}<br>"
            f"Bounds: X [{b.min_x:.0f}, {b.max_x:.0f}], Y [{b.min_y:.0f}, {b.max_y:.0f}], Z [{b.min_z:.0f}, {b.max_z:.0f}] HU<br>"
            f"Brushes: {st.world_brushes}W/{st.detail_brushes}D · Disps: {st.displacements} ({powers_str}) · "
            f"Tris: {st.triangles:,} · Load: {st.load_time_ms:.0f} ms"
        )


__all__ = ["VmfBuildTabWidget"]
