"""Wave-2 non-destructive VMF scene & overlay inspector panel (D-160, D-161).

Provides:
1. Read-only base VMF summary, overlay counters, sidecar Save/Load, and merged Export.
2. Selected entity transform (X/Y/Z, Yaw, ground-snap), delete, revert-to-base, and KV editor.
3. Verified Empires prop & entity catalog picker for interactive 2D/3D placement.
4. Live procedural polygon zone manager (draw in 2D, preset, seed, density, spacing, max slope).
5. Measured scene analysis, non-floor inspection layer toggles, and SHA-256 / conflict / load warnings.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.analysis import SceneAnalysisReport
from core.scene import (
    ZONE_RULE_PRESETS,
    PlaceableCatalogEntry,
    ProceduralZone,
    SceneObject,
    VmfOverlaySceneBackend,
)

from .inspector_ui import inspector_field_label, inspector_section

_INSPECTION_CATEGORIES: tuple[tuple[str, str], ...] = (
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


class VmfInspectorPanel(QWidget):
    """Non-destructive VMF overlay & inspection sidebar panel."""

    inspection_layers_changed = Signal(object)       # frozenset[str]
    save_sidecar_requested = Signal()
    load_sidecar_requested = Signal()
    export_vmf_requested = Signal()
    compile_vmf_requested = Signal()
    close_vmf_requested = Signal()

    # Wave-2 entity editing signals
    entity_transform_applied = Signal(str, object, object, bool)  # (object_id, origin, angles, ground_snap)
    entity_kv_applied = Signal(str, object)                       # (object_id, dict[str, str])
    entity_delete_requested = Signal(str)                         # object_id
    entity_restore_requested = Signal(int)                        # hammer_id

    # Wave-2 placement & procedural zone signals
    place_catalog_mode_requested = Signal()
    browse_3d_models_requested = Signal()
    auto_slope_alpha_requested = Signal(float, float, bool)       # (slope_start_deg, slope_full_deg, invert)
    draw_zone_requested = Signal()
    create_center_zone_requested = Signal()
    zone_upserted = Signal(object)                                # ProceduralZone
    zone_delete_requested = Signal(str)                           # zone_id
    clear_sculpts_requested = Signal()                            # revert displacement deltas

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        catalog_entries: Iterable[PlaceableCatalogEntry] = (),
    ) -> None:
        super().__init__(parent)
        self._backend: VmfOverlaySceneBackend | None = None
        self._selected_obj: SceneObject | None = None
        self._catalog_entries: tuple[PlaceableCatalogEntry, ...] = ()
        self._updating_controls = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1) Header + Sidecar & Export actions
        scene_hint = QLabel("Non-destructive overlay", self)
        scene_hint.setObjectName("hintLabel")
        header_box, header_layout = inspector_section(self, "VMF SCENE", scene_hint)
        self.summary_label = QLabel("No VMF scene loaded.", header_box)
        self.summary_label.setObjectName("hintLabel")
        self.summary_label.setWordWrap(True)
        header_layout.addWidget(self.summary_label)

        sidecar_row = QHBoxLayout()
        sidecar_row.setContentsMargins(0, 0, 0, 0)
        sidecar_row.setSpacing(6)
        self.save_sidecar_btn = QPushButton("Save Overlay…", header_box)
        self.save_sidecar_btn.setToolTip("Save edits & zones into *.mapire.json without touching the original VMF.")
        self.save_sidecar_btn.clicked.connect(self.save_sidecar_requested.emit)
        self.load_sidecar_btn = QPushButton("Load Overlay…", header_box)
        self.load_sidecar_btn.clicked.connect(self.load_sidecar_requested.emit)
        sidecar_row.addWidget(self.save_sidecar_btn)
        sidecar_row.addWidget(self.load_sidecar_btn)
        header_layout.addLayout(sidecar_row)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.export_btn = QPushButton("Export VMF (_mapire.vmf)…", header_box)
        self.export_btn.setObjectName("primaryButton")
        self.export_btn.setToolTip("Deterministically merge edits & procedural zones into a new VMF file.")
        self.export_btn.clicked.connect(self.export_vmf_requested.emit)
        self.compile_btn = QPushButton("Compile BSP…", header_box)
        self.compile_btn.setToolTip(
            "Export a merged temporary VMF and compile it to BSP with VBSP/VVIS/VRAD without modifying the original VMF."
        )
        self.compile_btn.clicked.connect(self.compile_vmf_requested.emit)
        btn_row.addWidget(self.export_btn)
        btn_row.addWidget(self.compile_btn)
        header_layout.addLayout(btn_row)

        self.close_btn = QPushButton("Return to Project Mode", header_box)
        self.close_btn.clicked.connect(self.close_vmf_requested.emit)
        header_layout.addWidget(self.close_btn)

        self.clear_sculpts_btn = QPushButton("Reset Terrain Sculpt", header_box)
        self.clear_sculpts_btn.setToolTip("Revert all non-destructive displacement sculpt & blend-alpha edits back to base VMF.")
        self.clear_sculpts_btn.clicked.connect(self.clear_sculpts_requested.emit)
        self.clear_sculpts_btn.setEnabled(False)
        header_layout.addWidget(self.clear_sculpts_btn)
        root.addWidget(header_box)

        # 2) Selected Entity Inspector (Wave 2)
        sel_box, sel_layout = inspector_section(self, "SELECTED ENTITY / PROP")
        self.sel_info_label = QLabel("Click a prop or entity in 2D/3D to inspect or edit.", sel_box)
        self.sel_info_label.setObjectName("hintLabel")
        self.sel_info_label.setWordWrap(True)
        sel_layout.addWidget(self.sel_info_label)

        tf_grid = QGridLayout()
        tf_grid.setContentsMargins(0, 0, 0, 0)
        tf_grid.setHorizontalSpacing(8)
        tf_grid.setVerticalSpacing(6)
        self.spin_x = self._make_coord_spin(sel_box)
        self.spin_y = self._make_coord_spin(sel_box)
        self.spin_z = self._make_coord_spin(sel_box)
        self.spin_yaw = QDoubleSpinBox(sel_box)
        self.spin_yaw.setRange(-360.0, 360.0)
        self.spin_yaw.setSingleStep(15.0)
        self.spin_yaw.setDecimals(1)
        self.spin_yaw.setSuffix("°")
        tf_grid.addWidget(inspector_field_label(sel_box, "X", min_width=24), 0, 0)
        tf_grid.addWidget(self.spin_x, 0, 1)
        tf_grid.addWidget(inspector_field_label(sel_box, "Y", min_width=28), 0, 2)
        tf_grid.addWidget(self.spin_y, 0, 3)
        tf_grid.addWidget(inspector_field_label(sel_box, "Z", min_width=24), 1, 0)
        tf_grid.addWidget(self.spin_z, 1, 1)
        tf_grid.addWidget(inspector_field_label(sel_box, "Yaw", min_width=28), 1, 2)
        tf_grid.addWidget(self.spin_yaw, 1, 3)
        sel_layout.addLayout(tf_grid)

        tf_btns = QHBoxLayout()
        tf_btns.setContentsMargins(0, 0, 0, 0)
        tf_btns.setSpacing(6)
        self.apply_tf_btn = QPushButton("Apply", sel_box)
        self.apply_tf_btn.clicked.connect(lambda: self._emit_transform(ground_snap=False))
        self.snap_z_btn = QPushButton("Snap Z", sel_box)
        self.snap_z_btn.clicked.connect(lambda: self._emit_transform(ground_snap=True))
        self.delete_ent_btn = QPushButton("Delete", sel_box)
        self.delete_ent_btn.clicked.connect(self._emit_delete_selected)
        self.restore_ent_btn = QPushButton("Revert", sel_box)
        self.restore_ent_btn.clicked.connect(self._emit_restore_selected)
        tf_btns.addWidget(self.apply_tf_btn)
        tf_btns.addWidget(self.snap_z_btn)
        tf_btns.addWidget(self.delete_ent_btn)
        tf_btns.addWidget(self.restore_ent_btn)
        sel_layout.addLayout(tf_btns)

        kv_row = QHBoxLayout()
        kv_row.setContentsMargins(0, 0, 0, 0)
        kv_row.setSpacing(6)
        self.kv_key_combo = QComboBox(sel_box)
        self.kv_key_combo.setEditable(True)
        self.kv_key_combo.addItems(
            ["disableshadows", "fademindist", "fademaxdist", "solid", "skin", "model", "targetname"]
        )
        self.kv_val_edit = QLineEdit(sel_box)
        self.kv_val_edit.setPlaceholderText("value")
        self.kv_apply_btn = QPushButton("Set KV", sel_box)
        self.kv_apply_btn.clicked.connect(self._emit_kv)
        kv_row.addWidget(self.kv_key_combo, 1)
        kv_row.addWidget(self.kv_val_edit, 1)
        kv_row.addWidget(self.kv_apply_btn)
        sel_layout.addLayout(kv_row)
        root.addWidget(sel_box)

        # 3) Add Prop / Entity Catalog (Wave 2)
        add_box, add_layout = inspector_section(self, "PLACE PROP / ENTITY")
        self.catalog_combo = QComboBox(add_box)
        add_layout.addWidget(self.catalog_combo)
        place_row = QHBoxLayout()
        place_row.setContentsMargins(0, 0, 0, 0)
        place_row.setSpacing(6)
        self.place_mode_btn = QPushButton("Place Tool (2D/3D)", add_box)
        self.place_mode_btn.clicked.connect(self.place_catalog_mode_requested.emit)
        self.browse_3d_models_btn = QPushButton("Browse 3D Models…", add_box)
        self.browse_3d_models_btn.setToolTip(
            "Open the 3D Empires prop picker (including optional full VPK scan) to select any prop_static model."
        )
        self.browse_3d_models_btn.clicked.connect(self.browse_3d_models_requested.emit)
        place_row.addWidget(self.place_mode_btn, 1)
        place_row.addWidget(self.browse_3d_models_btn)
        add_layout.addLayout(place_row)
        root.addWidget(add_box)

        # 3b) Auto Blend Alpha by Slope (Stufe 5)
        alpha_box, alpha_layout = inspector_section(self, "AUTO BLEND ALPHA")
        alpha_grid = QGridLayout()
        alpha_grid.setContentsMargins(0, 0, 0, 0)
        alpha_grid.setHorizontalSpacing(8)
        alpha_grid.setVerticalSpacing(6)
        self.slope_start_spin = QDoubleSpinBox(alpha_box)
        self.slope_start_spin.setRange(0.0, 85.0)
        self.slope_start_spin.setSingleStep(2.0)
        self.slope_start_spin.setDecimals(1)
        self.slope_start_spin.setSuffix("°")
        self.slope_start_spin.setValue(22.0)
        self.slope_full_spin = QDoubleSpinBox(alpha_box)
        self.slope_full_spin.setRange(1.0, 89.0)
        self.slope_full_spin.setSingleStep(2.0)
        self.slope_full_spin.setDecimals(1)
        self.slope_full_spin.setSuffix("°")
        self.slope_full_spin.setValue(42.0)
        alpha_grid.addWidget(inspector_field_label(alpha_box, "Slope start", min_width=0), 0, 0)
        alpha_grid.addWidget(self.slope_start_spin, 0, 1)
        alpha_grid.addWidget(inspector_field_label(alpha_box, "Slope full", min_width=0), 0, 2)
        alpha_grid.addWidget(self.slope_full_spin, 0, 3)
        alpha_layout.addLayout(alpha_grid)
        alpha_row = QHBoxLayout()
        alpha_row.setContentsMargins(0, 0, 0, 0)
        alpha_row.setSpacing(6)
        self.slope_invert_cb = QCheckBox("Invert", alpha_box)
        self.auto_slope_apply_btn = QPushButton("Apply Slope Blend", alpha_box)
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
        root.addWidget(alpha_box)

        # 4) Procedural Polygon Zones (Wave 2)
        zone_hint = QLabel("Live 3D mesh", self)
        zone_hint.setObjectName("hintLabel")
        zone_box, zone_layout = inspector_section(self, "PROCEDURAL POLYGON ZONES", zone_hint)
        self.zones_list = QListWidget(zone_box)
        self.zones_list.setMaximumHeight(96)
        self.zones_list.currentRowChanged.connect(self._on_zone_row_changed)
        zone_layout.addWidget(self.zones_list)

        z_btns = QHBoxLayout()
        z_btns.setContentsMargins(0, 0, 0, 0)
        z_btns.setSpacing(6)
        self.draw_zone_btn = QPushButton("Draw Polygon (2D)", zone_box)
        self.draw_zone_btn.clicked.connect(self.draw_zone_requested.emit)
        self.add_center_zone_btn = QPushButton("+ Center Zone", zone_box)
        self.add_center_zone_btn.clicked.connect(self.create_center_zone_requested.emit)
        self.del_zone_btn = QPushButton("Delete", zone_box)
        self.del_zone_btn.clicked.connect(self._emit_delete_zone)
        z_btns.addWidget(self.draw_zone_btn)
        z_btns.addWidget(self.add_center_zone_btn)
        z_btns.addWidget(self.del_zone_btn)
        zone_layout.addLayout(z_btns)

        z_grid = QGridLayout()
        z_grid.setContentsMargins(0, 0, 0, 0)
        z_grid.setHorizontalSpacing(8)
        z_grid.setVerticalSpacing(6)
        self.zone_preset_combo = QComboBox(zone_box)
        for pid, preset in ZONE_RULE_PRESETS.items():
            self.zone_preset_combo.addItem(preset.label, pid)
        self.zone_seed_spin = QSpinBox(zone_box)
        self.zone_seed_spin.setRange(0, 999999)
        self.zone_seed_spin.setValue(42)
        self.zone_density_spin = QDoubleSpinBox(zone_box)
        self.zone_density_spin.setRange(0.1, 4.0)
        self.zone_density_spin.setSingleStep(0.15)
        self.zone_density_spin.setValue(1.0)
        self.zone_spacing_spin = QDoubleSpinBox(zone_box)
        self.zone_spacing_spin.setRange(48.0, 1024.0)
        self.zone_spacing_spin.setSingleStep(24.0)
        self.zone_spacing_spin.setValue(220.0)
        self.zone_slope_spin = QDoubleSpinBox(zone_box)
        self.zone_slope_spin.setRange(5.0, 75.0)
        self.zone_slope_spin.setValue(28.0)
        self.zone_slope_spin.setSuffix("°")
        self.zone_enabled_cb = QCheckBox("Enabled", zone_box)
        self.zone_enabled_cb.setChecked(True)

        z_grid.addWidget(inspector_field_label(zone_box, "Preset", min_width=0), 0, 0)
        z_grid.addWidget(self.zone_preset_combo, 0, 1, 1, 3)
        z_grid.addWidget(inspector_field_label(zone_box, "Seed", min_width=0), 1, 0)
        z_grid.addWidget(self.zone_seed_spin, 1, 1)
        z_grid.addWidget(inspector_field_label(zone_box, "Density", min_width=0), 1, 2)
        z_grid.addWidget(self.zone_density_spin, 1, 3)
        z_grid.addWidget(inspector_field_label(zone_box, "Spacing", min_width=0), 2, 0)
        z_grid.addWidget(self.zone_spacing_spin, 2, 1)
        z_grid.addWidget(inspector_field_label(zone_box, "Max slope", min_width=0), 2, 2)
        z_grid.addWidget(self.zone_slope_spin, 2, 3)
        zone_layout.addLayout(z_grid)

        z_apply_row = QHBoxLayout()
        z_apply_row.setContentsMargins(0, 0, 0, 0)
        z_apply_row.setSpacing(6)
        z_apply_row.addWidget(self.zone_enabled_cb)
        self.zone_apply_btn = QPushButton("Update Zone", zone_box)
        self.zone_apply_btn.clicked.connect(self._emit_update_zone)
        z_apply_row.addWidget(self.zone_apply_btn)
        zone_layout.addLayout(z_apply_row)
        root.addWidget(zone_box)

        # 5) Measured Scene Analysis
        analysis_box, analysis_layout = inspector_section(self, "SCENE ANALYSIS")
        self.analysis_label = QLabel("—", analysis_box)
        self.analysis_label.setObjectName("hintLabel")
        self.analysis_label.setWordWrap(True)
        analysis_layout.addWidget(self.analysis_label)
        root.addWidget(analysis_box)

        # 6) Non-Floor Inspection Layers
        layers_hint = QLabel("Non-floor", self)
        layers_hint.setObjectName("hintLabel")
        layers_box, layers_layout = inspector_section(self, "INSPECTION LAYERS", layers_hint)
        self._layer_checks: dict[str, QCheckBox] = {}
        for cat_id, label in _INSPECTION_CATEGORIES:
            cb = QCheckBox(label, layers_box)
            cb.setChecked(False)
            cb.toggled.connect(self._emit_layers)
            self._layer_checks[cat_id] = cb
            layers_layout.addWidget(cb)
        root.addWidget(layers_box)

        # 7) Conflicts & Load Warnings
        warn_box, warn_layout = inspector_section(self, "CONFLICTS & WARNINGS", divider=False)
        self.warnings_list = QListWidget(warn_box)
        self.warnings_list.setMaximumHeight(160)
        self.warnings_list.setWordWrap(True)
        self.warnings_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        warn_layout.addWidget(self.warnings_list)
        root.addWidget(warn_box)
        root.addStretch(1)

        self.set_catalog_entries(catalog_entries)
        self._set_selected_controls_enabled(False)
        self._set_zone_controls_enabled(False)

    @staticmethod
    def _make_coord_spin(parent: QWidget) -> QDoubleSpinBox:
        sp = QDoubleSpinBox(parent)
        sp.setRange(-32768.0, 32768.0)
        sp.setDecimals(1)
        sp.setSingleStep(16.0)
        return sp

    @property
    def catalog_entries(self) -> tuple[PlaceableCatalogEntry, ...]:
        return self._catalog_entries

    def set_catalog_entries(self, entries: Iterable[PlaceableCatalogEntry]) -> None:
        self._catalog_entries = tuple(entries)
        self.catalog_combo.clear()
        for entry in self._catalog_entries:
            self.catalog_combo.addItem(entry.label, entry)

    def active_catalog_entry(self) -> PlaceableCatalogEntry | None:
        data = self.catalog_combo.currentData()
        return data if isinstance(data, PlaceableCatalogEntry) else None

    def set_custom_catalog_model(
        self,
        model_path: str,
        *,
        skin: int = 0,
        is_foliage: bool = False,
        label: str | None = None,
    ) -> None:
        """Select (or insert) a custom Empires static prop model from the 3D Prop Picker."""
        norm = str(model_path).strip().replace("\\", "/")
        if not norm:
            return
        for idx in range(self.catalog_combo.count()):
            data = self.catalog_combo.itemData(idx)
            if isinstance(data, PlaceableCatalogEntry) and data.model.lower() == norm.lower():
                existing_skin = dict(data.default_keyvalues).get("skin", "0")
                if str(int(skin)) == existing_skin:
                    self.catalog_combo.setCurrentIndex(idx)
                    return
        short = norm.rsplit("/", 1)[-1].replace(".mdl", "")
        kvs: list[tuple[str, str]] = [("solid", "6")]
        if int(skin) > 0:
            kvs.append(("skin", str(int(skin))))
        if is_foliage:
            kvs.append(("disableselfshadowing", "1"))
            kvs.append(("ignorenormals", "1"))
        entry = PlaceableCatalogEntry(
            entry_id=f"custom:{short}:{int(skin)}",
            label=label or f"Custom 3D · {short}" + (f" (skin {int(skin)})" if int(skin) > 0 else ""),
            category="Custom 3D Picker",
            classname="prop_static",
            kind="prop",
            model=norm,
            z_offset_hu=0.0,
            footprint_radius_hu=64.0,
            default_keyvalues=tuple(kvs),
        )
        self.catalog_combo.addItem(entry.label, entry)
        self.catalog_combo.setCurrentIndex(self.catalog_combo.count() - 1)

    def active_zone_preset_id(self) -> str:
        val = self.zone_preset_combo.currentData()
        return str(val) if val else "temperate_forest"

    def _set_selected_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.spin_x,
            self.spin_y,
            self.spin_z,
            self.spin_yaw,
            self.apply_tf_btn,
            self.snap_z_btn,
            self.delete_ent_btn,
            self.kv_key_combo,
            self.kv_val_edit,
            self.kv_apply_btn,
        ):
            w.setEnabled(enabled)
        self.restore_ent_btn.setEnabled(
            enabled
            and self._selected_obj is not None
            and self._selected_obj.hammer_id is not None
            and self._selected_obj.origin_layer == "override"
        )

    def _set_zone_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.del_zone_btn,
            self.zone_preset_combo,
            self.zone_seed_spin,
            self.zone_density_spin,
            self.zone_spacing_spin,
            self.zone_slope_spin,
            self.zone_enabled_cb,
            self.zone_apply_btn,
        ):
            w.setEnabled(enabled)

    def _emit_layers(self) -> None:
        enabled = frozenset(cat for cat, cb in self._layer_checks.items() if cb.isChecked())
        self.inspection_layers_changed.emit(enabled)

    def _emit_transform(self, *, ground_snap: bool) -> None:
        if self._selected_obj is None:
            return
        orig = (float(self.spin_x.value()), float(self.spin_y.value()), float(self.spin_z.value()))
        ang = (
            float(self._selected_obj.angles[0]),
            float(self.spin_yaw.value()),
            float(self._selected_obj.angles[2]),
        )
        self.entity_transform_applied.emit(self._selected_obj.object_id, orig, ang, ground_snap)

    def _emit_kv(self) -> None:
        if self._selected_obj is None:
            return
        k = self.kv_key_combo.currentText().strip()
        v = self.kv_val_edit.text().strip()
        if not k:
            return
        self.entity_kv_applied.emit(self._selected_obj.object_id, {k: v})

    def _emit_delete_selected(self) -> None:
        if self._selected_obj is not None:
            self.entity_delete_requested.emit(self._selected_obj.object_id)

    def _emit_restore_selected(self) -> None:
        if self._selected_obj is not None and self._selected_obj.hammer_id is not None:
            self.entity_restore_requested.emit(int(self._selected_obj.hammer_id))

    def _selected_zone(self) -> ProceduralZone | None:
        if self._backend is None:
            return None
        row = self.zones_list.currentRow()
        zones = self._backend.overlay.procedural_zones
        if 0 <= row < len(zones):
            return zones[row]
        return None

    def _on_zone_row_changed(self, _row: int) -> None:
        if self._updating_controls:
            return
        zone = self._selected_zone()
        if zone is None:
            self._set_zone_controls_enabled(False)
            return
        self._set_zone_controls_enabled(True)
        self._updating_controls = True
        try:
            idx = self.zone_preset_combo.findData(zone.rule_preset)
            if idx >= 0:
                self.zone_preset_combo.setCurrentIndex(idx)
            self.zone_seed_spin.setValue(int(zone.seed))
            self.zone_density_spin.setValue(float(zone.density))
            self.zone_spacing_spin.setValue(float(zone.min_spacing_hu))
            self.zone_slope_spin.setValue(float(zone.max_slope_deg))
            self.zone_enabled_cb.setChecked(bool(zone.enabled))
        finally:
            self._updating_controls = False

    def _emit_update_zone(self) -> None:
        zone = self._selected_zone()
        if zone is None:
            return
        updated = ProceduralZone(
            zone_id=zone.zone_id,
            name=zone.name,
            polygon=zone.polygon,
            rule_preset=self.active_zone_preset_id(),
            seed=int(self.zone_seed_spin.value()),
            density=float(self.zone_density_spin.value()),
            min_spacing_hu=float(self.zone_spacing_spin.value()),
            max_slope_deg=float(self.zone_slope_spin.value()),
            min_height_hu=zone.min_height_hu,
            max_height_hu=zone.max_height_hu,
            avoid_existing_radius_hu=zone.avoid_existing_radius_hu,
            allowed_models=zone.allowed_models,
            enabled=bool(self.zone_enabled_cb.isChecked()),
        )
        self.zone_upserted.emit(updated)

    def _emit_delete_zone(self) -> None:
        zone = self._selected_zone()
        if zone is not None:
            self.zone_delete_requested.emit(zone.zone_id)

    def set_selected_object(self, obj: SceneObject | None) -> None:
        self._selected_obj = obj
        if obj is None:
            self.sel_info_label.setText("Click a prop or entity in 2D/3D to inspect or edit.")
            self._set_selected_controls_enabled(False)
            return
        hid_txt = f"Hammer ID #{obj.hammer_id}" if obj.hammer_id is not None else f"Overlay ID {obj.object_id}"
        mdl_txt = f"<br>Model: <code>{obj.model}</code>" if obj.model else ""
        self.sel_info_label.setText(
            f"<b>{obj.classname}</b> ({hid_txt} · layer: <b>{obj.origin_layer}</b>){mdl_txt}"
        )
        self._updating_controls = True
        try:
            self.spin_x.setValue(float(obj.origin[0]))
            self.spin_y.setValue(float(obj.origin[1]))
            self.spin_z.setValue(float(obj.origin[2]))
            self.spin_yaw.setValue(float(obj.angles[1]))
            kv_dict = dict(obj.kv)
            cur_key = self.kv_key_combo.currentText().strip()
            self.kv_val_edit.setText(kv_dict.get(cur_key, ""))
        finally:
            self._updating_controls = False
        self._set_selected_controls_enabled(not obj.locked and obj.origin_layer != "procedural_zone")

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        report: SceneAnalysisReport | None,
        *,
        selected_object: SceneObject | None = None,
    ) -> None:
        self._backend = backend
        if backend is None:
            self.summary_label.setText("No VMF scene loaded.")
            self.analysis_label.setText("—")
            self.warnings_list.clear()
            self.zones_list.clear()
            self.set_selected_object(None)
            self._set_zone_controls_enabled(False)
            for cat_id, label in _INSPECTION_CATEGORIES:
                cb = self._layer_checks[cat_id]
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.setText(f"{label} (0)")
                cb.setEnabled(False)
                cb.blockSignals(False)
            for b in (
                self.save_sidecar_btn,
                self.load_sidecar_btn,
                self.export_btn,
                self.compile_btn,
                self.close_btn,
                self.clear_sculpts_btn,
                self.place_mode_btn,
                self.browse_3d_models_btn,
                self.auto_slope_apply_btn,
                self.draw_zone_btn,
                self.add_center_zone_btn,
            ):
                b.setEnabled(False)
            return

        for b in (
            self.save_sidecar_btn,
            self.load_sidecar_btn,
            self.export_btn,
            self.compile_btn,
            self.close_btn,
            self.place_mode_btn,
            self.browse_3d_models_btn,
            self.draw_zone_btn,
            self.add_center_zone_btn,
        ):
            b.setEnabled(True)
        self.auto_slope_apply_btn.setEnabled(bool(backend.base_data.stats.displacements > 0))

        base = backend.base_data
        st = base.stats
        b = backend.surface.bounds
        ov = backend.overlay
        proc_cnt = len(backend.evaluated_procedural_objects())
        disp_ed_cnt = len(ov.displacement_deltas)
        self.clear_sculpts_btn.setEnabled(disp_ed_cnt > 0)
        dirty_mark = " *" if backend.history.is_dirty else ""
        powers_str = ", ".join(f"P{p}:{cnt}" for p, cnt in st.displacement_powers) or "none"
        routes_txt = f" · <b>{len(ov.routes)}</b> routes" if ov.routes else ""
        self.summary_label.setText(
            f"<b>{base.scene_name}{dirty_mark}</b> (SHA-256: <code>{base.source_vmf_sha256[:12]}…</code>)<br>"
            f"Overlay: <b>{len(ov.entity_overrides)}</b> overrides · <b>{len(ov.added_entities)}</b> added · "
            f"<b>{len(ov.procedural_zones)}</b> zones ({proc_cnt} proc props) · "
            f"<b>{disp_ed_cnt}</b> sculpted disps{routes_txt}<br>"
            f"Bounds: X [{b.min_x:.0f}, {b.max_x:.0f}], Y [{b.min_y:.0f}, {b.max_y:.0f}], Z [{b.min_z:.0f}, {b.max_z:.0f}] HU<br>"
            f"Brushes: {st.world_brushes}W/{st.detail_brushes}D · Disps: {st.displacements} ({powers_str}) · "
            f"Tris: {st.triangles:,} · Load: {st.load_time_ms:.0f} ms"
        )

        # Refresh zones list preserving selection
        prev_row = self.zones_list.currentRow()
        self._updating_controls = True
        try:
            self.zones_list.clear()
            for z in ov.procedural_zones:
                z_objs = sum(
                    1 for o in backend.evaluated_procedural_objects() if dict(o.kv).get("_mapire_zone_id") == z.zone_id
                )
                state_tag = "" if z.enabled else " [off]"
                self.zones_list.addItem(
                    QListWidgetItem(f"{z.zone_id} · {z.rule_preset} (seed {z.seed}, {z_objs} props){state_tag}")
                )
            if ov.procedural_zones:
                row = max(0, min(prev_row if prev_row >= 0 else 0, len(ov.procedural_zones) - 1))
                self.zones_list.setCurrentRow(row)
        finally:
            self._updating_controls = False
        self._on_zone_row_changed(self.zones_list.currentRow())

        self.set_selected_object(selected_object)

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

        counts = Counter(v.category for v in backend.inspection_volumes())
        for cat_id, label in _INSPECTION_CATEGORIES:
            cnt = counts.get(cat_id, 0)
            cb = self._layer_checks[cat_id]
            cb.blockSignals(True)
            cb.setText(f"{label} ({cnt})")
            cb.setEnabled(cnt > 0)
            if cnt == 0:
                cb.setChecked(False)
            cb.blockSignals(False)

        self.warnings_list.clear()
        warns = backend.load_warnings()
        conflicts = backend.conflicts
        if not warns and not conflicts:
            self.warnings_list.addItem(QListWidgetItem("[ok] No conflicts or load warnings."))
        else:
            for c_item in conflicts:
                self.warnings_list.addItem(
                    QListWidgetItem(f"[CONFLICT] #{c_item.hammer_id} ({c_item.op}): {c_item.reason}")
                )
            for w in warns:
                self.warnings_list.addItem(QListWidgetItem(f"[{w.severity.upper()}] {w.code}: {w.message}"))


__all__ = ["VmfInspectorPanel"]
