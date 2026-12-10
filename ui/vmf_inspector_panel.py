"""Non-destructive VMF scene & overlay inspector panel (D-160, D-161, VMF 1).

Composes focused, ``source.*``-free child widgets:
1. Read-only base VMF summary, overlay counters, sidecar Save/Load, Export, and Compile.
2. Searchable Entity Outliner + Overlay Diff / Deleted-Entities Trash (:class:`VmfOutlinerPanel`).
3. Full FGD-backed Selected Entity Inspector: X/Y/Z, Pitch/Yaw/Roll, Spawnflags & KV Table (:class:`VmfFgdKvEditor`).
4. Multi-Select & 1-Undo Batch Edit Bar (:class:`VmfBatchEditBar`).
5. Verified Empires prop & entity catalog picker, Auto Blend Alpha, Procedural Polygon Zones,
   Scene Analysis, Non-Floor Inspection Layers, and Conflicts & Warnings.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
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
    EntityMetadataCatalog,
    PlaceableCatalogEntry,
    ProceduralZone,
    SceneObject,
    VmfLeakPointfile,
    VmfOverlaySceneBackend,
    resolve_vmf_atmosphere,
)

from .inspector_ui import inspector_field_label, inspector_section
from .vmf_atmosphere_panel import VmfAtmospherePanel
from .vmf_batch_edit_bar import VmfBatchEditBar
from .vmf_empires_panel import VmfEmpiresPanel
from .vmf_fgd_kv_editor import VmfFgdKvEditor
from .vmf_io_editor import VmfIoEditorWidget
from .vmf_outliner_panel import VmfOutlinerPanel
from .vmf_visgroups_widget import VmfVisgroupsWidget
from .vmf_zone_inspector import VmfZoneInspectorWidget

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

    # Entity editing & FGD KV signals (Wave 2 + VMF 1a)
    entity_transform_applied = Signal(str, object, object, bool)  # (object_id, origin, angles, ground_snap)
    entity_kv_applied = Signal(str, object)                       # (object_id, dict[str, str])
    entity_kv_reset_requested = Signal(str, str)                  # (object_id, key)
    entity_delete_requested = Signal(str)                         # object_id
    entity_restore_requested = Signal(int)                        # hammer_id

    # Outliner, multi-select, diff & batch-edit signals (VMF 1b + 1c)
    objects_selection_changed = Signal(object)                    # tuple[str, ...]
    focus_object_requested = Signal(str)                          # object_id
    focus_position_requested = Signal(float, float, float)        # (x, y, z)
    select_same_model_requested = Signal()
    select_same_class_requested = Signal()
    duplicate_selected_requested = Signal()
    delete_selected_batch_requested = Signal()
    randomize_yaw_batch_requested = Signal()
    snap_ground_batch_requested = Signal()
    align_normal_batch_requested = Signal()
    swap_model_batch_requested = Signal(str)                      # model_path
    browse_swap_model_requested = Signal()
    batch_kv_requested = Signal(object)                           # dict[str, str]

    # Placement & procedural zone signals
    place_catalog_mode_requested = Signal()
    browse_3d_models_requested = Signal()
    auto_slope_alpha_requested = Signal(float, float, bool)       # (slope_start_deg, slope_full_deg, invert)
    draw_zone_requested = Signal()
    create_center_zone_requested = Signal()
    zone_upserted = Signal(object)                                # ProceduralZone
    zone_delete_requested = Signal(str)                           # zone_id
    clear_sculpts_requested = Signal()                            # revert displacement deltas
    auto_reground_toggled = Signal(bool)                          # toggle auto prop/entity re-grounding on sculpt

    # Atmosphere, Pre-Compile Audit & 3D Leak Viewer signals (VMF 2)
    world_overrides_applied = Signal(object)                      # VmfWorldOverrides
    fix_farz_requested = Signal()
    sync_sky_camera_fog_requested = Signal()
    reset_atmosphere_requested = Signal()
    audit_vmf_requested = Signal()
    load_leak_pointfile_requested = Signal()
    jump_leak_entity_requested = Signal()
    jump_leak_void_requested = Signal()
    clear_leak_requested = Signal()

    # Materials, Displacement Lightmaps, VIS Helpers & Auto-Cubemaps (VMF 5)
    material_swap_requested = Signal()
    vis_lightmap_tools_requested = Signal()

    # Visgroups, Structures/func_instance, BSPSource Sanitizer & Hammer++ Rebase (VMF 6)
    structures_instances_requested = Signal()
    sanitizer_requested = Signal()
    rebase_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        catalog_entries: Iterable[PlaceableCatalogEntry] = (),
    ) -> None:
        super().__init__(parent)
        self._backend: VmfOverlaySceneBackend | None = None
        self._selected_obj: SceneObject | None = None
        self._selected_objs: tuple[SceneObject, ...] = ()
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

        sculpt_row = QHBoxLayout()
        sculpt_row.setContentsMargins(0, 0, 0, 0)
        sculpt_row.setSpacing(6)
        self.auto_reground_cb = QCheckBox("Re-ground props && entities", header_box)
        self.auto_reground_cb.setChecked(True)
        self.auto_reground_cb.setToolTip(
            "Automatically re-ground VMF props & entities in sculpted areas (preserves Z-offset, 1-Undo)."
        )
        self.auto_reground_cb.toggled.connect(self.auto_reground_toggled.emit)
        self.clear_sculpts_btn = QPushButton("Reset Terrain Sculpt", header_box)
        self.clear_sculpts_btn.setToolTip(
            "Revert all non-destructive displacement sculpt & blend-alpha edits back to base VMF."
        )
        self.clear_sculpts_btn.clicked.connect(self.clear_sculpts_requested.emit)
        self.clear_sculpts_btn.setEnabled(False)
        sculpt_row.addWidget(self.auto_reground_cb, 1)
        sculpt_row.addWidget(self.clear_sculpts_btn)
        header_layout.addLayout(sculpt_row)

        diag_row = QHBoxLayout()
        diag_row.setContentsMargins(0, 0, 0, 0)
        diag_row.setSpacing(6)
        self.audit_btn = QPushButton("Pre-Compile Audit…", header_box)
        self.audit_btn.setToolTip(
            "Check brushes, sides, displacements, Power-4, edicts (/2048), missing assets, farz/sky_camera rules, and 1-Click Prop Optimizer."
        )
        self.audit_btn.clicked.connect(self.audit_vmf_requested.emit)
        self.load_leak_btn = QPushButton("Load Leak (.lin)…", header_box)
        self.load_leak_btn.setToolTip("Load a VBSP .lin pointfile to render the red 3D leak path in the viewport.")
        self.load_leak_btn.clicked.connect(self.load_leak_pointfile_requested.emit)
        diag_row.addWidget(self.audit_btn, 1)
        diag_row.addWidget(self.load_leak_btn, 1)
        header_layout.addLayout(diag_row)

        opt_row = QHBoxLayout()
        opt_row.setContentsMargins(0, 0, 0, 0)
        opt_row.setSpacing(6)
        self.material_swap_btn = QPushButton("Materials && Swap…", header_box)
        self.material_swap_btn.setToolTip(
            "Inventory VMF materials (MISSING check), Find & Replace globally or per-3D face, and live preview."
        )
        self.material_swap_btn.clicked.connect(self.material_swap_requested.emit)
        self.vis_lightmap_btn = QPushButton("Lightmaps && VIS…", header_box)
        self.vis_lightmap_btn.setToolTip(
            "Optimize displacement lightmapscale (16/32/64 + 126-luxel guard), VIS helper volumes & Auto-env_cubemaps."
        )
        self.vis_lightmap_btn.clicked.connect(self.vis_lightmap_tools_requested.emit)
        opt_row.addWidget(self.material_swap_btn, 1)
        opt_row.addWidget(self.vis_lightmap_btn, 1)
        header_layout.addLayout(opt_row)

        wf_row = QHBoxLayout()
        wf_row.setContentsMargins(0, 0, 0, 0)
        wf_row.setSpacing(6)
        self.structures_btn = QPushButton("Structures/Inst…", header_box)
        self.structures_btn.setToolTip("Place & edit VMF Structures (func_detail · U) and func_instance references.")
        self.structures_btn.clicked.connect(self.structures_instances_requested.emit)
        self.sanitizer_btn = QPushButton("Sanitizer…", header_box)
        self.sanitizer_btn.setToolTip("Non-destructive BSPSource Decompile Sanitizer (Power-4→Power-3, banned props, micro-brushes).")
        self.sanitizer_btn.clicked.connect(self.sanitizer_requested.emit)
        self.rebase_btn = QPushButton("Rebase…", header_box)
        self.rebase_btn.setToolTip("Hammer++ Smart Rebase: auto-match orphaned Hammer IDs after VMF_SHA256_MISMATCH.")
        self.rebase_btn.clicked.connect(self.rebase_requested.emit)
        wf_row.addWidget(self.structures_btn, 1)
        wf_row.addWidget(self.sanitizer_btn, 1)
        wf_row.addWidget(self.rebase_btn, 1)
        header_layout.addLayout(wf_row)

        self.leak_bar = QWidget(header_box)
        leak_layout = QVBoxLayout(self.leak_bar)
        leak_layout.setContentsMargins(0, 4, 0, 0)
        leak_layout.setSpacing(4)
        self.leak_info_label = QLabel("", self.leak_bar)
        self.leak_info_label.setObjectName("hintLabel")
        self.leak_info_label.setWordWrap(True)
        leak_layout.addWidget(self.leak_info_label)
        leak_btns = QHBoxLayout()
        leak_btns.setContentsMargins(0, 0, 0, 0)
        leak_btns.setSpacing(4)
        self.jump_leak_entity_btn = QPushButton("Jump to Leak Entity", self.leak_bar)
        self.jump_leak_entity_btn.clicked.connect(self.jump_leak_entity_requested.emit)
        self.jump_leak_void_btn = QPushButton("Jump to Void Breach", self.leak_bar)
        self.jump_leak_void_btn.clicked.connect(self.jump_leak_void_requested.emit)
        self.clear_leak_btn = QPushButton("Clear", self.leak_bar)
        self.clear_leak_btn.clicked.connect(self.clear_leak_requested.emit)
        leak_btns.addWidget(self.jump_leak_entity_btn, 1)
        leak_btns.addWidget(self.jump_leak_void_btn, 1)
        leak_btns.addWidget(self.clear_leak_btn)
        leak_layout.addLayout(leak_btns)
        self.leak_bar.setVisible(False)
        header_layout.addWidget(self.leak_bar)
        root.addWidget(header_box)

        # 1b) Live Atmosphere, Skybox, Fog & Tonemap Overrides (VMF 2a)
        atm_hint = QLabel("Live 3D · Hard Rules", self)
        atm_hint.setObjectName("hintLabel")
        atm_box, atm_layout = inspector_section(self, "ATMOSPHERE & SKYBOX", atm_hint)
        self.atmosphere_panel = VmfAtmospherePanel(atm_box)
        self.atmosphere_panel.world_overrides_applied.connect(self.world_overrides_applied.emit)
        self.atmosphere_panel.fix_farz_requested.connect(self.fix_farz_requested.emit)
        self.atmosphere_panel.sync_sky_camera_fog_requested.connect(self.sync_sky_camera_fog_requested.emit)
        self.atmosphere_panel.reset_atmosphere_requested.connect(self.reset_atmosphere_requested.emit)
        atm_layout.addWidget(self.atmosphere_panel)
        root.addWidget(atm_box)

        # 1c) Empires Map Setup, Minimap/Config Export, Balance Audit & Mirror Symmetry (VMF 4a + 4d)
        emp_hint = QLabel("Params · Minimap · 32v32 · Mirror", self)
        emp_hint.setObjectName("hintLabel")
        emp_box, emp_layout = inspector_section(self, "EMPIRES GAMEPLAY & BALANCE", emp_hint)
        self.empires_panel = VmfEmpiresPanel(emp_box)
        emp_layout.addWidget(self.empires_panel)
        root.addWidget(emp_box)

        # 2) Searchable Entity Outliner & Overlay Diff / Trash (VMF 1b)
        ol_hint = QLabel("Double-click focuses", self)
        ol_hint.setObjectName("hintLabel")
        ol_box, ol_layout = inspector_section(self, "ENTITY OUTLINER & DIFF", ol_hint)
        self.outliner_panel = VmfOutlinerPanel(ol_box)
        self.outliner_panel.selection_changed.connect(self.objects_selection_changed.emit)
        self.outliner_panel.focus_object_requested.connect(self.focus_object_requested.emit)
        self.outliner_panel.focus_position_requested.connect(self.focus_position_requested.emit)
        self.outliner_panel.select_same_model_requested.connect(self.select_same_model_requested.emit)
        self.outliner_panel.select_same_class_requested.connect(self.select_same_class_requested.emit)
        self.outliner_panel.restore_base_requested.connect(self.entity_restore_requested.emit)
        self.outliner_panel.delete_added_requested.connect(self.entity_delete_requested.emit)
        ol_layout.addWidget(self.outliner_panel)
        root.addWidget(ol_box)

        # 3) Full FGD-Backed Selected Entity Inspector (VMF 1a)
        sel_hint = QLabel("FGD · Pitch/Yaw/Roll", self)
        sel_hint.setObjectName("hintLabel")
        sel_box, sel_layout = inspector_section(self, "SELECTED ENTITY / PROP", sel_hint)
        self.kv_editor = VmfFgdKvEditor(sel_box)
        self.kv_editor.transform_applied.connect(self.entity_transform_applied.emit)
        self.kv_editor.kv_applied.connect(self.entity_kv_applied.emit)
        self.kv_editor.kv_reset_requested.connect(self.entity_kv_reset_requested.emit)
        self.kv_editor.duplicate_requested.connect(lambda _oid: self.duplicate_selected_requested.emit())
        self.kv_editor.delete_requested.connect(self.entity_delete_requested.emit)
        self.kv_editor.restore_requested.connect(self.entity_restore_requested.emit)
        sel_layout.addWidget(self.kv_editor)
        root.addWidget(sel_box)

        # 3b) Entity I/O (Connections / Outputs) & 2D/3D Links (VMF 4c)
        io_hint = QLabel("Outputs · 2D/3D Arrows · Broken Checks", self)
        io_hint.setObjectName("hintLabel")
        io_box, io_layout = inspector_section(self, "ENTITY I/O (CONNECTIONS)", io_hint)
        self.io_editor = VmfIoEditorWidget(io_box)
        io_layout.addWidget(self.io_editor)
        root.addWidget(io_box)

        # 4) Multi-Select & 1-Undo Batch Edit Bar (VMF 1c)
        batch_hint = QLabel("1-Undo atomic", self)
        batch_hint.setObjectName("hintLabel")
        batch_box, batch_layout = inspector_section(self, "BATCH EDIT", batch_hint)
        self.batch_edit_bar = VmfBatchEditBar(batch_box)
        self.batch_edit_bar.duplicate_requested.connect(self.duplicate_selected_requested.emit)
        self.batch_edit_bar.delete_requested.connect(self.delete_selected_batch_requested.emit)
        self.batch_edit_bar.select_same_model_requested.connect(self.select_same_model_requested.emit)
        self.batch_edit_bar.select_same_class_requested.connect(self.select_same_class_requested.emit)
        self.batch_edit_bar.randomize_yaw_requested.connect(self.randomize_yaw_batch_requested.emit)
        self.batch_edit_bar.snap_ground_requested.connect(self.snap_ground_batch_requested.emit)
        self.batch_edit_bar.align_normal_requested.connect(self.align_normal_batch_requested.emit)
        self.batch_edit_bar.swap_model_requested.connect(self.swap_model_batch_requested.emit)
        self.batch_edit_bar.browse_swap_model_requested.connect(self.browse_swap_model_requested.emit)
        self.batch_edit_bar.batch_kv_requested.connect(self.batch_kv_requested.emit)
        batch_layout.addWidget(self.batch_edit_bar)
        root.addWidget(batch_box)

        # 5) Add Prop / Entity / Capture Point / Building / Decal Catalog (VMF 4b)
        add_box, add_layout = inspector_section(self, "PLACE PROP / ENTITY / PREFAB")
        self.catalog_category_combo = QComboBox(add_box)
        self.catalog_category_combo.currentIndexChanged.connect(self._rebuild_catalog_combo)
        add_layout.addWidget(self.catalog_category_combo)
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

        # 6) Auto Blend Alpha by Slope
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

        # 6b) Map Zones & Overlay Routes Post-Editor (VMF 3c)
        zr_hint = QLabel("Z-bounds · corners · nav_tags", self)
        zr_hint.setObjectName("hintLabel")
        zr_box, zr_layout = inspector_section(self, "MAP ZONES & ROUTES", zr_hint)
        self.zone_route_inspector = VmfZoneInspectorWidget(zr_box)
        zr_layout.addWidget(self.zone_route_inspector)
        root.addWidget(zr_box)

        # 7) Procedural Polygon Zones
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

        # 8) Measured Scene Analysis
        analysis_box, analysis_layout = inspector_section(self, "SCENE ANALYSIS")
        self.analysis_label = QLabel("—", analysis_box)
        self.analysis_label.setObjectName("hintLabel")
        self.analysis_label.setWordWrap(True)
        analysis_layout.addWidget(self.analysis_label)
        root.addWidget(analysis_box)

        # 8b) Base-VMF Hammer Visgroups (VMF 6a — View-only filter, export unchanged)
        vg_hint = QLabel("View-only · Export intact", self)
        vg_hint.setObjectName("hintLabel")
        vg_box, vg_layout = inspector_section(self, "BASE VISGROUPS", vg_hint)
        self.visgroups_widget = VmfVisgroupsWidget(vg_box)
        vg_layout.addWidget(self.visgroups_widget)
        root.addWidget(vg_box)

        # 9) Non-Floor Inspection Layers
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

        # 10) Conflicts & Load Warnings
        warn_box, warn_layout = inspector_section(self, "CONFLICTS & WARNINGS", divider=False)
        self.warnings_list = QListWidget(warn_box)
        self.warnings_list.setMaximumHeight(160)
        self.warnings_list.setWordWrap(True)
        self.warnings_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        warn_layout.addWidget(self.warnings_list)
        root.addWidget(warn_box)
        root.addStretch(1)

        self.set_catalog_entries(catalog_entries)
        self._set_zone_controls_enabled(False)

    # ------------------------------------------------------------------ Compatibility aliases

    @property
    def sel_info_label(self):
        return self.kv_editor.sel_info_label

    @property
    def spin_x(self):
        return self.kv_editor.spin_x

    @property
    def spin_y(self):
        return self.kv_editor.spin_y

    @property
    def spin_z(self):
        return self.kv_editor.spin_z

    @property
    def spin_pitch(self):
        return self.kv_editor.spin_pitch

    @property
    def spin_yaw(self):
        return self.kv_editor.spin_yaw

    @property
    def spin_roll(self):
        return self.kv_editor.spin_roll

    @property
    def apply_tf_btn(self):
        return self.kv_editor.apply_tf_btn

    @property
    def snap_z_btn(self):
        return self.kv_editor.snap_z_btn

    @property
    def delete_ent_btn(self):
        return self.kv_editor.delete_ent_btn

    @property
    def restore_ent_btn(self):
        return self.kv_editor.restore_ent_btn

    @property
    def kv_key_combo(self):
        return self.kv_editor.kv_key_combo

    @property
    def kv_val_edit(self):
        return self.kv_editor.kv_val_edit

    @property
    def kv_apply_btn(self):
        return self.kv_editor.kv_apply_btn

    # ------------------------------------------------------------------ Catalog & Metadata

    @property
    def catalog_entries(self) -> tuple[PlaceableCatalogEntry, ...]:
        return self._catalog_entries

    def set_catalog_entries(self, entries: Iterable[PlaceableCatalogEntry]) -> None:
        self._catalog_entries = tuple(entries)
        cats: list[str] = []
        for entry in self._catalog_entries:
            if entry.category and entry.category not in cats:
                cats.append(entry.category)
        was = self.catalog_category_combo.blockSignals(True)
        self.catalog_category_combo.clear()
        self.catalog_category_combo.addItem("All Categories", "")
        for cat in cats:
            self.catalog_category_combo.addItem(cat, cat)
        self.catalog_category_combo.blockSignals(was)
        self._rebuild_catalog_combo()

    def _rebuild_catalog_combo(self) -> None:
        cat_filter = str(self.catalog_category_combo.currentData() or "")
        prev = self.active_catalog_entry()
        self.catalog_combo.clear()
        restore_idx = 0
        for entry in self._catalog_entries:
            if cat_filter and entry.category != cat_filter:
                continue
            self.catalog_combo.addItem(entry.label, entry)
            if prev is not None and entry.entry_id == prev.entry_id:
                restore_idx = self.catalog_combo.count() - 1
        if self.catalog_combo.count() > 0:
            self.catalog_combo.setCurrentIndex(restore_idx)

    def set_entity_metadata_catalog(self, catalog: EntityMetadataCatalog | None) -> None:
        self.kv_editor.set_metadata_catalog(catalog)

    def active_catalog_entry(self) -> PlaceableCatalogEntry | None:
        data = self.catalog_combo.currentData()
        return data if isinstance(data, PlaceableCatalogEntry) else None

    def select_catalog_entry_by_id(self, entry_id: str) -> PlaceableCatalogEntry | None:
        """Select a placeable catalog entry by ``entry_id`` (clearing category filter if needed)."""
        target = str(entry_id or "").strip()
        if not target:
            return None
        for idx in range(self.catalog_combo.count()):
            data = self.catalog_combo.itemData(idx)
            if isinstance(data, PlaceableCatalogEntry) and data.entry_id == target:
                self.catalog_combo.setCurrentIndex(idx)
                return data
        if any(e.entry_id == target for e in self._catalog_entries):
            self.catalog_category_combo.setCurrentIndex(0)
            for idx in range(self.catalog_combo.count()):
                data = self.catalog_combo.itemData(idx)
                if isinstance(data, PlaceableCatalogEntry) and data.entry_id == target:
                    self.catalog_combo.setCurrentIndex(idx)
                    return data
        return None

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

    # ------------------------------------------------------------------ Zone & Layer Helpers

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

    # ------------------------------------------------------------------ Selection & Scene Sync

    def set_selected_objects(
        self,
        primary: SceneObject | None,
        selected_objects: Sequence[SceneObject] = (),
    ) -> None:
        objs = tuple(selected_objects)
        if not objs and primary is not None:
            objs = (primary,)
        if primary is None and objs:
            primary = objs[0]
        self._selected_obj = primary
        self._selected_objs = objs

        base_obj = None
        if primary is not None and primary.hammer_id is not None and self._backend is not None:
            base_obj = self._backend.base_object_by_hammer_id(primary.hammer_id)

        self.kv_editor.set_entity(primary, base_obj=base_obj, multi_count=len(objs))
        self.batch_edit_bar.set_selected_objects(objs)
        self.outliner_panel.set_selected_ids(tuple(o.object_id for o in objs))

    def set_selected_object(self, obj: SceneObject | None) -> None:
        self.set_selected_objects(obj, (obj,) if obj is not None else ())

    def set_leak_pointfile(self, pointfile: VmfLeakPointfile | None) -> None:
        if pointfile is None:
            self.leak_info_label.setText("")
            self.leak_bar.setVisible(False)
            return
        ent_lbl = pointfile.entity_classname or "unknown entity"
        hid_txt = f" #{pointfile.entity_hammer_id}" if pointfile.entity_hammer_id is not None else ""
        self.leak_info_label.setText(
            f"<b style='color:#f06a6a;'>Leak active:</b> {ent_lbl}{hid_txt} · "
            f"{len(pointfile.points)} pts ({pointfile.total_length_hu:.0f} HU)"
        )
        self.leak_bar.setVisible(True)

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        report: SceneAnalysisReport | None,
        *,
        selected_object: SceneObject | None = None,
        selected_objects: Sequence[SceneObject] = (),
        entity_catalog: EntityMetadataCatalog | None = None,
    ) -> None:
        self._backend = backend
        if entity_catalog is not None:
            self.kv_editor.set_metadata_catalog(entity_catalog)

        if backend is None:
            self.summary_label.setText("No VMF scene loaded.")
            self.analysis_label.setText("—")
            self.warnings_list.clear()
            self.zones_list.clear()
            self.outliner_panel.set_scene(None)
            self.atmosphere_panel.set_atmosphere(None)
            self.zone_route_inspector.set_scene(None)
            self.set_leak_pointfile(None)
            self.set_selected_objects(None, ())
            self._set_zone_controls_enabled(False)
            for cat_id, label in _INSPECTION_CATEGORIES:
                cb = self._layer_checks[cat_id]
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.setText(f"{label} (0)")
                cb.setEnabled(False)
                cb.blockSignals(False)
            for b in (
                self.save_sidecar_btn, self.load_sidecar_btn, self.export_btn, self.compile_btn,
                self.close_btn, self.clear_sculpts_btn, self.audit_btn, self.load_leak_btn,
                self.material_swap_btn, self.vis_lightmap_btn, self.structures_btn,
                self.sanitizer_btn, self.rebase_btn, self.place_mode_btn,
                self.browse_3d_models_btn, self.auto_slope_apply_btn,
                self.draw_zone_btn, self.add_center_zone_btn,
            ):
                b.setEnabled(False)
            self.visgroups_widget.set_visgroups(None)
            self.rebase_btn.setText("Rebase…")
            return

        for b in (
            self.save_sidecar_btn, self.load_sidecar_btn, self.export_btn, self.compile_btn,
            self.close_btn, self.audit_btn, self.load_leak_btn, self.material_swap_btn,
            self.vis_lightmap_btn, self.structures_btn, self.sanitizer_btn, self.rebase_btn,
            self.place_mode_btn, self.browse_3d_models_btn, self.draw_zone_btn, self.add_center_zone_btn,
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
        rec = backend.reconciliation
        self.rebase_btn.setText(
            f"Rebase ({len(rec.conflicts)}!)…" if (rec.conflicts or not rec.sha256_matches) else "Rebase…"
        )
        opt_txt = f" · {' · '.join(opt_parts)}" if opt_parts else ""
        self.summary_label.setText(
            f"<b>{base.scene_name}{dirty_mark}</b> (SHA-256: <code>{base.source_vmf_sha256[:12]}…</code>)<br>"
            f"Overlay: <b>{len(ov.entity_overrides)}</b> overrides · <b>{len(ov.added_entities)}</b> added · "
            f"<b>{len(ov.procedural_zones)}</b> zones ({proc_cnt} proc props) · "
            f"<b>{disp_ed_cnt}</b> sculpted disps{routes_txt}{opt_txt}<br>"
            f"Bounds: X [{b.min_x:.0f}, {b.max_x:.0f}], Y [{b.min_y:.0f}, {b.max_y:.0f}], Z [{b.min_z:.0f}, {b.max_z:.0f}] HU<br>"
            f"Brushes: {st.world_brushes}W/{st.detail_brushes}D · Disps: {st.displacements} ({powers_str}) · "
            f"Tris: {st.triangles:,} · Load: {st.load_time_ms:.0f} ms"
        )

        # Refresh Atmosphere, Zone/Route Inspector & Outliner + Overlay Diff / Trash
        self.atmosphere_panel.set_atmosphere(resolve_vmf_atmosphere(backend))
        self.zone_route_inspector.set_scene(backend)
        sel_tuple = tuple(selected_objects) if selected_objects else ((selected_object,) if selected_object is not None else ())
        self.outliner_panel.set_scene(backend, selected_ids=tuple(o.object_id for o in sel_tuple))
        self.set_selected_objects(selected_object, sel_tuple)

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
