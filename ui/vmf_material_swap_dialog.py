"""Non-modal studio dialog for VMF 5 Material Find & Replace, Displacement Lightmaps, VIS Helpers & Auto-Cubemaps.

Zero ``source.*`` or ``tools.*`` imports — consumes pure ``core.scene`` DTOs and emits Qt signals
handled by :class:`ui.vmf_optimization_presenter.VmfOptimizationPresenter`.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.scene import (
    FaceLightmapOverride,
    FaceMaterialOverride,
    VmfAutoCubemapPlan,
    VmfLightmapOptimizationPlan,
    VmfMaterialInventory,
    VmfPickedFaceInfo,
    VmfVisHelperVolume,
)


class VmfMaterialSwapDialog(QDialog):
    """Studio dialog for VMF 5a (Material Swap), 5b (Lightmap Tuning), and 5c (VIS & Auto-Cubemaps)."""

    # 5a: Material Inventory, Global Swap & 3D Face Eyedropper/Paint
    refresh_inventory_requested = Signal()
    global_material_swap_requested = Signal(str, str)        # (source_material, target_material)
    side_material_override_requested = Signal(int, str, str) # (side_id, target_material, source_material)
    remove_material_override_requested = Signal(str, str, int)  # (scope, source_material, side_id)
    clear_material_overrides_requested = Signal()
    face_pick_mode_changed = Signal(str)                     # "off" | "eyedropper" | "paint"
    focus_position_requested = Signal(float, float, float)

    # 5b: Displacement Lightmap Optimization
    recompute_lightmap_plan_requested = Signal(int, int, int, int)  # (playable, cliff, outer, max_dim)
    apply_lightmap_plan_requested = Signal(object, bool)            # (plan, vbsp_only)
    clear_lightmap_overrides_requested = Signal()

    # 5c: VIS Helpers & Auto-Cubemaps
    generate_vis_helpers_requested = Signal(object)          # dict of options
    add_custom_vis_helper_requested = Signal(str, object, object, str)  # (kind, bmin, bmax, label)
    remove_vis_helper_requested = Signal(str)                # volume_id
    clear_vis_helpers_requested = Signal()
    vis_overlay_toggled = Signal(bool)
    plan_auto_cubemaps_requested = Signal(object)            # dict of options
    clear_auto_cubemaps_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VMF Materials, Lightmaps & VIS Optimization")
        self.resize(900, 660)
        self.setModal(False)

        self._inventory: VmfMaterialInventory | None = None
        self._lightmap_plan: VmfLightmapOptimizationPlan | None = None
        self._picked_face: VmfPickedFaceInfo | None = None
        self._vis_volumes: tuple[VmfVisHelperVolume, ...] = ()
        self._scene_bounds_xyz: tuple[tuple[float, float, float], tuple[float, float, float]] = (
            (-4096.0, -4096.0, -512.0),
            (4096.0, 4096.0, 2048.0),
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_materials_tab(), "Material Find && Replace")
        self.tabs.addTab(self._build_lightmaps_tab(), "Displacement Lightmaps")
        self.tabs.addTab(self._build_vis_cubemaps_tab(), "VIS Helpers && Auto-Cubemaps")
        root.addWidget(self.tabs, 1)

        bottom = QHBoxLayout()
        self.status_label = QLabel("Non-destructive overrides stored in *.mapire.json (Ctrl+Z undoable).", self)
        self.status_label.setObjectName("hintLabel")
        self.status_label.setWordWrap(True)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.close)
        bottom.addWidget(self.status_label, 1)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)

    def open_tab(self, index: int) -> None:
        self.tabs.setCurrentIndex(max(0, min(self.tabs.count() - 1, int(index))))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.set_face_pick_mode_ui("off")
        self.face_pick_mode_changed.emit("off")
        super().closeEvent(event)

    # ------------------------------------------------------------------ Tab 1: Material Find & Replace (5a)

    def _build_materials_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setSpacing(8)

        top = QHBoxLayout()
        self.mat_summary_label = QLabel("Click Refresh to scan VMF materials & MaterialCatalog…", tab)
        self.mat_summary_label.setWordWrap(True)
        self.mat_refresh_btn = QPushButton("Refresh Inventory", tab)
        self.mat_refresh_btn.clicked.connect(self.refresh_inventory_requested.emit)
        top.addWidget(self.mat_summary_label, 1)
        top.addWidget(self.mat_refresh_btn)
        lay.addLayout(top)

        filt = QHBoxLayout()
        self.mat_search_edit = QLineEdit(tab)
        self.mat_search_edit.setPlaceholderText("Filter materials (e.g. nature/, concrete/, missing)…")
        self.mat_search_edit.textChanged.connect(self._repopulate_material_table)
        self.mat_missing_only_cb = QCheckBox("MISSING only", tab)
        self.mat_missing_only_cb.toggled.connect(self._repopulate_material_table)
        self.mat_hide_tools_cb = QCheckBox("Hide tools/*", tab)
        self.mat_hide_tools_cb.setChecked(True)
        self.mat_hide_tools_cb.toggled.connect(self._repopulate_material_table)
        filt.addWidget(self.mat_search_edit, 1)
        filt.addWidget(self.mat_missing_only_cb)
        filt.addWidget(self.mat_hide_tools_cb)
        lay.addLayout(filt)

        self.mat_table = QTableWidget(0, 6, tab)
        self.mat_table.setHorizontalHeaderLabels(
            ["Material", "Faces", "Brush / Disp", "Status", "Shader", "Active Override"]
        )
        self.mat_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.mat_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.mat_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mat_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.mat_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.mat_table.itemSelectionChanged.connect(self._on_material_row_selected)
        self.mat_table.cellDoubleClicked.connect(self._on_material_row_double_clicked)
        lay.addWidget(self.mat_table, 2)

        # Global & Per-Face Swap controls
        swap_box = QGroupBox("Replace Material (Map-Wide or Single 3D Face)", tab)
        swap_lay = QVBoxLayout(swap_box)

        row_src = QHBoxLayout()
        row_src.addWidget(QLabel("Source:", swap_box))
        self.src_mat_edit = QLineEdit(swap_box)
        self.src_mat_edit.setPlaceholderText("Select row above or pick a face in 3D…")
        row_src.addWidget(self.src_mat_edit, 1)
        row_src.addWidget(QLabel("Replace with:", swap_box))
        self.dst_mat_combo = QComboBox(swap_box)
        self.dst_mat_combo.setEditable(True)
        self.dst_mat_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.dst_mat_combo.setMinimumWidth(260)
        row_src.addWidget(self.dst_mat_combo, 1)
        swap_lay.addLayout(row_src)

        row_btns = QHBoxLayout()
        self.replace_global_btn = QPushButton("Replace Globally (1 Undo)", swap_box)
        self.replace_global_btn.setObjectName("primaryButton")
        self.replace_global_btn.clicked.connect(self._emit_global_swap)
        self.focus_mat_btn = QPushButton("Focus Sample Face", swap_box)
        self.focus_mat_btn.clicked.connect(self._focus_selected_material)
        self.eyedropper_btn = QPushButton("Pick Face in 3D (Eyedropper)", swap_box)
        self.eyedropper_btn.setCheckable(True)
        self.eyedropper_btn.toggled.connect(self._on_eyedropper_toggled)
        self.paint_face_btn = QPushButton("Paint Face in 3D", swap_box)
        self.paint_face_btn.setCheckable(True)
        self.paint_face_btn.toggled.connect(self._on_paint_face_toggled)
        row_btns.addWidget(self.replace_global_btn)
        row_btns.addWidget(self.focus_mat_btn)
        row_btns.addWidget(self.eyedropper_btn)
        row_btns.addWidget(self.paint_face_btn)
        swap_lay.addLayout(row_btns)

        row_face = QHBoxLayout()
        self.picked_face_label = QLabel("Picked 3D Face: none (enable Eyedropper and click any brush/disp in 3D)", swap_box)
        self.picked_face_label.setObjectName("hintLabel")
        self.replace_face_btn = QPushButton("Replace Picked Face Only (1 Undo)", swap_box)
        self.replace_face_btn.setEnabled(False)
        self.replace_face_btn.clicked.connect(self._emit_side_swap)
        row_face.addWidget(self.picked_face_label, 1)
        row_face.addWidget(self.replace_face_btn)
        swap_lay.addLayout(row_face)
        lay.addWidget(swap_box)

        # Active overrides list
        ov_box = QGroupBox("Active Non-Destructive Material Overrides", tab)
        ov_lay = QHBoxLayout(ov_box)
        self.mat_overrides_list = QListWidget(ov_box)
        self.mat_overrides_list.setMaximumHeight(110)
        ov_btns = QVBoxLayout()
        self.remove_mat_ov_btn = QPushButton("Remove Selected", ov_box)
        self.remove_mat_ov_btn.clicked.connect(self._emit_remove_selected_mat_override)
        self.clear_mat_ov_btn = QPushButton("Reset All Materials", ov_box)
        self.clear_mat_ov_btn.clicked.connect(self.clear_material_overrides_requested.emit)
        ov_btns.addWidget(self.remove_mat_ov_btn)
        ov_btns.addWidget(self.clear_mat_ov_btn)
        ov_btns.addStretch(1)
        ov_lay.addWidget(self.mat_overrides_list, 1)
        ov_lay.addLayout(ov_btns)
        lay.addWidget(ov_box)

        return tab

    # ------------------------------------------------------------------ Tab 2: Displacement Lightmaps (5b)

    def _build_lightmaps_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setSpacing(8)

        cfg = QHBoxLayout()
        cfg.addWidget(QLabel("Playable:", tab))
        self.lm_playable_combo = QComboBox(tab)
        self.lm_playable_combo.addItems(["8", "16", "32"])
        self.lm_playable_combo.setCurrentText("16")
        cfg.addWidget(self.lm_playable_combo)

        cfg.addWidget(QLabel("Steep Cliff:", tab))
        self.lm_cliff_combo = QComboBox(tab)
        self.lm_cliff_combo.addItems(["16", "32", "64"])
        self.lm_cliff_combo.setCurrentText("32")
        cfg.addWidget(self.lm_cliff_combo)

        cfg.addWidget(QLabel("Outer Rim / Seabed:", tab))
        self.lm_outer_combo = QComboBox(tab)
        self.lm_outer_combo.addItems(["32", "64", "128"])
        self.lm_outer_combo.setCurrentText("64")
        cfg.addWidget(self.lm_outer_combo)

        cfg.addWidget(QLabel("VBSP Max Luxels:", tab))
        self.lm_max_dim_spin = QSpinBox(tab)
        self.lm_max_dim_spin.setRange(64, 125)
        self.lm_max_dim_spin.setValue(124)
        cfg.addWidget(self.lm_max_dim_spin)

        self.lm_analyze_btn = QPushButton("Analyze Displacements", tab)
        self.lm_analyze_btn.clicked.connect(self._emit_recompute_lm)
        cfg.addWidget(self.lm_analyze_btn)
        lay.addLayout(cfg)

        self.lm_summary_label = QLabel("Adaptive lightmapscale (16 / 32 / 64 + VBSP 126-luxel guard).", tab)
        self.lm_summary_label.setWordWrap(True)
        lay.addWidget(self.lm_summary_label)

        self.lm_table = QTableWidget(0, 7, tab)
        self.lm_table.setHorizontalHeaderLabels(
            ["Side ID", "Zone", "Slope", "Base → Cur", "Recommended", "Luxels (U×V)", "VBSP Guard"]
        )
        self.lm_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.lm_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.lm_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.lm_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.lm_table.cellDoubleClicked.connect(self._on_lm_row_double_clicked)
        lay.addWidget(self.lm_table, 1)

        btns = QHBoxLayout()
        self.lm_apply_all_btn = QPushButton("Apply Adaptive Optimization (1 Undo)", tab)
        self.lm_apply_all_btn.setObjectName("primaryButton")
        self.lm_apply_all_btn.clicked.connect(lambda: self._emit_apply_lm(False))
        self.lm_fix_vbsp_btn = QPushButton("Fix >126-Luxel Risks Only (1 Undo)", tab)
        self.lm_fix_vbsp_btn.clicked.connect(lambda: self._emit_apply_lm(True))
        self.lm_clear_btn = QPushButton("Reset Lightmap Overrides", tab)
        self.lm_clear_btn.clicked.connect(self.clear_lightmap_overrides_requested.emit)
        btns.addWidget(self.lm_apply_all_btn)
        btns.addWidget(self.lm_fix_vbsp_btn)
        btns.addWidget(self.lm_clear_btn)
        lay.addLayout(btns)

        return tab

    # ------------------------------------------------------------------ Tab 3: VIS Helpers & Auto-Cubemaps (5c)

    def _build_vis_cubemaps_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setSpacing(8)

        # VIS Helpers section
        vis_box = QGroupBox("VIS-Helper Volumes (Visgroup: mapire_vis_helpers)", tab)
        vis_lay = QVBoxLayout(vis_box)

        opt_row = QHBoxLayout()
        self.vis_blockers_cb = QCheckBox("Buried toolsnodraw Blockers", vis_box)
        self.vis_blockers_cb.setChecked(True)
        self.vis_hint_cb = QCheckBox("Horizontal toolshint Plane", vis_box)
        self.vis_hint_cb.setChecked(True)
        self.vis_clusters_cb = QCheckBox("Upper-Air func_viscluster", vis_box)
        self.vis_clusters_cb.setChecked(True)
        self.vis_show_overlay_cb = QCheckBox("Show 2D/3D Overlay", vis_box)
        self.vis_show_overlay_cb.setChecked(True)
        self.vis_show_overlay_cb.toggled.connect(self.vis_overlay_toggled.emit)
        opt_row.addWidget(self.vis_blockers_cb)
        opt_row.addWidget(self.vis_hint_cb)
        opt_row.addWidget(self.vis_clusters_cb)
        opt_row.addWidget(self.vis_show_overlay_cb)
        vis_lay.addLayout(opt_row)

        num_row = QHBoxLayout()
        num_row.addWidget(QLabel("Clearance (HU):", vis_box))
        self.vis_clearance_spin = QDoubleSpinBox(vis_box)
        self.vis_clearance_spin.setRange(16.0, 256.0)
        self.vis_clearance_spin.setSingleStep(8.0)
        self.vis_clearance_spin.setValue(32.0)
        num_row.addWidget(self.vis_clearance_spin)

        num_row.addWidget(QLabel("Min Relief (HU):", vis_box))
        self.vis_relief_spin = QDoubleSpinBox(vis_box)
        self.vis_relief_spin.setRange(64.0, 2048.0)
        self.vis_relief_spin.setSingleStep(32.0)
        self.vis_relief_spin.setValue(192.0)
        num_row.addWidget(self.vis_relief_spin)

        num_row.addWidget(QLabel("Max Blockers:", vis_box))
        self.vis_max_blockers_spin = QSpinBox(vis_box)
        self.vis_max_blockers_spin.setRange(1, 224)
        self.vis_max_blockers_spin.setValue(96)
        num_row.addWidget(self.vis_max_blockers_spin)

        self.vis_generate_btn = QPushButton("Auto-Generate VIS Helpers (1 Undo)", vis_box)
        self.vis_generate_btn.setObjectName("primaryButton")
        self.vis_generate_btn.clicked.connect(self._emit_generate_vis)
        num_row.addWidget(self.vis_generate_btn)
        vis_lay.addLayout(num_row)

        # Manual custom volume row
        custom_row = QHBoxLayout()
        self.vis_custom_kind_combo = QComboBox(vis_box)
        self.vis_custom_kind_combo.addItem("func_viscluster (Sky Box)", "func_viscluster")
        self.vis_custom_kind_combo.addItem("Horizontal toolshint Plane", "hint_plane")
        self.vis_custom_kind_combo.addItem("Buried toolsnodraw Blocker", "vis_blocker")
        self.vis_custom_z0 = QDoubleSpinBox(vis_box)
        self.vis_custom_z0.setRange(-16000.0, 16000.0)
        self.vis_custom_z0.setPrefix("Z0 ")
        self.vis_custom_z0.setValue(512.0)
        self.vis_custom_z1 = QDoubleSpinBox(vis_box)
        self.vis_custom_z1.setRange(-16000.0, 16000.0)
        self.vis_custom_z1.setPrefix("Z1 ")
        self.vis_custom_z1.setValue(1536.0)
        self.vis_add_custom_btn = QPushButton("Add Full-XY Volume", vis_box)
        self.vis_add_custom_btn.clicked.connect(self._emit_add_custom_vis)
        custom_row.addWidget(self.vis_custom_kind_combo, 1)
        custom_row.addWidget(self.vis_custom_z0)
        custom_row.addWidget(self.vis_custom_z1)
        custom_row.addWidget(self.vis_add_custom_btn)
        vis_lay.addLayout(custom_row)

        list_row = QHBoxLayout()
        self.vis_list = QListWidget(vis_box)
        self.vis_list.setMaximumHeight(130)
        self.vis_list.itemDoubleClicked.connect(self._on_vis_item_double_clicked)
        vbtns = QVBoxLayout()
        self.vis_remove_btn = QPushButton("Remove Selected", vis_box)
        self.vis_remove_btn.clicked.connect(self._emit_remove_vis)
        self.vis_clear_btn = QPushButton("Clear All VIS Helpers", vis_box)
        self.vis_clear_btn.clicked.connect(self.clear_vis_helpers_requested.emit)
        vbtns.addWidget(self.vis_remove_btn)
        vbtns.addWidget(self.vis_clear_btn)
        vbtns.addStretch(1)
        list_row.addWidget(self.vis_list, 1)
        list_row.addLayout(vbtns)
        vis_lay.addLayout(list_row)
        lay.addWidget(vis_box)

        # Auto-Cubemaps section
        cube_box = QGroupBox("Auto-env_cubemap Planner (source/cubemaps.py + VMF 3D BVH)", tab)
        cube_form = QFormLayout(cube_box)
        c_row = QHBoxLayout()
        self.cube_max_spin = QSpinBox(cube_box)
        self.cube_max_spin.setRange(0, 48)
        self.cube_max_spin.setSpecialValueText("Auto (6–24)")
        self.cube_max_spin.setValue(0)
        self.cube_spacing_spin = QDoubleSpinBox(cube_box)
        self.cube_spacing_spin.setRange(0.0, 8192.0)
        self.cube_spacing_spin.setSingleStep(128.0)
        self.cube_spacing_spin.setSpecialValueText("Auto")
        self.cube_spacing_spin.setValue(0.0)
        self.cube_height_spin = QDoubleSpinBox(cube_box)
        self.cube_height_spin.setRange(16.0, 512.0)
        self.cube_height_spin.setSingleStep(16.0)
        self.cube_height_spin.setValue(96.0)
        self.cube_size_combo = QComboBox(cube_box)
        for code, lbl in ((0, "Default (32×32)"), (1, "1×1"), (2, "2×2"), (3, "4×4"), (4, "8×8"), (5, "16×16"), (6, "32×32"), (7, "64×64")):
            self.cube_size_combo.addItem(lbl, code)
        c_row.addWidget(QLabel("Max:", cube_box))
        c_row.addWidget(self.cube_max_spin)
        c_row.addWidget(QLabel("Min Spacing:", cube_box))
        c_row.addWidget(self.cube_spacing_spin)
        c_row.addWidget(QLabel("Height +HU:", cube_box))
        c_row.addWidget(self.cube_height_spin)
        c_row.addWidget(QLabel("Resolution:", cube_box))
        c_row.addWidget(self.cube_size_combo)
        cube_form.addRow(c_row)

        c_opts = QHBoxLayout()
        self.cube_avoid_existing_cb = QCheckBox("Avoid existing VMF env_cubemaps", cube_box)
        self.cube_avoid_existing_cb.setChecked(True)
        self.cube_replace_auto_cb = QCheckBox("Replace previous Mapire auto-cubemaps", cube_box)
        self.cube_replace_auto_cb.setChecked(True)
        c_opts.addWidget(self.cube_avoid_existing_cb)
        c_opts.addWidget(self.cube_replace_auto_cb)
        c_opts.addStretch(1)
        cube_form.addRow(c_opts)

        c_btns = QHBoxLayout()
        self.cube_plan_btn = QPushButton("Plan && Place Auto-Cubemaps (1 Undo)", cube_box)
        self.cube_plan_btn.setObjectName("primaryButton")
        self.cube_plan_btn.clicked.connect(self._emit_plan_cubemaps)
        self.cube_clear_btn = QPushButton("Clear Auto-Cubemaps", cube_box)
        self.cube_clear_btn.clicked.connect(self.clear_auto_cubemaps_requested.emit)
        self.cube_status_label = QLabel("Places env_cubemap probes at bases, corridors, water & landmarks.", cube_box)
        self.cube_status_label.setObjectName("hintLabel")
        c_btns.addWidget(self.cube_plan_btn)
        c_btns.addWidget(self.cube_clear_btn)
        c_btns.addWidget(self.cube_status_label, 1)
        cube_form.addRow(c_btns)
        lay.addWidget(cube_box)

        return tab

    # ------------------------------------------------------------------ External State Binding

    def set_loading_inventory(self, loading: bool, message: str = "") -> None:
        self.mat_refresh_btn.setEnabled(not loading)
        if loading:
            self.mat_summary_label.setText(message or "Scanning VMF materials & MaterialCatalog…")
        elif message:
            self.mat_summary_label.setText(message)

    def set_inventory(self, inventory: VmfMaterialInventory | None) -> None:
        self._inventory = inventory
        self.mat_refresh_btn.setEnabled(True)
        if inventory is None:
            self.mat_summary_label.setText("No VMF scene loaded.")
            self.mat_table.setRowCount(0)
            return
        self.mat_summary_label.setText(inventory.format_summary())
        cur_text = self.dst_mat_combo.currentText()
        self.dst_mat_combo.blockSignals(True)
        self.dst_mat_combo.clear()
        if inventory.available_catalog_materials:
            self.dst_mat_combo.addItems(list(inventory.available_catalog_materials))
        if cur_text:
            self.dst_mat_combo.setEditText(cur_text)
        self.dst_mat_combo.blockSignals(False)
        self._repopulate_material_table()

    def set_active_material_overrides(self, overrides: Sequence[FaceMaterialOverride]) -> None:
        self.mat_overrides_list.clear()
        for ov in overrides:
            if ov.scope == "global":
                txt = f"[Global] {ov.source_material}  →  {ov.target_material}"
            else:
                src_hint = f" ({ov.source_material})" if ov.source_material else ""
                txt = f"[Side #{ov.side_id}]{src_hint}  →  {ov.target_material}"
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, ov)
            self.mat_overrides_list.addItem(item)
        self.clear_mat_ov_btn.setEnabled(bool(overrides))
        if self._inventory is not None:
            self._repopulate_material_table()

    def set_picked_face(self, info: VmfPickedFaceInfo | None) -> None:
        self._picked_face = info
        if info is None:
            self.picked_face_label.setText("Picked 3D Face: none")
            self.replace_face_btn.setEnabled(False)
            return
        arrow = f" → {info.effective_material}" if info.effective_material != info.base_material else ""
        self.picked_face_label.setText(
            f"Picked Side #{info.side_id} ({info.surface_kind}): {info.base_material}{arrow}"
        )
        self.src_mat_edit.setText(info.base_material)
        self.replace_face_btn.setEnabled(True)

    def set_face_pick_mode_ui(self, mode: str) -> None:
        for btn, key in ((self.eyedropper_btn, "eyedropper"), (self.paint_face_btn, "paint")):
            was = btn.blockSignals(True)
            btn.setChecked(mode == key)
            btn.blockSignals(was)

    def set_lightmap_plan(
        self,
        plan: VmfLightmapOptimizationPlan | None,
        active_overrides: Sequence[FaceLightmapOverride] = (),
    ) -> None:
        self._lightmap_plan = plan
        self.lm_clear_btn.setEnabled(bool(active_overrides))
        if plan is None:
            self.lm_summary_label.setText("No VMF scene loaded.")
            self.lm_table.setRowCount(0)
            self.lm_apply_all_btn.setEnabled(False)
            self.lm_fix_vbsp_btn.setEnabled(False)
            return
        self.lm_summary_label.setText(plan.format_summary())
        self.lm_apply_all_btn.setEnabled(plan.total_displacements > 0)
        self.lm_fix_vbsp_btn.setEnabled(plan.vbsp_violations_before > 0)

        self.lm_table.setRowCount(len(plan.recommendations))
        for r, rec in enumerate(plan.recommendations):
            vals = (
                f"#{rec.side_id} (p{rec.power})",
                rec.zone,
                f"{rec.mean_slope_deg:.1f}°",
                f"{rec.base_lightmapscale} → {rec.current_lightmapscale}",
                str(rec.recommended_lightmapscale),
                f"{rec.luxels_u_after}×{rec.luxels_v_after}",
                "VBSP >126 FIX" if rec.current_exceeds_vbsp_limit else ("Clamped" if rec.clamped_for_vbsp_limit else "OK"),
            )
            for c, text in enumerate(vals):
                it = QTableWidgetItem(text)
                if c == 0:
                    it.setData(Qt.ItemDataRole.UserRole, rec.center_xyz)
                if rec.current_exceeds_vbsp_limit and c == 6:
                    it.setForeground(QColor("#ff5c72"))
                elif rec.needs_change and c == 4:
                    it.setForeground(QColor("#52e096"))
                self.lm_table.setItem(r, c, it)

    def set_vis_state(
        self,
        volumes: Sequence[VmfVisHelperVolume],
        *,
        scene_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        overlay_visible: bool = True,
    ) -> None:
        self._vis_volumes = tuple(volumes)
        if scene_bounds is not None:
            self._scene_bounds_xyz = scene_bounds
        was = self.vis_show_overlay_cb.blockSignals(True)
        self.vis_show_overlay_cb.setChecked(bool(overlay_visible))
        self.vis_show_overlay_cb.blockSignals(was)
        self.vis_list.clear()
        for vol in self._vis_volumes:
            sx, sy, sz = vol.size_xyz
            txt = f"[{vol.kind}] {vol.volume_id}: {vol.label or vol.kind} ({sx:.0f}×{sy:.0f}×{sz:.0f} HU, Z={vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f})"
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, vol)
            self.vis_list.addItem(item)
        self.vis_clear_btn.setEnabled(bool(self._vis_volumes))

    def set_cubemap_status(self, text: str, *, busy: bool = False) -> None:
        self.cube_plan_btn.setEnabled(not busy)
        self.cube_status_label.setText(text)

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    # ------------------------------------------------------------------ Internal Table / Signal Helpers

    def _repopulate_material_table(self) -> None:
        inv = self._inventory
        if inv is None:
            return
        needle = self.mat_search_edit.text().strip().lower()
        missing_only = self.mat_missing_only_cb.isChecked()
        hide_tools = self.mat_hide_tools_cb.isChecked()

        # Overlay maps reflected live from list items
        global_ov: dict[str, str] = {}
        side_cnt: dict[str, int] = {}
        for i in range(self.mat_overrides_list.count()):
            ov = self.mat_overrides_list.item(i).data(Qt.ItemDataRole.UserRole)
            if isinstance(ov, FaceMaterialOverride):
                if ov.scope == "global":
                    global_ov[ov.source_material] = ov.target_material
                elif ov.source_material:
                    side_cnt[ov.source_material] = side_cnt.get(ov.source_material, 0) + 1

        rows = []
        for entry in inv.entries:
            if hide_tools and entry.status == "tool":
                continue
            if missing_only and not entry.is_missing:
                continue
            if needle and needle not in entry.material.lower() and needle not in entry.status.lower():
                continue
            rows.append(entry)

        self.mat_table.setRowCount(len(rows))
        for r, entry in enumerate(rows):
            ov_parts: list[str] = []
            g_dst = global_ov.get(entry.material, entry.overridden_to)
            if g_dst:
                ov_parts.append(f"→ {g_dst}")
            sc = side_cnt.get(entry.material, entry.side_override_count)
            if sc:
                ov_parts.append(f"{sc} face(s)")
            status_lbl = {
                "ok": "OK",
                "missing": "MISSING",
                "missing_textures": f"MISSING VTF ({len(entry.missing_textures)})",
                "tool": "Tool",
                "unchecked": "Unchecked",
            }.get(entry.status, entry.status)
            cells = (
                entry.material,
                str(entry.face_count),
                f"{entry.brush_face_count} / {entry.displacement_face_count}",
                status_lbl,
                entry.shader or "—",
                " · ".join(ov_parts) if ov_parts else "—",
            )
            for c, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                if c == 0:
                    it.setData(Qt.ItemDataRole.UserRole, entry)
                if c == 3:
                    if entry.status == "missing":
                        it.setForeground(QColor("#ff5c72"))
                    elif entry.status == "missing_textures":
                        it.setForeground(QColor("#ffb84d"))
                    elif entry.status == "ok":
                        it.setForeground(QColor("#52e096"))
                self.mat_table.setItem(r, c, it)

    def _selected_material_entry(self):
        row = self.mat_table.currentRow()
        if row < 0:
            return None
        it = self.mat_table.item(row, 0)
        return it.data(Qt.ItemDataRole.UserRole) if it is not None else None

    def _on_material_row_selected(self) -> None:
        entry = self._selected_material_entry()
        if entry is not None:
            self.src_mat_edit.setText(entry.material)

    def _on_material_row_double_clicked(self, row: int, _col: int) -> None:
        it = self.mat_table.item(row, 0)
        entry = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
        if entry is not None and entry.sample_position is not None:
            x, y, z = entry.sample_position
            self.focus_position_requested.emit(float(x), float(y), float(z))

    def _focus_selected_material(self) -> None:
        entry = self._selected_material_entry()
        if entry is not None and entry.sample_position is not None:
            x, y, z = entry.sample_position
            self.focus_position_requested.emit(float(x), float(y), float(z))

    def _emit_global_swap(self) -> None:
        src = self.src_mat_edit.text().strip()
        dst = self.dst_mat_combo.currentText().strip()
        if src and dst:
            self.global_material_swap_requested.emit(src, dst)

    def _emit_side_swap(self) -> None:
        if self._picked_face is None:
            return
        dst = self.dst_mat_combo.currentText().strip()
        if dst:
            self.side_material_override_requested.emit(
                int(self._picked_face.side_id),
                dst,
                self._picked_face.base_material,
            )

    def _on_eyedropper_toggled(self, checked: bool) -> None:
        if checked:
            was = self.paint_face_btn.blockSignals(True)
            self.paint_face_btn.setChecked(False)
            self.paint_face_btn.blockSignals(was)
            self.face_pick_mode_changed.emit("eyedropper")
        elif not self.paint_face_btn.isChecked():
            self.face_pick_mode_changed.emit("off")

    def _on_paint_face_toggled(self, checked: bool) -> None:
        if checked:
            was = self.eyedropper_btn.blockSignals(True)
            self.eyedropper_btn.setChecked(False)
            self.eyedropper_btn.blockSignals(was)
            self.face_pick_mode_changed.emit("paint")
        elif not self.eyedropper_btn.isChecked():
            self.face_pick_mode_changed.emit("off")

    def _emit_remove_selected_mat_override(self) -> None:
        item = self.mat_overrides_list.currentItem()
        if item is None:
            return
        ov = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(ov, FaceMaterialOverride):
            self.remove_material_override_requested.emit(
                ov.scope,
                ov.source_material,
                int(ov.side_id) if ov.side_id is not None else -1,
            )

    def _emit_recompute_lm(self) -> None:
        self.recompute_lightmap_plan_requested.emit(
            int(self.lm_playable_combo.currentText()),
            int(self.lm_cliff_combo.currentText()),
            int(self.lm_outer_combo.currentText()),
            int(self.lm_max_dim_spin.value()),
        )

    def _emit_apply_lm(self, vbsp_only: bool) -> None:
        if self._lightmap_plan is not None:
            self.apply_lightmap_plan_requested.emit(self._lightmap_plan, bool(vbsp_only))

    def _on_lm_row_double_clicked(self, row: int, _col: int) -> None:
        it = self.lm_table.item(row, 0)
        pos = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
        if isinstance(pos, tuple) and len(pos) == 3:
            self.focus_position_requested.emit(float(pos[0]), float(pos[1]), float(pos[2]))

    def _emit_generate_vis(self) -> None:
        self.generate_vis_helpers_requested.emit(
            {
                "include_blockers": bool(self.vis_blockers_cb.isChecked()),
                "include_hint_plane": bool(self.vis_hint_cb.isChecked()),
                "include_visclusters": bool(self.vis_clusters_cb.isChecked()),
                "blocker_clearance_hu": float(self.vis_clearance_spin.value()),
                "blocker_min_relief_hu": float(self.vis_relief_spin.value()),
                "blocker_max_solids": int(self.vis_max_blockers_spin.value()),
            }
        )

    def _emit_add_custom_vis(self) -> None:
        kind = str(self.vis_custom_kind_combo.currentData() or "func_viscluster")
        (bx0, by0, _bz0), (bx1, by1, _bz1) = self._scene_bounds_xyz
        z0 = float(self.vis_custom_z0.value())
        z1 = float(self.vis_custom_z1.value())
        if kind == "hint_plane":
            z1 = z0 + 64.0
        elif z1 <= z0 + 16.0:
            z1 = z0 + 128.0
        bmin = (bx0 + 64.0, by0 + 64.0, z0)
        bmax = (bx1 - 64.0, by1 - 64.0, z1)
        self.add_custom_vis_helper_requested.emit(kind, bmin, bmax, f"Custom {kind} (Z={z0:.0f}→{z1:.0f})")

    def _emit_remove_vis(self) -> None:
        item = self.vis_list.currentItem()
        if item is None:
            return
        vol = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(vol, VmfVisHelperVolume):
            self.remove_vis_helper_requested.emit(vol.volume_id)

    def _on_vis_item_double_clicked(self, item: QListWidgetItem) -> None:
        vol = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(vol, VmfVisHelperVolume):
            x, y, z = vol.center_xyz
            self.focus_position_requested.emit(float(x), float(y), float(z))

    def _emit_plan_cubemaps(self) -> None:
        max_c = int(self.cube_max_spin.value())
        spacing = float(self.cube_spacing_spin.value())
        self.plan_auto_cubemaps_requested.emit(
            {
                "max_cubemaps": max_c if max_c > 0 else None,
                "min_spacing_hu": spacing if spacing > 0.0 else None,
                "height_offset_hu": float(self.cube_height_spin.value()),
                "cubemap_size": int(self.cube_size_combo.currentData() or 0),
                "avoid_existing_cubemaps": bool(self.cube_avoid_existing_cb.isChecked()),
                "replace_previous_auto": bool(self.cube_replace_auto_cb.isChecked()),
            }
        )


__all__ = ["VmfMaterialSwapDialog"]
