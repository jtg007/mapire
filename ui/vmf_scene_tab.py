"""VMF Scene Studio Tab widget: Segmented Inspector / Outliner / Changes workspace.

Presents a calm, jump-free Studio workflow with zero nested tab bars:
- ``Inspector``: Dynamic context cards (Match Setup, Selected Entity Transform/KV/I/O, Batch Edit,
  or Map Zones & Routes) plus collapsed Progressive-Disclosure drawers for Quick Place & Foliage.
- ``Outliner``: Full-height searchable entity browser with single-click role filter chips.
- ``Changes``: Dedicated non-destructive Overlay Diff & Trash manager.

Zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from PySide6.QtCore import QSettings, QSize, Qt, Signal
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
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.scene import (
    ZONE_RULE_PRESETS,
    EntityMetadataCatalog,
    PlaceableCatalogEntry,
    ProceduralZone,
    SceneObject,
    VmfOverlaySceneBackend,
    select_matching_object_ids,
)

from .brush_entity_card import BrushEntityInspectorCard
from .collapsible_drawer import ActivePageStack, CollapsibleAdvancedSection
from .inspector_model_preview_3d import InspectorModelPreview3DWidget
from .inspector_ui import inspector_field_label, inspector_section
from .studio_controls import StudioSegmentedBar
from .vmf_batch_edit_bar import VmfBatchEditBar, VmfSingleModelBar
from .vmf_entity_essential_card import entity_supports_3d_preview
from .vmf_fgd_kv_editor import VmfFgdKvEditor
from .vmf_io_editor import VmfIoEditorWidget
from .vmf_mprefab_card import VmfMprefabInspectorCard
from .vmf_outliner_panel import VmfOutlinerPanel
from .vmf_zone_inspector import VmfZoneInspectorWidget


class VmfSceneTabWidget(QWidget):
    """Tab 1 (Scene) widget with segmented Inspector / Outliner / Changes workspace."""

    entity_transform_changed = Signal(str, object, object, bool, bool)
    entity_kv_changed = Signal(str, object, bool)
    entity_prop_scale_previewed = Signal(float)
    entity_prop_scale_committed = Signal(float)
    entity_prop_scale_cancelled = Signal()
    entity_kv_reset_requested = Signal(str, str)
    entity_delete_requested = Signal(str)
    entity_restore_requested = Signal(int)

    objects_selection_changed = Signal(object)
    entity_context_menu_requested = Signal(object)
    focus_object_requested = Signal(str)
    focus_position_requested = Signal(float, float, float)
    select_same_model_requested = Signal()
    select_same_class_requested = Signal()
    duplicate_selected_requested = Signal()
    delete_selected_batch_requested = Signal()
    randomize_yaw_batch_requested = Signal()
    snap_ground_batch_requested = Signal()
    align_normal_batch_requested = Signal()
    swap_model_batch_requested = Signal(str)
    browse_swap_model_requested = Signal()
    batch_kv_requested = Signal(object)

    place_catalog_mode_requested = Signal()
    browse_3d_models_requested = Signal()
    structures_instances_requested = Signal()
    blender_prefabs_requested = Signal()
    draw_zone_requested = Signal()
    create_center_zone_requested = Signal()
    zone_upserted = Signal(object, bool)
    zone_delete_requested = Signal(str)
    preview_commit_requested = Signal()
    clear_sculpts_requested = Signal()
    auto_reground_toggled = Signal(bool)
    mprefab_scale_previewed = Signal(float)
    mprefab_scale_committed = Signal(float)
    mprefab_scale_cancelled = Signal()
    mprefab_carve_pocket_requested = Signal()
    mprefab_delete_requested = Signal()

    _CONTEXT_MODES: tuple[str, ...] = ("empty", "single", "multi", "zone_route", "mprefab", "brush")
    _SCENE_VIEW_MODES: tuple[str, ...] = ("inspector", "outliner", "diff")

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        catalog_entries: Iterable[PlaceableCatalogEntry] = (),
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend: VmfOverlaySceneBackend | None = None
        self._catalog_entries: tuple[PlaceableCatalogEntry, ...] = ()
        self._updating_controls = False
        self._zone_spin_dirty = False
        self._context_mode: str = "empty"
        self._scene_view_mode: str = "inspector"
        self._last_selected_count: int = 0
        self._last_primary_obj: SceneObject | None = None
        self._last_selected_objs: tuple[SceneObject, ...] = ()
        self._settings = settings
        self._preview_3d_enabled: bool = (
            bool(settings.value("studio/vmf_inspector_3d_preview", False, type=bool))
            if settings is not None
            else False
        )
        self._empires_params_widget: QWidget | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 10)
        root.setSpacing(8)

        # ---- Top Segmented Studio Mode Switcher: Inspector | Outliner | Changes
        self.view_segmented_bar = StudioSegmentedBar(
            (("inspector", "Inspector"), ("outliner", "Outliner"), ("diff", "Changes")),
            self,
        )
        self.view_segmented_bar.keyChanged.connect(self.set_scene_view_mode)
        self.inspector_view_btn = self.view_segmented_bar.button("inspector")
        self.outliner_view_btn = self.view_segmented_bar.button("outliner")
        self.diff_view_btn = self.view_segmented_bar.button("diff")
        root.addWidget(self.view_segmented_bar, 0)

        # Compact 3D preview toggle mounted inside the Entity Hero Header (auto-hides on logic/point entities)
        self.preview_3d_toggle_btn = QToolButton(self)
        self.preview_3d_toggle_btn.setObjectName("studioPreview3DToggle")
        self.preview_3d_toggle_btn.setText("3D")
        self.preview_3d_toggle_btn.setCheckable(True)
        self.preview_3d_toggle_btn.setChecked(self._preview_3d_enabled)
        self.preview_3d_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.preview_3d_toggle_btn.setToolTip(
            "Show interactive 3D preview of the selected model, prop, brush, or directional light (off by default)."
        )
        self.preview_3d_toggle_btn.setFixedHeight(22)
        self.preview_3d_toggle_btn.setFixedWidth(34)
        self.preview_3d_toggle_btn.setVisible(False)
        self.preview_3d_toggle_btn.toggled.connect(self._on_preview_3d_toggled)

        # ---- Main View Stack (Page 0: Inspector | Page 1: Outliner & Changes)
        self.scene_view_stack = ActivePageStack(self)

        # Page 0: Context-Sensitive Inspector + Collapsible Quick Tools
        self._inspector_view_page = QWidget(self.scene_view_stack)
        insp_root = QVBoxLayout(self._inspector_view_page)
        insp_root.setContentsMargins(0, 0, 0, 0)
        insp_root.setSpacing(8)

        # Live interactive 3D Studio Preview (only shown for model/brush/directional-light entities)
        self._preview_wrap = QWidget(self._inspector_view_page)
        self._preview_wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        prev_lay = QVBoxLayout(self._preview_wrap)
        prev_lay.setContentsMargins(0, 0, 0, 0)
        prev_lay.setSpacing(0)
        self.model_preview_3d = InspectorModelPreview3DWidget(self._preview_wrap)
        prev_lay.addWidget(self.model_preview_3d)
        self._preview_wrap.setVisible(False)
        insp_root.addWidget(self._preview_wrap, 0)

        # Dynamic Context-Sensitive Inspector Stack (0=Empty/Match Setup, 1=Single, 2=Multi, 3=Zones/Routes)
        self.context_stack = ActivePageStack(self._inspector_view_page)

        # Context Page 0: Empty selection -> Match Setup & Quick Scene Actions
        self._context_empty_page = QWidget(self.context_stack)
        empty_root = QVBoxLayout(self._context_empty_page)
        empty_root.setContentsMargins(0, 0, 0, 0)
        empty_root.setSpacing(8)
        setup_hint = QLabel("Live · 1-Undo", self._context_empty_page)
        setup_hint.setObjectName("hintLabel")
        setup_box, setup_layout = inspector_section(self._context_empty_page, "EMPIRES MATCH SETUP", setup_hint)
        self._empires_params_host_layout = QVBoxLayout()
        self._empires_params_host_layout.setContentsMargins(0, 0, 0, 0)
        self._empires_params_host_layout.setSpacing(0)
        setup_layout.addLayout(self._empires_params_host_layout)
        self.empty_selection_hint = QLabel(
            "Click any object in 2D/3D to inspect Transform, Smart Settings & Properties — or switch to Outliner above.",
            setup_box,
        )
        self.empty_selection_hint.setObjectName("hintLabel")
        self.empty_selection_hint.setWordWrap(True)
        setup_layout.addWidget(self.empty_selection_hint)
        self.open_zone_route_btn = QPushButton("Edit Map Zones && Routes…", setup_box)
        self.open_zone_route_btn.setToolTip("Inspect and edit VMF clip/trigger block zones and overlay routes.")
        self.open_zone_route_btn.clicked.connect(lambda: self.set_context_mode("zone_route"))
        setup_layout.addWidget(self.open_zone_route_btn)
        empty_root.addWidget(setup_box)
        self.context_stack.addWidget(self._context_empty_page)

        # Context Page 1: Single Selected Entity -> Hero + Transform + Smart Essentials + Inline FGD + I/O
        self._context_single_page = QWidget(self.context_stack)
        single_root = QVBoxLayout(self._context_single_page)
        single_root.setContentsMargins(0, 0, 0, 0)
        single_root.setSpacing(8)
        self.kv_editor = VmfFgdKvEditor(self._context_single_page, settings=settings)
        self.kv_editor.transform_changed.connect(self.entity_transform_changed.emit)
        self.kv_editor.kv_changed.connect(self.entity_kv_changed.emit)
        self.kv_editor.prop_scale_previewed.connect(self.entity_prop_scale_previewed.emit)
        self.kv_editor.prop_scale_committed.connect(self.entity_prop_scale_committed.emit)
        self.kv_editor.prop_scale_cancelled.connect(self.entity_prop_scale_cancelled.emit)
        self.kv_editor.kv_reset_requested.connect(self.entity_kv_reset_requested.emit)
        self.kv_editor.focus_requested.connect(self.focus_object_requested.emit)
        self.kv_editor.duplicate_requested.connect(lambda _oid: self.duplicate_selected_requested.emit())
        self.kv_editor.delete_requested.connect(self.entity_delete_requested.emit)
        self.kv_editor.restore_requested.connect(self.entity_restore_requested.emit)
        self.single_model_bar = VmfSingleModelBar(self._context_single_page)
        self.single_model_bar.browse_swap_model_requested.connect(self.browse_swap_model_requested.emit)
        self.single_model_bar.select_same_model_requested.connect(self.select_same_model_requested.emit)
        self.kv_editor.set_model_actions_widget(self.single_model_bar)
        self.kv_editor.set_preview_toggle_widget(self.preview_3d_toggle_btn)
        single_root.addWidget(self.kv_editor)

        self.io_drawer = CollapsibleAdvancedSection(
            "Entity I/O (Connections)",
            self._context_single_page,
            settings=settings,
            settings_key="studio/adv_vmf_entity_io",
            default_expanded=False,
            subtitle="Inspect & wire Source trigger outputs",
        )
        self.io_drawer.set_badge("0 outputs", tone="neutral")
        self.io_editor = VmfIoEditorWidget(self.io_drawer.body_widget)
        self.io_editor.io_summary_changed.connect(self._on_io_summary_changed)
        self.io_drawer.add_widget(self.io_editor)
        single_root.addWidget(self.io_drawer)
        self.context_stack.addWidget(self._context_single_page)

        # Context Page 2: Multi-Select -> 1-Undo Batch Edit Card
        self._context_multi_page = QWidget(self.context_stack)
        multi_root = QVBoxLayout(self._context_multi_page)
        multi_root.setContentsMargins(0, 0, 0, 0)
        multi_root.setSpacing(8)
        batch_hint = QLabel("1-Undo atomic", self._context_multi_page)
        batch_hint.setObjectName("hintLabel")
        batch_box, batch_layout = inspector_section(self._context_multi_page, "BATCH EDIT", batch_hint)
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
        self.batch_edit_bar.prop_scale_previewed.connect(self.entity_prop_scale_previewed.emit)
        self.batch_edit_bar.prop_scale_committed.connect(self.entity_prop_scale_committed.emit)
        self.batch_edit_bar.prop_scale_cancelled.connect(self.entity_prop_scale_cancelled.emit)
        batch_layout.addWidget(self.batch_edit_bar)
        multi_root.addWidget(batch_box)
        self.context_stack.addWidget(self._context_multi_page)

        # Context Page 3: Map Zones & Overlay Routes Post-Editor
        self._context_zone_route_page = QWidget(self.context_stack)
        zr_root = QVBoxLayout(self._context_zone_route_page)
        zr_root.setContentsMargins(0, 0, 0, 0)
        zr_root.setSpacing(8)
        self.zone_route_back_btn = QPushButton("← Overview", self._context_zone_route_page)
        self.zone_route_back_btn.setObjectName("subtleButton")
        self.zone_route_back_btn.setToolTip("Return to entity selection / Empires match setup.")
        self.zone_route_back_btn.clicked.connect(self._return_from_zone_route_context)
        zr_box, zr_layout = inspector_section(
            self._context_zone_route_page, "MAP ZONES & ROUTES", self.zone_route_back_btn
        )
        self.zone_route_inspector = VmfZoneInspectorWidget(zr_box)
        self.zone_route_inspector.zone_selected.connect(self._on_zone_or_route_selected_internal)
        self.zone_route_inspector.route_selected.connect(self._on_zone_or_route_selected_internal)
        zr_layout.addWidget(self.zone_route_inspector)
        zr_root.addWidget(zr_box)
        self.context_stack.addWidget(self._context_zone_route_page)

        # Context Page 4: Selected Blender .mprefab Instance(s)
        self._context_mprefab_page = QWidget(self.context_stack)
        mp_root = QVBoxLayout(self._context_mprefab_page)
        mp_root.setContentsMargins(0, 0, 0, 0)
        mp_root.setSpacing(8)
        self.mprefab_card = VmfMprefabInspectorCard(self._context_mprefab_page)
        self.mprefab_card.scale_previewed.connect(self.mprefab_scale_previewed.emit)
        self.mprefab_card.scale_committed.connect(self.mprefab_scale_committed.emit)
        self.mprefab_card.scale_cancelled.connect(self.mprefab_scale_cancelled.emit)
        self.mprefab_card.carve_pocket_requested.connect(self.mprefab_carve_pocket_requested.emit)
        self.mprefab_card.delete_requested.connect(self.mprefab_delete_requested.emit)
        mp_root.addWidget(self.mprefab_card)
        self.context_stack.addWidget(self._context_mprefab_page)

        # Context Page 5: Selected ConvexBrush / Multi-Solid FGD Brush Entity (Etappe 3C.3)
        self._context_brush_page = QWidget(self.context_stack)
        br_root = QVBoxLayout(self._context_brush_page)
        br_root.setContentsMargins(0, 0, 0, 0)
        br_root.setSpacing(8)
        self.brush_entity_card = BrushEntityInspectorCard(self._context_brush_page)
        br_root.addWidget(self.brush_entity_card)
        self.context_stack.addWidget(self._context_brush_page)

        insp_root.addWidget(self.context_stack, 0)

        # Progressive-Disclosure Drawer: Quick Place & Terrain Sculpt (keeps Inspector uncluttered)
        self.quick_place_drawer = CollapsibleAdvancedSection(
            "Quick Place & Terrain Sculpt",
            self._inspector_view_page,
            settings=settings,
            settings_key="studio/adv_vmf_quick_place",
            default_expanded=False,
            subtitle="Catalog props, Structures, Blender .mprefab & sculpt options",
        )
        add_box = self.quick_place_drawer.body_widget
        add_layout = self.quick_place_drawer.content_layout
        self.catalog_category_combo = QComboBox(add_box)
        self.catalog_category_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.catalog_category_combo.setMinimumContentsLength(8)
        self.catalog_category_combo.currentIndexChanged.connect(self._rebuild_catalog_combo)
        add_layout.addWidget(self.catalog_category_combo)
        self.catalog_combo = QComboBox(add_box)
        self.catalog_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.catalog_combo.setMinimumContentsLength(8)
        add_layout.addWidget(self.catalog_combo)
        place_grid = QGridLayout()
        place_grid.setContentsMargins(0, 0, 0, 0)
        place_grid.setHorizontalSpacing(6)
        place_grid.setVerticalSpacing(6)
        self.place_mode_btn = QPushButton("Place Tool", add_box)
        self.place_mode_btn.clicked.connect(self.place_catalog_mode_requested.emit)
        self.browse_3d_models_btn = QPushButton("3D Models…", add_box)
        self.browse_3d_models_btn.setToolTip(
            "Open the 3D Empires prop picker (including optional full VPK scan) to select any prop_static model."
        )
        self.browse_3d_models_btn.clicked.connect(self.browse_3d_models_requested.emit)
        self.structures_btn = QPushButton("Structures…", add_box)
        self.structures_btn.setToolTip("Place & edit VMF Structures (func_detail · U) and func_instance references.")
        self.structures_btn.clicked.connect(self.structures_instances_requested.emit)
        self.blender_prefabs_btn = QPushButton("Blender Prefabs…", add_box)
        self.blender_prefabs_btn.setToolTip(
            "Open Blender Prefabs (.mprefab) library to import, hot-reload, and place custom assets."
        )
        self.blender_prefabs_btn.clicked.connect(self.blender_prefabs_requested.emit)
        place_grid.addWidget(self.place_mode_btn, 0, 0)
        place_grid.addWidget(self.browse_3d_models_btn, 0, 1)
        place_grid.addWidget(self.structures_btn, 1, 0)
        place_grid.addWidget(self.blender_prefabs_btn, 1, 1)
        place_grid.setColumnStretch(0, 1)
        place_grid.setColumnStretch(1, 1)
        add_layout.addLayout(place_grid)

        sculpt_row = QHBoxLayout()
        sculpt_row.setContentsMargins(0, 0, 0, 0)
        sculpt_row.setSpacing(6)
        self.auto_reground_cb = QCheckBox("Re-ground props && entities", add_box)
        self.auto_reground_cb.setChecked(True)
        self.auto_reground_cb.setToolTip(
            "Automatically re-ground VMF props & entities in sculpted areas (preserves Z-offset, 1-Undo)."
        )
        self.auto_reground_cb.toggled.connect(self.auto_reground_toggled.emit)
        self.clear_sculpts_btn = QPushButton("Reset Sculpt", add_box)
        self.clear_sculpts_btn.setObjectName("subtleButton")
        self.clear_sculpts_btn.setToolTip(
            "Revert all non-destructive displacement sculpt & blend-alpha edits back to base VMF."
        )
        self.clear_sculpts_btn.clicked.connect(self.clear_sculpts_requested.emit)
        self.clear_sculpts_btn.setEnabled(False)
        sculpt_row.addWidget(self.auto_reground_cb, 1)
        sculpt_row.addWidget(self.clear_sculpts_btn)
        add_layout.addLayout(sculpt_row)
        insp_root.addWidget(self.quick_place_drawer, 0)

        # Procedural Polygon Zones (Progressive-Disclosure Drawer, Zero-Apply Live)
        self.procedural_zones_drawer = CollapsibleAdvancedSection(
            "Procedural Foliage Zones",
            self._inspector_view_page,
            settings=settings,
            settings_key="studio/adv_vmf_foliage_zones",
            default_expanded=False,
            subtitle="Scatter tree & rock polygons across VMF displacements",
        )
        zone_box = self.procedural_zones_drawer.body_widget
        zone_layout = self.procedural_zones_drawer.content_layout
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
        self.del_zone_btn.setObjectName("subtleDangerButton")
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
        self.zone_preset_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.zone_preset_combo.setMinimumContentsLength(8)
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
        self.zone_enabled_cb = QCheckBox("Enabled (live)", zone_box)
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
        zone_layout.addWidget(self.zone_enabled_cb)
        insp_root.addWidget(self.procedural_zones_drawer, 0)
        self.scene_view_stack.addWidget(self._inspector_view_page)

        # Page 1: Full-Height Outliner & Overlay Changes Card (zero nested tab bar!)
        self._outliner_view_page = QWidget(self.scene_view_stack)
        ol_page_root = QVBoxLayout(self._outliner_view_page)
        ol_page_root.setContentsMargins(0, 0, 0, 0)
        ol_page_root.setSpacing(0)
        self._outliner_hint = QLabel("Double-click focuses", self._outliner_view_page)
        self._outliner_hint.setObjectName("hintLabel")
        ol_box, ol_layout = inspector_section(self._outliner_view_page, "SCENE ENTITIES", self._outliner_hint)
        self.outliner_panel = VmfOutlinerPanel(ol_box, show_tab_bar=False)
        self.outliner_panel.selection_changed.connect(self.objects_selection_changed.emit)
        self.outliner_panel.entity_context_menu_requested.connect(self.entity_context_menu_requested.emit)
        self.outliner_panel.focus_object_requested.connect(self.focus_object_requested.emit)
        self.outliner_panel.focus_position_requested.connect(self.focus_position_requested.emit)
        self.outliner_panel.select_same_model_requested.connect(self.select_same_model_requested.emit)
        self.outliner_panel.select_same_class_requested.connect(self.select_same_class_requested.emit)
        self.outliner_panel.restore_base_requested.connect(self.entity_restore_requested.emit)
        self.outliner_panel.delete_added_requested.connect(self.entity_delete_requested.emit)
        self.outliner_panel.inspect_selected_requested.connect(lambda: self.set_scene_view_mode("inspector"))
        self.outliner_panel.counts_changed.connect(self._update_view_mode_counts)
        ol_layout.addWidget(self.outliner_panel)
        ol_page_root.addWidget(ol_box)
        self.scene_view_stack.addWidget(self._outliner_view_page)

        root.addWidget(self.scene_view_stack, 0)
        root.addStretch(1)

        for spin in (
            self.zone_seed_spin,
            self.zone_density_spin,
            self.zone_spacing_spin,
            self.zone_slope_spin,
        ):
            spin.valueChanged.connect(self._on_zone_spin_preview)
            spin.editingFinished.connect(self._on_zone_spin_commit)
        self.zone_preset_combo.currentIndexChanged.connect(self._on_zone_discrete_commit)
        self.zone_enabled_cb.toggled.connect(self._on_zone_discrete_commit)

        self.set_catalog_entries(catalog_entries)
        self._set_zone_controls_enabled(False)
        self.set_context_mode("empty")
        self.set_scene_view_mode("inspector")

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    @property
    def active_context_mode(self) -> str:
        return self._context_mode

    @property
    def active_scene_view_mode(self) -> str:
        return self._scene_view_mode

    def set_scene_view_mode(self, mode: str) -> None:
        """Switch top-level Scene sub-view between ``inspector``, ``outliner``, and ``diff``."""
        if mode not in self._SCENE_VIEW_MODES:
            mode = "inspector"
        self._scene_view_mode = mode
        self.view_segmented_bar.set_current_key(mode, emit=False)
        if mode == "inspector":
            self.scene_view_stack.setCurrentIndex(0)
        else:
            self.outliner_panel.set_active_subtab(1 if mode == "diff" else 0)
            self.scene_view_stack.setCurrentIndex(1)
            self._outliner_hint.setText("Non-destructive diff & trash" if mode == "diff" else "Double-click focuses")

    def _update_view_mode_counts(self, visible_outliner: int, total_diff: int) -> None:
        self.view_segmented_bar.set_segment_text("outliner", f"Outliner · {visible_outliner}" if visible_outliner > 0 else "Outliner")
        self.view_segmented_bar.set_segment_text("diff", f"Changes · {total_diff}" if total_diff > 0 else "Changes")

    def _on_io_summary_changed(self, outgoing_count: int, incoming_count: int, broken_count: int) -> None:
        has_links = outgoing_count > 0 or incoming_count > 0
        if broken_count > 0:
            self.io_drawer.set_badge(f"{outgoing_count} out · {broken_count} broken", tone="danger")
        elif has_links:
            parts = [f"{outgoing_count} out"]
            if incoming_count > 0:
                parts.append(f"{incoming_count} in")
            self.io_drawer.set_badge(" · ".join(parts), tone="accent")
        else:
            self.io_drawer.set_badge("0 outputs", tone="neutral")
        self.io_drawer.set_modified(
            has_links,
            tooltip=f"{outgoing_count} outgoing, {incoming_count} incoming I/O connection(s)",
        )
        # Auto-expand when entity actually carries I/O; collapse cleanly on plain props.
        self.io_drawer.set_expanded(has_links, persist=False, emit=False)

    def mount_empires_params_widget(self, widget: QWidget) -> None:
        if self._empires_params_widget is widget:
            return
        self._empires_params_widget = widget
        widget.setParent(self._context_empty_page)
        self._empires_params_host_layout.addWidget(widget)

    @property
    def is_3d_preview_enabled(self) -> bool:
        return self._preview_3d_enabled

    def set_3d_preview_enabled(self, enabled: bool, *, persist: bool = True) -> None:
        flag = bool(enabled)
        self._preview_3d_enabled = flag
        was = self.preview_3d_toggle_btn.blockSignals(True)
        self.preview_3d_toggle_btn.setChecked(flag)
        self.preview_3d_toggle_btn.blockSignals(was)
        if persist and self._settings is not None:
            self._settings.setValue("studio/vmf_inspector_3d_preview", flag)
        self._sync_model_preview_3d()

    def _on_preview_3d_toggled(self, checked: bool) -> None:
        self.set_3d_preview_enabled(bool(checked), persist=True)

    def set_preview_asset_context(self, game_dir: object, model_library: object = None) -> None:
        self.model_preview_3d.set_asset_context(game_dir, model_library)

    def _sync_model_preview_3d(self) -> None:
        supports_3d = entity_supports_3d_preview(self._last_primary_obj)
        self.preview_3d_toggle_btn.setVisible(self._context_mode == "single" and supports_3d)
        show = (
            self._preview_3d_enabled
            and self._context_mode in ("single", "multi")
            and supports_3d
            and self._last_primary_obj is not None
        )
        self._preview_wrap.setVisible(show)
        self.model_preview_3d.set_selected_objects(
            self._last_primary_obj,
            self._last_selected_objs,
            visible_in_context=show,
        )

    def set_context_mode(self, mode: str) -> None:
        if mode not in self._CONTEXT_MODES:
            mode = "empty"
        if mode != self._context_mode:
            self.preview_commit_requested.emit()
        self._context_mode = mode
        self.context_stack.setCurrentIndex(self._CONTEXT_MODES.index(mode))
        self._sync_model_preview_3d()

    def _on_zone_or_route_selected_internal(self, item_id: object) -> None:
        if item_id:
            self.set_context_mode("zone_route")
            self.set_scene_view_mode("inspector")

    def _return_from_zone_route_context(self) -> None:
        if self._last_selected_count >= 2:
            self.set_context_mode("multi")
        elif self._last_selected_count == 1:
            self.set_context_mode("single")
        else:
            self.set_context_mode("empty")

    def set_expert_mode(self, expert: bool) -> None:
        flag = bool(expert)
        self.kv_editor.set_expert_mode(flag)
        self.quick_place_drawer.set_expanded(flag, persist=False, emit=False)
        self.procedural_zones_drawer.set_expanded(flag, persist=False, emit=False)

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

    def _set_zone_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.del_zone_btn,
            self.zone_preset_combo,
            self.zone_seed_spin,
            self.zone_density_spin,
            self.zone_spacing_spin,
            self.zone_slope_spin,
            self.zone_enabled_cb,
        ):
            w.setEnabled(enabled)

    def _selected_zone(self) -> ProceduralZone | None:
        if self._backend is None:
            return None
        row = self.zones_list.currentRow()
        zones = self._backend.overlay.procedural_zones
        return zones[row] if 0 <= row < len(zones) else None

    def _on_zone_row_changed(self, _row: int) -> None:
        if self._updating_controls:
            return
        if self._zone_spin_dirty:
            self._zone_spin_dirty = False
            self.preview_commit_requested.emit()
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

    def _on_zone_spin_preview(self) -> None:
        if self._updating_controls:
            return
        self._zone_spin_dirty = True
        self._emit_update_zone(record_history=False)

    def _on_zone_spin_commit(self) -> None:
        if self._updating_controls or not self._zone_spin_dirty:
            return
        self._zone_spin_dirty = False
        self._emit_update_zone(record_history=True)

    def _on_zone_discrete_commit(self) -> None:
        if self._updating_controls:
            return
        self._zone_spin_dirty = False
        self._emit_update_zone(record_history=True)

    def _emit_update_zone(self, *, record_history: bool = True) -> None:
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
        self.zone_upserted.emit(updated, bool(record_history))

    def _emit_delete_zone(self) -> None:
        zone = self._selected_zone()
        if zone is not None:
            self.zone_delete_requested.emit(zone.zone_id)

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
        self._last_selected_count = len(objs)
        self._last_primary_obj = primary
        self._last_selected_objs = objs
        base_obj = None
        same_model_count = 0
        if primary is not None and self._backend is not None:
            if primary.hammer_id is not None:
                base_obj = self._backend.base_object_by_hammer_id(primary.hammer_id)
            if primary.model:
                same_model_count = len(select_matching_object_ids(self._backend, (primary.object_id,), by="model"))
        self.kv_editor.set_entity(primary, base_obj=base_obj, multi_count=len(objs))
        self.single_model_bar.set_entity(primary if len(objs) == 1 else None, same_model_count=same_model_count)
        self.batch_edit_bar.set_selected_objects(objs)
        self.outliner_panel.set_selected_ids(tuple(o.object_id for o in objs))
        if len(objs) >= 2:
            self.set_context_mode("multi")
        elif len(objs) == 1:
            self.set_context_mode("single")
        elif self._backend is None or self._context_mode not in ("zone_route", "brush", "mprefab"):
            self.set_context_mode("empty")
        else:
            self._sync_model_preview_3d()

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        *,
        selected_object: SceneObject | None = None,
        selected_objects: Sequence[SceneObject] = (),
        entity_catalog: EntityMetadataCatalog | None = None,
    ) -> None:
        self._backend = backend
        if entity_catalog is not None:
            self.kv_editor.set_metadata_catalog(entity_catalog)
            self.brush_entity_card.set_metadata_catalog(entity_catalog)

        buttons = (
            self.place_mode_btn,
            self.browse_3d_models_btn,
            self.structures_btn,
            self.blender_prefabs_btn,
            self.draw_zone_btn,
            self.add_center_zone_btn,
            self.open_zone_route_btn,
        )
        if backend is None:
            self.zones_list.clear()
            self.outliner_panel.set_scene(None)
            self.zone_route_inspector.set_scene(None)
            self.set_context_mode("empty")
            self.set_scene_view_mode("inspector")
            self.set_selected_objects(None, ())
            self._set_zone_controls_enabled(False)
            self.procedural_zones_drawer.set_modified(False)
            self.clear_sculpts_btn.setEnabled(False)
            for b in buttons:
                b.setEnabled(False)
            return

        for b in buttons:
            b.setEnabled(True)
        ov = backend.overlay
        self.clear_sculpts_btn.setEnabled(len(ov.displacement_deltas) > 0)
        self.zone_route_inspector.set_scene(backend)
        sel_tuple = (
            tuple(selected_objects)
            if selected_objects
            else ((selected_object,) if selected_object is not None else ())
        )
        self.outliner_panel.set_scene(backend, selected_ids=tuple(o.object_id for o in sel_tuple))
        self.set_selected_objects(selected_object, sel_tuple)

        prev_row = self.zones_list.currentRow()
        self._updating_controls = True
        try:
            self.zones_list.clear()
            proc_objs = backend.evaluated_procedural_objects()
            for z in ov.procedural_zones:
                z_objs = sum(1 for o in proc_objs if dict(o.kv).get("_mapire_zone_id") == z.zone_id)
                state_tag = "" if z.enabled else " [off]"
                self.zones_list.addItem(
                    QListWidgetItem(f"{z.zone_id} · {z.rule_preset} (seed {z.seed}, {z_objs} props){state_tag}")
                )
            if ov.procedural_zones:
                row = max(0, min(prev_row if prev_row >= 0 else 0, len(ov.procedural_zones) - 1))
                self.zones_list.setCurrentRow(row)
        finally:
            self._updating_controls = False
        self.procedural_zones_drawer.set_modified(
            bool(ov.procedural_zones),
            tooltip=f"{len(ov.procedural_zones)} procedural foliage zone(s) active",
        )
        self._on_zone_row_changed(self.zones_list.currentRow())


__all__ = ["VmfSceneTabWidget"]
