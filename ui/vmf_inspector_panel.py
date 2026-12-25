"""Non-destructive VMF scene & overlay inspector facade composing the 4 Studio Tab widgets.

Composes four focused ``source.*``-free tab widgets:
- :class:`ui.vmf_scene_tab.VmfSceneTabWidget` (Outliner, Dynamic Inspector, I/O, Batch, Catalog, Zones)
- :class:`ui.vmf_world_style_tab.VmfWorldStyleTabWidget` (Atmosphere, Materials/VIS, Slope, Visgroups, Layers)
- :class:`ui.vmf_check_tab.VmfCheckTabWidget` (Rebase Banner, Balance Audit, Mirror, Audit, Sanitizer, Warnings)
- :class:`ui.vmf_build_tab.VmfBuildTabWidget` (Scene Summary, Sidecar, Export, Compile, Minimap/Cfg Export, Leaks)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import shiboken6
from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from core.analysis import SceneAnalysisReport
from core.scene import (
    EntityMetadataCatalog,
    PlaceableCatalogEntry,
    SceneObject,
    VmfLeakPointfile,
    VmfOverlaySceneBackend,
)

from .vmf_build_tab import VmfBuildTabWidget
from .vmf_check_tab import VmfCheckTabWidget
from .vmf_scene_tab import VmfSceneTabWidget
from .vmf_world_style_tab import VmfWorldStyleTabWidget


class VmfInspectorPanel(QWidget):
    """Non-destructive VMF overlay & inspection facade composing the 4 Studio Tab widgets."""

    inspection_layers_changed = Signal(object)       # frozenset[str]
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

    # Entity editing & FGD KV signals (Zero-Apply Live + Coalesced 1-Undo)
    entity_transform_changed = Signal(str, object, object, bool, bool)
    entity_kv_changed = Signal(str, object, bool)
    entity_prop_scale_previewed = Signal(float)
    entity_prop_scale_committed = Signal(float)
    entity_prop_scale_cancelled = Signal()
    entity_kv_reset_requested = Signal(str, str)
    entity_delete_requested = Signal(str)
    entity_restore_requested = Signal(int)

    # Outliner, multi-select, diff & batch-edit signals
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

    # Placement & procedural zone signals
    place_catalog_mode_requested = Signal()
    browse_3d_models_requested = Signal()
    blender_prefabs_requested = Signal()
    auto_slope_alpha_requested = Signal(float, float, bool)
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

    # Atmosphere, Pre-Compile Audit & 3D Leak Viewer signals
    world_overrides_changed = Signal(object, bool)
    fix_farz_requested = Signal()
    sync_sky_camera_fog_requested = Signal()
    reset_atmosphere_requested = Signal()
    audit_vmf_requested = Signal()
    load_leak_pointfile_requested = Signal()
    jump_leak_entity_requested = Signal()
    jump_leak_void_requested = Signal()
    clear_leak_requested = Signal()

    # Materials, Displacement Lightmaps, VIS Helpers & Auto-Cubemaps
    material_swap_requested = Signal()
    vis_lightmap_tools_requested = Signal()
    face_pick_eyedropper_toggled = Signal(bool)
    face_uv_changed = Signal(int, str, float, float, float, float, float, bool)
    face_uv_reset_requested = Signal(int, str)

    # Visgroups, Structures/func_instance, BSPSource Sanitizer & Hammer++ Rebase
    structures_instances_requested = Signal()
    sanitizer_requested = Signal()
    rebase_requested = Signal()
    bsp_rescue_requested = Signal()
    inspect_selection_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        catalog_entries: Iterable[PlaceableCatalogEntry] = (),
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend: VmfOverlaySceneBackend | None = None
        self._selected_obj: SceneObject | None = None
        self._selected_objs: tuple[SceneObject, ...] = ()
        self._settings = settings

        self.build_tab = VmfBuildTabWidget(self, settings=settings)
        self.scene_tab = VmfSceneTabWidget(self, catalog_entries=catalog_entries, settings=settings)
        self.world_style_tab = VmfWorldStyleTabWidget(self, settings=settings)
        self.check_tab = VmfCheckTabWidget(self, settings=settings)
        self.scene_tab.mount_empires_params_widget(self.check_tab.empires_panel.params_widget)
        self.build_tab.mount_empires_export_widget(self.check_tab.empires_panel.overview_export_widget)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.build_tab)
        root.addWidget(self.world_style_tab)
        root.addWidget(self.check_tab)
        root.addWidget(self.scene_tab)
        root.addStretch(1)

        self._connect_tab_signals()
        self._bind_subpanel_accessors()

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802 - Qt API name
        super().setEnabled(enabled)
        for tab in (self.scene_tab, self.world_style_tab, self.check_tab, self.build_tab):
            tab.setEnabled(enabled)

    def set_expert_mode(self, expert: bool) -> None:
        for tab in (self.scene_tab, self.world_style_tab, self.check_tab, self.build_tab):
            fn = getattr(tab, "set_expert_mode", None)
            if callable(fn):
                fn(bool(expert))

    def _connect_tab_signals(self) -> None:
        bt = self.build_tab
        bt.save_sidecar_requested.connect(self.save_sidecar_requested.emit)
        bt.load_sidecar_requested.connect(self.load_sidecar_requested.emit)
        bt.export_vmf_requested.connect(self.export_vmf_requested.emit)
        bt.compile_vmf_requested.connect(self.compile_vmf_requested.emit)
        bt.compile_cordon_requested.connect(self.compile_cordon_requested.emit)
        bt.cordon_toggled.connect(self.cordon_toggled.emit)
        bt.cordon_changed.connect(self.cordon_changed.emit)
        bt.cordon_fit_selection_requested.connect(self.cordon_fit_selection_requested.emit)
        bt.cordon_fit_camera_requested.connect(self.cordon_fit_camera_requested.emit)
        bt.cordon_reset_requested.connect(self.cordon_reset_requested.emit)
        bt.close_vmf_requested.connect(self.close_vmf_requested.emit)
        bt.load_leak_pointfile_requested.connect(self.load_leak_pointfile_requested.emit)
        bt.jump_leak_entity_requested.connect(self.jump_leak_entity_requested.emit)
        bt.jump_leak_void_requested.connect(self.jump_leak_void_requested.emit)
        bt.clear_leak_requested.connect(self.clear_leak_requested.emit)
        bt.inspect_selection_requested.connect(self.inspect_selection_requested.emit)

        st = self.scene_tab
        st.entity_transform_changed.connect(self.entity_transform_changed.emit)
        st.entity_kv_changed.connect(self.entity_kv_changed.emit)
        st.entity_prop_scale_previewed.connect(self.entity_prop_scale_previewed.emit)
        st.entity_prop_scale_committed.connect(self.entity_prop_scale_committed.emit)
        st.entity_prop_scale_cancelled.connect(self.entity_prop_scale_cancelled.emit)
        st.entity_kv_reset_requested.connect(self.entity_kv_reset_requested.emit)
        st.entity_delete_requested.connect(self.entity_delete_requested.emit)
        st.entity_restore_requested.connect(self.entity_restore_requested.emit)
        st.objects_selection_changed.connect(self.objects_selection_changed.emit)
        st.entity_context_menu_requested.connect(self.entity_context_menu_requested.emit)
        st.focus_object_requested.connect(self.focus_object_requested.emit)
        st.focus_position_requested.connect(self.focus_position_requested.emit)
        st.select_same_model_requested.connect(self.select_same_model_requested.emit)
        st.select_same_class_requested.connect(self.select_same_class_requested.emit)
        st.duplicate_selected_requested.connect(self.duplicate_selected_requested.emit)
        st.delete_selected_batch_requested.connect(self.delete_selected_batch_requested.emit)
        st.randomize_yaw_batch_requested.connect(self.randomize_yaw_batch_requested.emit)
        st.snap_ground_batch_requested.connect(self.snap_ground_batch_requested.emit)
        st.align_normal_batch_requested.connect(self.align_normal_batch_requested.emit)
        st.swap_model_batch_requested.connect(self.swap_model_batch_requested.emit)
        st.browse_swap_model_requested.connect(self.browse_swap_model_requested.emit)
        st.batch_kv_requested.connect(self.batch_kv_requested.emit)
        st.place_catalog_mode_requested.connect(self.place_catalog_mode_requested.emit)
        st.browse_3d_models_requested.connect(self.browse_3d_models_requested.emit)
        st.structures_instances_requested.connect(self.structures_instances_requested.emit)
        st.blender_prefabs_requested.connect(self.blender_prefabs_requested.emit)
        st.draw_zone_requested.connect(self.draw_zone_requested.emit)
        st.create_center_zone_requested.connect(self.create_center_zone_requested.emit)
        st.zone_upserted.connect(self.zone_upserted.emit)
        st.zone_delete_requested.connect(self.zone_delete_requested.emit)
        st.preview_commit_requested.connect(self.preview_commit_requested.emit)
        st.clear_sculpts_requested.connect(self.clear_sculpts_requested.emit)
        st.auto_reground_toggled.connect(self.auto_reground_toggled.emit)
        st.mprefab_scale_previewed.connect(self.mprefab_scale_previewed.emit)
        st.mprefab_scale_committed.connect(self.mprefab_scale_committed.emit)
        st.mprefab_scale_cancelled.connect(self.mprefab_scale_cancelled.emit)
        st.mprefab_carve_pocket_requested.connect(self.mprefab_carve_pocket_requested.emit)
        st.mprefab_delete_requested.connect(self.mprefab_delete_requested.emit)

        wt = self.world_style_tab
        wt.world_overrides_changed.connect(self.world_overrides_changed.emit)
        wt.fix_farz_requested.connect(self.fix_farz_requested.emit)
        wt.sync_sky_camera_fog_requested.connect(self.sync_sky_camera_fog_requested.emit)
        wt.reset_atmosphere_requested.connect(self.reset_atmosphere_requested.emit)
        wt.material_swap_requested.connect(self.material_swap_requested.emit)
        wt.vis_lightmap_tools_requested.connect(self.vis_lightmap_tools_requested.emit)
        wt.face_pick_eyedropper_toggled.connect(self.face_pick_eyedropper_toggled.emit)
        wt.face_uv_changed.connect(self.face_uv_changed.emit)
        wt.face_uv_reset_requested.connect(self.face_uv_reset_requested.emit)
        wt.auto_slope_alpha_requested.connect(self.auto_slope_alpha_requested.emit)
        wt.inspection_layers_changed.connect(self.inspection_layers_changed.emit)
        wt.inspect_selection_requested.connect(self.inspect_selection_requested.emit)

        ct = self.check_tab
        ct.audit_vmf_requested.connect(self.audit_vmf_requested.emit)
        ct.sanitizer_requested.connect(self.sanitizer_requested.emit)
        ct.rebase_requested.connect(self.rebase_requested.emit)
        ct.bsp_rescue_requested.connect(self.bsp_rescue_requested.emit)
        ct.inspect_selection_requested.connect(self.inspect_selection_requested.emit)

    def _bind_subpanel_accessors(self) -> None:
        st, wt, ct = self.scene_tab, self.world_style_tab, self.check_tab
        self.outliner_panel = st.outliner_panel
        self.model_preview_3d = st.model_preview_3d
        self.kv_editor = st.kv_editor
        self.single_model_bar = st.single_model_bar
        self.io_editor = st.io_editor
        self.batch_edit_bar = st.batch_edit_bar
        self.zone_route_inspector = st.zone_route_inspector
        self.mprefab_card = st.mprefab_card
        self.atmosphere_panel = wt.atmosphere_panel
        self.visgroups_widget = wt.visgroups_widget
        self.empires_panel = ct.empires_panel

    # ------------------------------------------------------------------ Catalog & Scene Forwarding

    @property
    def catalog_entries(self) -> tuple[PlaceableCatalogEntry, ...]:
        return self.scene_tab.catalog_entries

    def set_catalog_entries(self, entries: Iterable[PlaceableCatalogEntry]) -> None:
        self.scene_tab.set_catalog_entries(entries)

    def set_entity_metadata_catalog(self, catalog: EntityMetadataCatalog | None) -> None:
        self.scene_tab.set_entity_metadata_catalog(catalog)

    def active_catalog_entry(self) -> PlaceableCatalogEntry | None:
        return self.scene_tab.active_catalog_entry()

    def select_catalog_entry_by_id(self, entry_id: str) -> PlaceableCatalogEntry | None:
        return self.scene_tab.select_catalog_entry_by_id(entry_id)

    def set_custom_catalog_model(
        self,
        model_path: str,
        *,
        skin: int = 0,
        is_foliage: bool = False,
        label: str | None = None,
    ) -> None:
        self.scene_tab.set_custom_catalog_model(model_path, skin=skin, is_foliage=is_foliage, label=label)

    def active_zone_preset_id(self) -> str:
        return self.scene_tab.active_zone_preset_id()

    @property
    def is_3d_preview_enabled(self) -> bool:
        return self.scene_tab.is_3d_preview_enabled

    def set_3d_preview_enabled(self, enabled: bool, *, persist: bool = True) -> None:
        self.scene_tab.set_3d_preview_enabled(enabled, persist=persist)

    def set_preview_asset_context(self, game_dir: object, model_library: object = None) -> None:
        self.scene_tab.set_preview_asset_context(game_dir, model_library)

    def _sync_cross_tab_selection_banners(
        self,
        primary: SceneObject | None,
        objs: tuple[SceneObject, ...],
    ) -> None:
        banners = (
            self.world_style_tab.selection_banner,
            self.check_tab.selection_banner,
            self.build_tab.selection_banner,
        )
        if primary is None or not objs:
            for b in banners:
                b.clear_selection()
            return
        if len(objs) > 1:
            title = f"{len(objs)} entities"
            sub = primary.classname
            accent = "#38bdf8"
        else:
            kv = {str(k).lower(): str(v).strip() for k, v in primary.kv}
            tname = kv.get("targetname", "")
            title = tname or primary.classname
            sub = primary.classname if tname else (f"#{primary.hammer_id}" if primary.hammer_id is not None else "")
            accent = "#4ade80" if primary.origin_layer == "added" else (
                "#38bdf8" if primary.origin_layer == "override" else "#5c9ce6"
            )
        for b in banners:
            b.set_selection(title, subtitle=sub, accent_color=accent)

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
        self.scene_tab.set_selected_objects(primary, objs)
        self._sync_cross_tab_selection_banners(primary, objs)

    def set_leak_pointfile(self, pointfile: VmfLeakPointfile | None) -> None:
        self.build_tab.set_leak_pointfile(pointfile)

    def set_bsp_rescue_report(self, report: object) -> None:
        self.check_tab.set_bsp_rescue_report(report)  # type: ignore[arg-type]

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
        self.build_tab.set_scene(backend)
        self.world_style_tab.set_scene(backend)
        self.check_tab.set_scene(backend, report)
        self.scene_tab.set_scene(
            backend,
            selected_object=selected_object,
            selected_objects=selected_objects,
            entity_catalog=entity_catalog,
        )
        sel_tuple = (
            tuple(selected_objects)
            if selected_objects
            else ((selected_object,) if selected_object is not None else ())
        )
        self._selected_obj = selected_object if selected_object is not None else (sel_tuple[0] if sel_tuple else None)
        self._selected_objs = sel_tuple
        self._sync_cross_tab_selection_banners(self._selected_obj, sel_tuple)

    def shutdown(self) -> None:
        """Stop timers and join background 3D preview worker threads cleanly."""

        if shiboken6.isValid(self.model_preview_3d):
            self.model_preview_3d.cleanup()


__all__ = ["VmfInspectorPanel"]
