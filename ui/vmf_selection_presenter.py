"""Qt view presenter for VMF selection, focus, duplicate/clipboard, batch edits, and zone/prop placement.

Extracted from ``ui/vmf_overlay_presenter.py`` in Etappe 0 to keep both presenters
well under their line-count ratchets with zero domain side caches and zero ``source.*``
or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QMainWindow, QStackedWidget

from core.scene import ProceduralZone, VmfSelectionRef, is_light_only_overlay_diff, is_vmf_light_classname

from .prop_picker_dialog import PropPickerDialog
from .tools import EditorTool
from .vmf_collision_ghost_3d import refresh_vmf_tool_options_preview_3d
from .vmf_live_lights_3d import sync_vmf_live_lights_3d
from . import vmf_mprefab_presenter_ops as _mp_ops
from .workspace_coordinator import WorkspaceCoordinator

if TYPE_CHECKING:
    from .map_editor import MapEditor
    from .viewport_3d import TerrainViewport3D
    from .vmf_inspector_panel import VmfInspectorPanel


class VmfSelectionPresenter(QObject):
    """Stateless Qt view delegate handling VMF selection, transform/KV, batch ops, and placement."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        inspector: VmfInspectorPanel,
        map_editor: MapEditor,
        map_stack: QStackedWidget,
        get_viewport_3d: Callable[[], TerrainViewport3D | None],
        sync_views: Callable[[bool], None],
        refresh_tool_banner: Callable[[], None],
        sync_light_only_views: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._inspector = inspector
        self._map_editor = map_editor
        self._map_stack = map_stack
        self._get_viewport_3d = get_viewport_3d
        self._sync_views = sync_views
        self._sync_light_only_views = sync_light_only_views
        self._refresh_tool_banner = refresh_tool_banner

    def connect_signals(self) -> None:
        p = self._inspector
        p.entity_transform_changed.connect(self.on_entity_transform_changed)
        p.entity_kv_changed.connect(self.on_entity_kv_changed)
        p.entity_kv_reset_requested.connect(self.on_entity_kv_reset)
        p.entity_delete_requested.connect(self.on_object_delete)
        p.entity_restore_requested.connect(self.on_object_restore)
        p.objects_selection_changed.connect(self.on_objects_selected)
        p.focus_object_requested.connect(self.on_focus_object)
        p.focus_position_requested.connect(self.on_focus_position)
        p.select_same_model_requested.connect(lambda: self.on_select_matching("model"))
        p.select_same_class_requested.connect(lambda: self.on_select_matching("classname"))
        p.duplicate_selected_requested.connect(self.on_duplicate_selected)
        p.delete_selected_batch_requested.connect(self.on_delete_selected_batch)
        p.randomize_yaw_batch_requested.connect(self.on_randomize_yaw_batch)
        p.snap_ground_batch_requested.connect(self.on_snap_ground_batch)
        p.align_normal_batch_requested.connect(self.on_align_normal_batch)
        p.swap_model_batch_requested.connect(self.on_swap_model_batch)
        p.browse_swap_model_requested.connect(self.browse_3d_swap_model)
        p.batch_kv_requested.connect(self.on_batch_kv_applied)
        p.place_catalog_mode_requested.connect(self.on_place_mode_requested)
        p.browse_3d_models_requested.connect(self.browse_3d_prop_model)
        p.draw_zone_requested.connect(self.on_draw_zone_requested)
        p.create_center_zone_requested.connect(self.on_create_center_zone)
        p.zone_upserted.connect(self.on_zone_upserted)
        p.zone_delete_requested.connect(self.on_zone_deleted)
        p.mprefab_scale_previewed.connect(self.on_mprefab_scale_previewed)
        p.mprefab_scale_committed.connect(self.on_mprefab_scale_committed)
        p.mprefab_scale_cancelled.connect(self.on_mprefab_scale_cancelled)
        p.entity_prop_scale_previewed.connect(self.on_vmf_prop_scale_previewed)
        p.entity_prop_scale_committed.connect(self.on_vmf_prop_scale_committed)
        p.entity_prop_scale_cancelled.connect(self.on_vmf_prop_scale_cancelled)
        p.mprefab_carve_pocket_requested.connect(lambda: self.on_carve_mprefab_cliff_pocket())
        p.mprefab_delete_requested.connect(self.on_delete_active_selection)

        ed = self._map_editor
        ed.vmf_object_selected.connect(self.on_object_selected)
        ed.vmf_object_toggled.connect(self.on_object_toggled)
        ed.vmf_objects_selected.connect(lambda ids: self.on_objects_selected(ids, from_viewport=True))
        ed.vmf_object_moved.connect(self.on_object_moved_2d)
        ed.vmf_ref_selected.connect(self.on_vmf_ref_selected)
        ed.vmf_ref_moved.connect(self.on_vmf_ref_moved_2d)
        ed.vmf_ref_cloned.connect(self.on_vmf_ref_cloned_2d)
        ed.vmf_ref_delete_requested.connect(self.on_vmf_ref_delete)
        ed.vmf_active_delete_requested.connect(self.on_delete_active_selection)
        ed.vmf_place_requested.connect(self.on_place_2d)
        ed.vmf_mprefab_place_requested.connect(self.on_mprefab_place_2d)
        ed.vmf_mprefab_rotate_requested.connect(self.on_mprefab_rotate)
        ed.vmf_object_delete_requested.connect(self.on_object_delete)
        ed.vmf_objects_delete_requested.connect(self.on_objects_delete)
        ed.vmf_duplicate_requested.connect(self.on_duplicate_selected)
        ed.vmf_zone_polygon_drawn.connect(self.on_zone_polygon_drawn)
        ed.vmf_block_zone_box_requested.connect(self.on_block_zone_box)
        ed.vmf_block_zone_polygon_requested.connect(self.on_block_zone_polygon)
        ed.vmf_block_zone_erase_requested.connect(self.on_block_zone_erase)
        ed.vmf_clear_block_zones_requested.connect(self.on_clear_block_zones)
        self._connect_vmf_options_strip(ed.tool_options_bar.vmf_options_strip)
        self._inspector.scene_tab.catalog_combo.currentIndexChanged.connect(self._on_inspector_catalog_changed)
        from .brush_entity_studio_ops import wire_brush_entity_card_signals

        wire_brush_entity_card_signals(self._inspector.scene_tab.brush_entity_card, self._window)
        self.sync_catalog_to_strips()

    def connect_viewport_3d(self, vp: TerrainViewport3D) -> None:
        vp.vmf_object_selected.connect(self.on_object_selected)
        vp.vmf_object_toggled.connect(self.on_object_toggled)
        vp.vmf_object_moved.connect(self.on_object_moved_3d)
        vp.vmf_entity_transform_preview.connect(
            lambda oid, orig, ang, rec, _vp=vp: self._on_viewport_3d_entity_transform(_vp, oid, orig, ang, rec)
        )
        vp.selection_3d.vmf_objects_selected.connect(lambda ids: self.on_objects_selected(ids, from_viewport=True))
        vp.selection_3d.vmf_ref_selected.connect(self.on_vmf_ref_selected)
        vp.selection_3d.vmf_ref_moved.connect(self.on_vmf_ref_moved_3d)
        vp.selection_3d.vmf_gizmo_transform_requested.connect(self.on_vmf_gizmo_transform)
        vp.selection_3d.vmf_ref_cloned.connect(self.on_vmf_ref_cloned_3d)
        vp.selection_3d.vmf_ref_delete_requested.connect(self.on_vmf_ref_delete)
        vp.selection_3d.vmf_active_delete_requested.connect(self.on_delete_active_selection)
        vp.vmf_place_requested.connect(self.on_place_3d)
        vp.vmf_mprefab_place_requested.connect(self.on_mprefab_place_3d)
        vp.vmf_mprefab_rotate_requested.connect(self.on_mprefab_rotate)
        vp.vmf_object_delete_requested.connect(self.on_object_delete)
        vp.vmf_objects_delete_requested.connect(self.on_objects_delete)
        vp.vmf_duplicate_requested.connect(self.on_duplicate_selected)
        vp.vmf_block_zone_box_requested.connect(self.on_block_zone_box)
        vp.vmf_block_zone_polygon_requested.connect(self.on_block_zone_polygon)
        vp.vmf_block_zone_erase_requested.connect(self.on_block_zone_erase)
        vp.vmf_clear_block_zones_requested.connect(self.on_clear_block_zones)
        self._connect_vmf_options_strip(vp.tool_options_bar.vmf_options_strip)
        self.sync_catalog_to_strips(extra_bars=(vp.tool_options_bar,))

    def _connect_vmf_options_strip(self, strip) -> None:
        strip.catalog_entry_selected.connect(self._on_strip_catalog_entry_selected)
        strip.browse_3d_prop_requested.connect(self.browse_3d_prop_model)
        strip.draw_foliage_zone_requested.connect(self.on_draw_zone_requested)
        strip.vmf_selected_transform_changed.connect(
            lambda oid, orig, ang, rec: self.on_entity_transform_changed(oid, orig, ang, False, rec)
        )
        strip.gizmo_mode_changed.connect(self._on_gizmo_mode_changed)
        strip.normal_snap_toggled.connect(self._on_normal_snap_toggled)
        strip.mprefab_scale_changed.connect(self._on_vmf_strip_mprefab_scale_changed)
        strip.options_changed.connect(lambda _s=strip: self._on_vmf_strip_options_changed(_s))

    def _on_vmf_strip_options_changed(self, source_strip: object) -> None:
        for bar in self._iter_tool_bars():
            other = bar.vmf_options_strip
            if other is not source_strip:
                other.sync_from_other(source_strip)
        self._refresh_vmf_tool_previews()

    def _refresh_vmf_tool_previews(self) -> None:
        self._map_editor.update()
        self._map_editor.context_changed.emit()
        vp = self._get_viewport_3d()
        if vp is not None:
            refresh_vmf_tool_options_preview_3d(vp)

    def _on_gizmo_mode_changed(self, mode: str) -> None:
        vp = self._get_viewport_3d()
        if vp is not None:
            vp.set_transform_gizmo_mode(mode)
        for bar in self._iter_tool_bars():
            bar.vmf_options_strip.set_gizmo_mode(mode, emit=False)

    def _on_normal_snap_toggled(self, enabled: bool) -> None:
        vp = self._get_viewport_3d()
        if vp is not None:
            vp.set_transform_normal_snap(enabled)
        for bar in self._iter_tool_bars():
            bar.vmf_options_strip.set_normal_snap_enabled(enabled, emit=False)

    def sync_catalog_to_strips(self, *, extra_bars: tuple[object, ...] = ()) -> None:
        entries = self._inspector.catalog_entries or self._workspace.vmf_editing.placeable_catalog()
        if not entries:
            return
        active = self._inspector.active_catalog_entry()
        seen: set[int] = set()
        for bar in (*self._iter_tool_bars(), *extra_bars):
            if id(bar) in seen:
                continue
            seen.add(id(bar))
            bar.vmf_options_strip.set_catalog(entries)
            if active is not None:
                bar.vmf_options_strip.select_catalog_entry(active)

    def _iter_tool_bars(self):
        yield self._map_editor.tool_options_bar
        vp = self._get_viewport_3d()
        if vp is not None:
            yield vp.tool_options_bar

    def _on_strip_catalog_entry_selected(self, entry: object) -> None:
        if entry is None:
            return
        eid = getattr(entry, "entry_id", "")
        if eid:
            self._inspector.select_catalog_entry_by_id(eid)
        for bar in self._iter_tool_bars():
            bar.vmf_options_strip.select_catalog_entry(entry)
        self._refresh_vmf_tool_previews()

    def _on_inspector_catalog_changed(self, _idx: int) -> None:
        entry = self._inspector.active_catalog_entry()
        if entry is None:
            return
        for bar in self._iter_tool_bars():
            bar.vmf_options_strip.select_catalog_entry(entry)
        self._refresh_vmf_tool_previews()

    # ------------------------------------------------------------------ Selection & Focus

    def on_object_selected(self, object_id: str | None) -> None:
        self._workspace.vmf_editing.select_object(object_id)
        if object_id:
            self._inspector.scene_tab.set_scene_view_mode("inspector")
        self._sync_views(True)

    def on_object_toggled(self, object_id: str) -> None:
        objs = self._workspace.vmf_editing.toggle_object_selection(object_id)
        if objs:
            self._inspector.scene_tab.set_scene_view_mode("inspector")
        self._sync_views(True)
        self._window.statusBar().showMessage(f"Selected {len(objs)} VMF entit{'y' if len(objs) == 1 else 'ies'}")

    def on_objects_selected(self, object_ids: object, *, from_viewport: bool = False) -> None:
        raw = tuple(object_ids) if object_ids else ()
        if raw and all(isinstance(x, VmfSelectionRef) for x in raw):
            refs = self._workspace.vmf_editing.selection.select_refs(raw)  # type: ignore[arg-type]
            if from_viewport and refs:
                self._sync_unified_ref_panels(refs[0])
            self._sync_views(True)
            if len(refs) > 1:
                self._window.statusBar().showMessage(f"Selected {len(refs)} VMF objects (Ctrl+C copies · Del deletes)")
            return
        ids = tuple(str(x) for x in raw)
        objs = self._workspace.vmf_editing.select_objects(ids)
        if from_viewport and objs:
            self._inspector.scene_tab.set_scene_view_mode("inspector")
        self._sync_views(True)
        if len(objs) > 1:
            self._window.statusBar().showMessage(f"Selected {len(objs)} VMF entities (Ctrl+C copies · Del deletes)")

    def _sync_unified_ref_panels(self, ref: VmfSelectionRef | None) -> None:
        if ref is not None and ref.kind == "block_volume":
            self._inspector.zone_route_inspector.select_zone(ref.item_id)
            self._inspector.scene_tab.set_context_mode("zone_route")
            self._inspector.scene_tab.set_scene_view_mode("inspector")
        elif ref is not None and ref.kind == "overlay_route":
            self._inspector.zone_route_inspector.select_route(ref.item_id)
            self._inspector.scene_tab.set_context_mode("zone_route")
            self._inspector.scene_tab.set_scene_view_mode("inspector")
        elif ref is not None and ref.kind == "procedural_zone":
            self._inspector.scene_tab.set_scene_view_mode("inspector")
            self._inspector.scene_tab.procedural_zones_drawer.set_expanded(True, persist=False, emit=False)
        elif ref is not None and ref.kind == "entity":
            self._inspector.scene_tab.set_scene_view_mode("inspector")
        elif ref is not None and ref.kind == "mprefab":
            be = self._workspace.scene_controller.vmf_backend
            if be is not None:
                selected_ids = {r.item_id for r in self._workspace.vmf_editing.selection.active_selection_refs() if r.kind == "mprefab"}
                selected_ids.add(ref.item_id)
                mps = tuple(m for m in be.overlay.mprefab_instances() if m.instance_id in selected_ids)
                if mps:
                    self._inspector.scene_tab.mprefab_card.set_mprefabs(mps)
                    self._inspector.scene_tab.set_context_mode("mprefab")
                    self._inspector.scene_tab.set_scene_view_mode("inspector")
        elif ref is not None and ref.kind == "convex_brush":
            from .brush_entity_studio_ops import sync_brush_entity_inspector_for_window

            sync_brush_entity_inspector_for_window(self._window)

    def on_vmf_ref_selected(self, kind: object, item_id: object) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is not None and be.history.has_active_preview:
            be.commit_overlay_preview()
        ref = VmfSelectionRef(str(kind), str(item_id)) if (kind and item_id) else None  # type: ignore[arg-type]
        selected = self._workspace.vmf_editing.selection.select_ref(ref)
        self._sync_unified_ref_panels(selected)
        self._sync_views(True)
        summary = self._workspace.vmf_editing.selection.active_selection_summary()
        if summary is not None:
            self._window.statusBar().showMessage(
                f"Selected {summary[0]} (Drag moves · Shift+Drag clones · Ctrl+C copies · Del deletes)"
            )

    def on_vmf_ref_moved_2d(self, kind: str, item_id: str, x: float, y: float, record_history: bool) -> None:
        ref = VmfSelectionRef(kind, item_id)  # type: ignore[arg-type]
        if self._workspace.vmf_editing.selection.move_selection_ref(
            ref, (float(x), float(y), 0.0), ground_snap=True, record_history=bool(record_history)
        ):
            self._sync_views(bool(record_history))

    def on_vmf_ref_moved_3d(
        self, kind: str, item_id: str, x: float, y: float, z: float, record_history: bool
    ) -> None:
        ref = VmfSelectionRef(kind, item_id)  # type: ignore[arg-type]
        if self._workspace.vmf_editing.selection.move_selection_ref(
            ref, (float(x), float(y), float(z)), ground_snap=False, record_history=bool(record_history)
        ):
            self._sync_views(bool(record_history))

    def on_vmf_gizmo_transform(
        self,
        refs: object,
        delta_xyz: object,
        origin: object,
        angles: object,
        record_history: bool,
    ) -> None:
        ref_tuple = tuple(r for r in refs if isinstance(r, VmfSelectionRef)) if refs else ()
        if not ref_tuple:
            return
        dxyz = (float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])) if delta_xyz is not None else (0.0, 0.0, 0.0)
        orig = (float(origin[0]), float(origin[1]), float(origin[2])) if origin is not None else None
        ang = (float(angles[0]), float(angles[1]), float(angles[2])) if angles is not None else None
        if self._workspace.vmf_editing.selection.apply_gizmo_transform(
            ref_tuple,
            delta_xyz=dxyz,
            origin=orig,
            angles=ang,
            record_history=bool(record_history),
        ):
            self._sync_views(bool(record_history))

    def on_vmf_ref_cloned_2d(self, kind: str, item_id: str, x: float, y: float) -> None:
        ref = VmfSelectionRef(kind, item_id)  # type: ignore[arg-type]
        cloned = self._workspace.vmf_editing.selection.clone_ref_to(
            ref, (float(x), float(y), 0.0), ground_snap=True
        )
        if cloned is not None:
            self._sync_unified_ref_panels(cloned)
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Cloned {cloned.kind} ({cloned.item_id}) via Shift+Drag (Ctrl+Z to undo)")

    def on_vmf_ref_cloned_3d(self, kind: str, item_id: str, x: float, y: float, z: float) -> None:
        ref = VmfSelectionRef(kind, item_id)  # type: ignore[arg-type]
        cloned = self._workspace.vmf_editing.selection.clone_ref_to(
            ref, (float(x), float(y), float(z)), ground_snap=False
        )
        if cloned is not None:
            self._sync_unified_ref_panels(cloned)
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Cloned {cloned.kind} ({cloned.item_id}) in 3D via Shift+Drag (Ctrl+Z to undo)")

    def on_vmf_ref_delete(self, kind: str, item_id: str) -> None:
        ref = VmfSelectionRef(kind, item_id)  # type: ignore[arg-type]
        if self._workspace.vmf_editing.selection.delete_ref(ref):
            self._sync_unified_ref_panels(self._workspace.vmf_editing.selection.active_selection_ref)
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Deleted {kind} '{item_id}' (Ctrl+Z to undo)")

    def on_delete_active_selection(self) -> None:
        count = self._workspace.vmf_editing.selection.delete_active_selection()
        if count > 0:
            self._sync_unified_ref_panels(None)
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Deleted {count} VMF object{'s' if count != 1 else ''} (Ctrl+Z to undo)"
            )

    def active_unified_selection_summary(self) -> tuple[str, int, bool, bool, bool] | None:
        summary = self._workspace.vmf_editing.selection.active_selection_summary()
        if summary is None:
            return None
        refs = self._workspace.vmf_editing.selection.active_selection_refs()
        return (summary[0], len(refs), True, True, True)

    def on_copy_selection(self) -> bool:
        snap = self._workspace.vmf_editing.selection.copy_active_selection()
        if snap is None or snap.is_empty:
            self._window.statusBar().showMessage("Nothing selected to copy.")
            return False
        self._window.statusBar().showMessage(
            f"Copied {snap.total_count} VMF item{'s' if snap.total_count != 1 else ''} — press Ctrl+V to paste at cursor."
        )
        return True

    def on_paste_at(self, target_xyz: tuple[float, float, float], *, ground_snap: bool = True) -> bool:
        created = self._workspace.vmf_editing.selection.paste_clipboard_at(target_xyz, ground_snap=ground_snap)
        if not created:
            return False
        self._sync_unified_ref_panels(created[0])
        self._sync_views(True)
        self._window.statusBar().showMessage(
            f"Pasted {len(created)} VMF item{'s' if len(created) != 1 else ''} at "
            f"({target_xyz[0]:.0f}, {target_xyz[1]:.0f}, {target_xyz[2]:.0f}) (Ctrl+Z to undo)"
        )
        return True

    def on_select_matching(self, by: str) -> None:
        mode = "model" if by == "model" else "classname"
        objs = self._workspace.vmf_editing.select_matching_objects(by=mode)
        self._sync_views(True)
        if objs:
            self._window.statusBar().showMessage(f"Selected {len(objs)} VMF entities with matching {mode}")

    def on_focus_position(self, x: float, y: float, z: float) -> None:
        self._map_editor._apply_viewport()
        if self._map_editor.transform.zoom_factor < 2.0:
            self._map_editor.transform.zoom_at(
                2.0 / max(self._map_editor.transform.zoom_factor, 1e-6),
                self._map_editor.width() / 2.0,
                self._map_editor.height() / 2.0,
            )
        self._map_editor.pan_to_world(float(x), float(y))
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.focus_world(float(x), float(y), float(z))

    def on_focus_object(self, object_id: str) -> None:
        be = self._workspace.scene_controller.vmf_backend
        obj = be.objects.get(object_id) if be is not None else None
        if obj is None:
            return
        if object_id not in self._workspace.vmf_editing.selected_object_ids:
            self._workspace.vmf_editing.select_object(object_id)
            self._sync_views(True)
        self.on_focus_position(float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2]))
        self._window.statusBar().showMessage(f"Focused {obj.classname} ({obj.object_id})")

    # ------------------------------------------------------------------ Transform, KV & Base Restore

    def _capture_before_doc(self):
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            return None
        return getattr(be.history, "_preview_base", None) or be.overlay

    def _try_light_only_preview_sync(
        self,
        object_id: str,
        record_history: bool,
        *,
        before_doc: object | None = None,
    ) -> bool:
        """Fast-path for visual-only live preview & committed edits on VMF light entities.

        Updates ONLY GPU light uniforms + lightweight cone gizmo (ZERO VMF mesh, prop, or BVH rebuild).
        Never fires when ``IO_TOPOLOGY`` or non-visual domains changed (e.g. ``targetname`` rename).
        """
        sc = self._workspace.scene_controller
        be = sc.vmf_backend
        if be is None:
            return False
        obj = be.objects.get(object_id)
        if obj is None or not is_vmf_light_classname(obj.classname):
            return False
        if before_doc is not None and before_doc != be.overlay:
            if not is_light_only_overlay_diff(be, before_doc, be.overlay):
                return False
        if record_history:
            if self._sync_light_only_views is not None:
                self._sync_light_only_views(True)
                return True
            return False
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            sync_vmf_live_lights_3d(vp3d.canvas, be, sc.selected_object_ids, update_canvas=True)
        self._map_editor.update()
        return True

    def on_object_moved_2d(self, object_id: str, x: float, y: float, record_history: bool) -> None:
        before_doc = self._capture_before_doc()
        if self._workspace.vmf_editing.move_object_2d(object_id, x, y, record_history=record_history) is None:
            return
        if not self._try_light_only_preview_sync(object_id, record_history, before_doc=before_doc):
            self._sync_views(record_history)

    def on_object_moved_3d(self, object_id: str, x: float, y: float, z: float, record_history: bool) -> None:
        before_doc = self._capture_before_doc()
        self._workspace.vmf_editing.move_object(
            object_id, origin=(x, y, z), ground_snap=False, record_history=record_history
        )
        if not self._try_light_only_preview_sync(object_id, record_history, before_doc=before_doc):
            self._sync_views(record_history)

    def _on_viewport_3d_entity_transform(
        self,
        vp: TerrainViewport3D,
        object_id: str,
        origin: tuple[float, float, float],
        angles: tuple[float, float, float],
        record_history: bool,
    ) -> None:
        canvas = getattr(vp, "canvas", None)
        gizmo = getattr(canvas, "_transform_gizmo_3d", None) if canvas is not None else None
        sync_pitch = bool(
            (gizmo is not None and getattr(gizmo, "last_transform_rotated", False))
            or (canvas is not None and getattr(canvas, "_vmf_drag_sync_light_pitch", False))
        )
        self.on_entity_transform_changed(
            object_id, origin, angles, False, record_history, sync_light_pitch=sync_pitch
        )

    def on_entity_transform_changed(
        self,
        object_id: str,
        origin: tuple[float, float, float],
        angles: tuple[float, float, float],
        ground_snap: bool,
        record_history: bool = True,
        *,
        sync_light_pitch: bool = False,
    ) -> None:
        before_doc = self._capture_before_doc()
        self._workspace.vmf_editing.move_object(
            object_id,
            origin=origin,
            angles=angles,
            ground_snap=ground_snap,
            record_history=bool(record_history),
            sync_light_pitch=bool(sync_light_pitch),
        )
        if not self._try_light_only_preview_sync(object_id, bool(record_history), before_doc=before_doc):
            self._sync_views(bool(record_history))

    def on_entity_kv_changed(
        self,
        object_id: str,
        values: dict[str, str],
        record_history: bool = True,
    ) -> None:
        before_doc = self._capture_before_doc()
        self._workspace.vmf_editing.set_object_kv(
            object_id,
            values,
            record_history=bool(record_history),
        )
        if not self._try_light_only_preview_sync(object_id, bool(record_history), before_doc=before_doc):
            self._sync_views(bool(record_history))
        if record_history:
            self._window.statusBar().showMessage(f"Updated KV on {object_id}: {values}")

    def on_entity_kv_reset(self, object_id: str, key: str) -> None:
        if self._workspace.vmf_editing.reset_object_kv(object_id, key) is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Reset '{key}' on {object_id} (Ctrl+Z to undo)")

    def on_object_restore(self, hammer_id: int) -> None:
        if self._workspace.vmf_editing.restore_base_object(hammer_id):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Reverted Hammer ID #{hammer_id} to base VMF")

    # ------------------------------------------------------------------ Delete, Duplicate & Batch Ops

    def on_object_delete(self, object_id: str) -> None:
        if self._workspace.vmf_editing.delete_object(object_id):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Deleted {object_id} in overlay (Ctrl+Z to undo)")

    def on_objects_delete(self, object_ids: object) -> None:
        ids = tuple(str(x) for x in object_ids) if object_ids else ()
        res = self._workspace.vmf_editing.delete_objects(ids)
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    def on_delete_selected_batch(self) -> None:
        res = self._workspace.vmf_editing.delete_objects()
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    def on_duplicate_selected(self) -> None:
        res = self._workspace.vmf_editing.duplicate_objects()
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)
            return
        sel_svc = self._workspace.vmf_editing.selection
        ref = sel_svc.active_selection_ref
        summary = sel_svc.active_selection_summary()
        if ref is not None and ref.kind != "entity" and summary is not None:
            cx, cy, cz = summary[1]
            cloned = sel_svc.clone_ref_to(ref, (cx + 64.0, cy + 64.0, cz), ground_snap=True)
            if cloned is not None:
                self._sync_unified_ref_panels(cloned)
                self._sync_views(True)
                self._window.statusBar().showMessage(f"Duplicated {cloned.kind} ({cloned.item_id}) (Ctrl+Z to undo)")

    def on_randomize_yaw_batch(self) -> None:
        res = self._workspace.vmf_editing.randomize_yaw_batch()
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    def on_snap_ground_batch(self) -> None:
        res = self._workspace.vmf_editing.snap_to_ground_batch()
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    def on_align_normal_batch(self) -> None:
        res = self._workspace.vmf_editing.align_to_surface_normal_batch()
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    def on_swap_model_batch(self, new_model: str) -> None:
        low = str(new_model).lower()
        is_foliage = any(tok in low for tok in ("/trees/", "/foliage/", "bush", "fern", "shrub"))
        res = self._workspace.vmf_editing.swap_model_batch(new_model, apply_foliage_flags=is_foliage)
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    def browse_3d_swap_model(self) -> None:
        dlg = PropPickerDialog(game_dir=self._workspace.session.game_dir, parent=self._window)
        if dlg.exec() != dlg.DialogCode.Accepted or dlg.selected_entry is None:
            return
        entry = dlg.selected_entry
        low = entry.model_path.lower()
        is_foliage = entry.kind_id in ("tree", "tree_small", "bush") or "foliage" in low or "/trees/" in low
        self._inspector.batch_edit_bar.swap_model_edit.setText(entry.model_path)
        res = self._workspace.vmf_editing.swap_model_batch(
            entry.model_path,
            skin=entry.skin if entry.skin > 0 else None,
            apply_foliage_flags=is_foliage,
        )
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    def on_batch_kv_applied(self, values: dict[str, str]) -> None:
        res = self._workspace.vmf_editing.set_kv_batch(values)
        if res.changed:
            self._sync_views(True)
            self._window.statusBar().showMessage(res.description)

    # ------------------------------------------------------------------ Catalog Placement & Zones

    def on_place_mode_requested(self) -> None:
        self._map_editor.set_tool(EditorTool.PROP)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_tool(EditorTool.PROP, emit=False)
        self._refresh_tool_banner()

    def browse_3d_prop_model(self) -> None:
        dlg = PropPickerDialog(game_dir=self._workspace.session.game_dir, parent=self._window)
        if dlg.exec() != dlg.DialogCode.Accepted or dlg.selected_entry is None:
            return
        entry = dlg.selected_entry
        low = entry.model_path.lower()
        is_foliage = entry.kind_id in ("tree", "tree_small", "bush") or "foliage" in low or "/trees/" in low
        self._inspector.set_custom_catalog_model(entry.model_path, skin=entry.skin, is_foliage=is_foliage)
        active = self._inspector.active_catalog_entry()
        for bar in self._iter_tool_bars():
            bar.vmf_options_strip.select_catalog_entry(active)
        self.on_place_mode_requested()
        self._window.statusBar().showMessage(
            f"Selected 3D prop model: {entry.model_path} (click in 2D/3D to place)"
        )

    def _place_from_active_strip(self, x: float, y: float, *, z: float | None = None) -> None:
        strip = self._active_zone_options_bar().vmf_options_strip
        if strip.prop_mode == "foliage":
            self.on_draw_zone_requested()
            return
        entry = strip.active_catalog_entry() or self._inspector.active_catalog_entry()
        if entry is None:
            return
        if strip.prop_mode == "spray":
            created_many = self._workspace.vmf_editing.place_catalog_spray_cluster(
                entry,
                x,
                y,
                z=z,
                radius_hu=strip.spray_radius_hu,
                count=strip.spray_count,
                z_offset_hu=strip.prop_z_offset_hu,
                scale=strip.prop_scale,
            )
            if created_many:
                be = self._workspace.scene_controller.vmf_backend
                _mp_ops.prewarm_vmf_stock_prop_scales(
                    self._window, created_many, source_vmf_path=be.base_data.source_vmf_path if be is not None else None
                )
                self._sync_views(True)
                self._window.statusBar().showMessage(
                    f"Sprayed {len(created_many)}× {entry.label} cluster in 1 Undo step"
                )
            return
        created = self._workspace.vmf_editing.place_catalog_entry(
            entry,
            x,
            y,
            z=z,
            yaw_deg=strip.prop_yaw_degrees,
            z_offset_hu=strip.prop_z_offset_hu,
            scale=strip.prop_scale,
        )
        if created is not None:
            be = self._workspace.scene_controller.vmf_backend
            _mp_ops.prewarm_vmf_stock_prop_scales(
                self._window, (created,), source_vmf_path=be.base_data.source_vmf_path if be is not None else None
            )
            self._sync_views(True)
            where = "on 3D mesh" if z is not None else f"at ({created.origin[0]:.0f}, {created.origin[1]:.0f}, {created.origin[2]:.0f})"
            self._window.statusBar().showMessage(
                f"Placed {created.classname} ({created.object_id}) {where}"
            )

    def on_place_2d(self, x: float, y: float) -> None:
        self._place_from_active_strip(x, y, z=None)

    def on_place_3d(self, x: float, y: float, z: float) -> None:
        self._place_from_active_strip(x, y, z=z)

    def _active_zone_options_bar(self):
        vp = self._get_viewport_3d()
        if vp is not None and self._map_stack.currentWidget() is vp:
            return vp.tool_options_bar
        return self._map_editor.tool_options_bar

    def on_block_zone_box(
        self, x0: float, y0: float, x1: float, y1: float, ref_z: object, full_height: bool
    ) -> None:
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        bar = self._active_zone_options_bar()
        vol = self._workspace.vmf_editing.add_block_volume_box(
            x0,
            y0,
            x1,
            y1,
            ref_z=rz,
            full_height=bool(full_height),
            zone_kind=bar.walkability_zone_kind.value,
            team=bar.walkability_zone_team,
            damage=bar.walkability_zone_damage,
            nav_tags=bar.walkability_nav_tags,
        )
        if vol is None:
            return
        self._sync_views(True)
        w = vol.bounds_max[0] - vol.bounds_min[0]
        h = vol.bounds_max[1] - vol.bounds_min[1]
        z_desc = "Full Height" if full_height else f"Z={vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f}"
        self._window.statusBar().showMessage(
            f"Added VMF {vol.label} ({vol.volume_id}: {w:.0f}×{h:.0f} HU, {z_desc} · Ctrl+Z to undo)"
        )

    def on_block_zone_polygon(
        self, points_xy: object, ref_z: object, full_height: bool
    ) -> None:
        pts = tuple((float(p[0]), float(p[1])) for p in points_xy) if points_xy else ()
        if len(pts) < 3:
            return
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        bar = self._active_zone_options_bar()
        vol = self._workspace.vmf_editing.add_block_volume_polygon(
            pts,
            ref_z=rz,
            full_height=bool(full_height),
            zone_kind=bar.walkability_zone_kind.value,
            team=bar.walkability_zone_team,
            damage=bar.walkability_zone_damage,
            nav_tags=bar.walkability_nav_tags,
        )
        if vol is None:
            return
        self._sync_views(True)
        z_desc = "Full Height" if full_height else f"Z={vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f}"
        self._window.statusBar().showMessage(
            f"Added VMF {vol.label} polygon ({vol.volume_id}, {len(pts)} pts, {z_desc} · Ctrl+Z to undo)"
        )

    def on_block_zone_erase(self, x: float, y: float, radius_hu: float, ref_z: object) -> None:
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        removed = self._workspace.vmf_editing.remove_block_volumes_at(x, y, radius_hu=radius_hu, z=rz)
        if removed > 0:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Removed {removed} VMF Block Zone clip{'s' if removed != 1 else ''} (Ctrl+Z to undo)"
            )
        else:
            self._window.statusBar().showMessage("No Mapire Block Zone clip found at click position.")

    def on_clear_block_zones(self) -> None:
        removed = self._workspace.vmf_editing.clear_block_volumes()
        if removed > 0:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Cleared {removed} VMF Block Zone clip{'s' if removed != 1 else ''} (Ctrl+Z to undo)"
            )

    def on_draw_zone_requested(self) -> None:
        self._map_stack.setCurrentWidget(self._map_editor)
        self._map_editor.start_vmf_zone_draw()

    def on_zone_polygon_drawn(self, polygon: tuple[tuple[float, float], ...]) -> None:
        created = self._workspace.vmf_editing.create_procedural_zone(
            polygon,
            preset_id=self._inspector.active_zone_preset_id(),
            seed=int(self._inspector.scene_tab.zone_seed_spin.value()),
        )
        if created is None:
            return
        zone, objs = created
        self._sync_views(True)
        self._window.statusBar().showMessage(
            f"Created procedural zone '{zone.zone_id}' ({len(objs)} props placed on 3D mesh)"
        )

    def on_create_center_zone(self) -> None:
        created = self._workspace.vmf_editing.create_center_procedural_zone(
            preset_id=self._inspector.active_zone_preset_id(),
            seed=int(self._inspector.scene_tab.zone_seed_spin.value()),
        )
        if created is None:
            return
        zone, objs = created
        self._sync_views(True)
        self._window.statusBar().showMessage(
            f"Created procedural zone '{zone.zone_id}' ({len(objs)} props placed on 3D mesh)"
        )

    def on_zone_upserted(self, zone: ProceduralZone, record_history: bool = True) -> None:
        objs = self._workspace.vmf_editing.upsert_procedural_zone(zone, record_history=bool(record_history))
        self._sync_views(bool(record_history))
        if record_history:
            self._window.statusBar().showMessage(f"Updated zone '{zone.zone_id}' ({len(objs)} props)")

    def on_zone_deleted(self, zone_id: str) -> None:
        if self._workspace.vmf_editing.delete_procedural_zone(zone_id):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Deleted procedural zone '{zone_id}'")

    # ------------------------------------------------------------------ Blender .mprefab in VMF Mode

    def _mprefab_definitions_map(self) -> dict[str, object]:
        return _mp_ops.mprefab_definitions_map(self)

    def _prefetch_vmf_mprefabs_for_window(self) -> None:
        _mp_ops.prefetch_vmf_mprefabs_for_window(self)

    def _active_vmf_mprefab_placement_scale(self) -> float:
        return _mp_ops.active_vmf_mprefab_placement_scale(self)

    def _on_vmf_strip_mprefab_scale_changed(self, scale: float) -> None:
        _mp_ops.on_vmf_strip_mprefab_scale_changed(self, scale)

    def _prewarm_scaled_vmf_mprefabs(self, instances: object) -> None:
        _mp_ops.prewarm_scaled_vmf_mprefabs(self, instances)

    def _selected_vmf_mprefab_ids(self) -> tuple[str, ...]:
        return _mp_ops.selected_vmf_mprefab_ids(self)

    def on_mprefab_scale_previewed(self, scale: float) -> None:
        _mp_ops.on_mprefab_scale_previewed(self, scale)

    def on_mprefab_scale_committed(self, scale: float) -> None:
        _mp_ops.on_mprefab_scale_committed(self, scale)

    def on_mprefab_scale_cancelled(self) -> None:
        _mp_ops.on_mprefab_scale_cancelled(self)

    def on_vmf_prop_scale_previewed(self, scale: float) -> None:
        _mp_ops.on_vmf_prop_scale_previewed(self, scale)

    def on_vmf_prop_scale_committed(self, scale: float) -> None:
        _mp_ops.on_vmf_prop_scale_committed(self, scale)

    def on_vmf_prop_scale_cancelled(self) -> None:
        _mp_ops.on_vmf_prop_scale_cancelled(self)

    def on_mprefab_place_2d(
        self, asset_id: str, x: float, y: float, yaw_deg: float, z_offset_hu: float
    ) -> None:
        _mp_ops.on_mprefab_place_2d(self, asset_id, x, y, yaw_deg, z_offset_hu)

    def on_mprefab_place_3d(
        self, asset_id: str, x: float, y: float, z: float, yaw_deg: float, z_offset_hu: float
    ) -> None:
        _mp_ops.on_mprefab_place_3d(self, asset_id, x, y, z, yaw_deg, z_offset_hu)

    def on_mprefab_rotate(self, instance_id: str, delta_yaw_deg: float) -> None:
        _mp_ops.on_mprefab_rotate(self, instance_id, delta_yaw_deg)

    def on_mprefab_definition_reloaded(self, definition: object) -> None:
        _mp_ops.on_mprefab_definition_reloaded(self, definition)

    def on_carve_mprefab_cliff_pocket(self, instance_id: str | None = None) -> int:
        return _mp_ops.on_carve_mprefab_cliff_pocket(self, instance_id)


__all__ = ["VmfSelectionPresenter"]
