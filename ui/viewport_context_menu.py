"""Studio right-click context menu for 2D/3D viewports and VMF Outliner (Etappe 2).

Cleanly separates right-drag navigation (pan / 3D free-look, >= 4 px) from a
short right-click (< 4 px), presenting contextual object or empty-ground actions
directly at the cursor with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QMenu, QWidget

from core.playtest_vehicles import EMPIRES_VEHICLES

from .map_overlay import VIEW_3D
from .playtest_mode_3d import PlaytestMode
from .playtest_spawn_3d import spawn_playtest_here_3d
from .selection_context_bar import describe_unified_selection_context

if TYPE_CHECKING:
    from .main_window import MainWindow

RIGHT_CLICK_MAX_DRAG_PX: float = 4.0


class RightClickGestureTracker:
    """Tracks right-mouse travel to distinguish navigation drags from short context clicks."""

    def __init__(self, *, threshold_px: float = RIGHT_CLICK_MAX_DRAG_PX) -> None:
        self._threshold_px = float(threshold_px)
        self._press_xy: tuple[float, float] | None = None
        self._max_dist_px: float = 0.0
        self._suppressed: bool = False

    @property
    def active(self) -> bool:
        return self._press_xy is not None

    @property
    def max_distance_px(self) -> float:
        return self._max_dist_px

    @property
    def suppressed(self) -> bool:
        return self._suppressed

    def begin(self, x: float, y: float, *, suppressed: bool = False) -> None:
        self._press_xy = (float(x), float(y))
        self._max_dist_px = 0.0
        self._suppressed = bool(suppressed)

    def move(self, x: float, y: float) -> float:
        if self._press_xy is None:
            return 0.0
        dist = math.hypot(float(x) - self._press_xy[0], float(y) - self._press_xy[1])
        if dist > self._max_dist_px:
            self._max_dist_px = dist
        return self._max_dist_px

    def suppress(self) -> None:
        """Mark the active gesture as consumed (e.g. right-hold + wheel) so release won't open a menu."""
        if self._press_xy is not None:
            self._suppressed = True

    def finish(self, x: float, y: float) -> bool:
        """Complete gesture and return True iff unsuppressed and max travel stayed strictly below threshold."""
        if self._press_xy is None:
            return False
        self.move(x, y)
        short_click = (not self._suppressed) and (self._max_dist_px < self._threshold_px)
        self._press_xy = None
        self._max_dist_px = 0.0
        self._suppressed = False
        return short_click

    def cancel(self) -> None:
        self._press_xy = None
        self._max_dist_px = 0.0
        self._suppressed = False


@dataclass(frozen=True)
class ViewportContextMenuTarget:
    """Declarative capability snapshot describing what was right-clicked."""

    is_vmf_mode: bool
    has_selection: bool
    selection_count: int = 0
    selection_label: str = ""
    can_duplicate: bool = False
    can_copy: bool = False
    can_paste: bool = False
    can_mirror: bool = False
    can_select_same_model: bool = False
    can_select_same_class: bool = False
    can_snap_to_ground: bool = False
    can_hide: bool = False
    can_isolate: bool = False
    can_unhide_all: bool = False
    hide_label: str = "Hide (H)"
    isolate_label: str = "Isolate (Shift+H)"
    can_reset_to_original_vmf: bool = False
    can_carve_cliff_pocket: bool = False
    can_tie_to_entity: bool = False
    can_move_to_world: bool = False
    can_thaw_base_solid: bool = False
    thaw_label: str = "Edit World Brush (Thaw)"
    can_reset_thawed_solid: bool = False
    can_snap_terrain_foundation: bool = False
    can_export_blockout_glb: bool = False
    can_replace_blockout_model: bool = False
    can_create_source_details: bool = False
    can_delete: bool = False
    can_spawn_test_here: bool = False
    can_drive_vehicle_here: bool = False
    can_bookmark_camera: bool = False
    world_pos: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ViewportContextMenuCallbacks:
    """Action callbacks bound into a built :class:`QMenu`."""

    on_duplicate: Callable[[], None] | None = None
    on_copy: Callable[[], None] | None = None
    on_paste_here: Callable[[], None] | None = None
    on_mirror: Callable[[], None] | None = None
    on_select_same_model: Callable[[], None] | None = None
    on_select_same_class: Callable[[], None] | None = None
    on_snap_to_ground: Callable[[], None] | None = None
    on_hide: Callable[[], None] | None = None
    on_isolate: Callable[[], None] | None = None
    on_unhide_all: Callable[[], None] | None = None
    on_reset_to_original_vmf: Callable[[], None] | None = None
    on_carve_cliff_pocket: Callable[[], None] | None = None
    on_tie_to_entity: Callable[[], None] | None = None
    on_move_to_world: Callable[[], None] | None = None
    on_thaw_base_solid: Callable[[], None] | None = None
    on_reset_thawed_solid: Callable[[], None] | None = None
    on_snap_terrain_foundation: Callable[[], None] | None = None
    on_export_blockout_glb: Callable[[], None] | None = None
    on_replace_blockout_model: Callable[[], None] | None = None
    on_create_arch: Callable[[], None] | None = None
    on_create_rope: Callable[[], None] | None = None
    on_place_overlay: Callable[[], None] | None = None
    on_create_tracktrain: Callable[[], None] | None = None
    on_delete: Callable[[], None] | None = None
    on_spawn_test_here: Callable[[], None] | None = None
    on_drive_vehicle_here: Callable[[str], None] | None = None
    on_bookmark_camera: Callable[[], None] | None = None


def _add_action(
    menu: QMenu,
    label: str,
    key: str,
    callback: Callable[[], None] | None,
    *,
    enabled: bool = True,
) -> None:
    act = menu.addAction(label)
    act.setData(key)
    act.setEnabled(bool(enabled) and callback is not None)
    if callback is not None:
        act.triggered.connect(lambda _checked=False, fn=callback: fn())


def _add_source_details_submenu(menu: QMenu, callbacks: ViewportContextMenuCallbacks) -> None:
    sub = menu.addMenu("Source Details && Setpieces…")
    sub.setObjectName("studioSourceDetailsMenu")
    _add_action(sub, "Create Arch / Tunnel / Silo…", "source_detail:create_arch", callbacks.on_create_arch)
    _add_action(sub, "String Cable / Rope…", "source_detail:create_rope", callbacks.on_create_rope)
    _add_action(sub, "Place Surface Overlay", "source_detail:place_overlay", callbacks.on_place_overlay)
    _add_action(
        sub,
        "Build Tracktrain / Gondola Route…",
        "source_detail:create_tracktrain",
        callbacks.on_create_tracktrain,
    )


def build_viewport_context_menu(
    parent: QWidget | None,
    target: ViewportContextMenuTarget,
    callbacks: ViewportContextMenuCallbacks,
) -> QMenu:
    """Build a crisp contextual Studio QMenu for either an object hit or empty ground."""

    menu = QMenu(parent)
    menu.setObjectName("studioViewportContextMenu")
    if target.has_selection:
        if target.selection_label:
            hdr = menu.addAction(target.selection_label)
            hdr.setEnabled(False)
            hdr.setData("header")
            menu.addSeparator()

        if target.can_duplicate:
            _add_action(menu, "Duplicate (Ctrl+D)", "duplicate", callbacks.on_duplicate)
        if target.can_copy:
            _add_action(menu, "Copy (Ctrl+C)", "copy", callbacks.on_copy)
        if target.can_mirror:
            _add_action(menu, "Mirror Across Axis", "mirror", callbacks.on_mirror)

        if target.can_select_same_model or target.can_select_same_class:
            if menu.actions():
                menu.addSeparator()
            if target.can_select_same_model:
                _add_action(menu, "Select Same Model", "select_same_model", callbacks.on_select_same_model)
            if target.can_select_same_class:
                _add_action(menu, "Select Same Class", "select_same_class", callbacks.on_select_same_class)

        if target.can_snap_to_ground or target.can_hide or target.can_isolate or target.can_unhide_all:
            if menu.actions():
                menu.addSeparator()
            if target.can_snap_to_ground:
                _add_action(menu, "Snap to Ground", "snap_to_ground", callbacks.on_snap_to_ground)
            if target.can_hide:
                _add_action(menu, target.hide_label, "hide", callbacks.on_hide)
            if target.can_isolate:
                _add_action(menu, target.isolate_label, "isolate", callbacks.on_isolate)
            if target.can_unhide_all:
                _add_action(menu, "Unhide All (Alt+H)", "unhide_all", callbacks.on_unhide_all)

        if target.can_tie_to_entity or target.can_move_to_world or target.can_reset_thawed_solid:
            if menu.actions():
                menu.addSeparator()
            if target.can_tie_to_entity:
                _add_action(menu, "Tie to Entity (Ctrl+T)", "tie_to_entity", callbacks.on_tie_to_entity)
            if target.can_move_to_world:
                _add_action(menu, "Move to World (Ctrl+Shift+W)", "move_to_world", callbacks.on_move_to_world)
            if target.can_reset_thawed_solid:
                _add_action(
                    menu,
                    "↺ Reset Thawed Brush to Original VMF",
                    "reset_thawed_solid",
                    callbacks.on_reset_thawed_solid,
                )

        if target.can_snap_terrain_foundation or target.can_export_blockout_glb or target.can_replace_blockout_model:
            if menu.actions():
                menu.addSeparator()
            if target.can_snap_terrain_foundation:
                _add_action(
                    menu,
                    "Snap Terrain Foundation",
                    "snap_terrain_foundation",
                    callbacks.on_snap_terrain_foundation,
                )
            if target.can_export_blockout_glb:
                _add_action(
                    menu,
                    "Export Blockout to .glb…",
                    "export_blockout_glb",
                    callbacks.on_export_blockout_glb,
                )
            if target.can_replace_blockout_model:
                _add_action(
                    menu,
                    "Replace Blockout with .glb/.mprefab + VIS-Sealer…",
                    "replace_blockout_model",
                    callbacks.on_replace_blockout_model,
                )

        if target.can_create_source_details:
            if menu.actions():
                menu.addSeparator()
            _add_source_details_submenu(menu, callbacks)

        if target.can_carve_cliff_pocket:
            if menu.actions():
                menu.addSeparator()
            _add_action(
                menu,
                "Carve Cliff Pocket (Flatten Z=0 Pad)",
                "carve_cliff_pocket",
                callbacks.on_carve_cliff_pocket,
            )

        if target.can_reset_to_original_vmf or target.can_delete:
            if menu.actions():
                menu.addSeparator()
            if target.can_reset_to_original_vmf:
                _add_action(
                    menu,
                    "↺ Reset to Original VMF",
                    "reset_to_original_vmf",
                    callbacks.on_reset_to_original_vmf,
                )
            if target.can_delete:
                del_lbl = f"Delete ({target.selection_count}) (Del)" if target.selection_count > 1 else "Delete (Del)"
                _add_action(menu, del_lbl, "delete", callbacks.on_delete)
        return menu

    # Empty-ground menu
    _add_action(
        menu,
        "Paste Here (Ctrl+V)",
        "paste_here",
        callbacks.on_paste_here,
        enabled=target.can_paste,
    )
    if target.can_thaw_base_solid:
        menu.addSeparator()
        _add_action(menu, target.thaw_label, "thaw_base_solid", callbacks.on_thaw_base_solid)
    if target.can_hide or target.can_isolate or target.can_unhide_all:
        menu.addSeparator()
        if target.can_hide:
            _add_action(menu, target.hide_label, "hide", callbacks.on_hide)
        if target.can_isolate:
            _add_action(menu, target.isolate_label, "isolate", callbacks.on_isolate)
        if target.can_unhide_all:
            _add_action(menu, "Unhide All (Alt+H)", "unhide_all", callbacks.on_unhide_all)
    if target.can_create_source_details:
        menu.addSeparator()
        _add_source_details_submenu(menu, callbacks)
    if target.can_spawn_test_here:
        menu.addSeparator()
        _add_action(menu, "▶ Spawn & Test Here (F5)", "spawn_test_here", callbacks.on_spawn_test_here)
        if target.can_drive_vehicle_here and callbacks.on_drive_vehicle_here is not None:
            veh_menu = menu.addMenu("▶ Drive Vehicle Here…")
            veh_menu.setObjectName("studioDriveVehicleHereMenu")
            last_faction = ""
            for spec in EMPIRES_VEHICLES:
                if last_faction and spec.faction != last_faction:
                    veh_menu.addSeparator()
                last_faction = spec.faction
                act = veh_menu.addAction(spec.label)
                act.setData(f"drive_vehicle:{spec.vehicle_id}")
                act.triggered.connect(
                    lambda _checked=False, vid=spec.vehicle_id, fn=callbacks.on_drive_vehicle_here: fn(vid)
                )
    if target.can_bookmark_camera:
        _add_action(menu, "Bookmark Camera", "bookmark_camera", callbacks.on_bookmark_camera)
    return menu


def reset_viewport_input_states(window: Any) -> None:
    """Deterministically reset 2D/3D camera fly/drag, marquee, clone, and modifier states before modal popups."""
    from .vmf_viewport_3d_controller import reset_canvas_input_state_3d

    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        canvas = getattr(vp, "canvas", None)
        if canvas is not None:
            reset_canvas_input_state_3d(canvas, type(vp))
    ed = getattr(window, "map_editor", None)
    if ed is not None:
        end_pan = getattr(ed, "_end_panning", None)
        if callable(end_pan):
            end_pan()
        rc = getattr(ed, "_right_click_tracker", None)
        if rc is not None:
            rc.cancel()
        vmf2d = getattr(ed, "_vmf_edit_2d", None)
        if vmf2d is not None:
            vmf2d.cancel_drag()
        ed._vmf_drag_object_id = None
        ed._vmf_drag_last_xy = None
        ed._vmf_marquee_additive = False
        ed._last_screen = None
        clear_drag = getattr(ed, "_clear_drag", None)
        if callable(clear_drag):
            clear_drag()


class StudioContextMenuController:
    """Stateless Qt view coordinator building & executing Studio right-click menus."""

    def __init__(self, window: MainWindow) -> None:
        self._win = window
        self._camera_bookmarks: list[tuple[float, float, float]] = []

    @property
    def camera_bookmarks(self) -> tuple[tuple[float, float, float], ...]:
        w = self._win
        tabs = getattr(w, "_studio_tabs", None)
        if tabs is not None and hasattr(tabs, "command_palette_controller"):
            store = tabs.command_palette_controller.service.bookmarks
            snaps = store.list_bookmarks(
                is_vmf_mode=bool(w.session.is_vmf_overlay_mode),
                vmf_backend=w.scene_controller.vmf_backend,
            )
            if snaps:
                return tuple(bm.target_xyz for bm in snaps)
        return tuple(self._camera_bookmarks)

    def build_menu_for_context(
        self,
        *,
        world_xyz: tuple[float, float, float] | None = None,
        is_3d: bool = False,
        outliner_only: bool = False,
    ) -> QMenu:
        """Construct the Studio context QMenu for the current workspace state without executing it."""
        w = self._win
        is_vmf = bool(w.session.is_vmf_overlay_mode)
        can_paste = bool(getattr(w, "has_clipboard_items", lambda: False)())

        if is_vmf:
            target, cbs = self._build_vmf_spec(world_xyz=world_xyz, is_3d=is_3d, can_paste=can_paste, outliner_only=outliner_only)
        else:
            target, cbs = self._build_procedural_spec(world_xyz=world_xyz, is_3d=is_3d, can_paste=can_paste)
        return build_viewport_context_menu(w, target, cbs)

    def show_viewport_menu(
        self,
        global_pos: QPoint,
        world_xyz: tuple[float, float, float] | None = None,
        *,
        is_3d: bool = False,
        outliner_only: bool = False,
    ) -> QMenu:
        reset_viewport_input_states(self._win)
        menu = self.build_menu_for_context(
            world_xyz=world_xyz, is_3d=is_3d, outliner_only=outliner_only
        )
        if menu.actions():
            try:
                menu.exec(global_pos)
            finally:
                reset_viewport_input_states(self._win)
        return menu

    # ------------------------------------------------------------------ Spec builders

    def _build_vmf_spec(
        self,
        *,
        world_xyz: tuple[float, float, float] | None,
        is_3d: bool,
        can_paste: bool,
        outliner_only: bool,
    ) -> tuple[ViewportContextMenuTarget, ViewportContextMenuCallbacks]:
        w = self._win
        sc = w.scene_controller
        be = sc.vmf_backend
        sel_objs = sc.selected_objects
        primary = sc.selected_object
        has_sel = bool(sel_objs)

        # Also recognize active non-entity VMF selections (zone / route / structure / instance)
        extra_sel = getattr(w._vmf_presenter.selection_presenter, "active_unified_selection_summary", None)
        extra_info = extra_sel() if callable(extra_sel) else None
        if not has_sel and extra_info is not None:
            sel_label, sel_count, can_dup_extra, can_copy_extra, can_del_extra = extra_info
            active_ref = w._workspace.vmf_editing.selection.active_selection_ref
            is_vmf_mprefab = bool(active_ref is not None and active_ref.kind == "mprefab")
            is_brush = bool(active_ref is not None and active_ref.kind == "convex_brush")
            sel_br_objs = (
                [
                    b
                    for b in (be.overlay.convex_brushes if be is not None else ())
                    if b.brush_id in {r.item_id for r in w._workspace.vmf_editing.selection.active_selection_refs() if r.kind == "convex_brush"}
                ]
                if is_brush
                else []
            )
            can_reset_thaw = any(b.source_base_solid_id is not None for b in sel_br_objs)
            has_disps = bool(be is not None and getattr(be, "displacement_engine", None) is not None and be.displacement_engine.has_displacements)
            can_carve = is_vmf_mprefab and has_disps
            from .brush_entity_studio_ops import (
                move_selected_brushes_to_world_studio,
                reset_selected_thawed_solid_studio,
                tie_selected_brushes_to_entity_studio,
            )

            target = ViewportContextMenuTarget(
                is_vmf_mode=True,
                has_selection=True,
                selection_count=sel_count,
                selection_label=sel_label,
                can_duplicate=can_dup_extra,
                can_copy=can_copy_extra,
                can_paste=can_paste,
                can_mirror=False,
                can_carve_cliff_pocket=can_carve,
                can_tie_to_entity=is_brush,
                can_move_to_world=is_brush and any(bool(b.brush_entity_id) or b.target_class != "worldspawn" for b in sel_br_objs),
                can_reset_thawed_solid=can_reset_thaw,
                can_snap_terrain_foundation=is_brush,
                can_export_blockout_glb=is_brush,
                can_replace_blockout_model=is_brush,
                can_create_source_details=is_brush and (not outliner_only),
                can_delete=can_del_extra,
                world_pos=world_xyz,
            )
            from .source_details_studio_ops import (
                create_arch_or_cylinder_studio,
                create_rope_span_studio,
                create_tracktrain_route_studio,
                place_surface_overlay_studio,
            )
            from .studio_exclusive_ops import (
                export_selected_blockout_glb_studio,
                replace_selected_blockout_with_model_studio,
                snap_terrain_foundation_studio,
            )

            callbacks = ViewportContextMenuCallbacks(
                on_duplicate=w._duplicate_selection,
                on_copy=lambda: self._invoke_copy(),
                on_carve_cliff_pocket=(
                    (lambda iid=active_ref.item_id: w._vmf_presenter.selection_presenter.on_carve_mprefab_cliff_pocket(iid))
                    if (can_carve and active_ref is not None)
                    else None
                ),
                on_tie_to_entity=(lambda: tie_selected_brushes_to_entity_studio(w)) if is_brush else None,
                on_move_to_world=(lambda: move_selected_brushes_to_world_studio(w)) if is_brush else None,
                on_reset_thawed_solid=(lambda: reset_selected_thawed_solid_studio(w)) if can_reset_thaw else None,
                on_snap_terrain_foundation=(lambda: snap_terrain_foundation_studio(w)) if is_brush else None,
                on_export_blockout_glb=(lambda: export_selected_blockout_glb_studio(w)) if is_brush else None,
                on_replace_blockout_model=(lambda: replace_selected_blockout_with_model_studio(w)) if is_brush else None,
                on_create_arch=(lambda pos=world_xyz: create_arch_or_cylinder_studio(w, pos)) if is_brush else None,
                on_create_rope=(lambda pos=world_xyz: create_rope_span_studio(w, pos)) if is_brush else None,
                on_place_overlay=(lambda pos=world_xyz: place_surface_overlay_studio(w, pos)) if is_brush else None,
                on_create_tracktrain=(lambda pos=world_xyz: create_tracktrain_route_studio(w, pos)) if is_brush else None,
                on_delete=lambda: self._invoke_delete(is_3d=is_3d),
            )
            return target, callbacks

        if has_sel and be is not None:
            editable = [o for o in sel_objs if not o.locked and o.origin_layer != "procedural_zone"]
            can_reset = (
                len(sel_objs) == 1
                and primary is not None
                and primary.hammer_id is not None
                and primary.origin_layer == "override"
            )
            lbl = (
                (primary.label or primary.classname)
                if len(sel_objs) == 1 and primary is not None
                else f"{len(sel_objs)} VMF Entities"
            )
            qh_active = bool(getattr(be, "quick_hide_active", False))
            target = ViewportContextMenuTarget(
                is_vmf_mode=True, has_selection=True, selection_count=len(editable) or len(sel_objs),
                selection_label=lbl, can_duplicate=bool(editable), can_copy=bool(editable),
                can_paste=can_paste, can_mirror=bool(editable),
                can_select_same_model=any(bool(o.model) for o in sel_objs),
                can_select_same_class=True, can_snap_to_ground=bool(editable),
                can_hide=bool(sel_objs), can_isolate=bool(sel_objs), can_unhide_all=qh_active,
                can_reset_to_original_vmf=can_reset,
                can_delete=bool(editable), world_pos=world_xyz,
            )
            callbacks = ViewportContextMenuCallbacks(
                on_duplicate=w._vmf_presenter.on_duplicate_selected,
                on_copy=self._invoke_copy,
                on_mirror=self._mirror_vmf_selection,
                on_select_same_model=lambda: w._vmf_presenter.on_select_matching("model"),
                on_select_same_class=lambda: w._vmf_presenter.on_select_matching("classname"),
                on_snap_to_ground=w._vmf_presenter.selection_presenter.on_snap_ground_batch,
                on_hide=lambda: self._hide_selection(is_vmf=True),
                on_isolate=lambda: self._isolate_selection(is_vmf=True),
                on_unhide_all=self._unhide_all_vmf if qh_active else None,
                on_reset_to_original_vmf=(
                    (lambda hid=int(primary.hammer_id): w._vmf_presenter.selection_presenter.on_object_restore(hid))
                    if (can_reset and primary is not None and primary.hammer_id is not None)
                    else None
                ),
                on_delete=lambda: self._invoke_delete(is_3d=is_3d),
            )
            return target, callbacks

        qh_active = bool(be is not None and getattr(be, "quick_hide_active", False))
        hover_side_id: int | None = None
        if is_3d and (not outliner_only) and w._viewport_3d is not None:
            from .vmf_viewport_3d_controller import pick_vmf_side_id_at_cursor_3d

            hover_side_id = pick_vmf_side_id_at_cursor_3d(w._viewport_3d.canvas)
        hover_base_solid = (
            be.base_solid_for_side_id(hover_side_id)
            if (be is not None and hover_side_id is not None and hasattr(be, "base_solid_for_side_id"))
            else None
        )
        if hover_base_solid is not None and (
            hover_base_solid.has_displacement or hover_base_solid.solid_id in be.overlay.replaced_world_solid_ids
        ):
            hover_base_solid = None
        from .brush_entity_studio_ops import thaw_targeted_base_vmf_solid_studio
        from .source_details_studio_ops import (
            create_arch_or_cylinder_studio,
            create_rope_span_studio,
            create_tracktrain_route_studio,
            place_surface_overlay_studio,
        )

        thaw_lbl = (
            f"Edit World Brush (Thaw Solid #{hover_base_solid.solid_id})"
            if hover_base_solid is not None
            else "Edit World Brush (Thaw)"
        )
        target = ViewportContextMenuTarget(
            is_vmf_mode=True, has_selection=False, can_paste=can_paste and (not outliner_only),
            can_thaw_base_solid=hover_base_solid is not None,
            thaw_label=thaw_lbl,
            can_hide=hover_side_id is not None,
            can_isolate=hover_side_id is not None,
            can_unhide_all=qh_active,
            hide_label="Hide Solid (H)",
            isolate_label="Isolate Solid (Shift+H)",
            can_create_source_details=(not outliner_only),
            can_spawn_test_here=(world_xyz is not None) and (not outliner_only),
            can_drive_vehicle_here=(world_xyz is not None) and (not outliner_only),
            can_bookmark_camera=(not outliner_only), world_pos=world_xyz,
        )
        callbacks = ViewportContextMenuCallbacks(
            on_paste_here=lambda pos=world_xyz: self._invoke_paste(pos),
            on_thaw_base_solid=(
                (lambda sid=hover_base_solid.solid_id: thaw_targeted_base_vmf_solid_studio(w, solid_id=sid))
                if hover_base_solid is not None
                else None
            ),
            on_hide=(lambda sid=hover_side_id: self._hide_selection(is_vmf=True, fallback_side_id=sid)) if hover_side_id is not None else None,
            on_isolate=(lambda sid=hover_side_id: self._isolate_selection(is_vmf=True, fallback_side_id=sid)) if hover_side_id is not None else None,
            on_unhide_all=self._unhide_all_vmf if qh_active else None,
            on_create_arch=lambda pos=world_xyz: create_arch_or_cylinder_studio(w, pos),
            on_create_rope=lambda pos=world_xyz: create_rope_span_studio(w, pos),
            on_place_overlay=lambda pos=world_xyz: place_surface_overlay_studio(w, pos),
            on_create_tracktrain=lambda pos=world_xyz: create_tracktrain_route_studio(w, pos),
            on_spawn_test_here=lambda pos=world_xyz: self._spawn_test_here(pos),
            on_drive_vehicle_here=lambda vid, pos=world_xyz: self._spawn_vehicle_here(pos, vid),
            on_bookmark_camera=lambda pos=world_xyz: self._bookmark_camera(pos),
        )
        return target, callbacks

    def _build_procedural_spec(
        self,
        *,
        world_xyz: tuple[float, float, float] | None,
        is_3d: bool,
        can_paste: bool,
    ) -> tuple[ViewportContextMenuTarget, ViewportContextMenuCallbacks]:
        w = self._win
        vp = w._viewport_3d if (is_3d and w._viewport_3d is not None) else None
        if vp is not None:
            sels = tuple(vp._multi_selection) if vp._multi_selection else ((vp.selection,) if vp.selection is not None else ())
            starter_boxes = vp.canvas._ghost_gizmo_3d.starter_boxes
        else:
            ed = w.map_editor
            sels = tuple(ed._multi_selection) if ed._multi_selection else ((ed.selection,) if ed.selection is not None else ())
            starter_boxes = None

        info = describe_unified_selection_context(
            w.project_controller,
            sels,
            starter_building_boxes=starter_boxes,
        )
        if sels:
            from .tools import SelectionKind

            has_prop = any(s.kind is SelectionKind.PROP for s in sels)
            has_brush = any(s.kind is SelectionKind.CONVEX_BRUSH for s in sels)
            from .brush_entity_studio_ops import (
                move_selected_brushes_to_world_studio,
                tie_selected_brushes_to_entity_studio,
            )
            from .source_details_studio_ops import (
                create_arch_or_cylinder_studio,
                create_rope_span_studio,
                create_tracktrain_route_studio,
                place_surface_overlay_studio,
            )
            from .studio_exclusive_ops import (
                export_selected_blockout_glb_studio,
                replace_selected_blockout_with_model_studio,
                snap_terrain_foundation_studio,
            )

            target = ViewportContextMenuTarget(
                is_vmf_mode=False,
                has_selection=True,
                selection_count=info.count,
                selection_label=info.label,
                can_duplicate=info.can_duplicate,
                can_copy=info.can_duplicate,
                can_paste=can_paste,
                can_mirror=info.can_mirror,
                can_snap_to_ground=has_prop,
                can_tie_to_entity=has_brush,
                can_move_to_world=has_brush,
                can_snap_terrain_foundation=has_brush,
                can_export_blockout_glb=has_brush,
                can_replace_blockout_model=has_brush,
                can_create_source_details=has_brush,
                can_hide=False,
                can_delete=info.can_delete,
                world_pos=world_xyz,
            )
            callbacks = ViewportContextMenuCallbacks(
                on_duplicate=w._duplicate_selection,
                on_copy=lambda: self._invoke_copy(),
                on_mirror=lambda: self._mirror_procedural_selection(is_3d=is_3d),
                on_snap_to_ground=lambda: self._snap_procedural_props_to_ground(sels),
                on_tie_to_entity=(lambda: tie_selected_brushes_to_entity_studio(w)) if has_brush else None,
                on_move_to_world=(lambda: move_selected_brushes_to_world_studio(w)) if has_brush else None,
                on_snap_terrain_foundation=(lambda: snap_terrain_foundation_studio(w)) if has_brush else None,
                on_export_blockout_glb=(lambda: export_selected_blockout_glb_studio(w)) if has_brush else None,
                on_replace_blockout_model=(lambda: replace_selected_blockout_with_model_studio(w)) if has_brush else None,
                on_create_arch=(lambda pos=world_xyz: create_arch_or_cylinder_studio(w, pos)) if has_brush else None,
                on_create_rope=(lambda pos=world_xyz: create_rope_span_studio(w, pos)) if has_brush else None,
                on_place_overlay=(lambda pos=world_xyz: place_surface_overlay_studio(w, pos)) if has_brush else None,
                on_create_tracktrain=(lambda pos=world_xyz: create_tracktrain_route_studio(w, pos)) if has_brush else None,
                on_delete=lambda: self._invoke_delete(is_3d=is_3d),
            )
            return target, callbacks

        has_terrain = w.project_controller.terrain_result is not None
        from .source_details_studio_ops import (
            create_arch_or_cylinder_studio,
            create_rope_span_studio,
            create_tracktrain_route_studio,
            place_surface_overlay_studio,
        )

        target = ViewportContextMenuTarget(
            is_vmf_mode=False,
            has_selection=False,
            can_paste=can_paste,
            can_create_source_details=True,
            can_spawn_test_here=has_terrain and (world_xyz is not None),
            can_drive_vehicle_here=has_terrain and (world_xyz is not None),
            can_bookmark_camera=True,
            world_pos=world_xyz,
        )
        callbacks = ViewportContextMenuCallbacks(
            on_paste_here=lambda pos=world_xyz: self._invoke_paste(pos),
            on_create_arch=lambda pos=world_xyz: create_arch_or_cylinder_studio(w, pos),
            on_create_rope=lambda pos=world_xyz: create_rope_span_studio(w, pos),
            on_place_overlay=lambda pos=world_xyz: place_surface_overlay_studio(w, pos),
            on_create_tracktrain=lambda pos=world_xyz: create_tracktrain_route_studio(w, pos),
            on_spawn_test_here=lambda pos=world_xyz: self._spawn_test_here(pos),
            on_drive_vehicle_here=lambda vid, pos=world_xyz: self._spawn_vehicle_here(pos, vid),
            on_bookmark_camera=lambda pos=world_xyz: self._bookmark_camera(pos),
        )
        return target, callbacks

    # ------------------------------------------------------------------ Action implementations

    def _invoke_copy(self) -> None:
        fn = getattr(self._win, "copy_selection", None)
        if callable(fn):
            fn(from_shortcut=False)
        else:
            self._win.statusBar().showMessage("Copied selection.")

    def _invoke_paste(self, world_xyz: tuple[float, float, float] | None) -> None:
        fn = getattr(self._win, "paste_clipboard_at", None)
        if callable(fn):
            fn(world_xyz)

    def _invoke_delete(self, *, is_3d: bool) -> None:
        w = self._win
        if w.session.is_vmf_overlay_mode:
            fn = getattr(w._vmf_presenter.selection_presenter, "on_delete_active_selection", None)
            if callable(fn):
                fn()
            else:
                w._vmf_presenter.selection_presenter.on_delete_selected_batch()
            return
        if is_3d and w._viewport_3d is not None:
            w._viewport_3d._delete_selected_3d()
        else:
            w.map_editor._delete_selection()

    def _mirror_vmf_selection(self) -> None:
        w = self._win
        emp = w._vmf_presenter.empires_presenter
        emp.on_mirror_selection()

    def _mirror_procedural_selection(self, *, is_3d: bool) -> None:
        w = self._win
        if is_3d and w._viewport_3d is not None:
            w._viewport_3d._mirror_selected_3d()
        else:
            w.map_editor._mirror_selection()

    def _snap_procedural_props_to_ground(self, sels: tuple[Any, ...]) -> None:
        from .tools import SelectionKind

        w = self._win
        ctrl = w.project_controller
        changed = False
        for s in sels:
            if s.kind is SelectionKind.PROP:
                try:
                    p = ctrl.prop(s.object_id)
                except StopIteration:
                    continue
                if abs(float(p.z_offset_hu)) > 1e-4:
                    ctrl.update_prop(s.object_id, z_offset_hu=0.0, symmetry_mode=w.map_editor.symmetry_mode)
                    changed = True
        if changed:
            w.statusBar().showMessage("Snapped selected prop(s) to ground (Z offset = 0 HU · Ctrl+Z to undo).")

    def _hide_selection(self, *, is_vmf: bool, fallback_side_id: int | None = None) -> None:
        w = self._win
        if not is_vmf:
            return
        w._vmf_presenter.workflow_presenter.on_quick_hide(fallback_side_id=fallback_side_id)

    def _isolate_selection(self, *, is_vmf: bool, fallback_side_id: int | None = None) -> None:
        w = self._win
        if not is_vmf:
            return
        w._vmf_presenter.workflow_presenter.on_quick_isolate(fallback_side_id=fallback_side_id)

    def _unhide_all_vmf(self) -> None:
        self._win._vmf_presenter.workflow_presenter.on_quick_unhide_all()

    def _spawn_test_here(self, world_xyz: tuple[float, float, float] | None) -> None:
        w = self._win
        if world_xyz is None:
            return
        if w.map_stack.currentWidget() is not w._viewport_3d:
            w.map_editor.set_view_mode(VIEW_3D, user=True)
        vp = w._viewport_3d
        if vp is None:
            return
        ok, msg, _ev = spawn_playtest_here_3d(vp, PlaytestMode.WALK, world_xyz=world_xyz)
        w.statusBar().showMessage(msg if ok else f"Cannot spawn here: {msg}")

    def _spawn_vehicle_here(self, world_xyz: tuple[float, float, float] | None, vehicle_id: str) -> None:
        w = self._win
        if world_xyz is None:
            return
        if w.map_stack.currentWidget() is not w._viewport_3d:
            w.map_editor.set_view_mode(VIEW_3D, user=True)
        vp = w._viewport_3d
        if vp is None:
            return
        ok, msg, _ev = spawn_playtest_here_3d(
            vp, PlaytestMode.TANK, world_xyz=world_xyz, vehicle_id=vehicle_id
        )
        w.statusBar().showMessage(msg if ok else f"Cannot spawn vehicle here: {msg}")

    def _bookmark_camera(self, world_xyz: tuple[float, float, float] | None) -> None:
        w = self._win
        tabs = getattr(w, "_studio_tabs", None)
        if tabs is not None and hasattr(tabs, "command_palette_controller"):
            saved = tabs.command_palette_controller.save_camera_bookmark(world_pos=world_xyz)
            self._camera_bookmarks.append(saved.target_xyz)
            return
        if w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d:
            cam = w._viewport_3d.canvas.camera
            pt = (float(cam.target_x), float(cam.target_y), float(cam.target_z))
        elif world_xyz is not None:
            pt = (float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]))
        else:
            pt = (0.0, 0.0, 0.0)
        self._camera_bookmarks.append(pt)
        idx = len(self._camera_bookmarks)
        w.statusBar().showMessage(
            f"Saved camera bookmark #{idx} at ({pt[0]:.0f}, {pt[1]:.0f}, {pt[2]:.0f})."
        )


__all__ = [
    "RIGHT_CLICK_MAX_DRAG_PX",
    "RightClickGestureTracker",
    "StudioContextMenuController",
    "ViewportContextMenuCallbacks",
    "ViewportContextMenuTarget",
    "build_viewport_context_menu",
    "reset_viewport_input_states",
]
