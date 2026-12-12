"""Focused 3D VMF surface/object picking, unified selection, 3D marquee, Shift+Drag clone, and preview controller.

Extracted from ``ui/viewport_3d.py`` so ``TerrainViewport3D`` stays well below its
falling line-count ratchet while keeping zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen

from core import Point2D
from core.mprefab import extract_vmf_mprefabs
from core.scene import (
    VmfSelectionRef,
    align_entity_to_surface_normal,
    compute_surface_snap_origin,
    hit_test_block_volume_ray_3d,
    hit_test_overlay_route_2d,
    hit_test_procedural_zone_2d,
    hit_test_vmf_mprefab_ray_3d,
    project_vmf_objects_in_screen_rect_3d,
)

from .mesh_3d import ColoredMesh
from .studio_clipboard import clone_procedural_selection_to, clone_procedural_selections_to
from .tools import EditorTool, Selection, SelectionKind
from .viewport_context_menu import RIGHT_CLICK_MAX_DRAG_PX
from .vmf_collision_ghost_3d import update_vmf_collision_ghost_3d
from .vmf_mprefab_bridge import MPREFAB_GL_SCOPE, build_vmf_mprefab_hover_ghost_3d
from .vmf_picking_3d import (
    _pick_procedural_selection_at_3d,
    cursor_world_xyz_3d,
    pick_vmf_non_entity_3d,
    pick_vmf_object_3d,
    pick_vmf_plane_z_3d,
    pick_vmf_side_id_at_cursor_3d,
    pick_vmf_structure_or_instance_3d,
    pick_vmf_surface_3d,
    pick_vmf_surface_hit_3d,
    project_procedural_objects_in_screen_rect_3d,
    ray_world_from_canvas,
)


class VmfSelection3DBridge(QObject):
    """Encapsulates 3D marquee, Shift+Drag clone, unified VMF ref drag, and cursor hover state."""

    vmf_objects_selected = Signal(object)                          # tuple[VmfSelectionRef | str, ...] (3D marquee)
    vmf_ref_selected = Signal(object, object)                      # (kind | None, item_id | None)
    vmf_ref_moved = Signal(str, str, float, float, float, bool)    # (kind, id, x, y, z, record_history)
    vmf_gizmo_transform_requested = Signal(object, object, object, object, bool)  # (refs, delta_xyz, origin, angles, record_history)
    vmf_ref_cloned = Signal(str, str, float, float, float)         # (kind, id, x, y, z)
    vmf_ref_delete_requested = Signal(str, str)                    # (kind, id)
    vmf_active_delete_requested = Signal()                         # unified Del / Backspace in VMF 3D
    vmf_mirror_requested = Signal()                                # Mirror button in VMF 3D
    vmf_preview_cancelled = Signal()                               # real OverlayHistory.cancel_preview() request

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.marquee_start: QPointF | None = None
        self.marquee_curr: QPointF | None = None
        self.marquee_additive: bool = False
        self.drag_vmf_ref: VmfSelectionRef | None = None
        self.drag_vmf_press_pos: QPointF | None = None
        self.drag_vmf_engaged: bool = False
        self.drag_vmf_last_xyz: tuple[float, float, float] | None = None
        self.shift_clone_press_pos: QPointF | None = None
        self.shift_clone_engaged: bool = False
        self.shift_clone_vmf_ref: VmfSelectionRef | None = None
        self.shift_clone_proc_sel: Selection | None = None
        self.shift_clone_last_xyz: tuple[float, float, float] | None = None
        self.last_hover_world_xyz: tuple[float, float, float] | None = None
        self.last_hover_side_id: int | None = None

    def has_active_gesture(self) -> bool:
        return (
            self.marquee_start is not None
            or self.drag_vmf_ref is not None
            or self.shift_clone_vmf_ref is not None
            or self.shift_clone_proc_sel is not None
        )

    def reset_gestures(self) -> None:
        self.marquee_start = None
        self.marquee_curr = None
        self.marquee_additive = False
        self.drag_vmf_ref = None
        self.drag_vmf_press_pos = None
        self.drag_vmf_engaged = False
        self.drag_vmf_last_xyz = None
        self.shift_clone_press_pos = None
        self.shift_clone_engaged = False
        self.shift_clone_vmf_ref = None
        self.shift_clone_proc_sel = None
        self.shift_clone_last_xyz = None


def handle_canvas_shift_or_ctrl_press_3d(canvas: Any, event: Any, mods: Any, viewport_cls: type) -> bool:
    """Handle Ctrl+Left-Drag 3D marquee and Shift+Drag 3D clone (falling back to camera pan on empty space)."""

    pos = event.position()
    bridge = canvas._selection_3d
    ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
    shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
    if not ctrl and not shift:
        return False

    if ctrl and canvas._edit_tool is EditorTool.SELECT:
        bridge.marquee_start = pos
        bridge.marquee_curr = pos
        bridge.marquee_additive = shift
        canvas.update()
        return True

    if shift:
        if canvas._edit_tool is EditorTool.SELECT:
            is_vmf = (
                canvas._scene_backend is not None
                and not canvas._scene_backend.capabilities.supports_procedural_generation
            )
            if is_vmf:
                oid = canvas._pick_vmf_object(pos)
                ref = VmfSelectionRef("entity", oid) if oid is not None else pick_vmf_non_entity_3d(canvas, pos)
                if ref is not None:
                    bridge.shift_clone_press_pos = pos
                    bridge.shift_clone_engaged = False
                    bridge.shift_clone_vmf_ref = ref
                    bridge.shift_clone_proc_sel = None
                    bridge.shift_clone_last_xyz = pick_vmf_surface_3d(canvas, pos)
                    return True
            else:
                sel, xyz = _pick_procedural_selection_at_3d(canvas, pos)
                if sel is not None and sel.kind is not SelectionKind.BASE:
                    bridge.shift_clone_press_pos = pos
                    bridge.shift_clone_engaged = False
                    bridge.shift_clone_proc_sel = sel
                    bridge.shift_clone_vmf_ref = None
                    bridge.shift_clone_last_xyz = xyz
                    return True
        canvas._drag_mode = "pan"
        return True
    return False


def draw_canvas_marquee_3d(painter: QPainter, canvas: Any) -> None:
    """Render translucent cyan dashed 3D marquee, transform gizmo delta HUD, and live collision ghost HUD."""

    ghost = getattr(canvas, "_collision_ghost_3d", None)
    if ghost is not None:
        ghost.draw_hud_2d(painter, canvas)
    gizmo = getattr(canvas, "_transform_gizmo_3d", None)
    if gizmo is not None:
        gizmo.draw_hud_2d(painter, canvas)
    bridge = canvas._selection_3d
    if bridge.marquee_start is not None and bridge.marquee_curr is not None:
        rect = QRectF(bridge.marquee_start, bridge.marquee_curr).normalized()
        painter.setBrush(QBrush(QColor(94, 199, 245, 36)))
        painter.setPen(QPen(QColor("#5ec7f5"), 1.5, Qt.PenStyle.DashLine))
        painter.drawRect(rect)


def has_active_vmf_canvas_gesture_3d(canvas: Any) -> bool:
    """Return True if any 3D transform gizmo, cordon, marquee, shift-clone, VMF drag, or sculpt is active."""
    gizmo = getattr(canvas, "_transform_gizmo_3d", None)
    if gizmo is not None and gizmo.is_dragging:
        return True
    cordon_ov = getattr(canvas, "_vmf_cordon_overlay", None)
    if cordon_ov is not None and cordon_ov.is_dragging:
        return True
    bridge = getattr(canvas, "_selection_3d", None)
    if bridge is not None and hasattr(bridge, "has_active_gesture") and bridge.has_active_gesture():
        return True
    return bool(
        getattr(canvas, "_vmf_drag_object_id", None) is not None
        or getattr(canvas, "_vmf_block_box_start_xyz", None) is not None
        or getattr(canvas, "_vmf_sculpt_active", False)
    )


def cancel_vmf_canvas_drag_3d(canvas: Any) -> bool:
    """Cancel active 3D gizmo/VMF/cordon/marquee/sculpt drags and request real ``cancel_preview()``."""
    cancelled = False
    emit_preview_cancel = False
    gizmo = getattr(canvas, "_transform_gizmo_3d", None)
    if gizmo is not None and gizmo.is_dragging:
        gizmo.cancel_drag(canvas)
        cancelled = True
    cordon_ov = getattr(canvas, "_vmf_cordon_overlay", None)
    if cordon_ov is not None and cordon_ov.is_dragging:
        cordon_ov.cancel_drag()
        cancelled = True
        emit_preview_cancel = True
    bridge = getattr(canvas, "_selection_3d", None)
    if bridge is not None and hasattr(bridge, "has_active_gesture") and bridge.has_active_gesture():
        if bridge.drag_vmf_ref is not None and bridge.drag_vmf_engaged:
            emit_preview_cancel = True
        bridge.reset_gestures()
        cancelled = True
    if getattr(canvas, "_vmf_drag_object_id", None) is not None:
        if getattr(canvas, "_vmf_drag_last_xyz", None) is not None:
            emit_preview_cancel = True
        canvas._vmf_drag_object_id = None
        canvas._vmf_drag_last_xyz = None
        if hasattr(canvas, "_vmf_drag_last_angles"):
            canvas._vmf_drag_last_angles = None
        cancelled = True
    ghost = getattr(canvas, "_collision_ghost_3d", None)
    if ghost is not None:
        ghost.clear()
    if getattr(canvas, "_vmf_block_box_start_xyz", None) is not None:
        canvas._vmf_block_box_start_xyz = None
        canvas._vmf_block_box_curr_xyz = None
        cancelled = True
    sculpt = getattr(canvas, "_vmf_sculpt", None)
    if sculpt is not None and hasattr(sculpt, "reset") and sculpt.reset():
        cancelled = True
        sig = getattr(canvas, "vmf_sculpt_cancelled", None)
        if sig is not None:
            sig.emit()
    if emit_preview_cancel and bridge is not None and hasattr(bridge, "vmf_preview_cancelled"):
        bridge.vmf_preview_cancelled.emit()
    if cancelled:
        canvas._last_pos = None
        if hasattr(canvas, "_mark_dirty_and_update"):
            canvas._mark_dirty_and_update()
        elif hasattr(canvas, "update"):
            canvas.update()
    return cancelled


def handle_vmf_canvas_active_drag_move_3d(
    canvas: Any, pos: QPointF, mods: Any = None, buttons: Any = None
) -> bool:
    """Advance active 3D transform gizmo, marquee, Shift+Drag clone, and VMF drags. Returns True if consumed."""
    if buttons is not None and not (buttons & Qt.MouseButton.LeftButton) and has_active_vmf_canvas_gesture_3d(canvas):
        cancel_vmf_canvas_drag_3d(canvas)
        return False

    gizmo = getattr(canvas, "_transform_gizmo_3d", None)
    if gizmo is not None and gizmo.handle_drag_move(canvas, pos, mods):
        return True
    cordon_ov = getattr(canvas, "_vmf_cordon_overlay", None)
    if cordon_ov is not None and cordon_ov.handle_move_3d(canvas, pos):
        return True
    bridge = canvas._selection_3d
    if bridge.marquee_start is not None:
        bridge.marquee_curr = pos
        canvas.update()
        return True

    if bridge.shift_clone_vmf_ref is not None or bridge.shift_clone_proc_sel is not None:
        p0 = bridge.shift_clone_press_pos
        if not bridge.shift_clone_engaged and p0 is not None:
            if math.hypot(pos.x() - p0.x(), pos.y() - p0.y()) >= RIGHT_CLICK_MAX_DRAG_PX:
                bridge.shift_clone_engaged = True
        if bridge.shift_clone_engaged:
            if bridge.shift_clone_vmf_ref is not None:
                hit_xyz = canvas._pick_vmf_surface(pos)
                if hit_xyz is not None:
                    bridge.shift_clone_last_xyz = hit_xyz
            else:
                thit = canvas.pick_terrain(pos)
                if thit is not None:
                    bridge.shift_clone_last_xyz = (float(thit[0].x), float(thit[0].y), float(thit[1]))
        return True

    if bridge.drag_vmf_ref is not None:
        p0 = bridge.drag_vmf_press_pos
        if not bridge.drag_vmf_engaged and p0 is not None:
            if math.hypot(pos.x() - p0.x(), pos.y() - p0.y()) < RIGHT_CLICK_MAX_DRAG_PX:
                return True
            bridge.drag_vmf_engaged = True
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            bridge.drag_vmf_last_xyz = hit_xyz
            bridge.vmf_ref_moved.emit(
                bridge.drag_vmf_ref.kind,
                bridge.drag_vmf_ref.item_id,
                hit_xyz[0],
                hit_xyz[1],
                hit_xyz[2],
                False,
            )
        return True

    if canvas._vmf_block_box_start_xyz is not None:
        start_z = canvas._vmf_block_box_start_xyz[2]
        plane_hit = canvas._pick_vmf_plane_z(pos, start_z)
        hit_xyz = plane_hit if plane_hit is not None else canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            canvas._vmf_block_box_curr_xyz = (hit_xyz[0], hit_xyz[1], start_z)
            canvas._vmf_hover_xyz = canvas._vmf_block_box_curr_xyz
            canvas._update_vmf_brush_overlay()
        return True
    if canvas._vmf_sculpt.active:
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            canvas._vmf_hover_xyz = hit_xyz
            act = canvas._vmf_sculpt.drag(hit_xyz)
            if act is not None:
                (canvas.vmf_sculpt_dab if act[0] == "dab" else canvas.vmf_sculpt_stroke_preview).emit(*act[1])
            canvas._update_vmf_brush_overlay()
        return True
    if canvas._vmf_drag_object_id is not None:
        hit_surf = pick_vmf_surface_hit_3d(canvas, pos)
        hit_xyz = (float(hit_surf.x), float(hit_surf.y), float(hit_surf.z)) if hit_surf is not None else None
        if hit_xyz is not None and hit_surf is not None:
            gizmo = getattr(canvas, "_transform_gizmo_3d", None)
            if gizmo is not None and gizmo.normal_snap_enabled and canvas._scene_backend is not None:
                obj = canvas._scene_backend.objects.get(canvas._vmf_drag_object_id)
                cname = str(obj.classname or "") if obj is not None else ""
                cur_yaw = float(obj.angles[1]) if obj is not None else 0.0
                nrm = (float(hit_surf.normal[0]), float(hit_surf.normal[1]), float(hit_surf.normal[2]))
                snapped = compute_surface_snap_origin(hit_xyz, nrm, classname=cname)
                ang = align_entity_to_surface_normal(nrm, classname=cname, current_yaw_deg=cur_yaw)
                canvas._vmf_drag_last_xyz = snapped
                canvas._vmf_drag_last_angles = ang
                canvas._vmf_drag_sync_light_pitch = True
                try:
                    canvas.vmf_entity_transform_preview.emit(canvas._vmf_drag_object_id, snapped, ang, False)
                finally:
                    canvas._vmf_drag_sync_light_pitch = False
            else:
                canvas._vmf_drag_last_xyz = hit_xyz
                canvas._vmf_drag_last_angles = None
                canvas.vmf_object_moved.emit(
                    canvas._vmf_drag_object_id, hit_xyz[0], hit_xyz[1], hit_xyz[2], False
                )
            update_vmf_collision_ghost_3d(
                canvas, pos, drag_object_id=canvas._vmf_drag_object_id, surface_hit=hit_surf
            )
        return True
    return False


def handle_vmf_canvas_hover_move_3d(canvas: Any, pos: QPointF) -> bool:
    """Update VMF hover cursor and 3D brush preview overlay when idle. Returns True if handled."""

    if not (
        canvas._scene_backend is not None
        and not canvas._scene_backend.capabilities.supports_procedural_generation
        and canvas._scene_backend.capabilities.supports_entity_kv_edit
    ):
        gizmo = getattr(canvas, "_transform_gizmo_3d", None)
        if gizmo is not None and gizmo.handle_hover(canvas, pos):
            canvas.setCursor(Qt.CursorShape.SizeAllCursor)
            parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
            if parent is not None and canvas._edit_tool in (EditorTool.PROP, EditorTool.STRUCTURE):
                if hasattr(parent, "_ghost_gizmo_3d"):
                    parent._ghost_gizmo_3d.clear_ghosts()
                if hasattr(parent, "_mprefab_3d"):
                    parent._mprefab_3d.clear_ghosts()
                canvas.set_tool_overlay_mesh(None)
            return True
        return False
    hover_ray = ray_world_from_canvas(canvas, pos)
    hit_surf = pick_vmf_surface_hit_3d(canvas, pos, ray=hover_ray)
    surf = (float(hit_surf.x), float(hit_surf.y), float(hit_surf.z)) if hit_surf is not None else None
    if surf is not None and hit_surf is not None:
        canvas._selection_3d.last_hover_world_xyz = surf
        canvas._selection_3d.last_hover_side_id = int(hit_surf.source_id) if hit_surf.source_id >= 0 else None
    else:
        canvas._selection_3d.last_hover_side_id = None
    if getattr(canvas, "_vmf_face_pick_active", False) or getattr(canvas, "_vmf_io_pick_active", False):
        canvas._vmf_hover_xyz = None
        canvas.set_tool_overlay_mesh(None)
        canvas.setCursor(Qt.CursorShape.CrossCursor)
        return True
    if canvas._edit_tool in (EditorTool.SELECT, EditorTool.DELETE):
        canvas._vmf_hover_xyz = None
        canvas.set_tool_overlay_mesh(None)
        if canvas._edit_tool is EditorTool.SELECT:
            gizmo = getattr(canvas, "_transform_gizmo_3d", None)
            if gizmo is not None and gizmo.handle_hover(canvas, pos):
                canvas.setCursor(Qt.CursorShape.SizeAllCursor)
                return True
        hit_oid = pick_vmf_object_3d(canvas, pos, ray=hover_ray)
        if hit_oid is not None or pick_vmf_non_entity_3d(canvas, pos, surface_hit_xyz=surf, ray=hover_ray) is not None:
            canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            cordon_ov = getattr(canvas, "_vmf_cordon_overlay", None)
            if canvas._edit_tool is EditorTool.SELECT and cordon_ov is not None and cordon_ov.handle_hover_3d(canvas, pos):
                canvas.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                canvas.setCursor(Qt.CursorShape.ArrowCursor)
    elif canvas._edit_tool in (
        EditorTool.SCULPT,
        EditorTool.TEXTURE_PAINT,
        EditorTool.WALKABILITY_ZONE,
        EditorTool.BUILD_PLOT,
        EditorTool.BE_BASE,
        EditorTool.NF_BASE,
        EditorTool.RESOURCE,
        EditorTool.STRUCTURE,
    ):
        ghost = getattr(canvas, "_collision_ghost_3d", None)
        if ghost is not None:
            ghost.clear()
        canvas._vmf_hover_xyz = surf
        canvas._update_vmf_brush_overlay()
        canvas.setCursor(Qt.CursorShape.CrossCursor)
    elif canvas._edit_tool is EditorTool.PROP:
        canvas._vmf_hover_xyz = surf
        mp_bridge = getattr(canvas, "_mprefab_3d", None)
        if mp_bridge is not None and mp_bridge.is_placing:
            ghost = getattr(canvas, "_collision_ghost_3d", None)
            if ghost is not None:
                ghost.clear()
            parent = canvas.parentWidget()
            defs = (
                parent.controller.draft_state.mprefab_definitions
                if (parent is not None and hasattr(parent, "controller"))
                else ()
            )
            ghosts, mesh = build_vmf_mprefab_hover_ghost_3d(
                canvas._scene_backend,
                defs,
                mp_bridge.placement,
                surf,
                getattr(canvas, "_vmf_mirror_axis", None),
                has_cached_fn=lambda mp, sk: canvas.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE),
            )
            prev_ghosts = mp_bridge.active_ghosts
            mp_bridge.active_ghosts = ghosts
            canvas.set_tool_overlay_mesh(mesh)
            if ghosts or prev_ghosts:
                canvas._mark_dirty_and_update()
            canvas.setCursor(Qt.CursorShape.CrossCursor)
            return True
        gizmo = getattr(canvas, "_transform_gizmo_3d", None)
        if gizmo is not None and gizmo.handle_hover(canvas, pos):
            if mp_bridge is not None and mp_bridge.active_ghosts:
                mp_bridge.active_ghosts = ()
            ghost = getattr(canvas, "_collision_ghost_3d", None)
            if ghost is not None:
                ghost.clear()
            canvas.set_tool_overlay_mesh(None)
            canvas.setCursor(Qt.CursorShape.SizeAllCursor)
            return True
        if mp_bridge is not None and mp_bridge.active_ghosts:
            mp_bridge.active_ghosts = ()
        parent = canvas.parentWidget()
        bar = getattr(parent, "tool_options_bar", None) if parent is not None else None
        strip = getattr(bar, "vmf_options_strip", None) if bar is not None else None
        prop_mode = getattr(strip, "prop_mode", "single") if strip is not None else "single"
        if prop_mode == "spray":
            ghost = getattr(canvas, "_collision_ghost_3d", None)
            if ghost is not None:
                ghost.clear(preserve_anchor=True)
                ghost.remember_hover_anchor(hit_surf, pos)
            canvas._update_vmf_brush_overlay()
        elif prop_mode == "foliage":
            ghost = getattr(canvas, "_collision_ghost_3d", None)
            if ghost is not None:
                ghost.clear(preserve_anchor=True)
                ghost.remember_hover_anchor(hit_surf, pos)
            canvas.set_tool_overlay_mesh(None)
        else:
            canvas.set_tool_overlay_mesh(None)
            update_vmf_collision_ghost_3d(canvas, pos, surface_hit=hit_surf)
        canvas.setCursor(Qt.CursorShape.CrossCursor)
    else:
        canvas._vmf_hover_xyz = None
        mp_bridge = getattr(canvas, "_mprefab_3d", None)
        if mp_bridge is not None and mp_bridge.active_ghosts:
            mp_bridge.active_ghosts = ()
        canvas.set_tool_overlay_mesh(None)
        ghost = getattr(canvas, "_collision_ghost_3d", None)
        if ghost is not None:
            ghost.clear()
        canvas.setCursor(Qt.CursorShape.ArrowCursor)
    return True


def handle_vmf_canvas_release_3d(canvas: Any, event: Any, viewport_cls: type | None = None) -> bool:
    """Commit active 3D gizmo drag, marquee, Shift+Drag clone, unified VMF drags, right-click menu, or Alt+Click erase."""

    gizmo = getattr(canvas, "_transform_gizmo_3d", None)
    if event.button() == Qt.MouseButton.LeftButton and gizmo is not None and gizmo.handle_release(canvas):
        canvas._last_pos = None
        return True
    cordon_ov = getattr(canvas, "_vmf_cordon_overlay", None)
    if event.button() == Qt.MouseButton.LeftButton and cordon_ov is not None and cordon_ov.handle_release_3d(canvas):
        canvas._last_pos = None
        return True
    bridge = canvas._selection_3d
    if event.button() == Qt.MouseButton.LeftButton and bridge.marquee_start is not None:
        p0 = bridge.marquee_start
        p1 = bridge.marquee_curr or event.position()
        additive = bridge.marquee_additive
        bridge.marquee_start = None
        bridge.marquee_curr = None
        bridge.marquee_additive = False
        canvas._last_pos = None
        parent = canvas.parentWidget()
        is_vmf = (
            canvas._scene_backend is not None
            and not canvas._scene_backend.capabilities.supports_procedural_generation
        )
        if math.hypot(p1.x() - p0.x(), p1.y() - p0.y()) >= 6.0:
            rect = (float(p0.x()), float(p0.y()), float(p1.x()), float(p1.y()))
            if is_vmf:
                w, h = max(float(canvas.width()), 1.0), max(float(canvas.height()), 1.0)
                mvp = canvas.camera.mvp_matrix(w / h).astype(np.float64)
                hits = project_vmf_objects_in_screen_rect_3d(
                    canvas._scene_backend,
                    mvp,
                    canvas.z_scale,
                    w,
                    h,
                    rect,
                    include_props=bool(canvas.show_props),
                    max_z=canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None,
                    return_refs=True,
                )
                if additive:
                    existing_refs = list(getattr(canvas, "_selected_vmf_refs", ())) or [
                        VmfSelectionRef("entity", oid)
                        for oid in getattr(canvas, "_selected_scene_object_ids", ())
                    ]
                    seen = set(existing_refs)
                    for ref in hits:
                        if ref not in seen:
                            existing_refs.append(ref)
                            seen.add(ref)
                    hits = tuple(existing_refs)
                bridge.vmf_objects_selected.emit(hits)
            elif viewport_cls is not None and isinstance(parent, viewport_cls):
                hits_proc = project_procedural_objects_in_screen_rect_3d(canvas, parent, rect)
                merged_proc = list(parent._multi_selection) if additive else []
                for s in hits_proc:
                    if s not in merged_proc:
                        merged_proc.append(s)
                parent._multi_selection = merged_proc
                parent._set_selection_3d(merged_proc[0] if merged_proc else None, preserve_multi=bool(merged_proc))
        elif not additive:
            if is_vmf:
                bridge.vmf_ref_selected.emit(None, None)
            elif viewport_cls is not None and isinstance(parent, viewport_cls):
                parent._set_selection_3d(None)
        canvas.update()
        return True

    if event.button() == Qt.MouseButton.LeftButton and (
        bridge.shift_clone_vmf_ref is not None or bridge.shift_clone_proc_sel is not None
    ):
        vmf_ref = bridge.shift_clone_vmf_ref
        proc_sel = bridge.shift_clone_proc_sel
        engaged = bridge.shift_clone_engaged
        last_xyz = bridge.shift_clone_last_xyz
        bridge.shift_clone_press_pos = None
        bridge.shift_clone_engaged = False
        bridge.shift_clone_vmf_ref = None
        bridge.shift_clone_proc_sel = None
        bridge.shift_clone_last_xyz = None
        canvas._last_pos = None
        if vmf_ref is not None:
            if engaged and last_xyz is not None:
                bridge.vmf_ref_cloned.emit(vmf_ref.kind, vmf_ref.item_id, last_xyz[0], last_xyz[1], last_xyz[2])
            elif vmf_ref.kind == "entity":
                canvas.vmf_object_toggled.emit(vmf_ref.item_id)
            else:
                bridge.vmf_ref_selected.emit(vmf_ref.kind, vmf_ref.item_id)
        elif proc_sel is not None and viewport_cls is not None:
            parent = canvas.parentWidget()
            if isinstance(parent, viewport_cls):
                if engaged and last_xyz is not None:
                    dest_2d = Point2D(last_xyz[0], last_xyz[1])
                    if proc_sel in parent._multi_selection and len(parent._multi_selection) > 1:
                        cloned_many = clone_procedural_selections_to(
                            parent.controller,
                            tuple(parent._multi_selection),
                            proc_sel,
                            dest_2d,
                            symmetry_mode=parent.symmetry_mode,
                        )
                    else:
                        one = clone_procedural_selection_to(
                            parent.controller,
                            proc_sel,
                            dest_2d,
                            symmetry_mode=parent.symmetry_mode,
                        )
                        cloned_many = (one,) if one is not None else ()
                    if cloned_many:
                        parent._multi_selection = list(cloned_many)
                        parent._set_selection_3d(cloned_many[0], preserve_multi=len(cloned_many) > 1)
                        if any(
                            c.kind
                            not in (
                                SelectionKind.PROP,
                                SelectionKind.PROP_ZONE,
                                SelectionKind.MAP_ZONE,
                                SelectionKind.STRUCTURE,
                                SelectionKind.MPREFAB,
                            )
                            for c in cloned_many
                        ):
                            parent.layout_edited.emit()
                        parent._emit_status("Cloned object(s) in 3D via Shift+Drag. Ctrl+Z undoes.")
                else:
                    if proc_sel in parent._multi_selection:
                        parent._multi_selection.remove(proc_sel)
                        parent._set_selection_3d(
                            parent._multi_selection[-1] if parent._multi_selection else None, preserve_multi=True
                        )
                    else:
                        if parent.selection is not None and parent.selection not in parent._multi_selection:
                            parent._multi_selection.append(parent.selection)
                        parent._multi_selection.append(proc_sel)
                        parent._set_selection_3d(proc_sel, preserve_multi=True)
        canvas.update()
        return True

    if event.button() == Qt.MouseButton.LeftButton and bridge.drag_vmf_ref is not None:
        ref = bridge.drag_vmf_ref
        engaged = bridge.drag_vmf_engaged
        last_xyz = bridge.drag_vmf_last_xyz
        bridge.drag_vmf_ref = None
        bridge.drag_vmf_press_pos = None
        bridge.drag_vmf_engaged = False
        bridge.drag_vmf_last_xyz = None
        canvas._last_pos = None
        if engaged and last_xyz is not None:
            bridge.vmf_ref_moved.emit(ref.kind, ref.item_id, last_xyz[0], last_xyz[1], last_xyz[2], True)
        return True

    if event.button() == Qt.MouseButton.RightButton and canvas._right_click_tracker.active:
        short_rc = canvas._right_click_tracker.finish(event.position().x(), event.position().y())
        canvas._drag_mode = None
        canvas._last_pos = None
        if short_rc and not canvas._playtest_active and viewport_cls is not None:
            handle_canvas_short_right_click_3d(canvas, event, viewport_cls)
        return True
    if event.button() == Qt.MouseButton.LeftButton and canvas._alt_erase_tracker.active:
        short_alt = canvas._alt_erase_tracker.finish(event.position().x(), event.position().y())
        canvas._drag_mode = None
        canvas._last_pos = None
        if short_alt and viewport_cls is not None:
            handle_canvas_alt_quick_erase_3d(canvas, event.position(), viewport_cls)
        return True
    if event.button() == Qt.MouseButton.LeftButton and canvas._vmf_block_box_start_xyz is not None:
        p0 = canvas._vmf_block_box_start_xyz
        p1 = canvas._vmf_block_box_curr_xyz or p0
        canvas._vmf_block_box_start_xyz = None
        canvas._vmf_block_box_curr_xyz = None
        canvas._last_pos = None
        _wmode, wrad, full_h = canvas._vmf_walkability_params()
        if abs(p1[0] - p0[0]) < 16.0 and abs(p1[1] - p0[1]) < 16.0:
            x0, y0, x1, y1 = p0[0] - wrad, p0[1] - wrad, p0[0] + wrad, p0[1] + wrad
        else:
            x0, y0, x1, y1 = p0[0], p0[1], p1[0], p1[1]
        canvas._update_vmf_brush_overlay()
        canvas.vmf_block_zone_box_requested.emit(
            float(x0), float(y0), float(x1), float(y1), float(p0[2]), bool(full_h)
        )
        return True
    if event.button() == Qt.MouseButton.LeftButton and canvas._vmf_sculpt.reset():
        canvas._last_pos = None
        canvas.vmf_sculpt_committed.emit()
        return True
    if event.button() == Qt.MouseButton.LeftButton and canvas._vmf_drag_object_id is not None:
        oid = canvas._vmf_drag_object_id
        last_xyz = canvas._vmf_drag_last_xyz
        last_ang = getattr(canvas, "_vmf_drag_last_angles", None)
        canvas._vmf_drag_object_id = None
        canvas._vmf_drag_last_xyz = None
        canvas._vmf_drag_last_angles = None
        canvas._last_pos = None
        ghost = getattr(canvas, "_collision_ghost_3d", None)
        if ghost is not None:
            ghost.clear()
        if last_xyz is not None:
            if last_ang is not None:
                canvas._vmf_drag_sync_light_pitch = True
                try:
                    canvas.vmf_entity_transform_preview.emit(oid, last_xyz, last_ang, True)
                finally:
                    canvas._vmf_drag_sync_light_pitch = False
            else:
                canvas.vmf_object_moved.emit(oid, last_xyz[0], last_xyz[1], last_xyz[2], True)
        return True
    return False


def apply_vmf_preview_package_3d(canvas: Any, preview_package: Any) -> None:
    """Bind or clear textured VMF preview material batches & prop groups on *canvas*."""

    be = canvas._scene_backend
    if be is None:
        return
    if preview_package is not None:
        canvas._vmf_has_textured_base = True
        canvas._pending_vmf_batches = preview_package.material_batches
        canvas._pending_vmf_batches_dirty = True
        canvas._prop_instances_by_model = canvas._prop_instance_cache.sync_slot(
            "props", preview_package.prop_groups
        )
        canvas._pending_colored["scene_mesh"] = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        canvas._pending_colored["scene_props"] = canvas._scene_objects_to_colored(preview_package.fallback_objects)
    else:
        canvas._pending_colored["scene_mesh"] = canvas._triangle_mesh_to_colored(be.surface.triangle_mesh)
        canvas._pending_colored["scene_props"] = canvas._scene_props_to_colored(be)
    canvas._mark_dirty_and_update()


def apply_vmf_skybox_cubemap_3d(canvas: Any, skybox: Any) -> None:
    """Bind a newly loaded VMF skybox cubemap onto *canvas*."""

    canvas._pending_sky_cubemap = skybox
    canvas._pending_sky_dirty = True
    canvas._loaded_sky_key = ("vmf", skybox.skyname if skybox is not None else None)
    canvas._mark_dirty_and_update()


def reset_canvas_input_state_3d(canvas: Any, viewport_cls: type | None = None) -> None:
    """Deterministically reset 3D fly keys, drag modes, gesture trackers, marquee, and clone states."""

    keys_down = getattr(canvas, "_keys_down", None)
    if keys_down is not None:
        keys_down.clear()
    fly_timer = getattr(canvas, "_fly_timer", None)
    if fly_timer is not None and hasattr(fly_timer, "stop"):
        fly_timer.stop()
    canvas._drag_mode = None
    canvas._last_pos = None
    if hasattr(canvas, "_claiming_left_drag"):
        canvas._claiming_left_drag = False
    if hasattr(canvas, "_empty_select_click"):
        canvas._empty_select_click = False
    for attr in ("_right_click_tracker", "_alt_erase_tracker"):
        tracker = getattr(canvas, attr, None)
        if tracker is not None and hasattr(tracker, "cancel"):
            tracker.cancel()
    cancel_vmf_canvas_drag_3d(canvas)
    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if parent is not None and (viewport_cls is None or isinstance(parent, viewport_cls)):
        playtest = getattr(parent, "_playtest", None)
        if playtest is not None and hasattr(playtest, "clear_keys"):
            playtest.clear_keys()
        pad_gizmo = getattr(parent, "_pad_gizmo_3d", None)
        if pad_gizmo is not None and hasattr(pad_gizmo, "cancel"):
            pad_gizmo.cancel()
        for attr in ("_drag_selection", "_drag_start_world", "_drag_origin_world", "_drag_current_world"):
            if hasattr(parent, attr):
                setattr(parent, attr, None)


def handle_canvas_wheel_3d(canvas: Any, event: Any, viewport_cls: type) -> None:
    """Handle 3D mouse wheel: Right-Button + Wheel scales fly speed (0.1x–4.0x) without moving eye()."""

    steps = event.angleDelta().y() / 120.0
    if steps == 0:
        return
    parent = canvas.parentWidget()
    if canvas._playtest_active:
        if isinstance(parent, viewport_cls):
            parent._handle_playtest_wheel(steps)
        return
    right_held = (
        canvas._drag_mode == "look"
        or bool(event.buttons() & Qt.MouseButton.RightButton)
    )
    if right_held:
        tracker = getattr(canvas, "_right_click_tracker", None)
        if tracker is not None and hasattr(tracker, "suppress"):
            tracker.suppress()
        mult = canvas.camera.adjust_fly_speed_multiplier(steps)
        speed = canvas.camera.fly_speed_hu_per_sec()
        if isinstance(parent, viewport_cls):
            parent._show_hint_text(f"Fly speed: {mult:.2g}× ({speed:.0f} HU/s)")
        event.accept()
        return
    canvas.camera.zoom(steps)
    canvas.camera_changed.emit()
    canvas.update()


def handle_canvas_short_right_click_3d(canvas: Any, event: Any, viewport_cls: type) -> None:
    """Resolve hit object or ground point for a short (< 4 px) 3D right-click and emit context menu."""

    pos = event.position()
    global_pos = event.globalPosition().toPoint() if hasattr(event, "globalPosition") else canvas.mapToGlobal(pos.toPoint())
    parent = canvas.parentWidget()
    reset_canvas_input_state_3d(canvas, viewport_cls)
    is_vmf = (
        canvas._scene_backend is not None
        and not canvas._scene_backend.capabilities.supports_procedural_generation
    )
    if is_vmf:
        oid = canvas._pick_vmf_object(pos)
        if oid is not None:
            if oid not in getattr(canvas, "_selected_scene_object_ids", ()):
                canvas.vmf_object_selected.emit(oid)
        else:
            ref = pick_vmf_non_entity_3d(canvas, pos)
            if ref is not None:
                canvas._selection_3d.vmf_ref_selected.emit(ref.kind, ref.item_id)
        world_xyz = canvas._pick_vmf_surface(pos)
        canvas.context_menu_requested.emit(global_pos, world_xyz)
        return

    sel, world_xyz = _pick_procedural_selection_at_3d(canvas, pos)
    if isinstance(parent, viewport_cls):
        if sel is not None:
            existing = parent._multi_selection or ([parent.selection] if parent.selection is not None else [])
            if sel not in existing:
                parent._set_selection_3d(sel)
        else:
            parent._set_selection_3d(None)
    canvas.context_menu_requested.emit(global_pos, world_xyz)


def handle_canvas_alt_quick_erase_3d(canvas: Any, pos: QPointF, viewport_cls: type) -> bool:
    """Erase hit Prop/Mprefab/Zone/Route/Structure/Entity on a clean (< 4 px) Alt+Left-Click."""

    tool = canvas._edit_tool
    route_tools = (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.CURVE_ROUTE)
    if tool not in (EditorTool.SELECT, EditorTool.PROP, EditorTool.WALKABILITY_ZONE, EditorTool.STRUCTURE, *route_tools):
        return False
    parent = canvas.parentWidget()
    is_vmf = (
        canvas._scene_backend is not None
        and not canvas._scene_backend.capabilities.supports_procedural_generation
    )
    if is_vmf:
        be = canvas._scene_backend
        ov = getattr(be, "overlay", None)
        cut_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None
        qh = getattr(be, "quick_hide_state", None)
        if tool is EditorTool.SELECT:
            oid = canvas._pick_vmf_object(pos)
            if oid is not None:
                canvas.vmf_object_delete_requested.emit(oid)
                return True
            ref = pick_vmf_non_entity_3d(canvas, pos)
            if ref is not None:
                canvas._selection_3d.vmf_ref_delete_requested.emit(ref.kind, ref.item_id)
                return True
            return False
        if tool is EditorTool.PROP:
            oid = canvas._pick_vmf_object(pos)
            if oid is not None:
                canvas.vmf_object_delete_requested.emit(oid)
                return True
            if ov is not None:
                ray = ray_world_from_canvas(canvas, pos)
                if ray is not None and ov.brush_group_ops:
                    mp_hit = hit_test_vmf_mprefab_ray_3d(
                        extract_vmf_mprefabs(ov), ray[0], ray[1], max_z=cut_z, quick_hide=qh
                    )
                    if mp_hit is not None:
                        canvas._selection_3d.vmf_ref_delete_requested.emit("mprefab", mp_hit[0].instance_id)
                        return True
                if ov.procedural_zones:
                    surf = canvas._pick_vmf_surface(pos)
                    if surf is not None and (cut_z is None or float(surf[2]) <= float(cut_z) + 1e-3):
                        pzs = [
                            z for z in ov.procedural_zones
                            if qh is None or not qh.is_ref_hidden(VmfSelectionRef("procedural_zone", z.zone_id))
                        ]
                        pz = hit_test_procedural_zone_2d(pzs, surf[0], surf[1])
                        if pz is not None:
                            canvas._selection_3d.vmf_ref_delete_requested.emit("procedural_zone", pz.zone_id)
                            return True
            return False
        if tool is EditorTool.WALKABILITY_ZONE:
            if ov is not None and ov.helper_volumes:
                ray = ray_world_from_canvas(canvas, pos)
                if ray is not None:
                    vol_hit = hit_test_block_volume_ray_3d(
                        ov.block_volumes(), ray[0], ray[1], max_z=cut_z, quick_hide=qh
                    )
                    if vol_hit is not None:
                        canvas._selection_3d.vmf_ref_delete_requested.emit("block_volume", vol_hit[0].volume_id)
                        return True
            return False
        if tool is EditorTool.STRUCTURE:
            ref = pick_vmf_structure_or_instance_3d(canvas, pos)
            if ref is not None:
                canvas._selection_3d.vmf_ref_delete_requested.emit(ref.kind, ref.item_id)
                return True
            return False
        if tool in route_tools:
            if ov is not None and ov.routes:
                surf = canvas._pick_vmf_surface(pos)
                if surf is not None and (cut_z is None or float(surf[2]) <= float(cut_z) + 1e-3):
                    rts = [
                        r for r in ov.routes
                        if qh is None or not qh.is_ref_hidden(VmfSelectionRef("overlay_route", r.route_id))
                    ]
                    rt = hit_test_overlay_route_2d(rts, surf[0], surf[1], tolerance_hu=96.0)
                    if rt is not None:
                        canvas._selection_3d.vmf_ref_delete_requested.emit("overlay_route", rt.route_id)
                        return True
            return False
        return False

    if not isinstance(parent, viewport_cls):
        return False
    hit, prop = canvas._pick_pointer(pos, pick_props=(tool is EditorTool.PROP))
    if tool is EditorTool.PROP:
        if prop is not None:
            sel = canvas._pointer_selection(Point2D(prop.x, prop.y), prop, None, None)
        elif hit is not None:
            sel = canvas._pointer_selection(hit[0], None, None, None)
            if sel is not None and sel.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE):
                sel = None
        else:
            sel = None
    elif tool is EditorTool.STRUCTURE:
        struct_id = canvas._pick_structure_3d(pos, hit)
        mp_sel = canvas._mprefab_3d.pick_canvas_3d(canvas, pos, hit) if struct_id is None else None
        if struct_id is not None:
            st = canvas._structures_by_id.get(struct_id)
            sel = canvas._pointer_selection(Point2D(st.x, st.y) if st is not None else None, None, struct_id, None)
        elif mp_sel is not None:
            sel = mp_sel
        else:
            sel = None
    elif tool is EditorTool.WALKABILITY_ZONE:
        sel = None
        if hit is not None:
            cand = parent._object_at_world(hit[0])
            if cand is not None and cand.kind is SelectionKind.MAP_ZONE:
                sel = cand
    else:
        sel = None

    if sel is not None and parent._delete_selection_with_confirmation_3d(sel):
        if parent.selection == sel:
            parent._set_selection_3d(None)
        return True
    return False


__all__ = [
    "RIGHT_CLICK_MAX_DRAG_PX",
    "VmfSelection3DBridge",
    "apply_vmf_preview_package_3d",
    "apply_vmf_skybox_cubemap_3d",
    "cancel_vmf_canvas_drag_3d",
    "cursor_world_xyz_3d",
    "draw_canvas_marquee_3d",
    "handle_canvas_alt_quick_erase_3d",
    "handle_canvas_shift_or_ctrl_press_3d",
    "handle_canvas_short_right_click_3d",
    "handle_canvas_wheel_3d",
    "handle_vmf_canvas_active_drag_move_3d",
    "handle_vmf_canvas_hover_move_3d",
    "handle_vmf_canvas_release_3d",
    "has_active_vmf_canvas_gesture_3d",
    "pick_vmf_non_entity_3d",
    "pick_vmf_object_3d",
    "pick_vmf_plane_z_3d",
    "pick_vmf_side_id_at_cursor_3d",
    "pick_vmf_structure_or_instance_3d",
    "pick_vmf_surface_3d",
    "pick_vmf_surface_hit_3d",
    "project_procedural_objects_in_screen_rect_3d",
    "reset_canvas_input_state_3d",
]
