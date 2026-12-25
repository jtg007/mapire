"""3D VMF/procedural short-right-click context menu & Alt+Click quick-erase helpers.

Behavior-neutral structural extraction from ``ui/vmf_viewport_3d_controller.py``
keeping both modules well below their 1,000-line ratchets with zero ``source.*``
or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF

from core import Point2D
from core.mprefab import extract_vmf_mprefabs
from core.scene import (
    VmfSelectionRef,
    hit_test_block_volume_ray_3d,
    hit_test_overlay_route_2d,
    hit_test_procedural_zone_2d,
    hit_test_vmf_mprefab_ray_3d,
)

from .tools import EditorTool, SelectionKind
from .vmf_picking_3d import (
    _pick_procedural_selection_at_3d,
    pick_vmf_non_entity_3d,
    pick_vmf_structure_or_instance_3d,
    ray_world_from_canvas,
)


def handle_canvas_short_right_click_3d(
    canvas: Any,
    event: Any,
    viewport_cls: type,
    *,
    reset_input_state_fn: Any,
) -> None:
    """Resolve hit object or ground point for a short (< 4 px) 3D right-click and emit context menu."""

    pos = event.position()
    global_pos = (
        event.globalPosition().toPoint()
        if hasattr(event, "globalPosition")
        else canvas.mapToGlobal(pos.toPoint())
    )
    parent = canvas.parentWidget()
    reset_input_state_fn(canvas, viewport_cls)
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
                if ray is not None and ov.prefab_instances:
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
                            z
                            for z in ov.procedural_zones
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
                        r
                        for r in ov.routes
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
    "handle_canvas_alt_quick_erase_3d",
    "handle_canvas_short_right_click_3d",
]
