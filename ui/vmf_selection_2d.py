"""Focused 2D VMF multi-selection rendering and box-select helpers (VMF 1c).

Extracted out of ``ui/map_editor.py`` to keep ``MapEditor`` strictly non-growing
while adding Shift-click multi-select, 2D marquee box-select, and multi-object
selection highlight rendering in VMF overlay mode. Strictly free of ``source.*``
and ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen

from core.layout import Point2D
from core.scene.interfaces import SceneObject
from core.scene.vmf_object_adapters import resolve_vmf_refs_in_world_box_2d
from core.scene.vmf_query import vmf_objects_in_world_box
from core.scene.vmf_selection import PICKABLE_VMF_ENTITY_KINDS, VmfSelectionRef

VMF_PICKABLE_KINDS_2D = PICKABLE_VMF_ENTITY_KINDS


def draw_vmf_selection_highlights_2d(
    painter: QPainter,
    transform,
    widget_width: float,
    *,
    primary_obj: SceneObject | None,
    selected_objs: Sequence[SceneObject],
    hover_obj: SceneObject | None,
    hover_is_delete: bool,
    dragging: bool,
    marquee_start=None,
    marquee_current=None,
) -> None:
    """Draw hover ring, marquee box, plus primary & secondary multi-selection highlights for VMF entities in 2D."""

    if marquee_start is not None and marquee_current is not None:
        rect = QRectF(
            QPointF(marquee_start.x, marquee_start.y),
            QPointF(marquee_current.x, marquee_current.y),
        ).normalized()
        painter.setBrush(QBrush(QColor(94, 199, 245, 36)))
        painter.setPen(QPen(QColor("#5ec7f5"), 1.5, Qt.PenStyle.DashLine))
        painter.drawRect(rect)

    selected_ids = {o.object_id for o in selected_objs}
    if primary_obj is not None:
        selected_ids.add(primary_obj.object_id)

    if hover_obj is not None and hover_obj.object_id not in selected_ids and not dragging:
        hpt = transform.world_to_screen(Point2D(hover_obj.origin[0], hover_obj.origin[1]))
        ring_col = QColor("#ff5c5c") if hover_is_delete else QColor("#6cebd6")
        painter.setBrush(QBrush(QColor(ring_col.red(), ring_col.green(), ring_col.blue(), 42)))
        painter.setPen(QPen(ring_col, 2.2))
        painter.drawEllipse(QPointF(hpt.x, hpt.y), 14.0, 14.0)

    # Secondary selected items (cyan-gold ring)
    primary_id = primary_obj.object_id if primary_obj is not None else None
    for obj in selected_objs:
        if obj.object_id == primary_id:
            continue
        spt = transform.world_to_screen(Point2D(obj.origin[0], obj.origin[1]))
        painter.setPen(QPen(QColor("#7dd3fc"), 2.1))
        painter.setBrush(QBrush(QColor(125, 211, 252, 64)))
        painter.drawEllipse(QPointF(spt.x, spt.y), 10.0, 10.0)

    # Primary selected item (gold ring, yaw vector, and label badge)
    if primary_obj is not None:
        spt = transform.world_to_screen(Point2D(primary_obj.origin[0], primary_obj.origin[1]))
        painter.setPen(QPen(QColor("#ffe84a"), 2.4))
        painter.setBrush(QBrush(QColor(255, 232, 74, 70)))
        painter.drawEllipse(QPointF(spt.x, spt.y), 11.5, 11.5)
        yaw_rad = math.radians(float(primary_obj.angles[1]))
        ex = spt.x + math.cos(yaw_rad) * 20.0
        ey = spt.y - math.sin(yaw_rad) * 20.0
        painter.setPen(QPen(QColor("#38f0ff"), 2.2))
        painter.drawLine(QPointF(spt.x, spt.y), QPointF(ex, ey))
        extra = f" (+{len(selected_ids) - 1})" if len(selected_ids) > 1 else ""
        lbl = f"{primary_obj.label or primary_obj.classname}{extra}"
        painter.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
        metrics = painter.fontMetrics()
        lw = metrics.horizontalAdvance(lbl) + 12.0
        lx = spt.x + 14.0
        if lx + lw > widget_width - 8.0:
            lx = max(8.0, spt.x - lw - 14.0)
        lbox = QRectF(lx, spt.y - 11.0, lw, 20.0)
        painter.setBrush(QColor(17, 23, 28, 224))
        painter.setPen(QPen(QColor("#ffe84a"), 1.0))
        painter.drawRoundedRect(lbox, 5.0, 5.0)
        painter.setPen(QColor("#fff8c4"))
        painter.drawText(lbox, Qt.AlignmentFlag.AlignCenter, lbl)


def resolve_vmf_marquee_selection(
    backend,
    transform,
    start_screen,
    end_screen,
    *,
    include_props: bool,
    existing_ids: Sequence[str] = (),
    existing_refs: Sequence[VmfSelectionRef] = (),
    additive: bool = False,
    max_z: float | None = None,
    return_refs: bool = False,
    hide_clip_volumes: bool = False,
) -> tuple:
    """Resolve visible VMF entity IDs (or all 7 ``VmfSelectionRef`` types when ``return_refs=True``) inside a 2D marquee."""

    w0 = transform.screen_to_world(start_screen)
    w1 = transform.screen_to_world(end_screen)
    if return_refs:
        hits_refs = resolve_vmf_refs_in_world_box_2d(
            backend, w0.x, w0.y, w1.x, w1.y, include_props=include_props, max_z=max_z, hide_clip_volumes=hide_clip_volumes
        )
        if not additive:
            return hits_refs
        merged_refs: list[VmfSelectionRef] = list(existing_refs) or [
            VmfSelectionRef("entity", oid) for oid in existing_ids
        ]
        seen_refs = set(merged_refs)
        for ref in hits_refs:
            if ref not in seen_refs:
                merged_refs.append(ref)
                seen_refs.add(ref)
        return tuple(merged_refs)

    hits = vmf_objects_in_world_box(
        backend, w0.x, w0.y, w1.x, w1.y, include_props=include_props, max_z=max_z
    )
    if not additive:
        return hits
    merged: list[str] = list(existing_ids)
    seen = set(merged)
    for oid in hits:
        if oid not in seen:
            merged.append(oid)
            seen.add(oid)
    return tuple(merged)


def pick_vmf_object_2d(
    backend,
    transform,
    screen,
    *,
    show_props: bool,
    prop_kinds: frozenset[str],
    screen_point_cls,
    max_z: float | None = None,
) -> str | None:
    """Pick the nearest editable VMF object under *screen* in 2D."""

    if backend is None:
        return None
    world = transform.screen_to_world(screen)
    world_p2 = transform.screen_to_world(screen_point_cls(screen.x + 14.0, screen.y))
    radius_hu = max(64.0, abs(world_p2.x - world.x) * 1.4)
    best_id: str | None = None
    best_px = 14.0
    cut_z = float(max_z) if max_z is not None else None
    hidden_vg = backend.visgroup_hidden_object_ids() if hasattr(backend, "visgroup_hidden_object_ids") else frozenset()
    for obj in backend.objects.query_radius(world.x, world.y, radius_hu):
        if obj.locked or obj.origin_layer == "procedural_zone" or obj.object_id in hidden_vg:
            continue
        if cut_z is not None and float(obj.origin[2]) > cut_z:
            continue
        if not show_props and obj.kind in prop_kinds:
            continue
        if obj.kind not in VMF_PICKABLE_KINDS_2D:
            continue
        sc = transform.world_to_screen(Point2D(obj.origin[0], obj.origin[1]))
        d = math.hypot(sc.x - screen.x, sc.y - screen.y)
        if d <= best_px:
            best_px = d
            best_id = obj.object_id
    return best_id


def handle_vmf_select_press_2d(editor, screen, *, shift: bool) -> None:
    """Handle Left-Press in 2D VMF SELECT mode (single click, Shift-toggle, or marquee start)."""

    oid = editor._pick_vmf_object_2d(screen)
    if oid is not None:
        if shift:
            editor.vmf_object_toggled.emit(oid)
        else:
            editor._vmf_selected_object_id = oid
            editor._vmf_selected_object_ids = (oid,)
            editor._vmf_drag_object_id = oid
            editor._vmf_drag_last_xy = None
            editor.vmf_object_selected.emit(oid)
        editor.update()
        return
    editor._marquee_start_screen = screen
    editor._marquee_current_screen = screen
    editor._vmf_marquee_additive = shift
    editor.update()


def finish_vmf_marquee_2d(editor, start_sc, end_sc, *, additive: bool) -> None:
    """Commit a 2D VMF marquee box-select drag across all 7 object types or empty-space deselect click."""

    if math.hypot(end_sc.x - start_sc.x, end_sc.y - start_sc.y) >= 6.0:
        hits = resolve_vmf_marquee_selection(
            editor._scene_backend,
            editor.transform,
            start_sc,
            end_sc,
            include_props=bool(editor.overlay_flags.props),
            existing_ids=editor._vmf_selected_object_ids,
            existing_refs=getattr(editor, "_vmf_selected_refs", ()),
            additive=additive,
            max_z=editor.effective_cutaway_z() if hasattr(editor, "effective_cutaway_z") else None,
            return_refs=True,
            hide_clip_volumes=bool(editor.overlay_flags.hide_clip_volumes),
        )
        editor.vmf_objects_selected.emit(hits)
    elif not additive:
        editor.vmf_object_selected.emit(None)
    editor.update()


def try_alt_quick_erase_vmf_2d(editor, screen, world) -> bool:
    """Alt+Left-Click quick eraser in 2D VMF across Prop/.mprefab/Zone/Route/Structure/Select tools."""
    from core.mprefab import extract_vmf_mprefabs
    from core.scene import (
        extract_vmf_instances,
        extract_vmf_structures,
        hit_test_block_volume_2d,
        hit_test_block_volume_vertex_2d,
        hit_test_overlay_route_2d,
        hit_test_overlay_route_waypoint_2d,
        hit_test_procedural_zone_2d,
        hit_test_vmf_instance_2d,
        hit_test_vmf_mprefab_2d,
        hit_test_vmf_non_entity_2d,
        hit_test_vmf_structure_2d,
    )
    from .tools import EditorTool

    backend = editor._scene_backend
    ov = getattr(backend, "overlay", None) if backend is not None else None
    cut_z = editor.effective_cutaway_z() if hasattr(editor, "effective_cutaway_z") else None
    qh = getattr(backend, "quick_hide_state", None) if backend is not None else None
    wx, wy = float(world.x), float(world.y)
    tool = editor.current_tool
    route_tools = (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.CURVE_ROUTE)

    if tool is EditorTool.SELECT:
        if ov is not None:
            hit_r = editor._vmf_edit_2d._world_radius_for_px(editor)
            sel_zid = editor._vmf_edit_2d.selected_zone_id
            if sel_zid:
                vol = next((v for v in ov.block_volumes() if v.volume_id == sel_zid), None)
                if vol is not None and hit_test_block_volume_vertex_2d(vol, wx, wy, radius_hu=hit_r) is not None:
                    return False
            sel_rid = editor._vmf_edit_2d.selected_route_id
            if sel_rid:
                rt = next((r for r in ov.routes if r.route_id == sel_rid), None)
                if rt is not None and hit_test_overlay_route_waypoint_2d(rt, wx, wy, radius_hu=hit_r) is not None:
                    return False
        oid = editor._pick_vmf_object_2d(screen)
        if oid is not None:
            editor.vmf_object_delete_requested.emit(oid)
            return True
        if ov is not None:
            ref = hit_test_vmf_non_entity_2d(
                ov,
                wx,
                wy,
                max_z=cut_z,
                quick_hide=qh,
                surface=backend.surface,
                hide_clip_volumes=bool(editor.overlay_flags.hide_clip_volumes),
            )
            if ref is not None:
                editor.vmf_ref_delete_requested.emit(ref.kind, ref.item_id)
                return True
        return False

    if tool is EditorTool.PROP:
        oid = editor._pick_vmf_object_2d(screen)
        if oid is not None:
            editor.vmf_object_delete_requested.emit(oid)
            return True
        if ov is not None:
            mps = [
                m for m in extract_vmf_mprefabs(ov)
                if (qh is None or not qh.is_ref_hidden(VmfSelectionRef("mprefab", m.instance_id)))
                and (cut_z is None or min(float(m.origin[2]), float(m.origin[2]) + float(m.bounds_min_hu[2])) <= cut_z)
            ]
            mp = hit_test_vmf_mprefab_2d(mps, wx, wy)
            if mp is not None:
                editor.vmf_ref_delete_requested.emit("mprefab", mp.instance_id)
                return True
            pzs = [
                z for z in ov.procedural_zones
                if qh is None or not qh.is_ref_hidden(VmfSelectionRef("procedural_zone", z.zone_id))
            ]
            pz = hit_test_procedural_zone_2d(pzs, wx, wy)
            if pz is not None:
                if cut_z is None:
                    editor.vmf_ref_delete_requested.emit("procedural_zone", pz.zone_id)
                    return True
                hit = backend.surface.sample_ground(wx, wy)
                if hit is None or float(hit.z) <= cut_z:
                    editor.vmf_ref_delete_requested.emit("procedural_zone", pz.zone_id)
                    return True
        return False

    if tool is EditorTool.WALKABILITY_ZONE:
        if ov is not None:
            vols = [
                v for v in ov.block_volumes()
                if (qh is None or not qh.is_ref_hidden(VmfSelectionRef("block_volume", v.volume_id)))
                and (cut_z is None or float(v.bounds_min[2]) <= cut_z)
            ]
            vol = hit_test_block_volume_2d(vols, wx, wy, margin_hu=0.0)
            if vol is not None:
                editor.vmf_ref_delete_requested.emit("block_volume", vol.volume_id)
                return True
        return False

    if tool is EditorTool.STRUCTURE:
        if ov is not None:
            structs = [
                s for s in extract_vmf_structures(ov)
                if (qh is None or not qh.is_ref_hidden(VmfSelectionRef("structure", s.structure_id)))
                and (cut_z is None or float(s.origin[2]) + float(s.z_offset_hu) <= cut_z)
            ]
            st = hit_test_vmf_structure_2d(structs, wx, wy)
            if st is not None:
                editor.vmf_ref_delete_requested.emit("structure", st.structure_id)
                return True
            insts = [
                i for i in extract_vmf_instances(ov)
                if (qh is None or not qh.is_ref_hidden(VmfSelectionRef("instance", i.instance_id)))
                and (cut_z is None or float(i.origin[2]) <= cut_z)
            ]
            inst = hit_test_vmf_instance_2d(insts, wx, wy)
            if inst is not None:
                editor.vmf_ref_delete_requested.emit("instance", inst.instance_id)
                return True
            mps = [
                m for m in extract_vmf_mprefabs(ov)
                if (qh is None or not qh.is_ref_hidden(VmfSelectionRef("mprefab", m.instance_id)))
                and (cut_z is None or min(float(m.origin[2]), float(m.origin[2]) + float(m.bounds_min_hu[2])) <= cut_z)
            ]
            mp = hit_test_vmf_mprefab_2d(mps, wx, wy)
            if mp is not None:
                editor.vmf_ref_delete_requested.emit("mprefab", mp.instance_id)
                return True
        return False

    if tool in route_tools and ov is not None and ov.routes:
        hit_r = max(96.0, editor._vmf_edit_2d._world_radius_for_px(editor))
        rts = [
            r for r in ov.routes
            if qh is None or not qh.is_ref_hidden(VmfSelectionRef("overlay_route", r.route_id))
        ]
        rt = hit_test_overlay_route_2d(rts, wx, wy, tolerance_hu=hit_r)
        if rt is not None:
            if cut_z is None:
                editor.vmf_ref_delete_requested.emit("overlay_route", rt.route_id)
                return True
            hit = backend.surface.sample_ground(wx, wy)
            if hit is None or float(hit.z) <= cut_z:
                editor.vmf_ref_delete_requested.emit("overlay_route", rt.route_id)
                return True
        return False

    return False


__all__ = [
    "VMF_PICKABLE_KINDS_2D",
    "draw_vmf_selection_highlights_2d",
    "finish_vmf_marquee_2d",
    "handle_vmf_select_press_2d",
    "pick_vmf_object_2d",
    "resolve_vmf_marquee_selection",
    "try_alt_quick_erase_vmf_2d",
]
