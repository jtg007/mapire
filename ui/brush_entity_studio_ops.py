"""Stateless Qt Studio coordinator for Multi-Solid Brush Entities & Base-VMF Brush Thawing (Etappe 3C.3).

Handles ``Ctrl+T`` (Tie to Entity, incl. Hammer-veteran shortcut on a targeted base VMF
``worldspawn`` solid -> atomic thaw + tie to ``func_detail``), ``Ctrl+Shift+W`` (Move to World),
*Edit World Brush (Thaw)* with Areaportal/Skybox sealer confirmation dialog, *Reset Thawed
Brush to Original VMF*, FGD property/class/origin updates, and 3D hovered base-solid tracking.

Zero ``source.*``, ``srctools``, or ``tools.*`` imports. Zero main-thread disk I/O.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QMessageBox

from core.brush_entities import (
    BrushEntityError,
    BrushEntityRecord,
    DEFAULT_TIE_BRUSH_CLASSNAME,
    brush_entity_to_virtual_scene_object,
    move_brushes_to_world,
    tie_brushes_to_entity,
    update_brush_entity,
)
from core.convex_brush_commands import (
    MoveBrushesToWorld,
    TieBrushesToEntity,
    UpdateBrushEntity,
)
from core.scene.interfaces import SurfaceHit
from core.scene.vmf_selection import VmfSelectionRef
from core.scene.vmf_world_brush_thaw import (
    BaseVmfSolidSnapshot,
    WorldBrushThawError,
    check_base_solid_thaw_protection,
    reset_thawed_solid_to_base,
    resolve_base_solid_at_point,
    resolve_base_solid_by_raycast,
    resolve_base_solid_for_side_id,
    thaw_base_vmf_solid,
)

from .tools import Selection, SelectionKind


def selected_brush_ids_for_window(window: Any) -> tuple[str, ...]:
    """Return currently selected ``ConvexBrush`` IDs in either VMF or Procedural Studio mode."""
    if window.session.is_vmf_overlay_mode:
        refs = window.workspace.vmf_editing.selection.active_selection_refs()
        return tuple(r.item_id for r in refs if r.kind == "convex_brush")
    vp = getattr(window, "_viewport_3d", None)
    if vp is not None and window.map_stack.currentWidget() is vp:
        sels = vp._active_selections_3d()
    else:
        ed = window.map_editor
        sels = list(ed._multi_selection) or ([ed.selection] if ed.selection is not None else [])
    return tuple(s.object_id for s in sels if s.kind is SelectionKind.CONVEX_BRUSH)


def selected_brush_entity_for_window(window: Any) -> BrushEntityRecord | None:
    """Return the single :class:`BrushEntityRecord` owning the currently selected brush(es), if unique."""
    bids = set(selected_brush_ids_for_window(window))
    if not bids:
        return None
    if window.session.is_vmf_overlay_mode:
        be = window.scene_controller.vmf_backend
        if be is None:
            return None
        brushes = be.overlay.convex_brushes
        ents = be.overlay.brush_entities
    else:
        st = window.project_controller.state
        brushes = st.convex_brushes
        ents = st.brush_entities
    ent_ids = {b.brush_entity_id for b in brushes if b.brush_id in bids and b.brush_entity_id}
    if len(ent_ids) != 1:
        return None
    eid = next(iter(ent_ids))
    return next((e for e in ents if e.brush_entity_id == eid), None)


def targeted_base_solid_for_window(
    window: Any,
    *,
    world_pos: tuple[float, float, float] | None = None,
) -> BaseVmfSolidSnapshot | None:
    """Resolve hovered, right-clicked, or crosshair-targeted un-thawed base VMF solid."""
    if not window.session.is_vmf_overlay_mode:
        return None
    be = window.scene_controller.vmf_backend
    if be is None:
        return None
    replaced = frozenset(be.overlay.replaced_world_solid_ids)

    vp = getattr(window, "_viewport_3d", None)
    if world_pos is not None:
        snap = resolve_base_solid_at_point(be, world_pos, tolerance_hu=12.0)
        if snap is not None and snap.solid_id not in replaced:
            return snap

    if vp is not None:
        hovered_id = getattr(vp.canvas, "_hovered_base_solid_id", None)
        if hovered_id is not None and int(hovered_id) not in replaced:
            snap = be.base_solid_by_id(int(hovered_id))
            if snap is not None and not snap.has_displacement:
                return snap
        # Fallback: crosshair raycast from 3D camera
        cam = vp.camera
        zs = max(0.05, float(getattr(vp.canvas, "z_scale", 1.0)))
        eye = cam.eye()
        tgt = cam.target
        ro = (float(eye[0]), float(eye[1]), float(eye[2]) / zs)
        rd = (float(tgt[0]) - ro[0], float(tgt[1]) - ro[1], float(tgt[2]) / zs - ro[2])
        hit_pair = resolve_base_solid_by_raycast(be, ro, rd)
        if hit_pair is not None and hit_pair[0].solid_id not in replaced:
            return hit_pair[0]
    return None


def update_hovered_base_solid_3d(canvas: Any, pos: QPointF | None) -> None:
    """Lightweight O(log N) BVH hover lookup for base-VMF solid highlight & sealer HUD in Brush tool."""
    prev_id = getattr(canvas, "_hovered_base_solid_id", None)
    if pos is None:
        if prev_id is not None:
            canvas._hovered_base_solid_id = None
            canvas._hovered_base_solid_sealer = None
            canvas.update()
        return
    be = getattr(canvas, "_scene_backend", None)
    if be is None or be.capabilities.supports_procedural_generation:
        canvas._hovered_base_solid_id = None
        canvas._hovered_base_solid_sealer = None
        return
    hit = canvas._pick_vmf_surface_hit(pos) if hasattr(canvas, "_pick_vmf_surface_hit") else None
    side_id = SurfaceHit.resolve_valid_side_id(hit)
    snap = resolve_base_solid_for_side_id(be, side_id) if side_id is not None else None
    if snap is not None and (snap.has_displacement or snap.solid_id in be.overlay.replaced_world_solid_ids):
        snap = None
    new_id = snap.solid_id if snap is not None else None
    new_sealer: str | None = None
    if snap is not None:
        prot_code, _ = check_base_solid_thaw_protection(
            snap,
            base_inspection_volumes=be.base_data.inspection_volumes,
            base_solids=be.base_data.base_solids,
            overlay=be.overlay,
        )
        new_sealer = prot_code
    if new_id != prev_id or new_sealer != getattr(canvas, "_hovered_base_solid_sealer", None):
        canvas._hovered_base_solid_id = new_id
        canvas._hovered_base_solid_sealer = new_sealer
        canvas.update()


def _refresh_after_brush_entity_mutation(window: Any, *, select_brush_ids: Sequence[str] | None = None) -> None:
    if window.session.is_vmf_overlay_mode:
        if select_brush_ids is not None:
            refs = tuple(VmfSelectionRef("convex_brush", bid) for bid in select_brush_ids)
            window.workspace.vmf_editing.selection.select_refs(refs)
        window.scene_controller.notify_vmf_overlay_mutated()
        window._vmf_presenter.sync_views(refresh_panel=True)
        window._refresh()
    else:
        if select_brush_ids is not None:
            sels = [Selection.convex_brush(bid) for bid in select_brush_ids]
            primary = sels[0] if sels else None
            if hasattr(window.map_editor, "_set_selection"):
                window.map_editor._set_selection(primary)
            vp = getattr(window, "_viewport_3d", None)
            if vp is not None and hasattr(vp, "_set_selection_3d"):
                vp._set_selection_3d(primary)
        window._refresh()
    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        vp.canvas._brush_renderer.invalidate()
        vp.canvas.update()
    sync_brush_entity_inspector_for_window(window)


def sync_brush_entity_inspector_for_window(window: Any) -> None:
    """Sync the right-sidebar BrushEntityInspectorCard (VMF & Procedural) with current brush selection."""
    bids = selected_brush_ids_for_window(window)
    if window.session.is_vmf_overlay_mode:
        be = window.scene_controller.vmf_backend
        if be is None:
            return
        scene_tab = window.vmf_inspector_panel.scene_tab
        card = getattr(scene_tab, "brush_entity_card", None)
        if card is None:
            return
        by_id = {b.brush_id: b for b in be.overlay.convex_brushes}
        sel_brushes = tuple(by_id[bid] for bid in bids if bid in by_id)
        card.set_brush_selection(
            sel_brushes,
            all_brushes=be.overlay.convex_brushes,
            brush_entities=be.overlay.brush_entities,
            is_vmf_mode=True,
        )
        if sel_brushes and not window.scene_controller.selected_objects:
            scene_tab.set_context_mode("brush")
            scene_tab.set_scene_view_mode("inspector")
        elif not sel_brushes and scene_tab.context_mode == "brush":
            scene_tab.set_context_mode("empty")
        return

    # Procedural mode: sync ProceduralSelectionCard embedded BrushEntityInspectorCard if present
    sel_card = getattr(getattr(window, "terrain_workflow_panel", None), "selection_card", None)
    card_proc = getattr(sel_card, "brush_entity_card", None) if sel_card is not None else None
    if card_proc is not None:
        st = window.project_controller.state
        by_id = {b.brush_id: b for b in st.convex_brushes}
        sel_brushes = tuple(by_id[bid] for bid in bids if bid in by_id)
        card_proc.set_brush_selection(
            sel_brushes,
            all_brushes=st.convex_brushes,
            brush_entities=st.brush_entities,
            is_vmf_mode=False,
        )
        card_proc.setVisible(bool(sel_brushes))


def _confirm_sealer_override_dialog(window: Any, code: str, message: str) -> bool:
    title = (
        "Areaportal Sealer Protected"
        if code == "AREAPORTAL_SEALER_PROTECTED"
        else "Skybox Hull Sealer Protected"
    )
    ans = QMessageBox.warning(
        window,
        title,
        f"{message}\n\nThaw this protected sealer brush anyway?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    return ans == QMessageBox.StandardButton.Yes


def tie_selected_brushes_to_entity_studio(
    window: Any,
    classname: str = DEFAULT_TIE_BRUSH_CLASSNAME,
    *,
    properties: Mapping[str, Any] | None = None,
    apply_tool_material: bool = False,
    world_pos: tuple[float, float, float] | None = None,
) -> bool:
    """Bind selected brushes to a multi-solid FGD brush entity (or thaw+tie a targeted base VMF solid)."""
    bids = selected_brush_ids_for_window(window)
    cls_name = str(classname or DEFAULT_TIE_BRUSH_CLASSNAME).strip() or DEFAULT_TIE_BRUSH_CLASSNAME

    if not bids and window.session.is_vmf_overlay_mode:
        # Hammer-veteran shortcut: Ctrl+T on targeted base worldspawn solid -> thaw + tie to func_detail atomically!
        snap = targeted_base_solid_for_window(window, world_pos=world_pos)
        if snap is not None and snap.owner_classname == "worldspawn":
            return thaw_targeted_base_vmf_solid_studio(
                window,
                solid_id=snap.solid_id,
                tie_to_classname=cls_name,
            )
        window.statusBar().showMessage("Select a ConvexBrush (or point at a base VMF brush) before pressing Ctrl+T.", 3500)
        return False

    if not bids:
        window.statusBar().showMessage("Select one or more brushes before pressing Ctrl+T (Tie to Entity).", 3500)
        return False

    try:
        if window.session.is_vmf_overlay_mode:
            be = window.scene_controller.vmf_backend
            if be is None:
                return False
            nxt_brushes, nxt_ents, rec = tie_brushes_to_entity(
                be.overlay.convex_brushes,
                be.overlay.brush_entities,
                bids,
                classname=cls_name,
                properties=properties,
                apply_tool_material=apply_tool_material,
            )
            nxt_doc = be.overlay.with_brushes_and_entities(nxt_brushes, nxt_ents)
            be.apply_overlay(nxt_doc, record_history=True)
            _refresh_after_brush_entity_mutation(window, select_brush_ids=bids)
            window.statusBar().showMessage(
                f"Tied {len(bids)} solid(s) to {rec.classname} ({rec.brush_entity_id}) — Ctrl+Z to undo.",
                4000,
            )
            return True

        cmd = TieBrushesToEntity(
            brush_ids=bids,
            classname=cls_name,
            properties=tuple(sorted((str(k), str(v)) for k, v in (properties or {}).items())),
            apply_tool_material=apply_tool_material,
        )
        window.project_controller.execute(cmd)
        _refresh_after_brush_entity_mutation(window, select_brush_ids=bids)
        window.statusBar().showMessage(f"Tied {len(bids)} solid(s) to {cls_name} — Ctrl+Z to undo.", 4000)
        return True
    except BrushEntityError as exc:
        window.statusBar().showMessage(f"Tie to Entity blocked [{exc.code}]: {exc.message}", 5000)
        if exc.code == "HINT_MUST_BE_WORLDSPAWN":
            QMessageBox.warning(window, "Hint Brush Guard", exc.message)
        return False


def move_selected_brushes_to_world_studio(window: Any) -> bool:
    """Move selected brush(es) back to ``worldspawn`` and prune empty brush-entity shells (`Ctrl+Shift+W`)."""
    bids = selected_brush_ids_for_window(window)
    if not bids:
        window.statusBar().showMessage("Select one or more brushes before pressing Ctrl+Shift+W (Move to World).", 3500)
        return False
    try:
        if window.session.is_vmf_overlay_mode:
            be = window.scene_controller.vmf_backend
            if be is None:
                return False
            nxt_brushes, nxt_ents, detached = move_brushes_to_world(
                be.overlay.convex_brushes, be.overlay.brush_entities, brush_ids=bids
            )
            nxt_doc = be.overlay.with_brushes_and_entities(nxt_brushes, nxt_ents)
            be.apply_overlay(nxt_doc, record_history=True)
            _refresh_after_brush_entity_mutation(window, select_brush_ids=detached or bids)
            window.statusBar().showMessage(
                f"Moved {len(detached)} brush(es) to worldspawn — Ctrl+Z to undo.", 4000
            )
            return True

        window.project_controller.execute(MoveBrushesToWorld(brush_ids=bids))
        _refresh_after_brush_entity_mutation(window, select_brush_ids=bids)
        window.statusBar().showMessage(f"Moved {len(bids)} brush(es) to worldspawn — Ctrl+Z to undo.", 4000)
        return True
    except BrushEntityError as exc:
        window.statusBar().showMessage(f"Move to World failed [{exc.code}]: {exc.message}", 4500)
        return False


def update_brush_entity_studio(
    window: Any,
    brush_entity_id: str,
    *,
    classname: str | None = None,
    properties: Mapping[str, Any] | None = None,
    reset_property_key: str | None = None,
    origin_hu: Any = ...,
    apply_tool_material: bool = False,
    record_history: bool = True,
) -> bool:
    """Update classname, FGD keyvalues, pivot origin, or tool texture on a ``BrushEntityRecord``."""
    eid = str(brush_entity_id or "").strip()
    if not eid:
        return False
    try:
        if window.session.is_vmf_overlay_mode:
            be = window.scene_controller.vmf_backend
            if be is None:
                return False
            cur = be.overlay.brush_entity_by_id(eid)
            if cur is None:
                return False
            props_arg: Any = properties
            replace_props = False
            if reset_property_key:
                k_low = str(reset_property_key).strip().lower()
                props_arg = {k: v for k, v in cur.properties if k.lower() != k_low}
                replace_props = True
            kwargs: dict[str, Any] = {
                "replace_properties": replace_props,
                "apply_tool_material": apply_tool_material,
            }
            if classname is not None:
                kwargs["classname"] = classname
            if props_arg is not None:
                kwargs["properties"] = props_arg
            if origin_hu is not ...:
                kwargs["origin_hu"] = origin_hu
            nxt_brushes, nxt_ents, _rec = update_brush_entity(be.overlay.convex_brushes, be.overlay.brush_entities, eid, **kwargs)
            nxt_doc = be.overlay.with_brushes_and_entities(nxt_brushes, nxt_ents)
            be.apply_overlay(nxt_doc, record_history=record_history)
            _refresh_after_brush_entity_mutation(window)
            return True

        st = window.project_controller.state
        cur = next((e for e in st.brush_entities if e.brush_entity_id == eid), None)
        if cur is None:
            return False
        props_tuple: tuple[tuple[str, str], ...] | None = None
        replace_props = False
        if reset_property_key:
            k_low = str(reset_property_key).strip().lower()
            props_tuple = tuple((k, v) for k, v in cur.properties if k.lower() != k_low)
            replace_props = True
        elif properties is not None:
            props_tuple = tuple(sorted((str(k), str(v)) for k, v in properties.items()))
        cmd = UpdateBrushEntity(
            brush_entity_id=eid,
            classname=classname,
            properties=props_tuple,
            replace_properties=replace_props,
            origin_hu=origin_hu if origin_hu is not ... else None,
            clear_origin=(origin_hu is None),
            apply_tool_material=apply_tool_material,
        )
        window.project_controller.execute(cmd)
        _refresh_after_brush_entity_mutation(window)
        return True
    except BrushEntityError as exc:
        window.statusBar().showMessage(f"Brush entity update blocked [{exc.code}]: {exc.message}", 4500)
        return False


def thaw_targeted_base_vmf_solid_studio(
    window: Any,
    *,
    solid_id: int | None = None,
    world_pos: tuple[float, float, float] | None = None,
    allow_sealer_override: bool = False,
    tie_to_classname: str | None = None,
) -> bool:
    """Thaw a base VMF solid into an editable overlay brush (with Sealer Protection confirmation)."""
    if not window.session.is_vmf_overlay_mode or window.scene_controller.vmf_backend is None:
        window.statusBar().showMessage("Edit World Brush (Thaw) requires an open Source VMF scene.", 3500)
        return False
    be = window.scene_controller.vmf_backend
    target_sid = int(solid_id) if solid_id is not None else None
    if target_sid is None:
        snap = targeted_base_solid_for_window(window, world_pos=world_pos)
        if snap is None:
            window.statusBar().showMessage(
                "Aim the 3D crosshair or cursor over a base VMF brush to thaw it for editing.", 4000
            )
            return False
        target_sid = snap.solid_id

    try:
        res = thaw_base_vmf_solid(
            be,
            target_sid,
            allow_sealer_override=allow_sealer_override,
            tie_to_classname=tie_to_classname,
        )
    except WorldBrushThawError as exc:
        if exc.code in ("AREAPORTAL_SEALER_PROTECTED", "SKYBOX_HULL_PROTECTED") and not allow_sealer_override:
            if not _confirm_sealer_override_dialog(window, exc.code, exc.message):
                window.statusBar().showMessage(f"Thaw cancelled ({exc.code}).", 3500)
                return False
            try:
                res = thaw_base_vmf_solid(
                    be,
                    target_sid,
                    allow_sealer_override=True,
                    tie_to_classname=tie_to_classname,
                )
            except (WorldBrushThawError, BrushEntityError) as exc2:
                window.statusBar().showMessage(f"Thaw failed [{exc2.code}]: {exc2.message}", 4500)
                return False
        else:
            window.statusBar().showMessage(f"Thaw failed [{exc.code}]: {exc.message}", 4500)
            return False
    except BrushEntityError as exc:
        window.statusBar().showMessage(f"Thaw & Tie blocked [{exc.code}]: {exc.message}", 4500)
        return False

    be.apply_overlay(res.doc, record_history=True)
    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        vp.canvas._hovered_base_solid_id = None
        vp.canvas._hovered_base_solid_sealer = None
    _refresh_after_brush_entity_mutation(window, select_brush_ids=(res.brush.brush_id,))
    extra = f" -> {tie_to_classname}" if tie_to_classname else ""
    window.statusBar().showMessage(
        f"Thawed base VMF solid #{res.solid_id} -> {res.brush.brush_id}{extra} (1 atomic Undo step).", 4500
    )
    return True


def reset_selected_thawed_solid_studio(
    window: Any,
    *,
    solid_id: int | None = None,
    brush_id: str | None = None,
) -> bool:
    """Reset a thawed base-VMF brush (and all split/opening children) back to the original base solid."""
    if not window.session.is_vmf_overlay_mode or window.scene_controller.vmf_backend is None:
        return False
    be = window.scene_controller.vmf_backend
    bid = brush_id
    if solid_id is None and bid is None:
        sel_bids = selected_brush_ids_for_window(window)
        bid = sel_bids[0] if sel_bids else None
    try:
        res = reset_thawed_solid_to_base(be.overlay, solid_id=solid_id, brush_id=bid)
    except WorldBrushThawError as exc:
        window.statusBar().showMessage(f"Reset failed [{exc.code}]: {exc.message}", 4000)
        return False

    be.apply_overlay(res.doc, record_history=True)
    _refresh_after_brush_entity_mutation(window, select_brush_ids=())
    window.statusBar().showMessage(
        f"Restored original base VMF solid #{res.solid_id} (removed {len(res.removed_brush_ids)} overlay brush(es) · Ctrl+Z to undo).",
        4500,
    )
    return True


def wire_brush_entity_card_signals(card: Any, window: Any) -> None:
    """Connect all :class:`BrushEntityInspectorCard` signals to the canonical Studio ops."""
    card.tie_to_entity_requested.connect(
        lambda cls_name: tie_selected_brushes_to_entity_studio(window, cls_name)
    )
    card.move_to_world_requested.connect(lambda: move_selected_brushes_to_world_studio(window))
    card.reset_thawed_solid_requested.connect(
        lambda sid: reset_selected_thawed_solid_studio(window, solid_id=int(sid))
    )
    card.entity_classname_changed.connect(
        lambda eid, cls_name: update_brush_entity_studio(window, eid, classname=cls_name)
    )
    card.entity_kv_changed.connect(
        lambda eid, patch, rec: update_brush_entity_studio(window, eid, properties=patch, record_history=bool(rec))
    )
    card.entity_kv_reset_requested.connect(
        lambda eid, key: update_brush_entity_studio(window, eid, reset_property_key=key)
    )
    card.entity_origin_changed.connect(
        lambda eid, orig: update_brush_entity_studio(window, eid, origin_hu=orig)
    )
    card.entity_apply_tool_material_requested.connect(
        lambda eid: update_brush_entity_studio(window, eid, apply_tool_material=True)
    )

    def _open_io(eid: str) -> None:
        if not window.session.is_vmf_overlay_mode:
            return
        scene_tab = window.vmf_inspector_panel.scene_tab
        be = window.scene_controller.vmf_backend
        if be is None:
            return
        rec = be.overlay.brush_entity_by_id(eid)
        if rec is None:
            return
        members = [b for b in be.overlay.convex_brushes if b.brush_entity_id == eid]
        vobj = brush_entity_to_virtual_scene_object(rec, members)
        emp = window.workspace.vmf_editing.empires
        graph = emp.build_io_graph()
        outgoing = emp.resolve_connections(eid, include_removed=True)
        incoming = emp.resolve_incoming(eid)
        scene_tab.io_editor.set_io_state(vobj, outgoing, incoming, graph)
        scene_tab.io_drawer.set_expanded(True, persist=False, emit=False)
        scene_tab.set_context_mode("single")
        scene_tab.set_scene_view_mode("inspector")

    card.open_io_editor_requested.connect(_open_io)


__all__ = [
    "move_selected_brushes_to_world_studio",
    "reset_selected_thawed_solid_studio",
    "selected_brush_entity_for_window",
    "selected_brush_ids_for_window",
    "sync_brush_entity_inspector_for_window",
    "targeted_base_solid_for_window",
    "thaw_targeted_base_vmf_solid_studio",
    "tie_selected_brushes_to_entity_studio",
    "update_brush_entity_studio",
    "update_hovered_base_solid_3d",
    "wire_brush_entity_card_signals",
]
