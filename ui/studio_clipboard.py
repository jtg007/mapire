"""Qt-free clipboard & Shift+Drag clone helper for procedural Studio selections (Etappe 2).

Supports centroid-relative Ctrl+C / Ctrl+V pasting at any 2D/3D cursor point
and single-Undo Shift+Drag cloning across Props, Structures, Resources,
Junctions, Build Plots, Map Zones, Prop Zones, Routes, and Blender ``.mprefab``
instances using a single atomic :class:`core.CompoundCommand`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from core import (
    AddBuildPlot,
    AddJunction,
    AddManualProps,
    AddMapZones,
    AddMprefabInstance,
    AddPropZones,
    AddResource,
    AddRoute,
    AddStructures,
    BrushEntityRecord,
    BuildPlot,
    Command,
    CompoundCommand,
    ConvexBrush,
    Junction,
    ManualProp,
    MapZone,
    MprefabInstance,
    Point2D,
    PropZone,
    ReplaceConvexBrushes,
    Resource,
    Route,
    StructurePrefab,
    SymmetryMode,
    mirror_structures,
)
from core.brush_entities import clone_brush_entities_for_copied_brushes
from core.convex_brush import next_convex_brush_id
from core.symmetry import (
    mirror_mprefab_instances,
    symmetric_points,
    symmetric_polylines,
    symmetric_transforms,
)
from core.symmetry.convex_brushes import mirror_convex_brush_mode
from core.symmetry.geometry import _mirror_faction_for_mode, symmetric_point, transform_point

from .project_controller import ProjectController
from .tools import Selection, SelectionKind


@dataclass(frozen=True)
class ProceduralClipboardSnapshot:
    """Immutable centroid-relative snapshot of copied procedural layout items."""

    centroid: Point2D
    props: tuple[ManualProp, ...] = ()
    structures: tuple[StructurePrefab, ...] = ()
    resources: tuple[Resource, ...] = ()
    junctions: tuple[Junction, ...] = ()
    build_plots: tuple[BuildPlot, ...] = ()
    map_zones: tuple[MapZone, ...] = ()
    prop_zones: tuple[PropZone, ...] = ()
    routes: tuple[Route, ...] = ()
    mprefabs: tuple[MprefabInstance, ...] = ()
    convex_brushes: tuple[ConvexBrush, ...] = ()
    brush_entities: tuple[BrushEntityRecord, ...] = ()

    @property
    def total_count(self) -> int:
        return (
            len(self.props)
            + len(self.structures)
            + len(self.resources)
            + len(self.junctions)
            + len(self.build_plots)
            + len(self.map_zones)
            + len(self.prop_zones)
            + len(self.routes)
            + len(self.mprefabs)
            + len(self.convex_brushes)
        )

    @property
    def is_empty(self) -> bool:
        return self.total_count == 0


def _next_id(prefix: str, used: set[str]) -> str:
    idx = 1
    while f"{prefix}-{idx}" in used:
        idx += 1
    nid = f"{prefix}-{idx}"
    used.add(nid)
    return nid


def _clamp_xy(controller: ProjectController, x: float, y: float) -> tuple[float, float]:
    st = controller.draft_state
    hw = float(st.map_width_hu) * 0.5 - 64.0
    hh = float(st.map_height_hu) * 0.5 - 64.0
    return (max(-hw, min(hw, float(x))), max(-hh, min(hh, float(y))))


def _has_point_near(occupied: Sequence[tuple[float, float]], x: float, y: float, tol_hu: float) -> bool:
    tol_sq = float(tol_hu) * float(tol_hu)
    return any((ox - x) * (ox - x) + (oy - y) * (oy - y) <= tol_sq for ox, oy in occupied)


def _has_poly_near(
    occupied: Sequence[tuple[Point2D, ...]],
    pts: tuple[Point2D, ...],
    tol_hu: float = 32.0,
) -> bool:
    if not pts:
        return False
    tol_sq = float(tol_hu) * float(tol_hu)
    cx = sum(p.x for p in pts) / len(pts)
    cy = sum(p.y for p in pts) / len(pts)
    for other in occupied:
        if len(other) != len(pts):
            continue
        ocx = sum(p.x for p in other) / len(other)
        ocy = sum(p.y for p in other) / len(other)
        if (ocx - cx) * (ocx - cx) + (ocy - cy) * (ocy - cy) > tol_sq:
            continue
        if all(any((p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) <= tol_sq for q in other) for p in pts):
            return True
    return False


def copy_procedural_selection(
    controller: ProjectController,
    selections: Sequence[Selection],
) -> ProceduralClipboardSnapshot | None:
    """Capture copyable procedural items from *selections* relative to their shared centroid."""

    state = controller.draft_state
    props_by_id = {p.prop_id: p for p in controller.props_for_edit()}
    props: list[ManualProp] = []
    structures: list[StructurePrefab] = []
    resources: list[Resource] = []
    junctions: list[Junction] = []
    plots: list[BuildPlot] = []
    mzones: list[MapZone] = []
    pzones: list[PropZone] = []
    routes: list[Route] = []
    mprefabs: list[MprefabInstance] = []
    brushes: list[ConvexBrush] = []
    anchors: list[tuple[float, float]] = []

    seen: set[tuple[SelectionKind, str]] = set()
    for sel in selections:
        key = (sel.kind, sel.object_id)
        if key in seen or sel.kind is SelectionKind.BASE:
            continue
        seen.add(key)
        if sel.kind is SelectionKind.PROP:
            p = props_by_id.get(sel.object_id)
            if p is not None:
                props.append(p)
                anchors.append((p.x, p.y))
        elif sel.kind is SelectionKind.STRUCTURE:
            s = next((x for x in state.structures if x.structure_id == sel.object_id), None)
            if s is not None:
                structures.append(s)
                anchors.append((s.x, s.y))
        elif sel.kind is SelectionKind.RESOURCE:
            r = next((x for x in state.resources if x.resource_id == sel.object_id), None)
            if r is not None:
                resources.append(r)
                anchors.append((r.x, r.y))
        elif sel.kind is SelectionKind.JUNCTION:
            j = next((x for x in state.junctions if x.junction_id == sel.object_id), None)
            if j is not None:
                junctions.append(j)
                anchors.append((j.x, j.y))
        elif sel.kind is SelectionKind.BUILD_PLOT:
            b = next((x for x in state.build_plots if x.plot_id == sel.object_id), None)
            if b is not None:
                plots.append(b)
                anchors.append((b.x, b.y))
        elif sel.kind is SelectionKind.MAP_ZONE:
            mz = next((x for x in state.map_zones if x.zone_id == sel.object_id), None)
            if mz is not None and len(mz.points) >= 3:
                mzones.append(mz)
                anchors.append((sum(pt.x for pt in mz.points) / len(mz.points), sum(pt.y for pt in mz.points) / len(mz.points)))
        elif sel.kind is SelectionKind.PROP_ZONE:
            pz = next((x for x in state.prop_zones if x.zone_id == sel.object_id), None)
            if pz is not None and len(pz.points) >= 3:
                pzones.append(pz)
                anchors.append((sum(pt.x for pt in pz.points) / len(pz.points), sum(pt.y for pt in pz.points) / len(pz.points)))
        elif sel.kind is SelectionKind.ROUTE:
            rt = next((x for x in state.routes if x.route_id == sel.object_id), None)
            if rt is not None and len(rt.points) >= 2:
                routes.append(rt)
                anchors.append((sum(pt.x for pt in rt.points) / len(rt.points), sum(pt.y for pt in rt.points) / len(rt.points)))
        elif sel.kind is SelectionKind.MPREFAB:
            mp = next((x for x in state.mprefab_instances if x.instance_id == sel.object_id), None)
            if mp is not None:
                mprefabs.append(mp)
                anchors.append((mp.x, mp.y))
        elif sel.kind is SelectionKind.CONVEX_BRUSH:
            br = next((x for x in state.convex_brushes if x.brush_id == sel.object_id), None)
            if br is not None:
                brushes.append(br)
                anchors.append((float(br.origin[0]), float(br.origin[1])))

    if not anchors:
        return None
    ref_be_ids = {b.brush_entity_id for b in brushes if b.brush_entity_id}
    snap_bents = tuple(e for e in state.brush_entities if e.brush_entity_id in ref_be_ids)
    cx = sum(a[0] for a in anchors) / len(anchors)
    cy = sum(a[1] for a in anchors) / len(anchors)
    return ProceduralClipboardSnapshot(
        centroid=Point2D(cx, cy),
        props=tuple(props),
        structures=tuple(structures),
        resources=tuple(resources),
        junctions=tuple(junctions),
        build_plots=tuple(plots),
        map_zones=tuple(mzones),
        prop_zones=tuple(pzones),
        routes=tuple(routes),
        mprefabs=tuple(mprefabs),
        convex_brushes=tuple(brushes),
        brush_entities=snap_bents,
    )


def paste_procedural_clipboard_at(
    controller: ProjectController,
    clipboard: ProceduralClipboardSnapshot,
    target_xy: Point2D,
    *,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
) -> tuple[Selection, ...]:
    """Paste *clipboard* centered at *target_xy* in 1 atomic Undo step."""

    if clipboard.is_empty:
        return ()
    state = controller.state
    dx = float(target_xy.x) - float(clipboard.centroid.x)
    dy = float(target_xy.y) - float(clipboard.centroid.y)
    sub_modes = (
        (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
        if symmetry_mode is SymmetryMode.QUAD_XY
        else (() if symmetry_mode is SymmetryMode.OFF else (symmetry_mode,))
    )
    used_prop = {p.prop_id for p in state.manual_props}
    used_struct = {s.structure_id for s in state.structures}
    used_res = {r.resource_id for r in state.resources}
    used_junc = {j.junction_id for j in state.junctions}
    used_plot = {b.plot_id for b in state.build_plots}
    used_mzone = {z.zone_id for z in state.map_zones}
    used_pzone = {z.zone_id for z in state.prop_zones}
    used_route = {r.route_id for r in state.routes}
    used_mp = {m.instance_id for m in state.mprefab_instances}

    commands: list[Command] = []
    created: list[Selection] = []

    prop_batch: list[ManualProp] = []
    primary_props: list[tuple[ManualProp, float, float]] = []
    occupied_props: list[tuple[float, float]] = []
    for p in clipboard.props:
        nx, ny = _clamp_xy(controller, p.x + dx, p.y + dy)
        pid = _next_id("prop", used_prop)
        prop_batch.append(replace(p, prop_id=pid, x=nx, y=ny))
        created.append(Selection.prop(pid))
        primary_props.append((p, nx, ny))
        occupied_props.append((nx, ny))
    if symmetry_mode is not SymmetryMode.OFF:
        for p, nx, ny in primary_props:
            for mp, myaw in symmetric_transforms(Point2D(nx, ny), p.yaw_degrees, symmetry_mode):
                mx, my = _clamp_xy(controller, mp.x, mp.y)
                if _has_point_near(occupied_props, mx, my, 16.0):
                    continue
                occupied_props.append((mx, my))
                mpid = _next_id("prop", used_prop)
                prop_batch.append(replace(p, prop_id=mpid, x=mx, y=my, yaw_degrees=float(myaw) % 360.0))
    if prop_batch:
        commands.append(AddManualProps(tuple(prop_batch)))

    struct_batch: list[StructurePrefab] = []
    primary_structs: list[StructurePrefab] = []
    occupied_structs: list[tuple[float, float]] = []
    for s in clipboard.structures:
        nx, ny = _clamp_xy(controller, s.x + dx, s.y + dy)
        sid = _next_id("struct", used_struct)
        primary = replace(s, structure_id=sid, x=nx, y=ny)
        struct_batch.append(primary)
        primary_structs.append(primary)
        occupied_structs.append((nx, ny))
        created.append(Selection.structure(sid))
    if symmetry_mode is not SymmetryMode.OFF:
        for primary in primary_structs:
            placed = mirror_structures(
                primary,
                symmetry_mode,
                existing_ids=tuple(used_struct),
                be_base=state.be_base,
                nf_base=state.nf_base,
            )
            for item in placed[1:]:
                if _has_point_near(occupied_structs, item.x, item.y, 32.0):
                    continue
                occupied_structs.append((item.x, item.y))
                used_struct.add(item.structure_id)
                struct_batch.append(item)
    if struct_batch:
        commands.append(AddStructures(tuple(struct_batch)))

    primary_resources: list[tuple[Resource, float, float]] = []
    occupied_res: list[tuple[float, float]] = []
    for r in clipboard.resources:
        nx, ny = _clamp_xy(controller, r.x + dx, r.y + dy)
        rid = _next_id("resource", used_res)
        commands.append(AddResource(replace(r, resource_id=rid, x=nx, y=ny)))
        created.append(Selection.resource(rid))
        primary_resources.append((r, nx, ny))
        occupied_res.append((nx, ny))
    if symmetry_mode is not SymmetryMode.OFF:
        for r, nx, ny in primary_resources:
            for mp in symmetric_points(Point2D(nx, ny), symmetry_mode):
                mx, my = _clamp_xy(controller, mp.x, mp.y)
                if _has_point_near(occupied_res, mx, my, 64.0):
                    continue
                occupied_res.append((mx, my))
                commands.append(AddResource(replace(r, resource_id=_next_id("resource", used_res), x=mx, y=my)))

    primary_junctions: list[tuple[Junction, float, float]] = []
    occupied_junc: list[tuple[float, float]] = []
    for j in clipboard.junctions:
        nx, ny = _clamp_xy(controller, j.x + dx, j.y + dy)
        jid = _next_id("junction", used_junc)
        commands.append(AddJunction(replace(j, junction_id=jid, x=nx, y=ny)))
        created.append(Selection.junction(jid))
        primary_junctions.append((j, nx, ny))
        occupied_junc.append((nx, ny))
    if symmetry_mode is not SymmetryMode.OFF:
        for j, nx, ny in primary_junctions:
            for mp in symmetric_points(Point2D(nx, ny), symmetry_mode):
                mx, my = _clamp_xy(controller, mp.x, mp.y)
                if _has_point_near(occupied_junc, mx, my, 64.0):
                    continue
                occupied_junc.append((mx, my))
                commands.append(AddJunction(replace(j, junction_id=_next_id("junction", used_junc), x=mx, y=my)))

    primary_plots: list[tuple[BuildPlot, float, float]] = []
    occupied_plots: list[tuple[float, float]] = []
    for b in clipboard.build_plots:
        nx, ny = _clamp_xy(controller, b.x + dx, b.y + dy)
        bid = _next_id("plot", used_plot)
        commands.append(AddBuildPlot(replace(b, plot_id=bid, x=nx, y=ny)))
        created.append(Selection.build_plot(bid))
        primary_plots.append((b, nx, ny))
        occupied_plots.append((nx, ny))
    if sub_modes:
        for b, nx, ny in primary_plots:
            for sm in sub_modes:
                tp = transform_point(Point2D(nx, ny), sm)
                mx, my = _clamp_xy(controller, tp.x, tp.y)
                if _has_point_near(occupied_plots, mx, my, 64.0):
                    continue
                occupied_plots.append((mx, my))
                mfac = _mirror_faction_for_mode(b.faction, sm, state.be_base, state.nf_base)
                commands.append(AddBuildPlot(replace(b, plot_id=_next_id("plot", used_plot), x=mx, y=my, faction=mfac)))

    mzone_batch: list[MapZone] = []
    primary_mzones: list[tuple[MapZone, tuple[Point2D, ...]]] = []
    occupied_mzones: list[tuple[Point2D, ...]] = []
    for mz in clipboard.map_zones:
        pts = tuple(Point2D(*_clamp_xy(controller, pt.x + dx, pt.y + dy)) for pt in mz.points)
        zid = _next_id("mapzone", used_mzone)
        mzone_batch.append(replace(mz, zone_id=zid, points=pts))
        created.append(Selection.map_zone(zid))
        primary_mzones.append((mz, pts))
        occupied_mzones.append(pts)
    if symmetry_mode is not SymmetryMode.OFF:
        for mz, pts in primary_mzones:
            for mpoly in symmetric_polylines(pts, symmetry_mode):
                mpts = tuple(Point2D(*_clamp_xy(controller, p.x, p.y)) for p in mpoly)
                if _has_poly_near(occupied_mzones, mpts, 32.0):
                    continue
                occupied_mzones.append(mpts)
                mzone_batch.append(replace(mz, zone_id=_next_id("mapzone", used_mzone), points=mpts))
    if mzone_batch:
        commands.append(AddMapZones(tuple(mzone_batch)))

    pzone_batch: list[PropZone] = []
    primary_pzones: list[tuple[PropZone, tuple[Point2D, ...]]] = []
    occupied_pzones: list[tuple[Point2D, ...]] = []
    for pz in clipboard.prop_zones:
        pts = tuple(Point2D(*_clamp_xy(controller, pt.x + dx, pt.y + dy)) for pt in pz.points)
        zid = _next_id("zone", used_pzone)
        pzone_batch.append(replace(pz, zone_id=zid, points=pts, seed_offset=int(pz.seed_offset) + 1))
        created.append(Selection.prop_zone(zid))
        primary_pzones.append((pz, pts))
        occupied_pzones.append(pts)
    if symmetry_mode is not SymmetryMode.OFF:
        for pz, pts in primary_pzones:
            for idx_m, mpoly in enumerate(symmetric_polylines(pts, symmetry_mode), start=1):
                mpts = tuple(Point2D(*_clamp_xy(controller, p.x, p.y)) for p in mpoly)
                if _has_poly_near(occupied_pzones, mpts, 32.0):
                    continue
                occupied_pzones.append(mpts)
                pzone_batch.append(
                    replace(pz, zone_id=_next_id("zone", used_pzone), points=mpts, seed_offset=int(pz.seed_offset) + 1 + idx_m)
                )
    if pzone_batch:
        commands.append(AddPropZones(tuple(pzone_batch)))

    for rt in clipboard.routes:
        pts = tuple(Point2D(*_clamp_xy(controller, pt.x + dx, pt.y + dy)) for pt in rt.points)
        cps = (
            tuple(Point2D(*_clamp_xy(controller, pt.x + dx, pt.y + dy)) for pt in rt.control_points)
            if rt.control_points is not None
            else None
        )
        rid = _next_id("route", used_route)
        commands.append(
            AddRoute(
                replace(
                    rt,
                    route_id=rid,
                    points=pts,
                    control_points=cps,
                    start_endpoint=None,
                    end_endpoint=None,
                )
            )
        )
        created.append(Selection.route(rid))

    primary_mprefabs: list[MprefabInstance] = []
    occupied_mp: list[tuple[float, float]] = []
    for mp in clipboard.mprefabs:
        nx, ny = _clamp_xy(controller, mp.x + dx, mp.y + dy)
        mid = _next_id("mprefab", used_mp)
        primary = replace(mp, instance_id=mid, x=nx, y=ny)
        commands.append(AddMprefabInstance(primary))
        primary_mprefabs.append(primary)
        occupied_mp.append((nx, ny))
        created.append(Selection.mprefab(mid))
    if symmetry_mode is not SymmetryMode.OFF:
        for primary in primary_mprefabs:
            placed = mirror_mprefab_instances(
                primary,
                state.mprefab_definitions,
                symmetry_mode,
                existing_ids=tuple(used_mp),
                be_base=state.be_base,
                nf_base=state.nf_base,
                clamp_xy=lambda x, y: _clamp_xy(controller, x, y),
            )
            for item in placed[1:]:
                if _has_point_near(occupied_mp, item.x, item.y, 32.0):
                    continue
                occupied_mp.append((item.x, item.y))
                used_mp.add(item.instance_id)
                commands.append(AddMprefabInstance(item))

    if clipboard.convex_brushes:
        pool_brushes: list[ConvexBrush] = list(state.convex_brushes)
        pool_bents: list[BrushEntityRecord] = list(state.brush_entities)
        raw_primary_b: list[ConvexBrush] = []
        primary_deltas: list[tuple[float, float, float]] = []
        for br in clipboard.convex_brushes:
            bcx, bcy, _bcz = br.origin
            nx, ny = _clamp_xy(controller, bcx + dx, bcy + dy)
            bdx, bdy = nx - bcx, ny - bcy
            bid = next_convex_brush_id(pool_brushes)
            moved_br = br.translated(bdx, bdy, 0.0, texture_lock=True, new_brush_id=bid)
            pool_brushes.append(moved_br)
            raw_primary_b.append(moved_br)
            primary_deltas.append((bdx, bdy, 0.0))
        rebound_primary, cloned_bents = clone_brush_entities_for_copied_brushes(
            clipboard.convex_brushes,
            raw_primary_b,
            clipboard.brush_entities,
            pool_bents,
            per_brush_deltas=primary_deltas,
        )
        rebound_by_id = {b.brush_id: b for b in rebound_primary}
        pool_brushes = [rebound_by_id.get(b.brush_id, b) for b in pool_brushes]
        pool_bents.extend(cloned_bents)
        for pbr in rebound_primary:
            created.append(Selection.convex_brush(pbr.brush_id))
        if sub_modes:
            occupied_b: list[tuple[float, float]] = [(b.origin[0], b.origin[1]) for b in rebound_primary]
            for sm in sub_modes:
                sm_srcs: list[ConvexBrush] = []
                sm_mirs: list[ConvexBrush] = []
                for pbr in rebound_primary:
                    cand_id = next_convex_brush_id(pool_brushes)
                    mbr = mirror_convex_brush_mode(pbr, sm, new_brush_id=cand_id)
                    if mbr is None or _has_point_near(occupied_b, mbr.origin[0], mbr.origin[1], 16.0):
                        continue
                    occupied_b.append((mbr.origin[0], mbr.origin[1]))
                    pool_brushes.append(mbr)
                    sm_srcs.append(pbr)
                    sm_mirs.append(mbr)
                if sm_mirs:
                    def _mirror_orig(o: tuple[float, float, float], m: SymmetryMode = sm) -> tuple[float, float, float]:
                        mp = symmetric_point(Point2D(o[0], o[1]), m)
                        return o if mp is None else (float(mp.x), float(mp.y), float(o[2]))
                    reb_m, new_mbents = clone_brush_entities_for_copied_brushes(
                        sm_srcs, sm_mirs, pool_bents, pool_bents, mirror_origin_fn=_mirror_orig,
                    )
                    reb_m_map = {b.brush_id: b for b in reb_m}
                    pool_brushes = [reb_m_map.get(b.brush_id, b) for b in pool_brushes]
                    pool_bents.extend(new_mbents)
        commands.append(ReplaceConvexBrushes(brushes=tuple(pool_brushes), brush_entities=tuple(pool_bents)))

    if not commands:
        return ()
    controller.execute(commands[0] if len(commands) == 1 else CompoundCommand(tuple(commands)))
    return tuple(created)


def clone_procedural_selections_to(
    controller: ProjectController,
    selections: Sequence[Selection],
    anchor_selection: Selection,
    target_xy: Point2D,
    *,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
) -> tuple[Selection, ...]:
    """Clone one or more procedural objects shifted so *anchor_selection* lands at *target_xy* (1 Undo)."""
    snap = copy_procedural_selection(controller, selections)
    if snap is None or snap.is_empty:
        return ()
    anchor_snap = copy_procedural_selection(controller, (anchor_selection,))
    anchor_pt = anchor_snap.centroid if anchor_snap is not None else snap.centroid
    shifted_centroid = Point2D(
        snap.centroid.x + (float(target_xy.x) - float(anchor_pt.x)),
        snap.centroid.y + (float(target_xy.y) - float(anchor_pt.y)),
    )
    return paste_procedural_clipboard_at(controller, snap, shifted_centroid, symmetry_mode=symmetry_mode)


def clone_procedural_selection_to(
    controller: ProjectController,
    selection: Selection,
    target_xy: Point2D,
    *,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
) -> Selection | None:
    """Clone one procedural object to *target_xy* in 1 atomic Undo step (Shift+Drag clone)."""
    pasted = clone_procedural_selections_to(
        controller, (selection,), selection, target_xy, symmetry_mode=symmetry_mode
    )
    return pasted[0] if pasted else None


__all__ = [
    "ProceduralClipboardSnapshot",
    "clone_procedural_selection_to",
    "clone_procedural_selections_to",
    "copy_procedural_selection",
    "paste_procedural_clipboard_at",
]
