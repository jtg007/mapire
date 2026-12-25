"""4-way (QUAD_XY) symmetry repair and public :func:`fix_symmetry` entry point."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

from ..layout import (
    Base,
    EndpointKind,
    Faction,
    Junction,
    Point2D,
    Resource,
    Route,
    RouteEndpoint,
)
from ..project_state import ProjectState, generation_inputs
from ..terrain_settings import LAYOUT_SHAPED_STYLES
from ..validation import ensure_valid
from .geometry import (
    _default_tolerances,
    _dist,
    _ensure_valid_polyline,
    _next_id,
    _propagate_endpoint_deltas,
    clamp_symmetric,
    evaluate_catmull_rom,
    resolve_symmetry_mode,
)
from .measure import measure_symmetry
from .repair import _fix_symmetry_single
from .types import (
    SymmetryFixOptions,
    SymmetryFixReport,
    SymmetryFixResult,
    SymmetryMode,
    SymmetryStrategy,
    _MIN_BASE_SEPARATION_HU,
    _MIN_JUNCTION_SEPARATION_HU,
    _MIN_RESOURCE_SEPARATION_HU,
    _SYMMETRY_TOL_HU,
)

def _quad_symmetrize_nodes(
    items: Sequence[Resource] | Sequence[Junction],
    kind: EndpointKind,
    id_prefix: str,
    min_sep: float,
    axis_tol: float,
    pair_tol: float,
    half_w: float,
    half_h: float,
    used_ids: set[str],
    track_shift: Callable[[Point2D, Point2D], None],
) -> tuple[list[tuple[str, Point2D]], dict[tuple[EndpointKind, str], tuple[float, float]], int, int, int]:
    """Cluster nodes by ``(|x|, |y|)`` into D2 orbits so 4-way symmetry preserves structure.

    - 4 nodes in 4 quadrants -> exact ``(±ax, ±ay)`` quad.
    - 3 nodes in 3 quadrants -> exact quad + 1 missing corner.
    - 2 nodes in opposite quadrants (slanted pair) -> straightened onto closer axis
      ``(0, ±ay)`` or ``(±ax, 0)`` when within ~37° of an axis (keeps count = 2!),
      else completed to a 4-corner quad.
    - 2 nodes mirrored across one axis -> snapped to axis if close, else mirrored to 4-quad.
    - 1 node near origin -> snapped to ``(0, 0)``; near one axis -> axis pair; else 4-quad.
    """

    sorted_items = sorted(items, key=lambda item: item.id)
    if not sorted_items:
        return [], {}, 0, 0, 0

    def quadrant_of(pt: Point2D) -> tuple[int, int]:
        return (1 if pt.x >= 0.0 else -1, 1 if pt.y >= 0.0 else -1)

    # Deterministic orbit clustering by (|x|, |y|) with distinct quadrants per cluster
    clusters: list[list[tuple[str, Point2D, tuple[int, int]]]] = []
    for item in sorted_items:
        pt = Point2D(item.x, item.y)
        q = quadrant_of(pt)
        phi = Point2D(abs(pt.x), abs(pt.y))
        best_idx = -1
        best_d = pair_tol + 1.0
        for idx, cl in enumerate(clusters):
            if any(existing_q == q for _, _, existing_q in cl):
                continue
            cx = sum(abs(p.x) for _, p, _ in cl) / len(cl)
            cy = sum(abs(p.y) for _, p, _ in cl) / len(cl)
            d = _dist(phi, Point2D(cx, cy))
            if d <= pair_tol and d < best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append((item.id, pt, q))
        else:
            clusters.append([(item.id, pt, q)])

    out_nodes: list[tuple[str, Point2D]] = []
    deltas: dict[tuple[EndpointKind, str], tuple[float, float]] = {}
    placed: list[Point2D] = []
    balanced = 0
    snapped = 0
    mirrored = 0

    def place_existing(item_id: str, old_pt: Point2D, new_pt: Point2D, *, is_axis_snap: bool = False) -> None:
        nonlocal balanced, snapped
        clamped = clamp_symmetric(new_pt, half_w, half_h)
        out_nodes.append((item_id, clamped))
        placed.append(clamped)
        deltas[(kind, item_id)] = (clamped.x - old_pt.x, clamped.y - old_pt.y)
        if _dist(old_pt, clamped) > _SYMMETRY_TOL_HU:
            track_shift(old_pt, clamped)
            if is_axis_snap:
                snapped += 1
            else:
                balanced += 1

    def place_new(new_pt: Point2D) -> None:
        nonlocal mirrored
        clamped = clamp_symmetric(new_pt, half_w, half_h)
        nid = _next_id(id_prefix, used_ids)
        out_nodes.append((nid, clamped))
        placed.append(clamped)
        deltas[(kind, nid)] = (0.0, 0.0)
        mirrored += 1

    for cl in clusters:
        ax = sum(abs(p.x) for _, p, _ in cl) / len(cl)
        ay = sum(abs(p.y) for _, p, _ in cl) / len(cl)
        k = len(cl)

        # Case 1: Single center node near origin
        if k == 1 and math.hypot(ax, ay) <= axis_tol:
            item_id, old_pt, _ = cl[0]
            if all(_dist(Point2D(0.0, 0.0), p) >= min_sep for p in placed):
                place_existing(item_id, old_pt, Point2D(0.0, 0.0), is_axis_snap=True)
                continue

        # Case 2: Single node near X or Y axis -> snap to axis + mirror counterpart (2 nodes)
        if k == 1 and min(ax, ay) <= axis_tol:
            item_id, old_pt, (qx, qy) = cl[0]
            if ay <= ax and 2.0 * ax >= min_sep:
                p1 = Point2D(qx * ax, 0.0)
                p2 = Point2D(-qx * ax, 0.0)
                place_existing(item_id, old_pt, p1, is_axis_snap=True)
                place_new(p2)
                continue
            if ax < ay and 2.0 * ay >= min_sep:
                p1 = Point2D(0.0, qy * ay)
                p2 = Point2D(0.0, -qy * ay)
                place_existing(item_id, old_pt, p1, is_axis_snap=True)
                place_new(p2)
                continue

        # Case 3: 2 nodes -> check if opposite quadrants (diagonal pair) or near axis -> straighten onto axis!
        if k == 2:
            (id1, pt1, (qx1, qy1)), (id2, pt2, (qx2, qy2)) = cl
            opposite_quads = (qx1 == -qx2 and qy1 == -qy2)
            # Snap to Y-axis (0, ±ay) when closer to vertical and non-colliding
            can_snap_y = (
                qy1 == -qy2
                and 2.0 * ay >= min_sep
                and (ax <= axis_tol or (opposite_quads and ax <= 0.75 * max(ay, 1.0)))
                and all(_dist(Point2D(0.0, qy1 * ay), p) >= min_sep for p in placed)
                and all(_dist(Point2D(0.0, qy2 * ay), p) >= min_sep for p in placed)
            )
            can_snap_x = (
                qx1 == -qx2
                and 2.0 * ax >= min_sep
                and (ay <= axis_tol or (opposite_quads and ay < 0.75 * max(ax, 1.0)))
                and all(_dist(Point2D(qx1 * ax, 0.0), p) >= min_sep for p in placed)
                and all(_dist(Point2D(qx2 * ax, 0.0), p) >= min_sep for p in placed)
            )
            if can_snap_y and (not can_snap_x or ax <= ay):
                place_existing(id1, pt1, Point2D(0.0, qy1 * ay))
                place_existing(id2, pt2, Point2D(0.0, qy2 * ay))
                continue
            if can_snap_x:
                place_existing(id1, pt1, Point2D(qx1 * ax, 0.0))
                place_existing(id2, pt2, Point2D(qx2 * ax, 0.0))
                continue

        # Case 4: General 4-corner quad (handles k=4, k=3 completing 4th, or off-axis k=1/2)
        ax_use = max(ax, 0.5 * min_sep)
        ay_use = max(ay, 0.5 * min_sep)
        by_q = {q: (item_id, pt) for item_id, pt, q in cl}
        for q in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            target = Point2D(q[0] * ax_use, q[1] * ay_use)
            if q in by_q:
                item_id, old_pt = by_q[q]
                place_existing(item_id, old_pt, target)
            else:
                place_new(target)

    return out_nodes, deltas, balanced, snapped, mirrored


def _fix_symmetry_quad_xy(
    state: ProjectState,
    opts: SymmetryFixOptions,
) -> SymmetryFixResult:
    """4-Way (↔ X + ↕ Y) structure-preserving symmetry & axis straightening."""

    axis_tol, pair_tol = _default_tolerances(state, opts)
    half_w = float(state.map_width_hu) / 2.0
    half_h = float(state.map_height_hu) / 2.0
    before = measure_symmetry(state, SymmetryMode.QUAD_XY, options=opts)
    if opts.strategy is SymmetryStrategy.BALANCE_BOTH and before.is_symmetric:
        return SymmetryFixResult(
            state=state,
            report=SymmetryFixReport(mode=SymmetryMode.QUAD_XY, strategy=opts.strategy),
            before=before,
            after=before,
            changed=False,
            terrain_invalidated=False,
        )

    # For explicit one-sided mirror strategies, first mirror across the base-separating axis,
    # then balance across the perpendicular axis.
    if opts.strategy in (SymmetryStrategy.MIRROR_BE_TO_NF, SymmetryStrategy.MIRROR_NF_TO_BE):
        horizontal_bases = True
        if state.be_base is not None and state.nf_base is not None:
            horizontal_bases = abs(state.be_base.x - state.nf_base.x) >= abs(state.be_base.y - state.nf_base.y)
        primary = SymmetryMode.MIRROR_X if horizontal_bases else SymmetryMode.MIRROR_Y
        secondary = SymmetryMode.MIRROR_Y if horizontal_bases else SymmetryMode.MIRROR_X
        step1 = fix_symmetry(state, replace(opts, mode=primary))
        step2 = fix_symmetry(
            step1.state,
            replace(opts, mode=secondary, strategy=SymmetryStrategy.BALANCE_BOTH),
        )
        final_candidate = step2.state
        terrain_invalidated = generation_inputs(final_candidate) != generation_inputs(state)
        changed = (
            terrain_invalidated
            or (final_candidate.manual_props != state.manual_props)
            or (final_candidate.structures != state.structures)
            or (final_candidate.map_zones != state.map_zones)
            or (final_candidate.mprefab_instances != state.mprefab_instances)
            or (final_candidate.convex_brushes != state.convex_brushes)
            or (final_candidate.brush_entities != state.brush_entities)
            or (final_candidate.added_entities != state.added_entities)
            or (final_candidate.starter_building_overrides != state.starter_building_overrides)
        )
        final_state = (
            state
            if not changed
            else ensure_valid(replace(final_candidate, terrain_result=None) if terrain_invalidated else final_candidate)
        )
        after = measure_symmetry(final_state, SymmetryMode.QUAD_XY, options=opts)
        rep = SymmetryFixReport(
            mode=SymmetryMode.QUAD_XY,
            strategy=opts.strategy,
            bases_adjusted=step1.report.bases_adjusted + step2.report.bases_adjusted,
            bases_added=step1.report.bases_added + step2.report.bases_added,
            resources_balanced=step1.report.resources_balanced + step2.report.resources_balanced,
            resources_snapped_axis=step1.report.resources_snapped_axis + step2.report.resources_snapped_axis,
            resources_mirrored=step1.report.resources_mirrored + step2.report.resources_mirrored,
            junctions_balanced=step1.report.junctions_balanced + step2.report.junctions_balanced,
            junctions_snapped_axis=step1.report.junctions_snapped_axis + step2.report.junctions_snapped_axis,
            junctions_mirrored=step1.report.junctions_mirrored + step2.report.junctions_mirrored,
            routes_balanced=step1.report.routes_balanced + step2.report.routes_balanced,
            routes_self_symmetrized=step1.report.routes_self_symmetrized + step2.report.routes_self_symmetrized,
            routes_mirrored=step1.report.routes_mirrored + step2.report.routes_mirrored,
            plots_balanced=step1.report.plots_balanced + step2.report.plots_balanced,
            plots_snapped_axis=step1.report.plots_snapped_axis + step2.report.plots_snapped_axis,
            plots_mirrored=step1.report.plots_mirrored + step2.report.plots_mirrored,
            props_balanced=step1.report.props_balanced + step2.report.props_balanced,
            props_snapped_axis=step1.report.props_snapped_axis + step2.report.props_snapped_axis,
            props_mirrored=step1.report.props_mirrored + step2.report.props_mirrored,
            sculpts_balanced=step1.report.sculpts_balanced + step2.report.sculpts_balanced,
            sculpts_self_symmetrized=step1.report.sculpts_self_symmetrized + step2.report.sculpts_self_symmetrized,
            sculpts_mirrored=step1.report.sculpts_mirrored + step2.report.sculpts_mirrored,
            walkability_overrides_fixed=step1.report.walkability_overrides_fixed + step2.report.walkability_overrides_fixed,
            structures_balanced=step1.report.structures_balanced + step2.report.structures_balanced,
            structures_snapped_axis=step1.report.structures_snapped_axis + step2.report.structures_snapped_axis,
            structures_mirrored=step1.report.structures_mirrored + step2.report.structures_mirrored,
            map_zones_balanced=step1.report.map_zones_balanced + step2.report.map_zones_balanced,
            map_zones_snapped_axis=step1.report.map_zones_snapped_axis + step2.report.map_zones_snapped_axis,
            map_zones_mirrored=step1.report.map_zones_mirrored + step2.report.map_zones_mirrored,
            mprefabs_balanced=step1.report.mprefabs_balanced + step2.report.mprefabs_balanced,
            mprefabs_snapped_axis=step1.report.mprefabs_snapped_axis + step2.report.mprefabs_snapped_axis,
            mprefabs_mirrored=step1.report.mprefabs_mirrored + step2.report.mprefabs_mirrored,
            convex_brushes_balanced=step1.report.convex_brushes_balanced + step2.report.convex_brushes_balanced,
            convex_brushes_snapped_axis=step1.report.convex_brushes_snapped_axis + step2.report.convex_brushes_snapped_axis,
            convex_brushes_mirrored=step1.report.convex_brushes_mirrored + step2.report.convex_brushes_mirrored,
            max_shift_hu=max(step1.report.max_shift_hu, step2.report.max_shift_hu),
            warnings=step1.report.warnings + step2.report.warnings,
        )
        return SymmetryFixResult(final_state, rep, before, after, changed, terrain_invalidated)

    # BALANCE_BOTH under QUAD_XY:
    # 1) Align bases cleanly onto dominant axis (Y=0 for W<->E, X=0 for N<->S)
    max_shift = 0.0

    def track_shift(old_p: Point2D, new_p: Point2D) -> None:
        nonlocal max_shift
        d = _dist(old_p, new_p)
        if d > max_shift:
            max_shift = d

    new_be = state.be_base
    new_nf = state.nf_base
    bases_adjusted = 0
    bases_added = 0
    node_deltas: dict[tuple[EndpointKind, str], tuple[float, float]] = {}

    if state.be_base is not None and state.nf_base is not None:
        p_be = Point2D(state.be_base.x, state.be_base.y)
        p_nf = Point2D(state.nf_base.x, state.nf_base.y)
        if abs(p_be.x - p_nf.x) >= abs(p_be.y - p_nf.y):
            sx = 1.0 if p_be.x >= p_nf.x else -1.0
            dist_axis = max(0.5 * _MIN_BASE_SEPARATION_HU, 0.5 * (abs(p_be.x) + abs(p_nf.x)))
            be_pt = clamp_symmetric(Point2D(sx * dist_axis, 0.0), half_w, half_h)
            nf_pt = clamp_symmetric(Point2D(-sx * dist_axis, 0.0), half_w, half_h)
        else:
            sy = 1.0 if p_be.y >= p_nf.y else -1.0
            dist_axis = max(0.5 * _MIN_BASE_SEPARATION_HU, 0.5 * (abs(p_be.y) + abs(p_nf.y)))
            be_pt = clamp_symmetric(Point2D(0.0, sy * dist_axis), half_w, half_h)
            nf_pt = clamp_symmetric(Point2D(0.0, -sy * dist_axis), half_w, half_h)
        if _dist(p_be, be_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted += 1
            track_shift(p_be, be_pt)
        if _dist(p_nf, nf_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted += 1
            track_shift(p_nf, nf_pt)
        avg_bh = 0.5 * (float(state.be_base.base_height) + float(state.nf_base.base_height))
        both_auto = bool(state.be_base.auto_height and state.nf_base.auto_height)
        be_r, nf_r = state.be_base.radius_hu, state.nf_base.radius_hu
        avg_r = (
            0.5 * (float(be_r) + float(nf_r))
            if (be_r is not None and nf_r is not None)
            else (float(be_r) if be_r is not None else (float(nf_r) if nf_r is not None else None))
        )
        new_be = Base(Faction.BE, be_pt.x, be_pt.y, base_height=avg_bh, auto_height=both_auto, radius_hu=avg_r)
        new_nf = Base(Faction.NF, nf_pt.x, nf_pt.y, base_height=avg_bh, auto_height=both_auto, radius_hu=avg_r)
        node_deltas[(EndpointKind.BASE, Faction.BE.value)] = (be_pt.x - p_be.x, be_pt.y - p_be.y)
        node_deltas[(EndpointKind.BASE, Faction.NF.value)] = (nf_pt.x - p_nf.x, nf_pt.y - p_nf.y)
    elif state.be_base is not None:
        p_be = Point2D(state.be_base.x, state.be_base.y)
        if abs(p_be.x) >= abs(p_be.y):
            sx = 1.0 if p_be.x >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_be.x))
            be_pt, nf_pt = clamp_symmetric(Point2D(sx * d, 0.0), half_w, half_h), clamp_symmetric(Point2D(-sx * d, 0.0), half_w, half_h)
        else:
            sy = 1.0 if p_be.y >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_be.y))
            be_pt, nf_pt = clamp_symmetric(Point2D(0.0, sy * d), half_w, half_h), clamp_symmetric(Point2D(0.0, -sy * d), half_w, half_h)
        if _dist(p_be, be_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted = 1
            track_shift(p_be, be_pt)
        bases_added = 1
        be_bh = float(state.be_base.base_height)
        be_auto = bool(state.be_base.auto_height)
        be_r = state.be_base.radius_hu
        new_be = Base(Faction.BE, be_pt.x, be_pt.y, base_height=be_bh, auto_height=be_auto, radius_hu=be_r)
        new_nf = Base(Faction.NF, nf_pt.x, nf_pt.y, base_height=be_bh, auto_height=be_auto, radius_hu=be_r)
        node_deltas[(EndpointKind.BASE, Faction.BE.value)] = (be_pt.x - p_be.x, be_pt.y - p_be.y)
    elif state.nf_base is not None:
        p_nf = Point2D(state.nf_base.x, state.nf_base.y)
        if abs(p_nf.x) >= abs(p_nf.y):
            sx = 1.0 if p_nf.x >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_nf.x))
            nf_pt, be_pt = clamp_symmetric(Point2D(sx * d, 0.0), half_w, half_h), clamp_symmetric(Point2D(-sx * d, 0.0), half_w, half_h)
        else:
            sy = 1.0 if p_nf.y >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_nf.y))
            nf_pt, be_pt = clamp_symmetric(Point2D(0.0, sy * d), half_w, half_h), clamp_symmetric(Point2D(0.0, -sy * d), half_w, half_h)
        if _dist(p_nf, nf_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted = 1
            track_shift(p_nf, nf_pt)
        bases_added = 1
        nf_bh = float(state.nf_base.base_height)
        nf_auto = bool(state.nf_base.auto_height)
        nf_r = state.nf_base.radius_hu
        new_be = Base(Faction.BE, be_pt.x, be_pt.y, base_height=nf_bh, auto_height=nf_auto, radius_hu=nf_r)
        new_nf = Base(Faction.NF, nf_pt.x, nf_pt.y, base_height=nf_bh, auto_height=nf_auto, radius_hu=nf_r)
        node_deltas[(EndpointKind.BASE, Faction.NF.value)] = (nf_pt.x - p_nf.x, nf_pt.y - p_nf.y)

    # 2) Place resources & junctions into exact D2 orbits (preserving diagonal pairs as axis pairs!)
    used_ids: set[str] = (
        {r.resource_id for r in state.resources}
        | {j.junction_id for j in state.junctions}
        | {r.route_id for r in state.routes}
    )
    res_nodes, res_deltas, res_bal, res_axis, res_mir = _quad_symmetrize_nodes(
        state.resources, EndpointKind.RESOURCE, "resource-sym",
        _MIN_RESOURCE_SEPARATION_HU, axis_tol, pair_tol, half_w, half_h, used_ids, track_shift,
    )
    junc_nodes, junc_deltas, junc_bal, junc_axis, junc_mir = _quad_symmetrize_nodes(
        state.junctions, EndpointKind.JUNCTION, "junction-sym",
        _MIN_JUNCTION_SEPARATION_HU, axis_tol, pair_tol, half_w, half_h, used_ids, track_shift,
    )
    node_deltas.update(res_deltas)
    node_deltas.update(junc_deltas)

    new_node_pos: dict[tuple[EndpointKind, str], Point2D] = {}
    if new_be is not None:
        new_node_pos[(EndpointKind.BASE, Faction.BE.value)] = Point2D(new_be.x, new_be.y)
    if new_nf is not None:
        new_node_pos[(EndpointKind.BASE, Faction.NF.value)] = Point2D(new_nf.x, new_nf.y)
    for rid, pt in res_nodes:
        new_node_pos[(EndpointKind.RESOURCE, rid)] = pt
    for jid, pt in junc_nodes:
        new_node_pos[(EndpointKind.JUNCTION, jid)] = pt

    # Smoothly adjust existing route endpoints to the new D2 node positions before X+Y passes
    adjusted_routes: list[Route] = []
    for r in state.routes:
        s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
        e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
        s_pos = new_node_pos.get(s_key) if s_key else None
        e_pos = new_node_pos.get(e_key) if e_key else None
        ds = node_deltas.get(s_key, (0.0, 0.0)) if s_key else (0.0, 0.0)
        de = node_deltas.get(e_key, (0.0, 0.0)) if e_key else (0.0, 0.0)
        if r.control_points is not None:
            adj_cp = _ensure_valid_polyline(
                _propagate_endpoint_deltas(r.control_points, ds, de, half_w, half_h), s_pos, e_pos
            )
            adj_pts = _ensure_valid_polyline(evaluate_catmull_rom(adj_cp), s_pos, e_pos)
        else:
            adj_cp = None
            adj_pts = _ensure_valid_polyline(
                _propagate_endpoint_deltas(r.points, ds, de, half_w, half_h), s_pos, e_pos
            )
        adjusted_routes.append(
            Route(
                r.route_id,
                r.route_type,
                adj_pts,
                r.width_hu,
                r.start_endpoint,
                r.end_endpoint,
                adj_cp,
                height_variation=r.height_variation,
                prop_tree_multiplier=r.prop_tree_multiplier,
                prop_rock_multiplier=r.prop_rock_multiplier,
                prop_bush_multiplier=r.prop_bush_multiplier,
                floor_undulation_hu=r.floor_undulation_hu,
            )
        )

    orig_res_by_id = {r.resource_id: r for r in state.resources}
    orig_junc_by_id = {j.junction_id: j for j in state.junctions}
    staged = ensure_valid(
        replace(
            state,
            be_base=new_be,
            nf_base=new_nf,
            resources=tuple(
                Resource(
                    rid,
                    pt.x,
                    pt.y,
                    value_multiplier=orig_res_by_id[rid].value_multiplier if rid in orig_res_by_id else 1.0,
                    barracks_spot=orig_res_by_id[rid].barracks_spot if rid in orig_res_by_id else None,
                    base_height=orig_res_by_id[rid].base_height if rid in orig_res_by_id else 0.0,
                    radius_hu=orig_res_by_id[rid].radius_hu if rid in orig_res_by_id else None,
                )
                for rid, pt in sorted(res_nodes, key=lambda x: x[0])
            ),
            junctions=tuple(
                Junction(
                    jid,
                    pt.x,
                    pt.y,
                    base_height=orig_junc_by_id[jid].base_height if jid in orig_junc_by_id else 0.0,
                    radius=orig_junc_by_id[jid].radius if jid in orig_junc_by_id else None,
                    height_variation=orig_junc_by_id[jid].height_variation if jid in orig_junc_by_id else 0.0,
                    prop_tree_multiplier=orig_junc_by_id[jid].prop_tree_multiplier if jid in orig_junc_by_id else 1.0,
                    prop_rock_multiplier=orig_junc_by_id[jid].prop_rock_multiplier if jid in orig_junc_by_id else 1.0,
                    prop_bush_multiplier=orig_junc_by_id[jid].prop_bush_multiplier if jid in orig_junc_by_id else 1.0,
                    floor_undulation_hu=orig_junc_by_id[jid].floor_undulation_hu if jid in orig_junc_by_id else None,
                )
                for jid, pt in sorted(junc_nodes, key=lambda x: x[0])
            ),
            routes=tuple(adjusted_routes),
            terrain_result=None,
        )
    )

    # 3) Apply MIRROR_X then MIRROR_Y on routes, plots, props, sculpts, and walkability overrides!
    pass_x = fix_symmetry(staged, replace(opts, mode=SymmetryMode.MIRROR_X, strategy=SymmetryStrategy.BALANCE_BOTH))
    pass_y = fix_symmetry(pass_x.state, replace(opts, mode=SymmetryMode.MIRROR_Y, strategy=SymmetryStrategy.BALANCE_BOTH))
    final_candidate = pass_y.state

    terrain_invalidated = generation_inputs(final_candidate) != generation_inputs(state)
    changed = (
        terrain_invalidated
        or (final_candidate.manual_props != state.manual_props)
        or (final_candidate.structures != state.structures)
        or (final_candidate.map_zones != state.map_zones)
        or (final_candidate.mprefab_instances != state.mprefab_instances)
        or (final_candidate.convex_brushes != state.convex_brushes)
        or (final_candidate.brush_entities != state.brush_entities)
        or (final_candidate.added_entities != state.added_entities)
        or (final_candidate.starter_building_overrides != state.starter_building_overrides)
    )
    final_state = (
        state
        if not changed
        else ensure_valid(replace(final_candidate, terrain_result=None) if terrain_invalidated else final_candidate)
    )
    after = measure_symmetry(final_state, SymmetryMode.QUAD_XY, options=opts)
    report = SymmetryFixReport(
        mode=SymmetryMode.QUAD_XY,
        strategy=opts.strategy,
        bases_adjusted=bases_adjusted,
        bases_added=bases_added,
        resources_balanced=res_bal + pass_x.report.resources_balanced + pass_y.report.resources_balanced,
        resources_snapped_axis=res_axis + pass_x.report.resources_snapped_axis + pass_y.report.resources_snapped_axis,
        resources_mirrored=res_mir + pass_x.report.resources_mirrored + pass_y.report.resources_mirrored,
        junctions_balanced=junc_bal + pass_x.report.junctions_balanced + pass_y.report.junctions_balanced,
        junctions_snapped_axis=junc_axis + pass_x.report.junctions_snapped_axis + pass_y.report.junctions_snapped_axis,
        junctions_mirrored=junc_mir + pass_x.report.junctions_mirrored + pass_y.report.junctions_mirrored,
        routes_balanced=pass_x.report.routes_balanced + pass_y.report.routes_balanced,
        routes_self_symmetrized=pass_x.report.routes_self_symmetrized + pass_y.report.routes_self_symmetrized,
        routes_mirrored=pass_x.report.routes_mirrored + pass_y.report.routes_mirrored,
        plots_balanced=pass_x.report.plots_balanced + pass_y.report.plots_balanced,
        plots_snapped_axis=pass_x.report.plots_snapped_axis + pass_y.report.plots_snapped_axis,
        plots_mirrored=pass_x.report.plots_mirrored + pass_y.report.plots_mirrored,
        props_balanced=pass_x.report.props_balanced + pass_y.report.props_balanced,
        props_snapped_axis=pass_x.report.props_snapped_axis + pass_y.report.props_snapped_axis,
        props_mirrored=pass_x.report.props_mirrored + pass_y.report.props_mirrored,
        sculpts_balanced=pass_x.report.sculpts_balanced + pass_y.report.sculpts_balanced,
        sculpts_self_symmetrized=pass_x.report.sculpts_self_symmetrized + pass_y.report.sculpts_self_symmetrized,
        sculpts_mirrored=pass_x.report.sculpts_mirrored + pass_y.report.sculpts_mirrored,
        walkability_overrides_fixed=pass_x.report.walkability_overrides_fixed + pass_y.report.walkability_overrides_fixed,
        structures_balanced=pass_x.report.structures_balanced + pass_y.report.structures_balanced,
        structures_snapped_axis=pass_x.report.structures_snapped_axis + pass_y.report.structures_snapped_axis,
        structures_mirrored=pass_x.report.structures_mirrored + pass_y.report.structures_mirrored,
        map_zones_balanced=pass_x.report.map_zones_balanced + pass_y.report.map_zones_balanced,
        map_zones_snapped_axis=pass_x.report.map_zones_snapped_axis + pass_y.report.map_zones_snapped_axis,
        map_zones_mirrored=pass_x.report.map_zones_mirrored + pass_y.report.map_zones_mirrored,
        mprefabs_balanced=pass_x.report.mprefabs_balanced + pass_y.report.mprefabs_balanced,
        mprefabs_snapped_axis=pass_x.report.mprefabs_snapped_axis + pass_y.report.mprefabs_snapped_axis,
        mprefabs_mirrored=pass_x.report.mprefabs_mirrored + pass_y.report.mprefabs_mirrored,
        convex_brushes_balanced=pass_x.report.convex_brushes_balanced + pass_y.report.convex_brushes_balanced,
        convex_brushes_snapped_axis=pass_x.report.convex_brushes_snapped_axis + pass_y.report.convex_brushes_snapped_axis,
        convex_brushes_mirrored=pass_x.report.convex_brushes_mirrored + pass_y.report.convex_brushes_mirrored,
        max_shift_hu=max(max_shift, pass_x.report.max_shift_hu, pass_y.report.max_shift_hu),
        warnings=tuple(dict.fromkeys((*pass_x.report.warnings, *pass_y.report.warnings))),
    )
    return SymmetryFixResult(final_state, report, before, after, changed, terrain_invalidated)


def fix_symmetry(
    state: ProjectState,
    options: SymmetryFixOptions | None = None,
) -> SymmetryFixResult:
    """Return a validated, symmetrically balanced ``ProjectState`` without destroying structure."""

    ensure_valid(state)
    opts = options or SymmetryFixOptions()
    mode = resolve_symmetry_mode(state, opts.mode)
    if mode is SymmetryMode.QUAD_XY:
        return _fix_symmetry_quad_xy(state, opts)
    return _fix_symmetry_single(state, mode, opts)
