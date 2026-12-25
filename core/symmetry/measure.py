"""Symmetry measurement and human-readable report formatting."""

from __future__ import annotations

from dataclasses import replace

from ..layout import EndpointKind, Faction, Point2D, Route
from ..project_state import ProjectState
from ..validation import ensure_valid
from .geometry import (
    _curve_max_distance,
    _default_tolerances,
    _dist,
    _mirror_faction_for_mode,
    _mode_swaps_factions,
    axis_distance,
    resolve_symmetry_mode,
    symmetric_yaw,
    transform_point,
)
from .added_entities import AddedEntitySymmetryMetrics, measure_added_entities_symmetry
from .convex_brushes import ConvexBrushSymmetryMetrics, measure_convex_brushes_symmetry
from .map_zones import MapZoneSymmetryMetrics, measure_map_zones_symmetry
from .mprefabs import MprefabSymmetryMetrics, measure_mprefabs_symmetry
from .matching import (
    _make_topo_penalty,
    _match_bipartite_min_cost,
    _match_points_involution,
    _match_route_group,
    _match_sculpt_strokes,
    _node_topology_signature,
)
from .types import (
    SymmetryFixOptions,
    SymmetryFixReport,
    SymmetryMeasurement,
    SymmetryMode,
    _MIN_JUNCTION_SEPARATION_HU,
    _MIN_OVERRIDE_SEPARATION_HU,
    _MIN_PLOT_SEPARATION_HU,
    _MIN_PROP_SEPARATION_HU,
    _MIN_RESOURCE_SEPARATION_HU,
)

def measure_symmetry(
    state: ProjectState,
    mode: SymmetryMode = SymmetryMode.OFF,
    *,
    options: SymmetryFixOptions | None = None,
) -> SymmetryMeasurement:
    """Measure current geometric & structural symmetry without modifying ``state``."""

    ensure_valid(state)
    opts = options or SymmetryFixOptions(mode=mode)
    resolved = resolve_symmetry_mode(state, mode if mode is not SymmetryMode.OFF else opts.mode)
    if resolved is SymmetryMode.QUAD_XY:
        mx = measure_symmetry(state, SymmetryMode.MIRROR_X, options=replace(opts, mode=SymmetryMode.MIRROR_X))
        my = measure_symmetry(state, SymmetryMode.MIRROR_Y, options=replace(opts, mode=SymmetryMode.MIRROR_Y))
        # Base error for QUAD_XY: distance from horizontal/vertical alignment
        base_err: float | None = None
        if state.be_base is not None and state.nf_base is not None:
            p_be = Point2D(state.be_base.x, state.be_base.y)
            p_nf = Point2D(state.nf_base.x, state.nf_base.y)
            if abs(p_be.x - p_nf.x) >= abs(p_be.y - p_nf.y):
                ax = 0.5 * (abs(p_be.x) + abs(p_nf.x))
                sx = 1.0 if p_be.x >= p_nf.x else -1.0
                base_err = max(_dist(p_be, Point2D(sx * ax, 0.0)), _dist(p_nf, Point2D(-sx * ax, 0.0)))
            else:
                ay = 0.5 * (abs(p_be.y) + abs(p_nf.y))
                sy = 1.0 if p_be.y >= p_nf.y else -1.0
                base_err = max(_dist(p_be, Point2D(0.0, sy * ay)), _dist(p_nf, Point2D(0.0, -sy * ay)))
        return SymmetryMeasurement(
            mode=SymmetryMode.QUAD_XY,
            base_error_hu=base_err,
            unmatched_bases=max(mx.unmatched_bases, my.unmatched_bases),
            max_resource_error_hu=max(mx.max_resource_error_hu, my.max_resource_error_hu),
            max_junction_error_hu=max(mx.max_junction_error_hu, my.max_junction_error_hu),
            max_route_error_hu=max(mx.max_route_error_hu, my.max_route_error_hu),
            max_route_width_error_hu=max(mx.max_route_width_error_hu, my.max_route_width_error_hu),
            max_plot_error_hu=max(mx.max_plot_error_hu, my.max_plot_error_hu),
            max_prop_error_hu=max(mx.max_prop_error_hu, my.max_prop_error_hu),
            max_prop_yaw_error_deg=max(mx.max_prop_yaw_error_deg, my.max_prop_yaw_error_deg),
            max_sculpt_error_hu=max(mx.max_sculpt_error_hu, my.max_sculpt_error_hu),
            max_walkability_override_error_hu=max(mx.max_walkability_override_error_hu, my.max_walkability_override_error_hu),
            unmatched_resources=max(mx.unmatched_resources, my.unmatched_resources),
            unmatched_junctions=max(mx.unmatched_junctions, my.unmatched_junctions),
            unmatched_routes=max(mx.unmatched_routes, my.unmatched_routes),
            unmatched_plots=max(mx.unmatched_plots, my.unmatched_plots),
            unmatched_props=max(mx.unmatched_props, my.unmatched_props),
            unmatched_sculpts=max(mx.unmatched_sculpts, my.unmatched_sculpts),
            unmatched_walkability_overrides=max(mx.unmatched_walkability_overrides, my.unmatched_walkability_overrides),
            max_structure_error_hu=max(mx.max_structure_error_hu, my.max_structure_error_hu),
            max_structure_yaw_error_deg=max(mx.max_structure_yaw_error_deg, my.max_structure_yaw_error_deg),
            unmatched_structures=max(mx.unmatched_structures, my.unmatched_structures),
            max_map_zone_error_hu=max(mx.max_map_zone_error_hu, my.max_map_zone_error_hu),
            unmatched_map_zones=max(mx.unmatched_map_zones, my.unmatched_map_zones),
            map_zone_attribute_mismatches=max(mx.map_zone_attribute_mismatches, my.map_zone_attribute_mismatches),
            max_mprefab_error_hu=max(mx.max_mprefab_error_hu, my.max_mprefab_error_hu),
            max_mprefab_yaw_error_deg=max(mx.max_mprefab_yaw_error_deg, my.max_mprefab_yaw_error_deg),
            unmatched_mprefabs=max(mx.unmatched_mprefabs, my.unmatched_mprefabs),
            mprefab_counterpart_mismatches=max(mx.mprefab_counterpart_mismatches, my.mprefab_counterpart_mismatches),
            max_convex_brush_error_hu=max(mx.max_convex_brush_error_hu, my.max_convex_brush_error_hu),
            unmatched_convex_brushes=max(mx.unmatched_convex_brushes, my.unmatched_convex_brushes),
            max_added_entity_error_hu=max(mx.max_added_entity_error_hu, my.max_added_entity_error_hu),
            unmatched_added_entities=max(mx.unmatched_added_entities, my.unmatched_added_entities),
        )
    axis_tol, pair_tol = _default_tolerances(state, opts)
    degree, base_adj = _node_topology_signature(state)

    # Bases
    unmatched_bases = 0
    base_error_hu: float | None = None
    node_partner: dict[tuple[EndpointKind, str], tuple[EndpointKind, str]] = {}
    swaps_factions = _mode_swaps_factions(resolved, state.be_base, state.nf_base)
    if state.be_base is not None and state.nf_base is not None:
        p_be = Point2D(state.be_base.x, state.be_base.y)
        p_nf = Point2D(state.nf_base.x, state.nf_base.y)
        if swaps_factions:
            base_error_hu = max(
                0.5 * _dist(p_be, transform_point(p_nf, resolved)),
                0.5 * abs(float(state.be_base.base_height) - float(state.nf_base.base_height)),
            )
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.NF.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.BE.value)
        else:
            # Bases lie on the symmetry axis itself (e.g., BE & NF on Y=0 measured under MIRROR_Y)
            base_error_hu = max(axis_distance(p_be, resolved), axis_distance(p_nf, resolved))
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.BE.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.NF.value)
    elif state.be_base is not None or state.nf_base is not None:
        unmatched_bases = 1

    # Resources
    res_sorted = sorted(state.resources, key=lambda r: r.resource_id)
    res_ids = [r.resource_id for r in res_sorted]
    res_pts = [Point2D(r.x, r.y) for r in res_sorted]
    res_match = _match_points_involution(
        res_ids, res_pts, resolved,
        axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_RESOURCE_SEPARATION_HU,
        topo_penalty_fn=_make_topo_penalty(EndpointKind.RESOURCE, res_ids, degree, base_adj),
    )
    max_res_err = 0.0
    for i, j in res_match.pairs:
        max_res_err = max(max_res_err, 0.5 * _dist(res_pts[i], transform_point(res_pts[j], resolved)))
        node_partner[(EndpointKind.RESOURCE, res_ids[i])] = (EndpointKind.RESOURCE, res_ids[j])
        node_partner[(EndpointKind.RESOURCE, res_ids[j])] = (EndpointKind.RESOURCE, res_ids[i])
    for i in res_match.axis_indices:
        max_res_err = max(max_res_err, axis_distance(res_pts[i], resolved))
        node_partner[(EndpointKind.RESOURCE, res_ids[i])] = (EndpointKind.RESOURCE, res_ids[i])

    # Junctions
    junc_sorted = sorted(state.junctions, key=lambda j: j.junction_id)
    junc_ids = [j.junction_id for j in junc_sorted]
    junc_pts = [Point2D(j.x, j.y) for j in junc_sorted]
    junc_match = _match_points_involution(
        junc_ids, junc_pts, resolved,
        axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_JUNCTION_SEPARATION_HU,
        topo_penalty_fn=_make_topo_penalty(EndpointKind.JUNCTION, junc_ids, degree, base_adj),
    )
    max_junc_err = 0.0
    for i, j in junc_match.pairs:
        max_junc_err = max(max_junc_err, 0.5 * _dist(junc_pts[i], transform_point(junc_pts[j], resolved)))
        node_partner[(EndpointKind.JUNCTION, junc_ids[i])] = (EndpointKind.JUNCTION, junc_ids[j])
        node_partner[(EndpointKind.JUNCTION, junc_ids[j])] = (EndpointKind.JUNCTION, junc_ids[i])
    for i in junc_match.axis_indices:
        max_junc_err = max(max_junc_err, axis_distance(junc_pts[i], resolved))
        node_partner[(EndpointKind.JUNCTION, junc_ids[i])] = (EndpointKind.JUNCTION, junc_ids[i])

    # Routes
    r_paired, r_self, r_unmatched = _match_route_group(
        state.routes, resolved, pair_tol=pair_tol, axis_tol=axis_tol, node_partner=node_partner
    )
    max_route_err = 0.0
    max_width_err = 0.0
    for ra, rb, rev_b in r_paired:
        pb = tuple(reversed(rb.points)) if rev_b else rb.points
        tb = tuple(transform_point(p, resolved) for p in pb)
        max_route_err = max(max_route_err, 0.5 * _curve_max_distance(ra.points, tb))
        max_width_err = max(max_width_err, abs(ra.width_hu - rb.width_hu))
        if ra.route_type is not rb.route_type:
            max_width_err = max(max_width_err, 1.0)
    for r, kind in r_self:
        if kind == "axis":
            max_route_err = max(max_route_err, max(axis_distance(p, resolved) for p in r.points))
        else:
            tr = tuple(transform_point(p, resolved) for p in reversed(r.points))
            max_route_err = max(max_route_err, 0.5 * _curve_max_distance(r.points, tr))

    # Build plots
    be_plots = sorted((p for p in state.build_plots if p.faction is Faction.BE), key=lambda p: p.plot_id)
    nf_plots = sorted((p for p in state.build_plots if p.faction is Faction.NF), key=lambda p: p.plot_id)
    sh_plots = sorted((p for p in state.build_plots if p.faction is None), key=lambda p: p.plot_id)
    max_plot_err = 0.0
    unmatched_plots = 0
    if swaps_factions:
        bp_matched, bp_un_be, bp_un_nf = _match_bipartite_min_cost(
            [p.plot_id for p in be_plots], [Point2D(p.x, p.y) for p in be_plots],
            [p.plot_id for p in nf_plots], [Point2D(p.x, p.y) for p in nf_plots],
            resolved, pair_tol=pair_tol,
        )
        for i, j in bp_matched:
            max_plot_err = max(
                max_plot_err,
                0.5 * _dist(Point2D(be_plots[i].x, be_plots[i].y), transform_point(Point2D(nf_plots[j].x, nf_plots[j].y), resolved)),
                0.5 * abs(be_plots[i].radius_hu - nf_plots[j].radius_hu),
            )
        unmatched_plots += len(bp_un_be) + len(bp_un_nf)
    else:
        for group in (be_plots, nf_plots):
            gm = _match_points_involution(
                [p.plot_id for p in group], [Point2D(p.x, p.y) for p in group],
                resolved, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
            )
            for i, j in gm.pairs:
                max_plot_err = max(
                    max_plot_err,
                    0.5 * _dist(Point2D(group[i].x, group[i].y), transform_point(Point2D(group[j].x, group[j].y), resolved)),
                    0.5 * abs(group[i].radius_hu - group[j].radius_hu),
                )
            for i in gm.axis_indices:
                max_plot_err = max(max_plot_err, axis_distance(Point2D(group[i].x, group[i].y), resolved))
            unmatched_plots += len(gm.unmatched_indices)
    sh_match = _match_points_involution(
        [p.plot_id for p in sh_plots], [Point2D(p.x, p.y) for p in sh_plots],
        resolved, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
    )
    for i, j in sh_match.pairs:
        max_plot_err = max(
            max_plot_err,
            0.5 * _dist(Point2D(sh_plots[i].x, sh_plots[i].y), transform_point(Point2D(sh_plots[j].x, sh_plots[j].y), resolved)),
            0.5 * abs(sh_plots[i].radius_hu - sh_plots[j].radius_hu),
        )
    for i in sh_match.axis_indices:
        max_plot_err = max(max_plot_err, axis_distance(Point2D(sh_plots[i].x, sh_plots[i].y), resolved))
    unmatched_plots += len(sh_match.unmatched_indices)

    # Manual props
    max_prop_err = 0.0
    max_prop_yaw_err = 0.0
    unmatched_props = 0
    if opts.include_manual_props and state.manual_props:
        prop_pair_tol = min(1024.0, pair_tol)
        prop_axis_tol = min(192.0, axis_tol)
        by_kind: dict[str, list[ManualProp]] = {}
        for pr in sorted(state.manual_props, key=lambda p: p.prop_id):
            by_kind.setdefault(pr.kind_id, []).append(pr)
        for kind_props in by_kind.values():
            pm = _match_points_involution(
                [p.prop_id for p in kind_props], [Point2D(p.x, p.y) for p in kind_props],
                resolved, axis_tol=prop_axis_tol, pair_tol=prop_pair_tol, min_pair_sep=_MIN_PROP_SEPARATION_HU,
            )
            for i, j in pm.pairs:
                pa, pb = kind_props[i], kind_props[j]
                max_prop_err = max(
                    max_prop_err,
                    0.5 * _dist(Point2D(pa.x, pa.y), transform_point(Point2D(pb.x, pb.y), resolved)),
                    0.5 * abs(pa.z_offset_hu - pb.z_offset_hu),
                )
                expected_yaw_b = symmetric_yaw(pa.yaw_degrees, resolved)
                diff_yaw = abs((float(pb.yaw_degrees) - expected_yaw_b + 180.0) % 360.0 - 180.0)
                max_prop_yaw_err = max(max_prop_yaw_err, 0.5 * diff_yaw)
                if pa.variant != pb.variant or abs(float(pa.scale) - float(pb.scale)) > 1e-4:
                    max_prop_yaw_err = max(max_prop_yaw_err, 1.0)
            for i in pm.axis_indices:
                max_prop_err = max(max_prop_err, axis_distance(Point2D(kind_props[i].x, kind_props[i].y), resolved))
            unmatched_props += len(pm.unmatched_indices)

    # Sculpt strokes
    max_sculpt_err = 0.0
    unmatched_sculpts = 0
    if opts.include_sculpt_strokes and state.terrain_settings.sculpt_strokes:
        sp, ss, su = _match_sculpt_strokes(state.terrain_settings.sculpt_strokes, resolved, axis_tol)
        strokes = state.terrain_settings.sculpt_strokes
        for i, j, rev in sp:
            sa, sb = strokes[i], strokes[j]
            pb = tuple(reversed(sb.points)) if rev else sb.points
            tb = tuple(transform_point(p, resolved) for p in pb)
            max_sculpt_err = max(
                max_sculpt_err,
                0.5 * _curve_max_distance(sa.points, tb, samples=9),
                0.5 * abs(sa.radius_hu - sb.radius_hu),
                0.5 * abs(sa.strength - sb.strength),
            )
        for i, kind in ss:
            if kind == "axis":
                max_sculpt_err = max(max_sculpt_err, max(axis_distance(p, resolved) for p in strokes[i].points))
            else:
                tr = tuple(transform_point(p, resolved) for p in reversed(strokes[i].points))
                max_sculpt_err = max(max_sculpt_err, 0.5 * _curve_max_distance(strokes[i].points, tr, samples=9))
        unmatched_sculpts = len(su)

    # Walkability overrides
    max_override_err = 0.0
    unmatched_overrides = 0
    if opts.include_walkability_overrides and state.terrain_settings.walkability_overrides:
        for flag in (True, False):
            ov = [(idx, Point2D(x, y)) for idx, (x, y, w) in enumerate(state.terrain_settings.walkability_overrides) if w is flag]
            om = _match_points_involution(
                [str(i) for i, _ in ov], [pt for _, pt in ov],
                resolved, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_OVERRIDE_SEPARATION_HU,
            )
            pts_o = [pt for _, pt in ov]
            for i, j in om.pairs:
                max_override_err = max(max_override_err, 0.5 * _dist(pts_o[i], transform_point(pts_o[j], resolved)))
            for i in om.axis_indices:
                max_override_err = max(max_override_err, axis_distance(pts_o[i], resolved))
            unmatched_overrides += len(om.unmatched_indices)

    # Structures
    max_struct_err = 0.0
    max_struct_yaw_err = 0.0
    unmatched_structs = 0
    if state.structures:
        from ..structures import structure_symmetric_yaw

        by_skind: dict[object, list] = {}
        for st in sorted(state.structures, key=lambda item: item.structure_id):
            by_skind.setdefault(st.kind, []).append(st)
        for kind_structs in by_skind.values():
            sm = _match_points_involution(
                [s.structure_id for s in kind_structs],
                [Point2D(s.x, s.y) for s in kind_structs],
                resolved,
                axis_tol=axis_tol,
                pair_tol=pair_tol,
                min_pair_sep=64.0,
            )
            for i, j in sm.pairs:
                sa, sb = kind_structs[i], kind_structs[j]
                max_struct_err = max(
                    max_struct_err,
                    0.5 * _dist(Point2D(sa.x, sa.y), transform_point(Point2D(sb.x, sb.y), resolved)),
                    0.5 * abs(sa.length_hu - sb.length_hu),
                    0.5 * abs(sa.width_hu - sb.width_hu),
                    0.5 * abs(sa.height_hu - sb.height_hu),
                    0.5 * abs(sa.z_offset_hu - sb.z_offset_hu),
                )
                expected_yaw_b = structure_symmetric_yaw(sa.kind, sa.yaw_degrees, resolved)
                diff_yaw = abs((float(sb.yaw_degrees) - expected_yaw_b + 180.0) % 360.0 - 180.0)
                max_struct_yaw_err = max(max_struct_yaw_err, 0.5 * diff_yaw)
                expected_fac_b = _mirror_faction_for_mode(sa.faction, resolved, state.be_base, state.nf_base)
                if sb.faction is not expected_fac_b:
                    max_struct_yaw_err = max(max_struct_yaw_err, 1.0)
            for i in sm.axis_indices:
                st = kind_structs[i]
                max_struct_err = max(max_struct_err, axis_distance(Point2D(st.x, st.y), resolved))
            unmatched_structs += len(sm.unmatched_indices)

    # Map zones (clips, Empires brush entities, bot nav zones)
    mz_metrics = (
        measure_map_zones_symmetry(
            state.map_zones,
            resolved,
            be_base=state.be_base,
            nf_base=state.nf_base,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            half_w=float(state.map_width_hu) / 2.0,
            half_h=float(state.map_height_hu) / 2.0,
        )
        if (opts.include_map_zones and state.map_zones)
        else MapZoneSymmetryMetrics()
    )

    mp_metrics = (
        measure_mprefabs_symmetry(
            state.mprefab_instances,
            state.mprefab_definitions,
            resolved,
            be_base=state.be_base,
            nf_base=state.nf_base,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
        )
        if (opts.include_mprefabs and state.mprefab_instances)
        else MprefabSymmetryMetrics()
    )

    cb_metrics = (
        measure_convex_brushes_symmetry(
            state.convex_brushes,
            resolved,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            brush_entities=state.brush_entities,
        )
        if (opts.include_convex_brushes and state.convex_brushes)
        else ConvexBrushSymmetryMetrics()
    )

    ae_metrics = (
        measure_added_entities_symmetry(
            state.added_entities,
            resolved,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
        )
        if state.added_entities
        else AddedEntitySymmetryMetrics()
    )

    return SymmetryMeasurement(
        mode=resolved,
        base_error_hu=base_error_hu,
        unmatched_bases=unmatched_bases,
        max_resource_error_hu=max_res_err,
        max_junction_error_hu=max_junc_err,
        max_route_error_hu=max_route_err,
        max_route_width_error_hu=max_width_err,
        max_plot_error_hu=max_plot_err,
        max_prop_error_hu=max_prop_err,
        max_prop_yaw_error_deg=max_prop_yaw_err,
        max_sculpt_error_hu=max_sculpt_err,
        max_walkability_override_error_hu=max_override_err,
        unmatched_resources=len(res_match.unmatched_indices),
        unmatched_junctions=len(junc_match.unmatched_indices),
        unmatched_routes=len(r_unmatched),
        unmatched_plots=unmatched_plots,
        unmatched_props=unmatched_props,
        unmatched_sculpts=unmatched_sculpts,
        unmatched_walkability_overrides=unmatched_overrides,
        max_structure_error_hu=max_struct_err,
        max_structure_yaw_error_deg=max_struct_yaw_err,
        unmatched_structures=unmatched_structs,
        max_map_zone_error_hu=mz_metrics.max_error_hu,
        unmatched_map_zones=mz_metrics.unmatched,
        map_zone_attribute_mismatches=mz_metrics.attribute_mismatches,
        max_mprefab_error_hu=mp_metrics.max_error_hu,
        max_mprefab_yaw_error_deg=mp_metrics.max_yaw_error_deg,
        unmatched_mprefabs=mp_metrics.unmatched,
        mprefab_counterpart_mismatches=mp_metrics.counterpart_mismatches,
        max_convex_brush_error_hu=cb_metrics.max_error_hu,
        unmatched_convex_brushes=cb_metrics.unmatched,
        max_added_entity_error_hu=ae_metrics.max_error_hu,
        unmatched_added_entities=ae_metrics.unmatched,
    )


def format_symmetry_report(report: SymmetryFixReport) -> str:
    """Human-readable single-line summary for UI status bar."""

    mode_label = {
        SymmetryMode.POINT_180: "180°",
        SymmetryMode.MIRROR_X: "Mirror X",
        SymmetryMode.MIRROR_Y: "Mirror Y",
        SymmetryMode.QUAD_XY: "4-Way (↔ X + ↕ Y)",
        SymmetryMode.OFF: "Auto",
    }[report.mode]
    parts: list[str] = []
    if report.bases_adjusted or report.bases_added:
        items = []
        if report.bases_adjusted:
            items.append(f"{report.bases_adjusted} balanced")
        if report.bases_added:
            items.append(f"{report.bases_added} mirrored")
        parts.append(f"bases ({', '.join(items)})")
    for label, bal, snap, mir in (
        ("resources", report.resources_balanced, report.resources_snapped_axis, report.resources_mirrored),
        ("junctions", report.junctions_balanced, report.junctions_snapped_axis, report.junctions_mirrored),
        ("routes", report.routes_balanced, report.routes_self_symmetrized, report.routes_mirrored),
        ("plots", report.plots_balanced, report.plots_snapped_axis, report.plots_mirrored),
        ("props", report.props_balanced, report.props_snapped_axis, report.props_mirrored),
        ("structures", report.structures_balanced, report.structures_snapped_axis, report.structures_mirrored),
        ("map zones", report.map_zones_balanced, report.map_zones_snapped_axis, report.map_zones_mirrored),
        ("prefabs", report.mprefabs_balanced, report.mprefabs_snapped_axis, report.mprefabs_mirrored),
        ("sculpts", report.sculpts_balanced, report.sculpts_self_symmetrized, report.sculpts_mirrored),
    ):
        sub = []
        if bal:
            sub.append(f"{bal} balanced")
        if snap:
            sub.append(f"{snap} center" if label != "routes" else f"{snap} centered")
        if mir:
            sub.append(f"{mir} mirrored")
        if sub:
            parts.append(f"{label} ({', '.join(sub)})")
    if report.walkability_overrides_fixed:
        parts.append(f"{report.walkability_overrides_fixed} walkability overrides")
    summary = ", ".join(parts) if parts else "layout aligned"
    shift_str = f" · max shift {report.max_shift_hu:.0f} HU" if report.max_shift_hu > 0.5 else ""
    warn_str = f" · Warning: {report.warnings[0]}" if report.warnings else ""
    return f"Fixed {mode_label} symmetry: {summary}{shift_str}. Ctrl+Z to undo.{warn_str}"
