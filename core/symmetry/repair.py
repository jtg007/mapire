"""Single-axis/point symmetry repair implementation (POINT_180, MIRROR_X, MIRROR_Y)."""

from __future__ import annotations

from dataclasses import replace

from ..layout import (
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    Junction,
    ManualProp,
    Point2D,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
)
from ..project_state import ProjectState, generation_inputs
from ..terrain_settings import LAYOUT_SHAPED_STYLES, SculptKind, SculptStroke
from ..validation import ensure_valid
from .geometry import (
    _curve_max_distance,
    _default_tolerances,
    _dist,
    _ensure_valid_polyline,
    _mirror_faction,
    _mirror_faction_for_mode,
    _mode_swaps_factions,
    _next_id,
    _propagate_endpoint_deltas,
    _sample_polyline,
    _symmetrize_paired_route_geometry,
    _symmetrize_self_route_geometry,
    average_symmetric_yaw,
    axis_distance,
    clamp_symmetric,
    evaluate_catmull_rom,
    project_to_axis,
    symmetric_yaw,
    transform_point,
)
from .added_entities import repair_added_entities_symmetry
from .convex_brushes import repair_convex_brushes_symmetry
from .map_zones import repair_map_zones_symmetry
from .mprefabs import repair_mprefabs_symmetry
from .matching import (
    _make_topo_penalty,
    _match_bipartite_min_cost,
    _match_points_involution,
    _match_route_group,
    _match_sculpt_strokes,
    _node_topology_signature,
    _route_is_axis_hugging,
    _side_sign,
    _source_half_polyline,
)
from .measure import measure_symmetry
from .types import (
    SymmetryFixOptions,
    SymmetryFixReport,
    SymmetryFixResult,
    SymmetryMode,
    SymmetryStrategy,
    _MIN_BASE_SEPARATION_HU,
    _MIN_JUNCTION_SEPARATION_HU,
    _MIN_OVERRIDE_SEPARATION_HU,
    _MIN_PLOT_SEPARATION_HU,
    _MIN_PROP_SEPARATION_HU,
    _MIN_RESOURCE_SEPARATION_HU,
    _SYMMETRY_TOL_HU,
)


def _fix_symmetry_single(
    state: ProjectState,
    mode: SymmetryMode,
    opts: SymmetryFixOptions,
) -> SymmetryFixResult:
    """Repair symmetry for a single involution mode (POINT_180, MIRROR_X, or MIRROR_Y)."""

    axis_tol, pair_tol = _default_tolerances(state, opts)
    half_w = float(state.map_width_hu) / 2.0
    half_h = float(state.map_height_hu) / 2.0

    before = measure_symmetry(state, mode, options=opts)
    if opts.strategy is SymmetryStrategy.BALANCE_BOTH and before.is_symmetric:
        # Check if yaw/variant/override details also already match
        report = SymmetryFixReport(mode=mode, strategy=opts.strategy)
        return SymmetryFixResult(
            state=state,
            report=report,
            before=before,
            after=before,
            changed=False,
            terrain_invalidated=False,
        )

    warnings: list[str] = []
    max_shift = 0.0

    def track_shift(old_p: Point2D, new_p: Point2D) -> None:
        nonlocal max_shift
        d = _dist(old_p, new_p)
        if d > max_shift:
            max_shift = d

    # Track ALL used IDs across resources, routes, junctions, plots, props to guarantee zero validation clashes
    used_node_route_ids: set[str] = (
        {r.resource_id for r in state.resources}
        | {j.junction_id for j in state.junctions}
        | {r.route_id for r in state.routes}
    )
    used_plot_ids: set[str] = {p.plot_id for p in state.build_plots}
    used_prop_ids: set[str] = {p.prop_id for p in state.manual_props}

    node_partner: dict[tuple[EndpointKind, str], tuple[EndpointKind, str]] = {}
    node_pos: dict[tuple[EndpointKind, str], Point2D] = {}
    node_delta: dict[tuple[EndpointKind, str], tuple[float, float]] = {}

    is_mirror_one = opts.strategy in (SymmetryStrategy.MIRROR_BE_TO_NF, SymmetryStrategy.MIRROR_NF_TO_BE)
    source_faction = Faction.BE if opts.strategy is SymmetryStrategy.MIRROR_BE_TO_NF else Faction.NF
    source_base = state.be_base if source_faction is Faction.BE else state.nf_base
    target_base = state.nf_base if source_faction is Faction.BE else state.be_base

    # ------------------------------------------------------------------ 1. Bases
    new_be = state.be_base
    new_nf = state.nf_base
    bases_adjusted = 0
    bases_added = 0
    swaps_factions = _mode_swaps_factions(mode, state.be_base, state.nf_base)
    bases_self_on_axis = (
        not swaps_factions
        and state.be_base is not None
        and state.nf_base is not None
        and axis_distance(Point2D(state.be_base.x, state.be_base.y), mode) <= _SYMMETRY_TOL_HU
        and axis_distance(Point2D(state.nf_base.x, state.nf_base.y), mode) <= _SYMMETRY_TOL_HU
    )

    if bases_self_on_axis:
        pass
    elif is_mirror_one:
        if source_base is not None:
            p_src = clamp_symmetric(Point2D(source_base.x, source_base.y), half_w, half_h)
            p_dst = clamp_symmetric(transform_point(p_src, mode), half_w, half_h)
            if _dist(p_src, p_dst) < _MIN_BASE_SEPARATION_HU:
                warnings.append(
                    f"Source base {source_faction.value} lies too close to the {mode.value} symmetry axis — bases unchanged."
                )
            else:
                src_bh = float(source_base.base_height)
                src_auto = bool(source_base.auto_height)
                src_rad = source_base.radius_hu
                if source_faction is Faction.BE:
                    new_be = Base(Faction.BE, p_src.x, p_src.y, base_height=src_bh, auto_height=src_auto, radius_hu=src_rad)
                    new_nf = Base(Faction.NF, p_dst.x, p_dst.y, base_height=src_bh, auto_height=src_auto, radius_hu=src_rad)
                    if state.nf_base is None:
                        bases_added += 1
                    elif _dist(Point2D(state.nf_base.x, state.nf_base.y), p_dst) > _SYMMETRY_TOL_HU:
                        bases_adjusted += 1
                        track_shift(Point2D(state.nf_base.x, state.nf_base.y), p_dst)
                else:
                    new_nf = Base(Faction.NF, p_src.x, p_src.y, base_height=src_bh, auto_height=src_auto, radius_hu=src_rad)
                    new_be = Base(Faction.BE, p_dst.x, p_dst.y, base_height=src_bh, auto_height=src_auto, radius_hu=src_rad)
                    if state.be_base is None:
                        bases_added += 1
                    elif _dist(Point2D(state.be_base.x, state.be_base.y), p_dst) > _SYMMETRY_TOL_HU:
                        bases_adjusted += 1
                        track_shift(Point2D(state.be_base.x, state.be_base.y), p_dst)
        elif target_base is not None:
            warnings.append(
                f"Cannot mirror from {source_faction.value} because {source_faction.value} base is not placed — bases unchanged."
            )
    else:
        if state.be_base is not None and state.nf_base is not None:
            p_be = Point2D(state.be_base.x, state.be_base.y)
            p_nf = Point2D(state.nf_base.x, state.nf_base.y)
            t_nf = transform_point(p_nf, mode)
            avg_be = clamp_symmetric(Point2D(0.5 * (p_be.x + t_nf.x), 0.5 * (p_be.y + t_nf.y)), half_w, half_h)
            avg_nf = clamp_symmetric(transform_point(avg_be, mode), half_w, half_h)
            if _dist(avg_be, avg_nf) < _MIN_BASE_SEPARATION_HU:
                warnings.append(
                    f"Selected {mode.value} axis passes between/through BE and NF bases — skipped base collapse."
                )
            else:
                if _dist(p_be, avg_be) > _SYMMETRY_TOL_HU:
                    bases_adjusted += 1
                    track_shift(p_be, avg_be)
                if _dist(p_nf, avg_nf) > _SYMMETRY_TOL_HU:
                    bases_adjusted += 1
                    track_shift(p_nf, avg_nf)
                avg_bh = 0.5 * (float(state.be_base.base_height) + float(state.nf_base.base_height))
                both_auto = bool(state.be_base.auto_height and state.nf_base.auto_height)
                be_r, nf_r = state.be_base.radius_hu, state.nf_base.radius_hu
                avg_r = (
                    0.5 * (float(be_r) + float(nf_r))
                    if (be_r is not None and nf_r is not None)
                    else (float(be_r) if be_r is not None else (float(nf_r) if nf_r is not None else None))
                )
                new_be = Base(Faction.BE, avg_be.x, avg_be.y, base_height=avg_bh, auto_height=both_auto, radius_hu=avg_r)
                new_nf = Base(Faction.NF, avg_nf.x, avg_nf.y, base_height=avg_bh, auto_height=both_auto, radius_hu=avg_r)
        elif state.be_base is not None:
            p_be = clamp_symmetric(Point2D(state.be_base.x, state.be_base.y), half_w, half_h)
            p_nf = clamp_symmetric(transform_point(p_be, mode), half_w, half_h)
            if _dist(p_be, p_nf) >= _MIN_BASE_SEPARATION_HU:
                be_bh = float(state.be_base.base_height)
                be_auto = bool(state.be_base.auto_height)
                be_r = state.be_base.radius_hu
                new_be = Base(Faction.BE, p_be.x, p_be.y, base_height=be_bh, auto_height=be_auto, radius_hu=be_r)
                new_nf = Base(Faction.NF, p_nf.x, p_nf.y, base_height=be_bh, auto_height=be_auto, radius_hu=be_r)
                bases_added = 1
            else:
                warnings.append("BE base sits on the symmetry axis — could not mirror NF base without overlap.")
        elif state.nf_base is not None:
            p_nf = clamp_symmetric(Point2D(state.nf_base.x, state.nf_base.y), half_w, half_h)
            p_be = clamp_symmetric(transform_point(p_nf, mode), half_w, half_h)
            if _dist(p_be, p_nf) >= _MIN_BASE_SEPARATION_HU:
                nf_bh = float(state.nf_base.base_height)
                nf_auto = bool(state.nf_base.auto_height)
                nf_r = state.nf_base.radius_hu
                new_be = Base(Faction.BE, p_be.x, p_be.y, base_height=nf_bh, auto_height=nf_auto, radius_hu=nf_r)
                new_nf = Base(Faction.NF, p_nf.x, p_nf.y, base_height=nf_bh, auto_height=nf_auto, radius_hu=nf_r)
                bases_added = 1
            else:
                warnings.append("NF base sits on the symmetry axis — could not mirror BE base without overlap.")

    if new_be is not None:
        key_be = (EndpointKind.BASE, Faction.BE.value)
        node_pos[key_be] = Point2D(new_be.x, new_be.y)
        old_be = Point2D(state.be_base.x, state.be_base.y) if state.be_base is not None else node_pos[key_be]
        node_delta[key_be] = (new_be.x - old_be.x, new_be.y - old_be.y)
    if new_nf is not None:
        key_nf = (EndpointKind.BASE, Faction.NF.value)
        node_pos[key_nf] = Point2D(new_nf.x, new_nf.y)
        old_nf = Point2D(state.nf_base.x, state.nf_base.y) if state.nf_base is not None else node_pos[key_nf]
        node_delta[key_nf] = (new_nf.x - old_nf.x, new_nf.y - old_nf.y)
    if new_be is not None and new_nf is not None:
        if bases_self_on_axis:
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.BE.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.NF.value)
        else:
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.NF.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.BE.value)

    # ------------------------------------------------------------------ 2. Resources & Junctions
    degree, base_adj = _node_topology_signature(state)

    def _symmetrize_nodes(
        items: Sequence[Resource] | Sequence[Junction],
        kind: EndpointKind,
        id_prefix: str,
        min_sep: float,
    ) -> tuple[list[tuple[str, Point2D]], int, int, int, dict[str, str]]:
        """Return (new_nodes, balanced_count, axis_count, mirrored_count, old_to_new_id_map)."""

        sorted_items = sorted(items, key=lambda item: item.id)
        ids = [item.id for item in sorted_items]
        pts = [Point2D(item.x, item.y) for item in sorted_items]
        out_nodes: list[tuple[str, Point2D]] = []
        balanced = 0
        snapped = 0
        mirrored = 0
        old_to_new: dict[str, str] = {}

        if is_mirror_one:
            placed_axis: list[Point2D] = []
            source_kept: list[tuple[str, Point2D]] = []
            target_existing: list[tuple[str, Point2D]] = []
            for item_id, pt in zip(ids, pts):
                side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
                if side == 0:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    if all(_dist(proj, p) >= min_sep for p in placed_axis):
                        placed_axis.append(proj)
                        out_nodes.append((item_id, proj))
                        old_to_new[item_id] = item_id
                        key = (kind, item_id)
                        node_partner[key] = key
                        node_pos[key] = proj
                        node_delta[key] = (proj.x - pt.x, proj.y - pt.y)
                        if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                            snapped += 1
                            track_shift(pt, proj)
                elif side > 0:
                    clamped = clamp_symmetric(pt, half_w, half_h)
                    source_kept.append((item_id, clamped))
                else:
                    target_existing.append((item_id, pt))

            # Match existing target-side IDs cleanly when close to mirrored positions (stable IDs!)
            used_target_ids: set[str] = set()
            for src_id, src_pt in source_kept:
                dst_pt = clamp_symmetric(transform_point(src_pt, mode), half_w, half_h)
                # Prefer reusing closest unused target ID within pair_tol
                best_tgt: tuple[float, str, Point2D] | None = None
                for tid, tpt in target_existing:
                    if tid in used_target_ids:
                        continue
                    d = _dist(tpt, dst_pt)
                    if d <= pair_tol and (best_tgt is None or d < best_tgt[0]):
                        best_tgt = (d, tid, tpt)
                if best_tgt is not None:
                    d_old, dst_id, old_tpt = best_tgt
                    used_target_ids.add(dst_id)
                    if d_old > _SYMMETRY_TOL_HU:
                        balanced += 1
                        track_shift(old_tpt, dst_pt)
                    old_to_new[dst_id] = dst_id
                else:
                    dst_id = _next_id(id_prefix, used_node_route_ids)
                    mirrored += 1

                out_nodes.append((src_id, src_pt))
                out_nodes.append((dst_id, dst_pt))
                old_to_new[src_id] = src_id
                ks = (kind, src_id)
                kd = (kind, dst_id)
                node_partner[ks] = kd
                node_partner[kd] = ks
                node_pos[ks] = src_pt
                node_pos[kd] = dst_pt
                node_delta[ks] = (0.0, 0.0)
                node_delta[kd] = (0.0, 0.0)
            return out_nodes, balanced, snapped, mirrored, old_to_new

        match = _match_points_involution(
            ids, pts, mode,
            axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=min_sep,
            topo_penalty_fn=_make_topo_penalty(kind, ids, degree, base_adj),
        )
        for i, j in match.pairs:
            pi, pj = pts[i], pts[j]
            tj = transform_point(pj, mode)
            new_i = clamp_symmetric(Point2D(0.5 * (pi.x + tj.x), 0.5 * (pi.y + tj.y)), half_w, half_h)
            new_j = clamp_symmetric(transform_point(new_i, mode), half_w, half_h)
            if _dist(pi, new_i) > _SYMMETRY_TOL_HU or _dist(pj, new_j) > _SYMMETRY_TOL_HU:
                balanced += 2
                track_shift(pi, new_i)
                track_shift(pj, new_j)
            id_i, id_j = ids[i], ids[j]
            out_nodes.append((id_i, new_i))
            out_nodes.append((id_j, new_j))
            old_to_new[id_i] = id_i
            old_to_new[id_j] = id_j
            ki, kj = (kind, id_i), (kind, id_j)
            node_partner[ki] = kj
            node_partner[kj] = ki
            node_pos[ki] = new_i
            node_pos[kj] = new_j
            node_delta[ki] = (new_i.x - pi.x, new_i.y - pi.y)
            node_delta[kj] = (new_j.x - pj.x, new_j.y - pj.y)

        for i in match.axis_indices:
            pi = pts[i]
            proj = clamp_symmetric(project_to_axis(pi, mode), half_w, half_h)
            if _dist(pi, proj) > _SYMMETRY_TOL_HU:
                snapped += 1
                track_shift(pi, proj)
            id_i = ids[i]
            out_nodes.append((id_i, proj))
            old_to_new[id_i] = id_i
            ki = (kind, id_i)
            node_partner[ki] = ki
            node_pos[ki] = proj
            node_delta[ki] = (proj.x - pi.x, proj.y - pi.y)

        for i in match.unmatched_indices:
            pi = clamp_symmetric(pts[i], half_w, half_h)
            partner_pt = clamp_symmetric(transform_point(pi, mode), half_w, half_h)
            id_i = ids[i]
            partner_id = _next_id(id_prefix, used_node_route_ids)
            mirrored += 1
            out_nodes.append((id_i, pi))
            out_nodes.append((partner_id, partner_pt))
            old_to_new[id_i] = id_i
            ki, kj = (kind, id_i), (kind, partner_id)
            node_partner[ki] = kj
            node_partner[kj] = ki
            node_pos[ki] = pi
            node_pos[kj] = partner_pt
            node_delta[ki] = (pi.x - pts[i].x, pi.y - pts[i].y)
            node_delta[kj] = (0.0, 0.0)

        return out_nodes, balanced, snapped, mirrored, old_to_new

    res_nodes, res_bal, res_axis, res_mir, res_id_map = _symmetrize_nodes(
        state.resources, EndpointKind.RESOURCE, "resource-sym", _MIN_RESOURCE_SEPARATION_HU
    )
    junc_nodes, junc_bal, junc_axis, junc_mir, junc_id_map = _symmetrize_nodes(
        state.junctions, EndpointKind.JUNCTION, "junction-sym", _MIN_JUNCTION_SEPARATION_HU
    )

    orig_res_by_id = {r.resource_id: r for r in state.resources}
    orig_junc_by_id = {j.junction_id: j for j in state.junctions}

    def _avg_optional(a: float | None, b: float | None) -> float | None:
        if a is not None and b is not None:
            return 0.5 * (float(a) + float(b))
        if a is not None:
            return float(a)
        if b is not None:
            return float(b)
        return None

    def _resource_meta(rid: str, pt: Point2D) -> tuple[float, bool | None, float, float | None]:
        orig = orig_res_by_id.get(rid)
        partner_key = node_partner.get((EndpointKind.RESOURCE, rid))
        partner_orig = orig_res_by_id.get(partner_key[1]) if partner_key is not None else None
        if is_mirror_one:
            side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
            if side >= 0 and orig is not None:
                return orig.value_multiplier, orig.barracks_spot, float(orig.base_height), orig.radius_hu
            if side < 0 and partner_orig is not None:
                return (
                    partner_orig.value_multiplier,
                    partner_orig.barracks_spot,
                    float(partner_orig.base_height),
                    partner_orig.radius_hu,
                )
        if orig is not None and partner_orig is not None and partner_orig.resource_id != orig.resource_id:
            avg_bh = 0.5 * (float(orig.base_height) + float(partner_orig.base_height))
            return (
                orig.value_multiplier,
                orig.barracks_spot,
                avg_bh,
                _avg_optional(orig.radius_hu, partner_orig.radius_hu),
            )
        if orig is not None:
            return orig.value_multiplier, orig.barracks_spot, float(orig.base_height), orig.radius_hu
        if partner_orig is not None:
            return (
                partner_orig.value_multiplier,
                partner_orig.barracks_spot,
                float(partner_orig.base_height),
                partner_orig.radius_hu,
            )
        return 1.0, None, 0.0, None

    def _junction_meta(
        jid: str, pt: Point2D
    ) -> tuple[float, float | None, float, float, float, float, float | None]:
        orig = orig_junc_by_id.get(jid)
        partner_key = node_partner.get((EndpointKind.JUNCTION, jid))
        partner_orig = orig_junc_by_id.get(partner_key[1]) if partner_key is not None else None
        if is_mirror_one:
            side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
            if side >= 0 and orig is not None:
                return (
                    float(orig.base_height),
                    orig.radius,
                    float(orig.height_variation),
                    float(orig.prop_tree_multiplier),
                    float(orig.prop_rock_multiplier),
                    float(orig.prop_bush_multiplier),
                    orig.floor_undulation_hu,
                )
            if side < 0 and partner_orig is not None:
                return (
                    float(partner_orig.base_height),
                    partner_orig.radius,
                    float(partner_orig.height_variation),
                    float(partner_orig.prop_tree_multiplier),
                    float(partner_orig.prop_rock_multiplier),
                    float(partner_orig.prop_bush_multiplier),
                    partner_orig.floor_undulation_hu,
                )
        if orig is not None and partner_orig is not None and partner_orig.junction_id != orig.junction_id:
            return (
                0.5 * (float(orig.base_height) + float(partner_orig.base_height)),
                _avg_optional(orig.radius, partner_orig.radius),
                0.5 * (float(orig.height_variation) + float(partner_orig.height_variation)),
                0.5 * (float(orig.prop_tree_multiplier) + float(partner_orig.prop_tree_multiplier)),
                0.5 * (float(orig.prop_rock_multiplier) + float(partner_orig.prop_rock_multiplier)),
                0.5 * (float(orig.prop_bush_multiplier) + float(partner_orig.prop_bush_multiplier)),
                _avg_optional(orig.floor_undulation_hu, partner_orig.floor_undulation_hu),
            )
        if orig is not None:
            return (
                float(orig.base_height),
                orig.radius,
                float(orig.height_variation),
                float(orig.prop_tree_multiplier),
                float(orig.prop_rock_multiplier),
                float(orig.prop_bush_multiplier),
                orig.floor_undulation_hu,
            )
        if partner_orig is not None:
            return (
                float(partner_orig.base_height),
                partner_orig.radius,
                float(partner_orig.height_variation),
                float(partner_orig.prop_tree_multiplier),
                float(partner_orig.prop_rock_multiplier),
                float(partner_orig.prop_bush_multiplier),
                partner_orig.floor_undulation_hu,
            )
        return 0.0, None, 0.0, 1.0, 1.0, 1.0, None

    def _route_tuning(route: Route) -> dict[str, object]:
        return {
            "prop_tree_multiplier": route.prop_tree_multiplier,
            "prop_rock_multiplier": route.prop_rock_multiplier,
            "prop_bush_multiplier": route.prop_bush_multiplier,
            "floor_undulation_hu": route.floor_undulation_hu,
        }

    new_resources = tuple(
        Resource(
            rid,
            pt.x,
            pt.y,
            value_multiplier=meta[0],
            barracks_spot=meta[1],
            base_height=meta[2],
            radius_hu=meta[3],
        )
        for rid, pt in sorted(res_nodes, key=lambda x: x[0])
        for meta in (_resource_meta(rid, pt),)
    )
    new_junctions = tuple(
        Junction(
            jid,
            pt.x,
            pt.y,
            base_height=meta[0],
            radius=meta[1],
            height_variation=meta[2],
            prop_tree_multiplier=meta[3],
            prop_rock_multiplier=meta[4],
            prop_bush_multiplier=meta[5],
            floor_undulation_hu=meta[6],
        )
        for jid, pt in sorted(junc_nodes, key=lambda x: x[0])
        for meta in (_junction_meta(jid, pt),)
    )

    # ------------------------------------------------------------------ 3. Routes
    new_routes: list[Route] = []
    routes_balanced = 0
    routes_self_sym = 0
    routes_mirrored = 0

    if is_mirror_one:
        valid_endpoints = set(node_pos.keys())
        # Keep source-side routes & cross-axis bridges; drop target-side-only routes
        for r in sorted(state.routes, key=lambda item: item.route_id):
            if r.start_endpoint is None or r.end_endpoint is None:
                s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
                e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
                if (s_key is not None and s_key not in valid_endpoints) or (
                    e_key is not None and e_key not in valid_endpoints
                ):
                    continue
                s_pos = node_pos.get(s_key) if s_key else None
                e_pos = node_pos.get(e_key) if e_key else None
                mid = _sample_polyline(r.points, 0.5)
                side = _side_sign(mid, mode, source_base, target_base, source_faction, axis_tol)
                if side == 0 and _route_is_axis_hugging(r.points, mode, axis_tol):
                    axis_pts = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.points],
                        s_pos, e_pos,
                    )
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            axis_pts,
                            r.width_hu,
                            r.start_endpoint,
                            r.end_endpoint,
                            None,
                            height_variation=r.height_variation,
                            **_route_tuning(r),
                        )
                    )
                    routes_self_sym += 1
                elif side >= 0:
                    clamped = _ensure_valid_polyline([clamp_symmetric(p, half_w, half_h) for p in r.points], s_pos, e_pos)
                    cp = (
                        _ensure_valid_polyline([clamp_symmetric(p, half_w, half_h) for p in r.control_points], s_pos, e_pos)
                        if r.control_points is not None
                        else None
                    )
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            clamped,
                            r.width_hu,
                            r.start_endpoint,
                            r.end_endpoint,
                            cp,
                            height_variation=r.height_variation,
                            **_route_tuning(r),
                        )
                    )
                    ps = node_partner.get(s_key) if s_key else None
                    pe = node_partner.get(e_key) if e_key else None
                    if (s_key is None or ps is not None) and (e_key is None or pe is not None):
                        mir_id = _next_id("route-sym", used_node_route_ids)
                        mir_pts = tuple(transform_point(p, mode) for p in clamped)
                        mir_cp = tuple(transform_point(p, mode) for p in cp) if cp is not None else None
                        mir_start = RouteEndpoint(ps[0], ps[1]) if ps is not None else None
                        mir_end = RouteEndpoint(pe[0], pe[1]) if pe is not None else None
                        new_routes.append(
                            Route(
                                mir_id,
                                r.route_type,
                                mir_pts,
                                r.width_hu,
                                mir_start,
                                mir_end,
                                mir_cp,
                                height_variation=r.height_variation,
                                **_route_tuning(r),
                            )
                        )
                        routes_mirrored += 1
                continue

            s_key = (r.start_endpoint.kind, r.start_endpoint.node_id)
            e_key = (r.end_endpoint.kind, r.end_endpoint.node_id)
            s_ok = s_key in valid_endpoints
            e_ok = e_key in valid_endpoints
            s_pt = node_pos.get(s_key, r.points[0])
            e_pt = node_pos.get(e_key, r.points[-1])
            s_side = _side_sign(s_pt, mode, source_base, target_base, source_faction, axis_tol)
            e_side = _side_sign(e_pt, mode, source_base, target_base, source_faction, axis_tol)

            # Both on axis -> axis road or bow
            if s_side == 0 and e_side == 0 and s_ok and e_ok:
                if _route_is_axis_hugging(r.points, mode, axis_tol):
                    axis_pts = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.points],
                        s_pt, e_pt,
                    )
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            axis_pts,
                            r.width_hu,
                            r.start_endpoint,
                            r.end_endpoint,
                            None,
                            height_variation=r.height_variation,
                            **_route_tuning(r),
                        )
                    )
                    routes_self_sym += 1
                else:
                    mid_side = _side_sign(_sample_polyline(r.points, 0.5), mode, source_base, target_base, source_faction, axis_tol)
                    if mid_side >= 0:
                        pts_a = _ensure_valid_polyline(r.points, s_pt, e_pt)
                        cp_a = _ensure_valid_polyline(r.control_points, s_pt, e_pt) if r.control_points is not None else None
                        if cp_a is not None:
                            pts_a = _ensure_valid_polyline(evaluate_catmull_rom(cp_a), s_pt, e_pt)
                        new_routes.append(
                            Route(
                                r.route_id,
                                r.route_type,
                                pts_a,
                                r.width_hu,
                                r.start_endpoint,
                                r.end_endpoint,
                                cp_a,
                                height_variation=r.height_variation,
                                **_route_tuning(r),
                            )
                        )
                        mir_id = _next_id("route-sym", used_node_route_ids)
                        mir_pts = tuple(transform_point(p, mode) for p in pts_a)
                        mir_cp = tuple(transform_point(p, mode) for p in cp_a) if cp_a is not None else None
                        new_routes.append(
                            Route(
                                mir_id,
                                r.route_type,
                                mir_pts,
                                r.width_hu,
                                r.start_endpoint,
                                r.end_endpoint,
                                mir_cp,
                                height_variation=r.height_variation,
                                **_route_tuning(r),
                            )
                        )
                        routes_mirrored += 1
                continue

            # Both in source half (or source + axis)
            if s_side >= 0 and e_side >= 0 and s_ok and e_ok:
                ps_key = node_partner[s_key]
                pe_key = node_partner[e_key]
                pts_a = _propagate_endpoint_deltas(r.points, node_delta.get(s_key, (0.0, 0.0)), node_delta.get(e_key, (0.0, 0.0)), half_w, half_h)
                cp_a = (
                    _ensure_valid_polyline(
                        _propagate_endpoint_deltas(r.control_points, node_delta.get(s_key, (0.0, 0.0)), node_delta.get(e_key, (0.0, 0.0)), half_w, half_h),
                        s_pt, e_pt,
                    )
                    if r.control_points is not None
                    else None
                )
                if cp_a is not None:
                    pts_a = _ensure_valid_polyline(evaluate_catmull_rom(cp_a), s_pt, e_pt)
                else:
                    pts_a = _ensure_valid_polyline(pts_a, s_pt, e_pt)
                new_routes.append(
                    Route(
                        r.route_id,
                        r.route_type,
                        pts_a,
                        r.width_hu,
                        r.start_endpoint,
                        r.end_endpoint,
                        cp_a,
                        height_variation=r.height_variation,
                        **_route_tuning(r),
                    )
                )
                mir_id = _next_id("route-sym", used_node_route_ids)
                mir_pts = tuple(transform_point(p, mode) for p in pts_a)
                mir_cp = tuple(transform_point(p, mode) for p in cp_a) if cp_a is not None else None
                new_routes.append(
                    Route(
                        mir_id,
                        r.route_type,
                        mir_pts,
                        r.width_hu,
                        RouteEndpoint(ps_key[0], ps_key[1]),
                        RouteEndpoint(pe_key[0], pe_key[1]),
                        mir_cp,
                        height_variation=r.height_variation,
                        **_route_tuning(r),
                    )
                )
                routes_mirrored += 1
                continue

            # Cross-axis bridge route (one endpoint in source half, one in target half)
            if (s_side > 0 and e_side < 0) or (s_side < 0 and e_side > 0):
                src_is_start = s_side > 0
                src_key = s_key if src_is_start else e_key
                dst_key = e_key if src_is_start else s_key
                if src_key not in valid_endpoints or src_key not in node_partner:
                    continue
                oriented_pts = list(r.points) if src_is_start else list(reversed(r.points))
                prefix = _source_half_polyline(oriented_pts, mode, source_base, target_base, source_faction, axis_tol)
                src_pos = node_pos[src_key]
                partner_key = node_partner[src_key]
                partner_pos = node_pos[partner_key]
                prefix[0] = src_pos
                # Build symmetric bridge from src_key -> partner_key
                mir_suffix = [transform_point(p, mode) for p in reversed(prefix[:-1])]
                full_pts = _ensure_valid_polyline(prefix + mir_suffix, src_pos, partner_pos)
                # Preserve original endpoint orientation if dst was already partner_key
                if dst_key == partner_key or True:
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            full_pts,
                            r.width_hu,
                            RouteEndpoint(src_key[0], src_key[1]),
                            RouteEndpoint(partner_key[0], partner_key[1]),
                            None,
                            height_variation=r.height_variation,
                            **_route_tuning(r),
                        )
                    )
                    routes_self_sym += 1
    else:
        r_paired, r_self, r_unmatched = _match_route_group(
            state.routes, mode, pair_tol=pair_tol, axis_tol=axis_tol, node_partner=node_partner
        )

        # Case 1: Self-symmetric routes (bridge or axis)
        for r, kind in r_self:
            s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
            e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
            s_pos = node_pos.get(s_key) if s_key else None
            e_pos = node_pos.get(e_key) if e_key else None

            if kind == "axis":
                if r.control_points is not None:
                    new_cp = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.control_points],
                        s_pos, e_pos,
                    )
                    new_pts = _ensure_valid_polyline(evaluate_catmull_rom(new_cp), s_pos, e_pos)
                else:
                    new_cp = None
                    new_pts = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.points],
                        s_pos, e_pos,
                    )
            else:
                new_pts, new_cp = _symmetrize_self_route_geometry(
                    r.points, r.control_points, mode, half_w, half_h, s_pos, e_pos
                )

            shift = _curve_max_distance(r.points, new_pts)
            if shift > _SYMMETRY_TOL_HU:
                routes_self_sym += 1
                max_shift = max(max_shift, shift)
            new_routes.append(
                Route(
                    r.route_id,
                    r.route_type,
                    new_pts,
                    r.width_hu,
                    r.start_endpoint,
                    r.end_endpoint,
                    new_cp,
                    height_variation=r.height_variation,
                    **_route_tuning(r),
                )
            )

        # Case 2: Paired routes
        for ra, rb, rev_b in r_paired:
            sa_key = (ra.start_endpoint.kind, ra.start_endpoint.node_id) if ra.start_endpoint else None
            ea_key = (ra.end_endpoint.kind, ra.end_endpoint.node_id) if ra.end_endpoint else None
            start_a = node_pos.get(sa_key) if sa_key else None
            end_a = node_pos.get(ea_key) if ea_key else None

            pts_b_al = tuple(reversed(rb.points)) if rev_b else rb.points
            cp_b_al = (
                (tuple(reversed(rb.control_points)) if rev_b else rb.control_points)
                if rb.control_points is not None
                else None
            )
            new_pts_a, new_cp_a, new_pts_b_al, new_cp_b_al = _symmetrize_paired_route_geometry(
                ra.points, ra.control_points, pts_b_al, cp_b_al, mode, half_w, half_h, start_a, end_a
            )
            new_pts_b = tuple(reversed(new_pts_b_al)) if rev_b else new_pts_b_al
            new_cp_b = (
                (tuple(reversed(new_cp_b_al)) if rev_b else new_cp_b_al)
                if new_cp_b_al is not None
                else None
            )
            avg_width = 0.5 * (float(ra.width_hu) + float(rb.width_hu))
            avg_hv = 0.5 * (float(ra.height_variation) + float(rb.height_variation))
            avg_tree_m = 0.5 * (float(ra.prop_tree_multiplier) + float(rb.prop_tree_multiplier))
            avg_rock_m = 0.5 * (float(ra.prop_rock_multiplier) + float(rb.prop_rock_multiplier))
            avg_bush_m = 0.5 * (float(ra.prop_bush_multiplier) + float(rb.prop_bush_multiplier))
            avg_undul = _avg_optional(ra.floor_undulation_hu, rb.floor_undulation_hu)
            unified_type = RouteType.MAIN if (ra.route_type is RouteType.MAIN or rb.route_type is RouteType.MAIN) else RouteType.SIDE

            shift_a = _curve_max_distance(ra.points, new_pts_a)
            shift_b = _curve_max_distance(rb.points, new_pts_b)
            if (
                shift_a > _SYMMETRY_TOL_HU
                or shift_b > _SYMMETRY_TOL_HU
                or abs(ra.width_hu - avg_width) > _SYMMETRY_TOL_HU
                or abs(ra.height_variation - avg_hv) > _SYMMETRY_TOL_HU
                or abs(ra.prop_tree_multiplier - avg_tree_m) > _SYMMETRY_TOL_HU
                or abs(ra.prop_rock_multiplier - avg_rock_m) > _SYMMETRY_TOL_HU
                or abs(ra.prop_bush_multiplier - avg_bush_m) > _SYMMETRY_TOL_HU
                or ra.floor_undulation_hu != avg_undul
                or rb.floor_undulation_hu != avg_undul
                or ra.route_type is not unified_type
                or rb.route_type is not unified_type
            ):
                routes_balanced += 2
                max_shift = max(max_shift, shift_a, shift_b)

            new_routes.append(
                Route(
                    ra.route_id,
                    unified_type,
                    new_pts_a,
                    avg_width,
                    ra.start_endpoint,
                    ra.end_endpoint,
                    new_cp_a,
                    height_variation=avg_hv,
                    prop_tree_multiplier=avg_tree_m,
                    prop_rock_multiplier=avg_rock_m,
                    prop_bush_multiplier=avg_bush_m,
                    floor_undulation_hu=avg_undul,
                )
            )
            new_routes.append(
                Route(
                    rb.route_id,
                    unified_type,
                    new_pts_b,
                    avg_width,
                    rb.start_endpoint,
                    rb.end_endpoint,
                    new_cp_b,
                    height_variation=avg_hv,
                    prop_tree_multiplier=avg_tree_m,
                    prop_rock_multiplier=avg_rock_m,
                    prop_bush_multiplier=avg_bush_m,
                    floor_undulation_hu=avg_undul,
                )
            )

        # Case 3: Unmatched routes -> smoothly preserve + mirror counterpart
        for r in r_unmatched:
            s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
            e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
            s_pos = node_pos.get(s_key) if s_key else None
            e_pos = node_pos.get(e_key) if e_key else None
            ds = node_delta.get(s_key, (0.0, 0.0)) if s_key else (0.0, 0.0)
            de = node_delta.get(e_key, (0.0, 0.0)) if e_key else (0.0, 0.0)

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

            new_routes.append(
                Route(
                    r.route_id,
                    r.route_type,
                    adj_pts,
                    r.width_hu,
                    r.start_endpoint,
                    r.end_endpoint,
                    adj_cp,
                    height_variation=r.height_variation,
                    **_route_tuning(r),
                )
            )

            # Build mirrored counterpart
            ps = node_partner.get(s_key) if s_key else None
            pe = node_partner.get(e_key) if e_key else None
            if (s_key is None or ps is not None) and (e_key is None or pe is not None):
                mir_id = _next_id("route-sym", used_node_route_ids)
                mir_pts = tuple(transform_point(p, mode) for p in adj_pts)
                mir_cp = tuple(transform_point(p, mode) for p in adj_cp) if adj_cp is not None else None
                mir_start = RouteEndpoint(ps[0], ps[1]) if ps is not None else None
                mir_end = RouteEndpoint(pe[0], pe[1]) if pe is not None else None
                new_routes.append(
                    Route(
                        mir_id,
                        r.route_type,
                        mir_pts,
                        r.width_hu,
                        mir_start,
                        mir_end,
                        mir_cp,
                        height_variation=r.height_variation,
                        **_route_tuning(r),
                    )
                )
                routes_mirrored += 1

    new_routes.sort(key=lambda r: r.route_id)

    # ------------------------------------------------------------------ 4. Build plots
    new_plots: list[BuildPlot] = []
    plots_balanced = 0
    plots_snapped = 0
    plots_mirrored = 0

    if is_mirror_one:
        placed_axis_plots: list[Point2D] = []
        for plot in sorted(state.build_plots, key=lambda p: p.plot_id):
            pt = Point2D(plot.x, plot.y)
            side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
            if plot.faction is None and side == 0:
                proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                if all(_dist(proj, p) >= _MIN_PLOT_SEPARATION_HU for p in placed_axis_plots):
                    placed_axis_plots.append(proj)
                    new_plots.append(BuildPlot(plot.plot_id, proj.x, proj.y, plot.radius_hu, None))
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        plots_snapped += 1
                        track_shift(pt, proj)
            elif plot.faction is source_faction or (plot.faction is None and side > 0):
                clamped = clamp_symmetric(pt, half_w, half_h)
                mir_pt = clamp_symmetric(transform_point(clamped, mode), half_w, half_h)
                new_plots.append(BuildPlot(plot.plot_id, clamped.x, clamped.y, plot.radius_hu, plot.faction))
                mir_id = _next_id("plot-sym", used_plot_ids)
                new_plots.append(BuildPlot(mir_id, mir_pt.x, mir_pt.y, plot.radius_hu, _mirror_faction(plot.faction)))
                plots_mirrored += 1
    else:
        be_plots = sorted((p for p in state.build_plots if p.faction is Faction.BE), key=lambda p: p.plot_id)
        nf_plots = sorted((p for p in state.build_plots if p.faction is Faction.NF), key=lambda p: p.plot_id)
        sh_plots = sorted((p for p in state.build_plots if p.faction is None), key=lambda p: p.plot_id)

        if swaps_factions:
            bp_matched, bp_un_be, bp_un_nf = _match_bipartite_min_cost(
                [p.plot_id for p in be_plots], [Point2D(p.x, p.y) for p in be_plots],
                [p.plot_id for p in nf_plots], [Point2D(p.x, p.y) for p in nf_plots],
                mode, pair_tol=pair_tol,
            )
            for i, j in bp_matched:
                pa, pb = be_plots[i], nf_plots[j]
                p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
                tb = transform_point(p_b, mode)
                avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
                avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                avg_r = 0.5 * (pa.radius_hu + pb.radius_hu)
                if _dist(p_a, avg_a) > _SYMMETRY_TOL_HU or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU or abs(pa.radius_hu - avg_r) > _SYMMETRY_TOL_HU:
                    plots_balanced += 2
                    track_shift(p_a, avg_a)
                    track_shift(p_b, avg_b)
                new_plots.append(BuildPlot(pa.plot_id, avg_a.x, avg_a.y, avg_r, Faction.BE))
                new_plots.append(BuildPlot(pb.plot_id, avg_b.x, avg_b.y, avg_r, Faction.NF))
            for idx_list, src_list in ((bp_un_be, be_plots), (bp_un_nf, nf_plots)):
                for i in idx_list:
                    p = src_list[i]
                    pt = clamp_symmetric(Point2D(p.x, p.y), half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    new_plots.append(BuildPlot(p.plot_id, pt.x, pt.y, p.radius_hu, p.faction))
                    new_plots.append(BuildPlot(_next_id("plot-sym", used_plot_ids), mpt.x, mpt.y, p.radius_hu, _mirror_faction(p.faction)))
                    plots_mirrored += 1
        else:
            for fac, fac_plots in ((Faction.BE, be_plots), (Faction.NF, nf_plots)):
                fm = _match_points_involution(
                    [p.plot_id for p in fac_plots], [Point2D(p.x, p.y) for p in fac_plots],
                    mode, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
                )
                for i, j in fm.pairs:
                    pa, pb = fac_plots[i], fac_plots[j]
                    p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
                    tb = transform_point(p_b, mode)
                    avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
                    avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                    avg_r = 0.5 * (pa.radius_hu + pb.radius_hu)
                    if _dist(p_a, avg_a) > _SYMMETRY_TOL_HU or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU or abs(pa.radius_hu - avg_r) > _SYMMETRY_TOL_HU:
                        plots_balanced += 2
                        track_shift(p_a, avg_a)
                        track_shift(p_b, avg_b)
                    new_plots.append(BuildPlot(pa.plot_id, avg_a.x, avg_a.y, avg_r, fac))
                    new_plots.append(BuildPlot(pb.plot_id, avg_b.x, avg_b.y, avg_r, fac))
                for i in fm.axis_indices:
                    p = fac_plots[i]
                    pt = Point2D(p.x, p.y)
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        plots_snapped += 1
                        track_shift(pt, proj)
                    new_plots.append(BuildPlot(p.plot_id, proj.x, proj.y, p.radius_hu, fac))
                for i in fm.unmatched_indices:
                    p = fac_plots[i]
                    pt = clamp_symmetric(Point2D(p.x, p.y), half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    new_plots.append(BuildPlot(p.plot_id, pt.x, pt.y, p.radius_hu, fac))
                    new_plots.append(BuildPlot(_next_id("plot-sym", used_plot_ids), mpt.x, mpt.y, p.radius_hu, fac))
                    plots_mirrored += 1

        sh_match = _match_points_involution(
            [p.plot_id for p in sh_plots], [Point2D(p.x, p.y) for p in sh_plots],
            mode, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
        )
        for i, j in sh_match.pairs:
            pa, pb = sh_plots[i], sh_plots[j]
            p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
            tb = transform_point(p_b, mode)
            avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
            avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
            avg_r = 0.5 * (pa.radius_hu + pb.radius_hu)
            if _dist(p_a, avg_a) > _SYMMETRY_TOL_HU or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU or abs(pa.radius_hu - avg_r) > _SYMMETRY_TOL_HU:
                plots_balanced += 2
                track_shift(p_a, avg_a)
                track_shift(p_b, avg_b)
            new_plots.append(BuildPlot(pa.plot_id, avg_a.x, avg_a.y, avg_r, None))
            new_plots.append(BuildPlot(pb.plot_id, avg_b.x, avg_b.y, avg_r, None))
        for i in sh_match.axis_indices:
            p = sh_plots[i]
            pt = Point2D(p.x, p.y)
            proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
            if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                plots_snapped += 1
                track_shift(pt, proj)
            new_plots.append(BuildPlot(p.plot_id, proj.x, proj.y, p.radius_hu, None))
        for i in sh_match.unmatched_indices:
            p = sh_plots[i]
            pt = clamp_symmetric(Point2D(p.x, p.y), half_w, half_h)
            mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
            new_plots.append(BuildPlot(p.plot_id, pt.x, pt.y, p.radius_hu, None))
            new_plots.append(BuildPlot(_next_id("plot-sym", used_plot_ids), mpt.x, mpt.y, p.radius_hu, None))
            plots_mirrored += 1

    new_plots.sort(key=lambda p: p.plot_id)

    # ------------------------------------------------------------------ 5. Manual props
    new_props: tuple[ManualProp, ...] = state.manual_props
    props_balanced = 0
    props_snapped = 0
    props_mirrored = 0

    if opts.include_manual_props and state.manual_props:
        prop_list: list[ManualProp] = []
        prop_pair_tol = min(1024.0, pair_tol)
        prop_axis_tol = min(192.0, axis_tol)
        if is_mirror_one:
            for pr in sorted(state.manual_props, key=lambda p: p.prop_id):
                pt = Point2D(pr.x, pr.y)
                side = _side_sign(pt, mode, source_base, target_base, source_faction, prop_axis_tol)
                if side == 0:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    prop_list.append(replace(pr, x=proj.x, y=proj.y))
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        props_snapped += 1
                        track_shift(pt, proj)
                elif side > 0:
                    clamped = clamp_symmetric(pt, half_w, half_h)
                    mpt = clamp_symmetric(transform_point(clamped, mode), half_w, half_h)
                    prop_list.append(replace(pr, x=clamped.x, y=clamped.y))
                    prop_list.append(
                        ManualProp(
                            prop_id=_next_id("prop-sym", used_prop_ids),
                            kind_id=pr.kind_id,
                            x=mpt.x,
                            y=mpt.y,
                            yaw_degrees=symmetric_yaw(pr.yaw_degrees, mode),
                            variant=pr.variant,
                            z_offset_hu=pr.z_offset_hu,
                            model_path=pr.model_path,
                            model_id=pr.model_id,
                            scale=pr.scale,
                        )
                    )
                    props_mirrored += 1
        else:
            by_kind: dict[str, list[ManualProp]] = {}
            for pr in sorted(state.manual_props, key=lambda p: p.prop_id):
                by_kind.setdefault(pr.kind_id, []).append(pr)
            for kind_props in by_kind.values():
                pm = _match_points_involution(
                    [p.prop_id for p in kind_props], [Point2D(p.x, p.y) for p in kind_props],
                    mode, axis_tol=prop_axis_tol, pair_tol=prop_pair_tol, min_pair_sep=_MIN_PROP_SEPARATION_HU,
                )
                for i, j in pm.pairs:
                    pa, pb = kind_props[i], kind_props[j]
                    p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
                    tb = transform_point(p_b, mode)
                    avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
                    avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                    yaw_a, yaw_b = average_symmetric_yaw(pa.yaw_degrees, pb.yaw_degrees, mode)
                    avg_z = 0.5 * (pa.z_offset_hu + pb.z_offset_hu)
                    variant = pa.variant
                    model_path = pa.model_path if pa.model_path is not None else pb.model_path
                    model_id = pa.model_id if pa.model_id is not None else pb.model_id
                    from ..mprefab_scaling import quantize_mprefab_scale

                    avg_scale = quantize_mprefab_scale(0.5 * (float(pa.scale) + float(pb.scale)))
                    if (
                        _dist(p_a, avg_a) > _SYMMETRY_TOL_HU
                        or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU
                        or abs(pa.z_offset_hu - avg_z) > _SYMMETRY_TOL_HU
                        or pb.variant != variant
                        or pa.model_path != model_path
                        or pb.model_path != model_path
                        or pa.model_id != model_id
                        or pb.model_id != model_id
                        or abs(float(pa.scale) - avg_scale) > 1e-4
                        or abs(float(pb.scale) - avg_scale) > 1e-4
                    ):
                        props_balanced += 2
                        track_shift(p_a, avg_a)
                        track_shift(p_b, avg_b)
                    prop_list.append(ManualProp(pa.prop_id, pa.kind_id, avg_a.x, avg_a.y, yaw_a, variant, avg_z, model_path=model_path, model_id=model_id, scale=avg_scale))
                    prop_list.append(ManualProp(pb.prop_id, pb.kind_id, avg_b.x, avg_b.y, yaw_b, variant, avg_z, model_path=model_path, model_id=model_id, scale=avg_scale))
                for i in pm.axis_indices:
                    pr = kind_props[i]
                    pt = Point2D(pr.x, pr.y)
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        props_snapped += 1
                        track_shift(pt, proj)
                    prop_list.append(replace(pr, x=proj.x, y=proj.y))
                for i in pm.unmatched_indices:
                    pr = kind_props[i]
                    pt = clamp_symmetric(Point2D(pr.x, pr.y), half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    prop_list.append(replace(pr, x=pt.x, y=pt.y))
                    prop_list.append(
                        ManualProp(
                            prop_id=_next_id("prop-sym", used_prop_ids),
                            kind_id=pr.kind_id,
                            x=mpt.x,
                            y=mpt.y,
                            yaw_degrees=symmetric_yaw(pr.yaw_degrees, mode),
                            variant=pr.variant,
                            z_offset_hu=pr.z_offset_hu,
                            model_path=pr.model_path,
                            model_id=pr.model_id,
                            scale=pr.scale,
                        )
                    )
                    props_mirrored += 1
        prop_list.sort(key=lambda p: p.prop_id)
        new_props = tuple(prop_list)

    # ------------------------------------------------------------------ 6. Sculpt strokes
    new_strokes = state.terrain_settings.sculpt_strokes
    sculpts_balanced = 0
    sculpts_self_sym = 0
    sculpts_mirrored = 0

    if opts.include_sculpt_strokes and state.terrain_settings.sculpt_strokes:
        strokes = state.terrain_settings.sculpt_strokes
        out_strokes: list[SculptStroke] = []
        if is_mirror_one:
            for st in strokes:
                mid = _sample_polyline(st.points, 0.5)
                side = _side_sign(mid, mode, source_base, target_base, source_faction, max(st.radius_hu * 0.5, axis_tol))
                if side == 0 and all(axis_distance(p, mode) <= max(st.radius_hu * 0.5, axis_tol) for p in st.points):
                    proj_pts = tuple(clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in st.points)
                    out_strokes.append(replace(st, points=proj_pts))
                    sculpts_self_sym += 1
                elif side >= 0:
                    clamped_pts = tuple(clamp_symmetric(p, half_w, half_h) for p in st.points)
                    mir_pts = tuple(transform_point(p, mode) for p in clamped_pts)
                    out_strokes.append(replace(st, points=clamped_pts))
                    out_strokes.append(replace(st, points=mir_pts))
                    sculpts_mirrored += 1
        else:
            sp, ss, su = _match_sculpt_strokes(strokes, mode, axis_tol)
            for i, j, rev in sp:
                sa, sb = strokes[i], strokes[j]
                pb = tuple(reversed(sb.points)) if rev else sb.points
                if len(sa.points) == 1 and len(pb) == 1:
                    tb = transform_point(pb[0], mode)
                    pa_new = (clamp_symmetric(Point2D(0.5 * (sa.points[0].x + tb.x), 0.5 * (sa.points[0].y + tb.y)), half_w, half_h),)
                    pb_new = (transform_point(pa_new[0], mode),)
                else:
                    pa_new, _, pb_new, _ = _symmetrize_paired_route_geometry(
                        sa.points, None, pb, None, mode, half_w, half_h, None, None
                    )
                avg_r = 0.5 * (sa.radius_hu + sb.radius_hu)
                avg_s = 0.5 * (sa.strength + sb.strength)
                if sa.target_height_hu is not None and sb.target_height_hu is not None:
                    avg_th: float | None = 0.5 * (sa.target_height_hu + sb.target_height_hu)
                else:
                    avg_th = sa.target_height_hu if sa.target_height_hu is not None else sb.target_height_hu
                shift = _curve_max_distance(sa.points, pa_new, samples=9)
                if shift > _SYMMETRY_TOL_HU or abs(sa.radius_hu - avg_r) > _SYMMETRY_TOL_HU or abs(sa.strength - avg_s) > _SYMMETRY_TOL_HU:
                    sculpts_balanced += 2
                    max_shift = max(max_shift, shift)
                out_strokes.append(SculptStroke(sa.kind, pa_new, avg_r, avg_s, avg_th, falloff=sa.falloff))
                out_strokes.append(SculptStroke(sb.kind, pb_new, avg_r, avg_s, avg_th, falloff=sa.falloff))
            for i, kind in ss:
                st = strokes[i]
                if kind == "axis":
                    new_pts = tuple(clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in st.points)
                else:
                    new_pts, _ = _symmetrize_self_route_geometry(st.points, None, mode, half_w, half_h, None, None)
                shift = _curve_max_distance(st.points, new_pts, samples=9)
                if shift > _SYMMETRY_TOL_HU:
                    sculpts_self_sym += 1
                    max_shift = max(max_shift, shift)
                out_strokes.append(replace(st, points=new_pts))
            for i in su:
                st = strokes[i]
                clamped_pts = tuple(clamp_symmetric(p, half_w, half_h) for p in st.points)
                mir_pts = tuple(transform_point(p, mode) for p in clamped_pts)
                out_strokes.append(replace(st, points=clamped_pts))
                out_strokes.append(replace(st, points=mir_pts))
                sculpts_mirrored += 1
        new_strokes = tuple(out_strokes)

    # ------------------------------------------------------------------ 7. Walkability overrides
    new_overrides = state.terrain_settings.walkability_overrides
    overrides_fixed = 0

    if opts.include_walkability_overrides and state.terrain_settings.walkability_overrides:
        ov_out: list[tuple[float, float, bool]] = []
        if is_mirror_one:
            for x, y, w in state.terrain_settings.walkability_overrides:
                pt = Point2D(x, y)
                side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
                if side == 0:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    ov_out.append((proj.x, proj.y, bool(w)))
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        overrides_fixed += 1
                elif side > 0:
                    clamped = clamp_symmetric(pt, half_w, half_h)
                    mpt = clamp_symmetric(transform_point(clamped, mode), half_w, half_h)
                    ov_out.append((clamped.x, clamped.y, bool(w)))
                    ov_out.append((mpt.x, mpt.y, bool(w)))
                    overrides_fixed += 1
        else:
            for flag in (True, False):
                group = [(idx, Point2D(x, y)) for idx, (x, y, w) in enumerate(state.terrain_settings.walkability_overrides) if w is flag]
                if not group:
                    continue
                om = _match_points_involution(
                    [str(i) for i, _ in group], [pt for _, pt in group],
                    mode, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_OVERRIDE_SEPARATION_HU,
                )
                pts_g = [pt for _, pt in group]
                for i, j in om.pairs:
                    tj = transform_point(pts_g[j], mode)
                    avg_i = clamp_symmetric(Point2D(0.5 * (pts_g[i].x + tj.x), 0.5 * (pts_g[i].y + tj.y)), half_w, half_h)
                    avg_j = clamp_symmetric(transform_point(avg_i, mode), half_w, half_h)
                    if _dist(pts_g[i], avg_i) > _SYMMETRY_TOL_HU or _dist(pts_g[j], avg_j) > _SYMMETRY_TOL_HU:
                        overrides_fixed += 2
                    ov_out.append((avg_i.x, avg_i.y, flag))
                    ov_out.append((avg_j.x, avg_j.y, flag))
                for i in om.axis_indices:
                    proj = clamp_symmetric(project_to_axis(pts_g[i], mode), half_w, half_h)
                    if _dist(pts_g[i], proj) > _SYMMETRY_TOL_HU:
                        overrides_fixed += 1
                    ov_out.append((proj.x, proj.y, flag))
                for i in om.unmatched_indices:
                    pt = clamp_symmetric(pts_g[i], half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    ov_out.append((pt.x, pt.y, flag))
                    ov_out.append((mpt.x, mpt.y, flag))
                    overrides_fixed += 1
        ov_out.sort(key=lambda item: (item[2], round(item[0], 3), round(item[1], 3)))
        new_overrides = tuple(ov_out)

    # ------------------------------------------------------------------ 7b. Structures
    new_structures = state.structures
    structures_balanced = 0
    structures_snapped_axis = 0
    structures_mirrored = 0
    if state.structures:
        from ..structures import StructurePrefab, structure_symmetric_yaw

        used_struct_ids = {s.structure_id for s in state.structures}
        struct_out: list[StructurePrefab] = []
        by_skind: dict[object, list[StructurePrefab]] = {}
        for st in sorted(state.structures, key=lambda item: item.structure_id):
            by_skind.setdefault(st.kind, []).append(st)
        for kind_structs in by_skind.values():
            sm = _match_points_involution(
                [s.structure_id for s in kind_structs],
                [Point2D(s.x, s.y) for s in kind_structs],
                mode,
                axis_tol=axis_tol,
                pair_tol=pair_tol,
                min_pair_sep=64.0,
            )
            for i, j in sm.pairs:
                sa, sb = kind_structs[i], kind_structs[j]
                pa_pt, pb_pt = Point2D(sa.x, sa.y), Point2D(sb.x, sb.y)
                tb = transform_point(pb_pt, mode)
                avg_a = clamp_symmetric(Point2D(0.5 * (pa_pt.x + tb.x), 0.5 * (pa_pt.y + tb.y)), half_w, half_h)
                avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                yaw_b = structure_symmetric_yaw(sa.kind, sa.yaw_degrees, mode)
                fac_b = _mirror_faction_for_mode(sa.faction, mode, new_be, new_nf)
                new_sa = replace(sa, x=avg_a.x, y=avg_a.y)
                new_sb = replace(
                    sb,
                    x=avg_b.x,
                    y=avg_b.y,
                    yaw_degrees=yaw_b,
                    length_hu=sa.length_hu,
                    width_hu=sa.width_hu,
                    height_hu=sa.height_hu,
                    z_offset_hu=sa.z_offset_hu,
                    faction=fac_b,
                )
                if new_sa != sa or new_sb != sb:
                    structures_balanced += 2
                    track_shift(pa_pt, avg_a)
                    track_shift(pb_pt, avg_b)
                struct_out.append(new_sa)
                struct_out.append(new_sb)
            for i in sm.axis_indices:
                st = kind_structs[i]
                pt = Point2D(st.x, st.y)
                proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                    structures_snapped_axis += 1
                    track_shift(pt, proj)
                struct_out.append(replace(st, x=proj.x, y=proj.y))
            for i in sm.unmatched_indices:
                st = kind_structs[i]
                pt = clamp_symmetric(Point2D(st.x, st.y), half_w, half_h)
                mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                if _dist(pt, mpt) >= max(64.0, min(st.length_hu, st.width_hu) * 0.45):
                    struct_out.append(replace(st, x=pt.x, y=pt.y))
                    struct_out.append(
                        replace(
                            st,
                            structure_id=_next_id("struct-sym", used_struct_ids),
                            x=mpt.x,
                            y=mpt.y,
                            yaw_degrees=structure_symmetric_yaw(st.kind, st.yaw_degrees, mode),
                            faction=_mirror_faction_for_mode(st.faction, mode, new_be, new_nf),
                        )
                    )
                    structures_mirrored += 1
                else:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    structures_snapped_axis += 1
                    track_shift(pt, proj)
                    struct_out.append(replace(st, x=proj.x, y=proj.y))
        struct_out.sort(key=lambda item: item.structure_id)
        new_structures = tuple(struct_out)

    # ------------------------------------------------------------------ 7b. Starter building overrides
    new_starter_overrides = state.starter_building_overrides
    if state.starter_building_overrides and _mode_swaps_factions(mode, new_be, new_nf):
        from ..layout import STARTER_BUILDING_KINDS, StarterBuildingOverride, starter_building_override_map
        from .geometry import symmetric_starter_building_override

        ov_map = starter_building_override_map(state.starter_building_overrides)
        out_overrides: list[StarterBuildingOverride] = []
        for kind in STARTER_BUILDING_KINDS:
            be_ov = ov_map.get((Faction.BE, kind))
            nf_ov = ov_map.get((Faction.NF, kind))
            if be_ov is None and nf_ov is None:
                continue
            if opts.strategy is SymmetryStrategy.MIRROR_BE_TO_NF:
                if be_ov is not None:
                    out_overrides.append(be_ov)
                    mir = symmetric_starter_building_override(be_ov, mode, be_base=new_be, nf_base=new_nf)
                    if mir is not None and not mir.is_noop:
                        out_overrides.append(mir)
            elif opts.strategy is SymmetryStrategy.MIRROR_NF_TO_BE:
                if nf_ov is not None:
                    mir = symmetric_starter_building_override(nf_ov, mode, be_base=new_be, nf_base=new_nf)
                    if mir is not None and not mir.is_noop:
                        out_overrides.append(mir)
                    out_overrides.append(nf_ov)
            else:
                if be_ov is not None and nf_ov is None:
                    out_overrides.append(be_ov)
                    mir = symmetric_starter_building_override(be_ov, mode, be_base=new_be, nf_base=new_nf)
                    if mir is not None and not mir.is_noop:
                        out_overrides.append(mir)
                elif nf_ov is not None and be_ov is None:
                    mir = symmetric_starter_building_override(nf_ov, mode, be_base=new_be, nf_base=new_nf)
                    if mir is not None and not mir.is_noop:
                        out_overrides.append(mir)
                    out_overrides.append(nf_ov)
                elif be_ov is not None and nf_ov is not None:
                    if be_ov.deleted and nf_ov.deleted:
                        out_overrides.extend((be_ov, nf_ov))
                    else:
                        bx = be_ov.x
                        by = be_ov.y
                        nx = nf_ov.x
                        ny = nf_ov.y
                        if bx is not None and by is not None and nx is not None and ny is not None:
                            tb = transform_point(Point2D(nx, ny), mode)
                            mid = clamp_symmetric(_lerp(Point2D(bx, by), tb, 0.5), half_w, half_h)
                            tmid = clamp_symmetric(transform_point(mid, mode), half_w, half_h)
                            bx, by, nx, ny = mid.x, mid.y, tmid.x, tmid.y
                        elif bx is not None and by is not None:
                            tpt = clamp_symmetric(transform_point(Point2D(bx, by), mode), half_w, half_h)
                            nx, ny = tpt.x, tpt.y
                        elif nx is not None and ny is not None:
                            tpt = clamp_symmetric(transform_point(Point2D(nx, ny), mode), half_w, half_h)
                            bx, by = tpt.x, tpt.y
                        byaw, nyaw = be_ov.yaw_degrees, nf_ov.yaw_degrees
                        if byaw is not None and nyaw is not None:
                            byaw, nyaw = average_symmetric_yaw(byaw, nyaw, mode)
                        elif byaw is not None:
                            nyaw = symmetric_yaw(byaw, mode)
                        elif nyaw is not None:
                            byaw = symmetric_yaw(nyaw, mode)
                        avg_z = 0.5 * (float(be_ov.z_offset_hu) + float(nf_ov.z_offset_hu))
                        deleted = bool(be_ov.deleted and nf_ov.deleted)
                        out_overrides.append(StarterBuildingOverride(Faction.BE, kind, bx, by, byaw, avg_z, deleted))
                        out_overrides.append(StarterBuildingOverride(Faction.NF, kind, nx, ny, nyaw, avg_z, deleted))
        new_starter_overrides = tuple(ov for ov in out_overrides if not ov.is_noop)

    # ------------------------------------------------------------------ 7c. Map zones
    new_map_zones = state.map_zones
    map_zones_balanced = 0
    map_zones_snapped_axis = 0
    map_zones_mirrored = 0
    if opts.include_map_zones and state.map_zones:
        mz_res = repair_map_zones_symmetry(
            state.map_zones,
            mode,
            opts.strategy,
            be_base=new_be,
            nf_base=new_nf,
            source_base=source_base,
            target_base=target_base,
            source_faction=source_faction,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            half_w=half_w,
            half_h=half_h,
            track_shift=track_shift,
        )
        new_map_zones = mz_res.zones
        map_zones_balanced = mz_res.balanced
        map_zones_snapped_axis = mz_res.snapped_axis
        map_zones_mirrored = mz_res.mirrored

    # ------------------------------------------------------------------ 7d. Blender .mprefab instances
    new_mprefabs = state.mprefab_instances
    mprefabs_balanced = 0
    mprefabs_snapped_axis = 0
    mprefabs_mirrored = 0
    if opts.include_mprefabs and state.mprefab_instances:
        mp_res = repair_mprefabs_symmetry(
            state.mprefab_instances,
            state.mprefab_definitions,
            mode,
            opts.strategy,
            be_base=new_be,
            nf_base=new_nf,
            source_base=source_base,
            target_base=target_base,
            source_faction=source_faction,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            half_w=half_w,
            half_h=half_h,
            track_shift=track_shift,
        )
        new_mprefabs = mp_res.instances
        mprefabs_balanced = mp_res.balanced
        mprefabs_snapped_axis = mp_res.snapped_axis
        mprefabs_mirrored = mp_res.mirrored

    # ------------------------------------------------------------------ 7e. Convex 3D brushes & brush entities
    new_convex_brushes = state.convex_brushes
    new_brush_entities = state.brush_entities
    convex_brushes_balanced = 0
    convex_brushes_snapped_axis = 0
    convex_brushes_mirrored = 0
    mirrored_brush_entity_pairs: tuple[tuple[str, str], ...] = ()
    if opts.include_convex_brushes and state.convex_brushes:
        cb_res = repair_convex_brushes_symmetry(
            state.convex_brushes,
            mode,
            opts.strategy,
            be_base=new_be,
            nf_base=new_nf,
            source_base=source_base,
            target_base=target_base,
            source_faction=source_faction,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            brush_entities=state.brush_entities,
            track_shift=lambda d: track_shift(Point2D(0.0, 0.0), Point2D(d, 0.0)),
        )
        new_convex_brushes = cb_res.brushes
        new_brush_entities = cb_res.brush_entities
        convex_brushes_balanced = cb_res.balanced
        convex_brushes_snapped_axis = cb_res.snapped_axis
        convex_brushes_mirrored = cb_res.mirrored
        mirrored_brush_entity_pairs = cb_res.mirrored_entity_pairs

    # ------------------------------------------------------------------ 7f. Added Source entities (ropes, path_tracks, overlays)
    new_added_entities = state.added_entities
    if state.added_entities or mirrored_brush_entity_pairs:
        ae_res = repair_added_entities_symmetry(
            state.added_entities,
            mode,
            opts.strategy,
            be_base=new_be,
            nf_base=new_nf,
            source_base=source_base,
            target_base=target_base,
            source_faction=source_faction,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            brush_entities=new_brush_entities,
            mirrored_brush_entity_pairs=mirrored_brush_entity_pairs,
            swaps_factions=swaps_factions,
            track_shift=lambda d: track_shift(Point2D(0.0, 0.0), Point2D(d, 0.0)),
        )
        new_added_entities = ae_res.added_entities
        new_brush_entities = ae_res.brush_entities

    # ------------------------------------------------------------------ 8. Assemble & validate
    new_terrain_settings = replace(
        state.terrain_settings,
        sculpt_strokes=new_strokes,
        walkability_overrides=new_overrides,
    )
    candidate_state = replace(
        state,
        be_base=new_be,
        nf_base=new_nf,
        resources=new_resources,
        junctions=new_junctions,
        routes=tuple(new_routes),
        build_plots=tuple(new_plots),
        manual_props=new_props,
        structures=new_structures,
        map_zones=new_map_zones,
        mprefab_instances=new_mprefabs,
        convex_brushes=new_convex_brushes,
        brush_entities=new_brush_entities,
        added_entities=new_added_entities,
        starter_building_overrides=new_starter_overrides,
        terrain_settings=new_terrain_settings,
    )
    terrain_invalidated = generation_inputs(candidate_state) != generation_inputs(state)
    changed = (
        terrain_invalidated
        or (candidate_state.manual_props != state.manual_props)
        or (candidate_state.structures != state.structures)
        or (candidate_state.map_zones != state.map_zones)
        or (candidate_state.mprefab_instances != state.mprefab_instances)
        or (candidate_state.convex_brushes != state.convex_brushes)
        or (candidate_state.brush_entities != state.brush_entities)
        or (candidate_state.added_entities != state.added_entities)
        or (candidate_state.starter_building_overrides != state.starter_building_overrides)
    )

    if not changed:
        final_state = state
    else:
        final_state = ensure_valid(
            replace(candidate_state, terrain_result=None) if terrain_invalidated else candidate_state
        )

    after = measure_symmetry(final_state, mode, options=opts)
    report = SymmetryFixReport(
        mode=mode,
        strategy=opts.strategy,
        bases_adjusted=bases_adjusted,
        bases_added=bases_added,
        resources_balanced=res_bal,
        resources_snapped_axis=res_axis,
        resources_mirrored=res_mir,
        junctions_balanced=junc_bal,
        junctions_snapped_axis=junc_axis,
        junctions_mirrored=junc_mir,
        routes_balanced=routes_balanced,
        routes_self_symmetrized=routes_self_sym,
        routes_mirrored=routes_mirrored,
        plots_balanced=plots_balanced,
        plots_snapped_axis=plots_snapped,
        plots_mirrored=plots_mirrored,
        props_balanced=props_balanced,
        props_snapped_axis=props_snapped,
        props_mirrored=props_mirrored,
        sculpts_balanced=sculpts_balanced,
        sculpts_self_symmetrized=sculpts_self_sym,
        sculpts_mirrored=sculpts_mirrored,
        walkability_overrides_fixed=overrides_fixed,
        structures_balanced=structures_balanced,
        structures_snapped_axis=structures_snapped_axis,
        structures_mirrored=structures_mirrored,
        map_zones_balanced=map_zones_balanced,
        map_zones_snapped_axis=map_zones_snapped_axis,
        map_zones_mirrored=map_zones_mirrored,
        mprefabs_balanced=mprefabs_balanced,
        mprefabs_snapped_axis=mprefabs_snapped_axis,
        mprefabs_mirrored=mprefabs_mirrored,
        convex_brushes_balanced=convex_brushes_balanced,
        convex_brushes_snapped_axis=convex_brushes_snapped_axis,
        convex_brushes_mirrored=convex_brushes_mirrored,
        max_shift_hu=max_shift,
        warnings=tuple(warnings),
    )
    return SymmetryFixResult(
        state=final_state,
        report=report,
        before=before,
        after=after,
        changed=changed,
        terrain_invalidated=terrain_invalidated,
    )
