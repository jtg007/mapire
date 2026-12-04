"""Topology-aware involution, bipartite, route-group, and sculpt-stroke matching."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

from ..layout import (
    EndpointKind,
    Faction,
    Point2D,
    Route,
)
from ..terrain_settings import SculptStroke
from .geometry import (
    _curve_max_distance,
    _curve_mean_distance,
    _dist,
    _lerp,
    _mirror_faction,
    _sample_polyline,
    axis_distance,
    project_to_axis,
    transform_point,
)
from .types import (
    SymmetryMode,
    _EPS,
    _NodeMatchResult,
)

# ------------------------------------------------------------------ involution matching



def _match_points_involution(
    ids: Sequence[str],
    points: Sequence[Point2D],
    mode: SymmetryMode,
    *,
    axis_tol: float,
    pair_tol: float,
    min_pair_sep: float,
    allow_axis: bool = True,
    topo_penalty_fn: Callable[[int, int], float] | None = None,
) -> _NodeMatchResult:
    """Deterministic min-cost maximum involution matching + axis classification."""

    n = len(points)
    if n == 0:
        return _NodeMatchResult((), (), ())

    axis_dists = [axis_distance(p, mode) for p in points]
    axis_candidates = {i for i in range(n) if allow_axis and axis_dists[i] <= axis_tol}

    edge_cost: dict[tuple[int, int], float] = {}
    candidates: list[tuple[float, str, str, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            raw = _dist(points[i], transform_point(points[j], mode))
            if raw > pair_tol:
                continue
            # Never drag a center/axis node out to pair with a distant flank node.
            if (i in axis_candidates) != (j in axis_candidates):
                if max(axis_dists[i], axis_dists[j]) > 2.0 * axis_tol:
                    continue
            # If both sit near the axis, only pair if pairing beats snapping both onto the axis.
            if i in axis_candidates and j in axis_candidates:
                if raw > axis_dists[i] + axis_dists[j] + 1e-6:
                    continue
            # Collapse guard: averaged pair must keep >= min_pair_sep apart.
            ti = transform_point(points[j], mode)
            avg_i = Point2D(0.5 * (points[i].x + ti.x), 0.5 * (points[i].y + ti.y))
            avg_j = transform_point(avg_i, mode)
            if _dist(avg_i, avg_j) < min_pair_sep:
                continue
            penalty = topo_penalty_fn(i, j) if topo_penalty_fn is not None else 0.0
            cost = raw + penalty
            edge_cost[(i, j)] = cost
            edge_cost[(j, i)] = cost
            candidates.append((cost, ids[i], ids[j], i, j))

    # 1) Deterministic greedy start
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    partner: list[int] = [-1] * n
    for _cost, _id_i, _id_j, i, j in candidates:
        if partner[i] == -1 and partner[j] == -1:
            partner[i] = j
            partner[j] = i

    # 2) Deterministic augmenting-path + 1-swap + 2-opt refinement
    max_iters = max(4, 2 * n)
    for _ in range(max_iters):
        improved = False
        unmatched = [i for i in range(n) if partner[i] == -1]
        matched_pairs = [(i, partner[i]) for i in range(n) if i < partner[i]]

        # 2a) Augmenting path u - a == b - v (increases cardinality by +1)
        best_aug: tuple[float, int, int, int, int] | None = None
        for idx_u, u in enumerate(unmatched):
            for v in unmatched[idx_u + 1 :]:
                for a, b in matched_pairs:
                    for x, y in ((a, b), (b, a)):
                        if (u, x) in edge_cost and (y, v) in edge_cost:
                            delta = edge_cost[(u, x)] + edge_cost[(y, v)] - edge_cost[(a, b)]
                            cand = (delta, u, x, y, v)
                            if best_aug is None or cand < best_aug:
                                best_aug = cand
        if best_aug is not None:
            _, u, x, y, v = best_aug
            partner[u] = x
            partner[x] = u
            partner[y] = v
            partner[v] = y
            improved = True
            continue

        # 2b) 1-swap: unmatched u replaces partner of a if strictly cheaper
        best_one: tuple[float, int, int, int] | None = None
        for u in unmatched:
            for a, b in matched_pairs:
                cur = edge_cost[(a, b)]
                if (u, a) in edge_cost and edge_cost[(u, a)] < cur - 1e-6:
                    gain = edge_cost[(u, a)] - cur
                    cand = (gain, u, a, b)
                    if best_one is None or cand < best_one:
                        best_one = cand
                if (u, b) in edge_cost and edge_cost[(u, b)] < cur - 1e-6:
                    gain = edge_cost[(u, b)] - cur
                    cand = (gain, u, b, a)
                    if best_one is None or cand < best_one:
                        best_one = cand
        if best_one is not None:
            _, u, keep, drop = best_one
            partner[drop] = -1
            partner[u] = keep
            partner[keep] = u
            improved = True
            continue

        # 2c) 2-opt swap between two matched pairs (a, b) and (c, d)
        best_two: tuple[float, int, int, int, int] | None = None
        for p_idx, (a, b) in enumerate(matched_pairs):
            for c, d in matched_pairs[p_idx + 1 :]:
                cur = edge_cost[(a, b)] + edge_cost[(c, d)]
                for x1, y1, x2, y2 in ((a, c, b, d), (a, d, b, c)):
                    if (x1, y1) in edge_cost and (x2, y2) in edge_cost:
                        new_cost = edge_cost[(x1, y1)] + edge_cost[(x2, y2)]
                        if new_cost < cur - 1e-6:
                            cand = (new_cost - cur, x1, y1, x2, y2)
                            if best_two is None or cand < best_two:
                                best_two = cand
        if best_two is not None:
            _, x1, y1, x2, y2 = best_two
            partner[x1] = y1
            partner[y1] = x1
            partner[x2] = y2
            partner[y2] = x2
            improved = True

        if not improved:
            break

    pairs = tuple(sorted((i, partner[i]) for i in range(n) if i < partner[i]))
    placed_positions: list[Point2D] = []
    for i, j in pairs:
        tj = transform_point(points[j], mode)
        avg_i = Point2D(0.5 * (points[i].x + tj.x), 0.5 * (points[i].y + tj.y))
        placed_positions.append(avg_i)
        placed_positions.append(transform_point(avg_i, mode))

    # Classify remaining unmatched nodes into axis-snapped vs unmatched (mirror-clone)
    remaining = sorted(
        (i for i in range(n) if partner[i] == -1),
        key=lambda i: (axis_dists[i], ids[i]),
    )
    axis_indices: list[int] = []
    unmatched_indices: list[int] = []
    for i in remaining:
        if i in axis_candidates:
            proj = project_to_axis(points[i], mode)
            if all(_dist(proj, p) >= min_pair_sep for p in placed_positions):
                axis_indices.append(i)
                placed_positions.append(proj)
                continue
        unmatched_indices.append(i)

    return _NodeMatchResult(
        pairs=pairs,
        axis_indices=tuple(sorted(axis_indices)),
        unmatched_indices=tuple(sorted(unmatched_indices)),
    )


def _match_bipartite_min_cost(
    left_ids: Sequence[str],
    left_pts: Sequence[Point2D],
    right_ids: Sequence[str],
    right_pts: Sequence[Point2D],
    mode: SymmetryMode,
    *,
    pair_tol: float,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]:
    """Deterministic min-cost bipartite matching between two disjoint sets (e.g., BE vs NF plots)."""

    nl, nr = len(left_pts), len(right_pts)
    edge_cost: dict[tuple[int, int], float] = {}
    cands: list[tuple[float, str, str, int, int]] = []
    for i in range(nl):
        for j in range(nr):
            d = _dist(left_pts[i], transform_point(right_pts[j], mode))
            if d <= pair_tol:
                edge_cost[(i, j)] = d
                cands.append((d, left_ids[i], right_ids[j], i, j))
    cands.sort(key=lambda item: (item[0], item[1], item[2]))
    match_l = [-1] * nl
    match_r = [-1] * nr
    for _d, _li, _rj, i, j in cands:
        if match_l[i] == -1 and match_r[j] == -1:
            match_l[i] = j
            match_r[j] = i

    # 2-opt refinement for bipartite pairs
    for _ in range(max(4, nl + nr)):
        improved = False
        pairs = [(i, match_l[i]) for i in range(nl) if match_l[i] != -1]
        for idx, (i1, j1) in enumerate(pairs):
            for i2, j2 in pairs[idx + 1 :]:
                if (i1, j2) in edge_cost and (i2, j1) in edge_cost:
                    if edge_cost[(i1, j2)] + edge_cost[(i2, j1)] < edge_cost[(i1, j1)] + edge_cost[(i2, j2)] - 1e-6:
                        match_l[i1], match_l[i2] = j2, j1
                        match_r[j2], match_r[j1] = i1, i2
                        improved = True
                        break
            if improved:
                break
        if not improved:
            break

    matched = tuple((i, match_l[i]) for i in range(nl) if match_l[i] != -1)
    unmatched_l = tuple(i for i in range(nl) if match_l[i] == -1)
    unmatched_r = tuple(j for j in range(nr) if match_r[j] == -1)
    return matched, unmatched_l, unmatched_r


# ------------------------------------------------------------------ topology helpers


def _node_topology_signature(state: ProjectState) -> tuple[dict[tuple[EndpointKind, str], int], dict[tuple[EndpointKind, str], set[Faction]]]:
    """Degree and direct base-adjacency per layout node for topology-aware matching."""

    degree: dict[tuple[EndpointKind, str], int] = {}
    base_adj: dict[tuple[EndpointKind, str], set[Faction]] = {}
    for route in state.routes:
        if route.start_endpoint is None or route.end_endpoint is None:
            continue
        s = (route.start_endpoint.kind, route.start_endpoint.node_id)
        e = (route.end_endpoint.kind, route.end_endpoint.node_id)
        degree[s] = degree.get(s, 0) + 1
        degree[e] = degree.get(e, 0) + 1
        if route.start_endpoint.kind is EndpointKind.BASE:
            base_adj.setdefault(e, set()).add(Faction(route.start_endpoint.node_id))
        if route.end_endpoint.kind is EndpointKind.BASE:
            base_adj.setdefault(s, set()).add(Faction(route.end_endpoint.node_id))
    return degree, base_adj


def _make_topo_penalty(
    kind: EndpointKind,
    ids: Sequence[str],
    degree: dict[tuple[EndpointKind, str], int],
    base_adj: dict[tuple[EndpointKind, str], set[Faction]],
) -> Callable[[int, int], float]:
    def penalty(i: int, j: int) -> float:
        key_i = (kind, ids[i])
        key_j = (kind, ids[j])
        deg_diff = abs(degree.get(key_i, 0) - degree.get(key_j, 0))
        adj_i = base_adj.get(key_i, set())
        adj_j = base_adj.get(key_j, set())
        expected_j = {_mirror_faction(f) for f in adj_i}
        base_mismatch = 0.0 if adj_j == expected_j else 450.0
        return 180.0 * deg_diff + base_mismatch

    return penalty


# ------------------------------------------------------------------ half-plane helpers (for MIRROR_BE/NF)


def _side_sign(
    point: Point2D,
    mode: SymmetryMode,
    source_base: Base | None,
    target_base: Base | None,
    source_faction: Faction,
    axis_tol: float,
) -> int:
    """Return ``0`` on axis, ``+1`` on source side, ``-1`` on target side."""

    if axis_distance(point, mode) <= axis_tol:
        return 0
    if mode is SymmetryMode.MIRROR_X:
        if source_base is not None and abs(source_base.x) > _EPS:
            src_sign = 1.0 if source_base.x > 0.0 else -1.0
        elif target_base is not None and abs(target_base.x) > _EPS:
            src_sign = -1.0 if target_base.x > 0.0 else 1.0
        else:
            src_sign = -1.0 if source_faction is Faction.BE else 1.0
        return 1 if point.x * src_sign > 0.0 else -1
    if mode is SymmetryMode.MIRROR_Y:
        if source_base is not None and abs(source_base.y) > _EPS:
            src_sign = 1.0 if source_base.y > 0.0 else -1.0
        elif target_base is not None and abs(target_base.y) > _EPS:
            src_sign = -1.0 if target_base.y > 0.0 else 1.0
        else:
            src_sign = -1.0 if source_faction is Faction.BE else 1.0
        return 1 if point.y * src_sign > 0.0 else -1
    # POINT_180: half-plane perpendicular to source_base - target_base
    if source_base is not None and target_base is not None:
        vx = source_base.x - target_base.x
        vy = source_base.y - target_base.y
    elif source_base is not None:
        vx, vy = source_base.x, source_base.y
    elif target_base is not None:
        vx, vy = -target_base.x, -target_base.y
    else:
        vx, vy = (-1.0, 0.0) if source_faction is Faction.BE else (1.0, 0.0)
    if math.hypot(vx, vy) <= _EPS:
        vx, vy = (-1.0, 0.0) if source_faction is Faction.BE else (1.0, 0.0)
    dot = point.x * vx + point.y * vy
    if abs(dot) <= _EPS:
        cross = point.x * vy - point.y * vx
        return 1 if cross >= 0.0 else -1
    return 1 if dot > 0.0 else -1


def _source_half_polyline(
    points: Sequence[Point2D],
    mode: SymmetryMode,
    source_base: Base | None,
    target_base: Base | None,
    source_faction: Faction,
    axis_tol: float,
) -> list[Point2D]:
    """Extract the source-side prefix of a cross-axis polyline up to its axis crossing."""

    # Compute signed scalar along separating normal for clean crossing interpolation
    def signed_val(pt: Point2D) -> float:
        if mode is SymmetryMode.MIRROR_X:
            src_sign = (1.0 if source_base.x > 0 else -1.0) if (source_base and abs(source_base.x) > _EPS) else (-1.0 if source_faction is Faction.BE else 1.0)
            return pt.x * src_sign
        if mode is SymmetryMode.MIRROR_Y:
            src_sign = (1.0 if source_base.y > 0 else -1.0) if (source_base and abs(source_base.y) > _EPS) else (-1.0 if source_faction is Faction.BE else 1.0)
            return pt.y * src_sign
        if source_base is not None and target_base is not None:
            vx, vy = source_base.x - target_base.x, source_base.y - target_base.y
        elif source_base is not None:
            vx, vy = source_base.x, source_base.y
        else:
            vx, vy = (-1.0, 0.0) if source_faction is Faction.BE else (1.0, 0.0)
        return pt.x * vx + pt.y * vy

    prefix: list[Point2D] = [points[0]]
    prev_val = signed_val(points[0])
    for pt in points[1:]:
        val = signed_val(pt)
        if val <= 0.0:
            denom = prev_val - val
            t = 0.5 if abs(denom) <= _EPS else max(0.0, min(1.0, prev_val / denom))
            cross = _lerp(prefix[-1], pt, t)
            prefix.append(project_to_axis(cross, mode))
            return prefix
        prefix.append(pt)
        prev_val = val
    # Never crossed: append midpoint projected onto axis
    prefix.append(project_to_axis(_sample_polyline(points, 0.5), mode))
    return prefix


# ------------------------------------------------------------------ route helpers


def _route_is_axis_hugging(points: Sequence[Point2D], mode: SymmetryMode, axis_tol: float) -> bool:
    return all(axis_distance(p, mode) <= axis_tol for p in points)


def _match_route_group(
    routes: Sequence[Route],
    mode: SymmetryMode,
    *,
    pair_tol: float,
    axis_tol: float,
    node_partner: dict[tuple[EndpointKind, str], tuple[EndpointKind, str]],
) -> tuple[
    list[tuple[Route, Route, bool]],  # paired (r_a, r_b, reverse_b)
    list[tuple[Route, str]],          # self-symmetric (route, "bridge" | "axis")
    list[Route],                      # unmatched
]:
    """Classify routes into paired, self-symmetric (bridge or axis), and unmatched."""

    paired: list[tuple[Route, Route, bool]] = []
    self_sym: list[tuple[Route, str]] = []
    unmatched: list[Route] = []

    used: set[str] = set()
    ordered = sorted(routes, key=lambda r: r.route_id)

    # Group connected routes by canonical unordered endpoint-pair bucket
    by_endpoints: dict[tuple[tuple[EndpointKind, str], tuple[EndpointKind, str]], list[Route]] = {}
    unconnected: list[Route] = []
    for r in ordered:
        if r.start_endpoint is None or r.end_endpoint is None:
            unconnected.append(r)
            continue
        s = (r.start_endpoint.kind, r.start_endpoint.node_id)
        e = (r.end_endpoint.kind, r.end_endpoint.node_id)
        key = (s, e) if s <= e else (e, s)
        by_endpoints.setdefault(key, []).append(r)

    # 1) Connected routes
    for key in sorted(by_endpoints.keys()):
        group = [r for r in by_endpoints[key] if r.route_id not in used]
        if not group:
            continue
        s, e = key
        ps = node_partner.get(s)
        pe = node_partner.get(e)
        if ps is None or pe is None:
            for r in group:
                used.add(r.route_id)
                unmatched.append(r)
            continue

        target_key = (ps, pe) if ps <= pe else (pe, ps)
        if target_key == key:
            # Routes whose endpoints map onto the SAME unordered pair (either bridge ps==e, pe==s OR both on axis ps==s, pe==e)
            both_axis = (ps == s and pe == e)
            # First pull out axis-hugging roads when both endpoints lie on axis
            remaining_in_group: list[Route] = []
            for r in group:
                if both_axis and _route_is_axis_hugging(r.points, mode, axis_tol):
                    used.add(r.route_id)
                    self_sym.append((r, "axis"))
                else:
                    remaining_in_group.append(r)

            if len(remaining_in_group) == 1 and not both_axis:
                r = remaining_in_group[0]
                used.add(r.route_id)
                # Check whether this single bridge route is symmetric with itself or a one-sided bow
                t_rev = tuple(transform_point(p, mode) for p in reversed(r.points))
                if _curve_mean_distance(r.points, t_rev) <= pair_tol:
                    self_sym.append((r, "bridge"))
                else:
                    # Still a single bridge between symmetric nodes — if it bends off-center,
                    # check if user wanted a symmetric S-curve vs bow: for a single route connecting
                    # BE <-> NF directly, self-symmetrizing preserves 1 central road without doubling!
                    self_sym.append((r, "bridge"))
            elif remaining_in_group:
                # Multiple parallel routes between (s, e) — e.g. north & south bows! Pair opposing bows first!
                cand_edges: list[tuple[float, str, str, Route, Route, bool]] = []
                for idx_a, ra in enumerate(remaining_in_group):
                    sa = (ra.start_endpoint.kind, ra.start_endpoint.node_id)
                    for rb in remaining_in_group[idx_a + 1 :]:
                        sb = (rb.start_endpoint.kind, rb.start_endpoint.node_id)
                        # Does rb start at partner[sa] (same dir) or at partner[ea] (reversed)?
                        same_dir = (sb == node_partner.get(sa))
                        tb = tuple(transform_point(p, mode) for p in (rb.points if same_dir else reversed(rb.points)))
                        d = _curve_mean_distance(ra.points, tb)
                        if d <= pair_tol:
                            cand_edges.append((d, ra.route_id, rb.route_id, ra, rb, not same_dir))
                cand_edges.sort(key=lambda item: (item[0], item[1], item[2]))
                for _d, _ia, _ib, ra, rb, rev_b in cand_edges:
                    if ra.route_id not in used and rb.route_id not in used:
                        used.add(ra.route_id)
                        used.add(rb.route_id)
                        paired.append((ra, rb, rev_b))
                for r in remaining_in_group:
                    if r.route_id in used:
                        continue
                    used.add(r.route_id)
                    if not both_axis:
                        t_rev = tuple(transform_point(p, mode) for p in reversed(r.points))
                        if _curve_mean_distance(r.points, t_rev) <= pair_tol:
                            self_sym.append((r, "bridge"))
                        else:
                            unmatched.append(r)
                    else:
                        unmatched.append(r)
        else:
            # Distinct endpoint buckets: pair routes from key against target_key
            other_group = [r for r in by_endpoints.get(target_key, []) if r.route_id not in used]
            cand_edges_b: list[tuple[float, str, str, Route, Route, bool]] = []
            for ra in group:
                sa = (ra.start_endpoint.kind, ra.start_endpoint.node_id)
                for rb in other_group:
                    sb = (rb.start_endpoint.kind, rb.start_endpoint.node_id)
                    same_dir = (sb == node_partner.get(sa))
                    tb = tuple(transform_point(p, mode) for p in (rb.points if same_dir else reversed(rb.points)))
                    d = _curve_mean_distance(ra.points, tb)
                    cand_edges_b.append((d, ra.route_id, rb.route_id, ra, rb, not same_dir))
            cand_edges_b.sort(key=lambda item: (item[0], item[1], item[2]))
            for d, _ia, _ib, ra, rb, rev_b in cand_edges_b:
                if ra.route_id not in used and rb.route_id not in used:
                    # Connected between exact partner endpoints -> pair even if curved slightly differently,
                    # unless there is a closer match or extreme mismatch (still match 1:1 to preserve graph!).
                    used.add(ra.route_id)
                    used.add(rb.route_id)
                    paired.append((ra, rb, rev_b))
            for r in group:
                if r.route_id not in used:
                    used.add(r.route_id)
                    unmatched.append(r)
            for r in other_group:
                if r.route_id not in used:
                    used.add(r.route_id)
                    unmatched.append(r)

    # 2) Unconnected routes
    if unconnected:
        cand_u: list[tuple[float, str, str, Route, Route, bool]] = []
        for idx_a, ra in enumerate(unconnected):
            for rb in unconnected[idx_a + 1 :]:
                tf = tuple(transform_point(p, mode) for p in rb.points)
                tr = tuple(transform_point(p, mode) for p in reversed(rb.points))
                df = _curve_mean_distance(ra.points, tf)
                dr = _curve_mean_distance(ra.points, tr)
                best_d, rev = (df, False) if df <= dr else (dr, True)
                if best_d <= pair_tol:
                    cand_u.append((best_d, ra.route_id, rb.route_id, ra, rb, rev))
        cand_u.sort(key=lambda item: (item[0], item[1], item[2]))
        for _d, _ia, _ib, ra, rb, rev_b in cand_u:
            if ra.route_id not in used and rb.route_id not in used:
                used.add(ra.route_id)
                used.add(rb.route_id)
                paired.append((ra, rb, rev_b))
        for r in unconnected:
            if r.route_id in used:
                continue
            used.add(r.route_id)
            if _route_is_axis_hugging(r.points, mode, axis_tol):
                self_sym.append((r, "axis"))
            else:
                t_rev = tuple(transform_point(p, mode) for p in reversed(r.points))
                if _curve_mean_distance(r.points, t_rev) <= pair_tol:
                    self_sym.append((r, "bridge"))
                else:
                    unmatched.append(r)

    return paired, self_sym, unmatched


# ------------------------------------------------------------------ sculpt matching


def _match_sculpt_strokes(
    strokes: Sequence[SculptStroke],
    mode: SymmetryMode,
    axis_tol: float,
) -> tuple[
    list[tuple[int, int, bool]],  # paired (i, j, reverse_j)
    list[tuple[int, str]],        # self-sym (i, "bridge" | "axis")
    list[int],                    # unmatched
]:
    n = len(strokes)
    used: set[int] = set()
    paired: list[tuple[int, int, bool]] = []
    self_sym: list[tuple[int, str]] = []
    unmatched: list[int] = []

    cands: list[tuple[float, int, int, bool]] = []
    for i in range(n):
        si = strokes[i]
        for j in range(i + 1, n):
            sj = strokes[j]
            if si.kind is not sj.kind:
                continue
            r_min = max(1.0, min(si.radius_hu, sj.radius_hu))
            r_max = max(si.radius_hu, sj.radius_hu)
            if r_max / r_min > 1.75:
                continue
            tol = max(r_max, 512.0)
            tf = tuple(transform_point(p, mode) for p in sj.points)
            tr = tuple(transform_point(p, mode) for p in reversed(sj.points))
            df = _curve_max_distance(si.points, tf, samples=9)
            dr = _curve_max_distance(si.points, tr, samples=9)
            best_d, rev = (df, False) if df <= dr else (dr, True)
            if best_d <= tol:
                cands.append((best_d, i, j, rev))
    cands.sort(key=lambda item: (item[0], item[1], item[2]))
    for _d, i, j, rev in cands:
        if i not in used and j not in used:
            used.add(i)
            used.add(j)
            paired.append((i, j, rev))

    for i in range(n):
        if i in used:
            continue
        si = strokes[i]
        tol = max(si.radius_hu * 0.5, axis_tol)
        if all(axis_distance(p, mode) <= tol for p in si.points):
            self_sym.append((i, "axis"))
        elif len(si.points) >= 2:
            tr = tuple(transform_point(p, mode) for p in reversed(si.points))
            if _curve_max_distance(si.points, tr, samples=9) <= max(si.radius_hu, 512.0):
                self_sym.append((i, "bridge"))
            else:
                unmatched.append(i)
        else:
            unmatched.append(i)

    return paired, self_sym, unmatched
