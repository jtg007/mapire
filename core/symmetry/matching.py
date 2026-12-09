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



def _top_unmatched_neighbors(
    neighbors: Sequence[int],
    partner: Sequence[int],
    edge_cost: dict[tuple[int, int], float],
    node: int,
) -> list[tuple[float, int]]:
    """Return all unmatched neighbors of ``node`` that can participate in an optimal augmenting path."""

    unmatched_costs = [(edge_cost[(u, node)], u) for u in neighbors if partner[u] == -1]
    if len(unmatched_costs) <= 2:
        return unmatched_costs
    unmatched_costs.sort()
    # Any neighbor strictly costlier than the 2nd-cheapest candidate can never beat both of the top 2
    # (at least one of the top 2 is distinct from any chosen partner on the opposite side).
    cutoff = unmatched_costs[1][0]
    out = [unmatched_costs[0], unmatched_costs[1]]
    for item in unmatched_costs[2:]:
        if item[0] <= cutoff:
            out.append(item)
        else:
            break
    return out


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

    t_points = [transform_point(p, mode) for p in points]
    axis_dists = [0.5 * _dist(points[i], t_points[i]) for i in range(n)]
    axis_candidates = {i for i in range(n) if allow_axis and axis_dists[i] <= axis_tol}

    edge_cost: dict[tuple[int, int], float] = {}
    adj: list[list[int]] = [[] for _ in range(n)]
    candidates: list[tuple[float, str, str, int, int]] = []

    def _consider_pair(i: int, j: int) -> None:
        ti = t_points[j]
        raw = _dist(points[i], ti)
        if raw > pair_tol:
            return
        # Never drag a center/axis node out to pair with a distant flank node.
        if (i in axis_candidates) != (j in axis_candidates):
            if max(axis_dists[i], axis_dists[j]) > 2.0 * axis_tol:
                return
        # If both sit near the axis, only pair if pairing beats snapping both onto the axis.
        if i in axis_candidates and j in axis_candidates:
            if raw > axis_dists[i] + axis_dists[j] + 1e-6:
                return
        # Collapse guard: averaged pair must keep >= min_pair_sep apart.
        avg_i = Point2D(0.5 * (points[i].x + ti.x), 0.5 * (points[i].y + ti.y))
        avg_j = transform_point(avg_i, mode)
        if _dist(avg_i, avg_j) < min_pair_sep:
            return
        penalty = topo_penalty_fn(i, j) if topo_penalty_fn is not None else 0.0
        cost = raw + penalty
        edge_cost[(i, j)] = cost
        edge_cost[(j, i)] = cost
        adj[i].append(j)
        adj[j].append(i)
        candidates.append((cost, ids[i], ids[j], i, j))

    if n >= 48 and pair_tol > 0.0 and math.isfinite(pair_tol):
        inv_cell = 1.0 / pair_tol
        buckets: dict[tuple[int, int], list[int]] = {}
        for j, tp in enumerate(t_points):
            buckets.setdefault(
                (math.floor(tp.x * inv_cell), math.floor(tp.y * inv_cell)), []
            ).append(j)
        for i, pi in enumerate(points):
            cx = math.floor(pi.x * inv_cell)
            cy = math.floor(pi.y * inv_cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bucket = buckets.get((cx + dx, cy + dy))
                    if not bucket:
                        continue
                    for j in bucket:
                        if j > i:
                            _consider_pair(i, j)
    else:
        for i in range(n):
            for j in range(i + 1, n):
                _consider_pair(i, j)

    for nbrs in adj:
        if len(nbrs) > 1:
            nbrs.sort()

    # 1) Deterministic greedy start
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    partner: list[int] = [-1] * n
    for _cost, _id_i, _id_j, i, j in candidates:
        if partner[i] == -1 and partner[j] == -1:
            partner[i] = j
            partner[j] = i

    # 2) Deterministic augmenting-path + 1-swap + 2-opt refinement (sparse adjacency lists)
    max_iters = max(4, 2 * n)
    for _ in range(max_iters):
        improved = False
        unmatched = [i for i in range(n) if partner[i] == -1]
        matched_pairs = [(i, partner[i]) for i in range(n) if i < partner[i]]

        # 2a) Augmenting path u - x == y - v (increases cardinality by +1)
        best_aug: tuple[float, int, int, int, int] | None = None
        if len(unmatched) >= 2 and matched_pairs:
            for a, b in matched_pairs:
                ua = _top_unmatched_neighbors(adj[a], partner, edge_cost, a)
                if not ua:
                    continue
                ub = _top_unmatched_neighbors(adj[b], partner, edge_cost, b)
                if not ub:
                    continue
                cost_ab = edge_cost[(a, b)]
                for cost_ua, u_a in ua:
                    for cost_vb, u_b in ub:
                        if u_a == u_b:
                            continue
                        delta = cost_ua + cost_vb - cost_ab
                        if u_a < u_b:
                            cand = (delta, u_a, a, b, u_b)
                        else:
                            cand = (delta, u_b, b, a, u_a)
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

        # 2b) 1-swap: unmatched u replaces partner of keep if strictly cheaper
        best_one: tuple[float, int, int, int] | None = None
        if unmatched and matched_pairs:
            for u in unmatched:
                for keep in adj[u]:
                    drop = partner[keep]
                    if drop == -1:
                        continue
                    cur = edge_cost[(keep, drop)]
                    cost_uk = edge_cost[(u, keep)]
                    if cost_uk < cur - 1e-6:
                        cand = (cost_uk - cur, u, keep, drop)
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
        if len(matched_pairs) >= 2:
            for a, b in matched_pairs:
                cost_ab = edge_cost[(a, b)]
                for w in adj[a]:
                    p = partner[w]
                    if p == -1 or w == b:
                        continue
                    if w < p:
                        c, d = w, p
                        if c <= a:
                            continue
                        cost_bd = edge_cost.get((b, d))
                        if cost_bd is not None:
                            cur = cost_ab + edge_cost[(c, d)]
                            new_cost = edge_cost[(a, c)] + cost_bd
                            if new_cost < cur - 1e-6:
                                cand = (new_cost - cur, a, c, b, d)
                                if best_two is None or cand < best_two:
                                    best_two = cand
                    else:
                        c, d = p, w
                        if c <= a:
                            continue
                        cost_bc = edge_cost.get((b, c))
                        if cost_bc is not None:
                            cur = cost_ab + edge_cost[(c, d)]
                            new_cost = edge_cost[(a, d)] + cost_bc
                            if new_cost < cur - 1e-6:
                                cand = (new_cost - cur, a, d, b, c)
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
    adj_l: list[list[int]] = [[] for _ in range(nl)]
    cands: list[tuple[float, str, str, int, int]] = []
    t_right = [transform_point(p, mode) for p in right_pts]
    if nl * nr >= 2000 and pair_tol > 0.0 and math.isfinite(pair_tol):
        inv_cell = 1.0 / pair_tol
        r_buckets: dict[tuple[int, int], list[int]] = {}
        for j, tp in enumerate(t_right):
            r_buckets.setdefault(
                (math.floor(tp.x * inv_cell), math.floor(tp.y * inv_cell)), []
            ).append(j)
        for i, lp in enumerate(left_pts):
            cx = math.floor(lp.x * inv_cell)
            cy = math.floor(lp.y * inv_cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bucket = r_buckets.get((cx + dx, cy + dy))
                    if not bucket:
                        continue
                    for j in bucket:
                        d = _dist(lp, t_right[j])
                        if d <= pair_tol:
                            edge_cost[(i, j)] = d
                            adj_l[i].append(j)
                            cands.append((d, left_ids[i], right_ids[j], i, j))
    else:
        for i in range(nl):
            lp = left_pts[i]
            for j in range(nr):
                d = _dist(lp, t_right[j])
                if d <= pair_tol:
                    edge_cost[(i, j)] = d
                    adj_l[i].append(j)
                    cands.append((d, left_ids[i], right_ids[j], i, j))
    cands.sort(key=lambda item: (item[0], item[1], item[2]))
    match_l = [-1] * nl
    match_r = [-1] * nr
    for _d, _li, _rj, i, j in cands:
        if match_l[i] == -1 and match_r[j] == -1:
            match_l[i] = j
            match_r[j] = i

    # 2-opt refinement for bipartite pairs (sparse adjacency lists)
    for _ in range(max(4, nl + nr)):
        improved = False
        pairs = [(i, match_l[i]) for i in range(nl) if match_l[i] != -1]
        for i1, j1 in pairs:
            cost_1 = edge_cost[(i1, j1)]
            best_i2: int | None = None
            best_j2: int = -1
            for j2 in adj_l[i1]:
                i2 = match_r[j2]
                if i2 <= i1:
                    continue
                cost_21 = edge_cost.get((i2, j1))
                if cost_21 is not None:
                    if edge_cost[(i1, j2)] + cost_21 < cost_1 + edge_cost[(i2, j2)] - 1e-6:
                        if best_i2 is None or i2 < best_i2:
                            best_i2 = i2
                            best_j2 = j2
            if best_i2 is not None:
                match_l[i1], match_l[best_i2] = best_j2, j1
                match_r[best_j2], match_r[j1] = i1, best_i2
                improved = True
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


def _sample_polyline_uniform(points: Sequence[Point2D], samples: int = 9) -> tuple[Point2D, ...]:
    """Sample ``points`` at ``samples`` evenly spaced arc-length fractions in one pass."""

    if not points:
        return ()
    if len(points) == 1:
        return (points[0],) * samples
    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + _dist(a, b))
    total = cum[-1]
    if total <= _EPS:
        n_pts = len(points)
        fracs = [idx / max(1, n_pts - 1) for idx in range(n_pts)]
    else:
        inv_total = 1.0 / total
        fracs = [c * inv_total for c in cum]
    denom = max(1, samples - 1)
    seg = 0
    last_seg = len(fracs) - 2
    out: list[Point2D] = []
    for s_idx in range(samples):
        frac = s_idx / denom
        if frac <= 0.0:
            out.append(points[0])
            continue
        if frac >= 1.0:
            out.append(points[-1])
            continue
        while seg < last_seg and frac > fracs[seg + 1]:
            seg += 1
        f0, f1 = fracs[seg], fracs[seg + 1]
        span = f1 - f0
        local = 0.0 if span <= _EPS else max(0.0, min(1.0, (frac - f0) / span))
        out.append(_lerp(points[seg], points[seg + 1], local))
    return tuple(out)


def _sampled_max_dist(pts_a: Sequence[Point2D], pts_b: Sequence[Point2D]) -> float:
    if not pts_a or not pts_b:
        return 0.0
    best = 0.0
    for a, b in zip(pts_a, pts_b):
        d = math.hypot(b.x - a.x, b.y - a.y)
        if d > best:
            best = d
    return best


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
    if n == 0:
        return paired, self_sym, unmatched

    # Precompute 9-point uniform arc-length samples once per stroke (O(n) instead of O(n^2) resamples).
    sampled_orig: list[tuple[Point2D, ...]] = []
    sampled_tf: list[tuple[Point2D, ...]] = []
    sampled_tr: list[tuple[Point2D, ...]] = []
    by_kind: dict[object, list[int]] = {}
    for idx, st in enumerate(strokes):
        s_orig = _sample_polyline_uniform(st.points, 9)
        s_tf = tuple(transform_point(p, mode) for p in s_orig)
        s_tr = _sample_polyline_uniform(tuple(transform_point(p, mode) for p in reversed(st.points)), 9)
        sampled_orig.append(s_orig)
        sampled_tf.append(s_tf)
        sampled_tr.append(s_tr)
        by_kind.setdefault(st.kind, []).append(idx)

    cands: list[tuple[float, int, int, bool]] = []
    for indices in by_kind.values():
        m = len(indices)
        for pos_a in range(m):
            i = indices[pos_a]
            si = strokes[i]
            pts_i = sampled_orig[i]
            mid_i = pts_i[4] if len(pts_i) >= 5 else None
            ri = si.radius_hu
            for pos_b in range(pos_a + 1, m):
                j = indices[pos_b]
                sj = strokes[j]
                rj = sj.radius_hu
                r_min = max(1.0, min(ri, rj))
                r_max = max(ri, rj)
                if r_max / r_min > 1.75:
                    continue
                tol = max(r_max, 512.0)
                tf_j = sampled_tf[j]
                tr_j = sampled_tr[j]
                if mid_i is not None and len(tf_j) >= 5 and len(tr_j) >= 5:
                    if (
                        math.hypot(tf_j[4].x - mid_i.x, tf_j[4].y - mid_i.y) > tol
                        and math.hypot(tr_j[4].x - mid_i.x, tr_j[4].y - mid_i.y) > tol
                    ):
                        continue
                df = _sampled_max_dist(pts_i, tf_j)
                dr = _sampled_max_dist(pts_i, tr_j)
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
            if _sampled_max_dist(sampled_orig[i], sampled_tr[i]) <= max(si.radius_hu, 512.0):
                self_sym.append((i, "bridge"))
            else:
                unmatched.append(i)
        else:
            unmatched.append(i)

    return paired, self_sym, unmatched
