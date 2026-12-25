"""Symmetry measurement & repair for ``ProjectState.mprefab_instances``.

Pure-core module (0 Qt/OpenGL/srctools/source/ui/tools imports), mirroring the
architecture of :mod:`core.symmetry.map_zones`:
- Supports ``POINT_180``, ``MIRROR_X``, ``MIRROR_Y`` (and ``QUAD_XY`` via 2-pass composition).
- Supports ``BALANCE_BOTH``, ``MIRROR_BE_TO_NF``, and ``MIRROR_NF_TO_BE``.
- Mirrors position, Source yaw, ``z_offset_hu``, and optional ``BE <-> NF`` counterpart
  asset IDs (e.g. ``nf_crate_large_01`` <-> ``be_crate_large_01``) on faction-swapping axes.
- Preserves ``terrain_invalidated = False`` (``mprefab_instances`` sit outside ``generation_inputs``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable, Mapping, Sequence

from ..layout import Base, Faction, Point2D, SymmetryMode
from ..mprefab import (
    MprefabDefinition,
    MprefabInstance,
    mprefab_symmetric_yaw,
    mprefab_symmetry_bucket_key,
    quantize_mprefab_scale,
    resolve_mprefab_counterpart_asset_id,
)
from .geometry import (
    _dist,
    _mode_swaps_factions,
    _next_id,
    average_symmetric_yaw,
    axis_distance,
    clamp_symmetric,
    project_to_axis,
    transform_point,
)
from .matching import _match_points_involution, _side_sign
from .types import _SYMMETRY_TOL_HU, SymmetryStrategy

_MIN_MPREFAB_PAIR_SEP_HU = 48.0


@dataclass(frozen=True)
class MprefabSymmetryMetrics:
    """Measured symmetry discrepancies for ``ProjectState.mprefab_instances``."""

    max_error_hu: float = 0.0
    max_yaw_error_deg: float = 0.0
    unmatched: int = 0
    counterpart_mismatches: int = 0


@dataclass(frozen=True)
class MprefabSymmetryRepair:
    """Repaired ``mprefab_instances`` tuple and report counters."""

    instances: tuple[MprefabInstance, ...]
    balanced: int = 0
    snapped_axis: int = 0
    mirrored: int = 0


def _angular_diff_deg(a: float, b: float) -> float:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def _counterpart_id_for_partner(
    inst: MprefabInstance,
    definitions_by_id: Mapping[str, MprefabDefinition],
    *,
    swap_factions: bool,
) -> str:
    return resolve_mprefab_counterpart_asset_id(
        inst.asset_id,
        definitions_by_id,
        explicit_counterpart=inst.counterpart_asset_id,
        swap_factions=swap_factions,
    )


def _counterpart_override_for_mirror(
    inst: MprefabInstance,
    mirrored_asset_id: str,
    swap_factions: bool,
) -> str:
    if not swap_factions:
        return inst.counterpart_asset_id
    if mirrored_asset_id != inst.asset_id and inst.counterpart_asset_id:
        return inst.asset_id
    return inst.counterpart_asset_id


def _bucket_instances(
    instances: Sequence[MprefabInstance],
    definitions_by_id: Mapping[str, MprefabDefinition],
) -> dict[tuple[str, int, bool, bool, bool], list[MprefabInstance]]:
    buckets: dict[tuple[str, int, bool, bool, bool], list[MprefabInstance]] = {}
    for inst in sorted(instances, key=lambda item: item.instance_id):
        bkey = mprefab_symmetry_bucket_key(
            inst.asset_id,
            definitions_by_id,
            explicit_counterpart=inst.counterpart_asset_id,
        )
        key = (bkey, int(inst.skin), bool(inst.solid), bool(inst.emit_vis_blockers), bool(inst.emit_zones))
        buckets.setdefault(key, []).append(inst)
    return buckets


def measure_mprefabs_symmetry(
    instances: Sequence[MprefabInstance],
    definitions: Sequence[MprefabDefinition],
    mode: SymmetryMode,
    *,
    be_base: Base | None,
    nf_base: Base | None,
    axis_tol: float,
    pair_tol: float,
) -> MprefabSymmetryMetrics:
    """Measure position, yaw, z-offset, and counterpart mismatches on ``mprefab_instances``."""

    if not instances or mode is SymmetryMode.OFF:
        return MprefabSymmetryMetrics()

    def_map = {d.asset_id: d for d in definitions}
    swap_fac = _mode_swaps_factions(mode, be_base, nf_base)
    max_err = 0.0
    max_yaw_err = 0.0
    unmatched = 0
    cp_mismatches = 0

    for bucket in _bucket_instances(instances, def_map).values():
        match = _match_points_involution(
            [item.instance_id for item in bucket],
            [Point2D(item.x, item.y) for item in bucket],
            mode,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            min_pair_sep=_MIN_MPREFAB_PAIR_SEP_HU,
        )
        for i, j in match.pairs:
            ia, ib = bucket[i], bucket[j]
            max_err = max(
                max_err,
                0.5 * _dist(Point2D(ia.x, ia.y), transform_point(Point2D(ib.x, ib.y), mode)),
                0.5 * abs(float(ia.z_offset_hu) - float(ib.z_offset_hu)),
            )
            if abs(float(ia.scale) - float(ib.scale)) > 1e-4:
                cp_mismatches += 1
            expected_yaw = mprefab_symmetric_yaw(ia.yaw_degrees, mode)
            max_yaw_err = max(max_yaw_err, 0.5 * _angular_diff_deg(ib.yaw_degrees, expected_yaw))
            expected_asset = _counterpart_id_for_partner(ia, def_map, swap_factions=swap_fac)
            if ib.asset_id != expected_asset:
                cp_mismatches += 1
        for i in match.axis_indices:
            ia = bucket[i]
            max_err = max(max_err, axis_distance(Point2D(ia.x, ia.y), mode))
        unmatched += len(match.unmatched_indices)

    return MprefabSymmetryMetrics(
        max_error_hu=max_err,
        max_yaw_error_deg=max_yaw_err,
        unmatched=unmatched,
        counterpart_mismatches=cp_mismatches,
    )


def repair_mprefabs_symmetry(
    instances: Sequence[MprefabInstance],
    definitions: Sequence[MprefabDefinition],
    mode: SymmetryMode,
    strategy: SymmetryStrategy,
    *,
    be_base: Base | None,
    nf_base: Base | None,
    source_base: Base | None,
    target_base: Base | None,
    source_faction: Faction | None = None,
    axis_tol: float,
    pair_tol: float,
    half_w: float,
    half_h: float,
    track_shift: Callable[[Point2D, Point2D], None],
) -> MprefabSymmetryRepair:
    """Repair ``ProjectState.mprefab_instances`` deterministically under ``mode`` and ``strategy``."""

    if not instances or mode is SymmetryMode.OFF:
        return MprefabSymmetryRepair(instances=tuple(instances))

    def_map = {d.asset_id: d for d in definitions}
    swap_fac = _mode_swaps_factions(mode, be_base, nf_base)
    used_ids: set[str] = {inst.instance_id for inst in instances}
    out: list[MprefabInstance] = []
    balanced = 0
    snapped_axis = 0
    mirrored = 0

    for bucket in _bucket_instances(instances, def_map).values():
        if strategy is SymmetryStrategy.BALANCE_BOTH:
            match = _match_points_involution(
                [item.instance_id for item in bucket],
                [Point2D(item.x, item.y) for item in bucket],
                mode,
                axis_tol=axis_tol,
                pair_tol=pair_tol,
                min_pair_sep=_MIN_MPREFAB_PAIR_SEP_HU,
            )
            for i, j in match.pairs:
                ia, ib = bucket[i], bucket[j]
                pa, pb = Point2D(ia.x, ia.y), Point2D(ib.x, ib.y)
                tb = transform_point(pb, mode)
                avg_a = clamp_symmetric(Point2D(0.5 * (pa.x + tb.x), 0.5 * (pa.y + tb.y)), half_w, half_h)
                avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                yaw_a, yaw_b = average_symmetric_yaw(ia.yaw_degrees, ib.yaw_degrees, mode)
                avg_z = 0.5 * (float(ia.z_offset_hu) + float(ib.z_offset_hu))
                avg_scale = quantize_mprefab_scale(0.5 * (float(ia.scale) + float(ib.scale)))
                asset_b = _counterpart_id_for_partner(ia, def_map, swap_factions=swap_fac)
                cp_b = _counterpart_override_for_mirror(ia, asset_b, swap_fac)
                new_a = replace(ia, x=avg_a.x, y=avg_a.y, yaw_degrees=yaw_a, z_offset_hu=avg_z, scale=avg_scale)
                new_b = replace(
                    ib,
                    asset_id=asset_b,
                    x=avg_b.x,
                    y=avg_b.y,
                    yaw_degrees=yaw_b,
                    z_offset_hu=avg_z,
                    scale=avg_scale,
                    counterpart_asset_id=cp_b,
                )
                if new_a != ia or new_b != ib:
                    balanced += 2
                    track_shift(pa, avg_a)
                    track_shift(pb, avg_b)
                out.append(new_a)
                out.append(new_b)

            for i in match.axis_indices:
                inst = bucket[i]
                pt = Point2D(inst.x, inst.y)
                proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                    snapped_axis += 1
                    track_shift(pt, proj)
                out.append(replace(inst, x=proj.x, y=proj.y))

            for i in match.unmatched_indices:
                inst = bucket[i]
                pt = clamp_symmetric(Point2D(inst.x, inst.y), half_w, half_h)
                mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                defn = def_map.get(inst.asset_id)
                min_sep = max(_MIN_MPREFAB_PAIR_SEP_HU, (defn.footprint_radius_hu * float(inst.scale) * 0.45) if defn else 48.0)
                if _dist(pt, mpt) >= min_sep:
                    asset_b = _counterpart_id_for_partner(inst, def_map, swap_factions=swap_fac)
                    cp_b = _counterpart_override_for_mirror(inst, asset_b, swap_fac)
                    out.append(replace(inst, x=pt.x, y=pt.y))
                    out.append(
                        replace(
                            inst,
                            instance_id=_next_id("mprefab-sym", used_ids),
                            asset_id=asset_b,
                            x=mpt.x,
                            y=mpt.y,
                            yaw_degrees=mprefab_symmetric_yaw(inst.yaw_degrees, mode),
                            counterpart_asset_id=cp_b,
                        )
                    )
                    mirrored += 1
                else:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    snapped_axis += 1
                    track_shift(pt, proj)
                    out.append(replace(inst, x=proj.x, y=proj.y))
        else:
            # Directional mirror (MIRROR_BE_TO_NF / MIRROR_NF_TO_BE)
            for inst in bucket:
                pt = Point2D(inst.x, inst.y)
                side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
                if side == 0:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        snapped_axis += 1
                        track_shift(pt, proj)
                    out.append(replace(inst, x=proj.x, y=proj.y))
                elif side > 0:
                    cpt = clamp_symmetric(pt, half_w, half_h)
                    mpt = clamp_symmetric(transform_point(cpt, mode), half_w, half_h)
                    asset_b = _counterpart_id_for_partner(inst, def_map, swap_factions=swap_fac)
                    cp_b = _counterpart_override_for_mirror(inst, asset_b, swap_fac)
                    out.append(replace(inst, x=cpt.x, y=cpt.y))
                    out.append(
                        replace(
                            inst,
                            instance_id=_next_id("mprefab-sym", used_ids),
                            asset_id=asset_b,
                            x=mpt.x,
                            y=mpt.y,
                            yaw_degrees=mprefab_symmetric_yaw(inst.yaw_degrees, mode),
                            counterpart_asset_id=cp_b,
                        )
                    )
                    mirrored += 1

    out.sort(key=lambda item: item.instance_id)
    return MprefabSymmetryRepair(
        instances=tuple(out),
        balanced=balanced,
        snapped_axis=snapped_axis,
        mirrored=mirrored,
    )


def mprefab_symmetric_transforms(
    point: Point2D,
    yaw_degrees: float,
    mode: SymmetryMode,
    *,
    eps: float = 1e-3,
) -> tuple[tuple[Point2D, float, SymmetryMode], ...]:
    """Return distinct ``(mirrored_point, mirrored_yaw, submode)`` tuples under ``mode``."""

    if mode is SymmetryMode.OFF:
        return ()
    submodes = (
        (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
        if mode is SymmetryMode.QUAD_XY
        else (mode,)
    )
    result: list[tuple[Point2D, float, SymmetryMode]] = []
    for sub in submodes:
        cand = transform_point(point, sub)
        if _dist(cand, point) <= eps:
            continue
        if any(_dist(cand, prev[0]) <= eps for prev in result):
            continue
        result.append((cand, mprefab_symmetric_yaw(yaw_degrees, sub), sub))
    return tuple(result)


def mirror_mprefab_instances(
    primary: MprefabInstance,
    definitions: Sequence[MprefabDefinition],
    mode: SymmetryMode,
    *,
    existing_ids: Sequence[str] = (),
    be_base: Base | None = None,
    nf_base: Base | None = None,
    clamp_xy: Callable[[float, float], tuple[float, float]] | None = None,
) -> tuple[MprefabInstance, ...]:
    """Return ``(primary, *mirrored_partners)`` with yaw & optional BE<->NF counterpart swap."""

    if mode is SymmetryMode.OFF:
        return (primary,)
    def_map = {d.asset_id: d for d in definitions}
    used = set(existing_ids)
    used.add(primary.instance_id)
    out: list[MprefabInstance] = [primary]
    for pt, myaw, sub in mprefab_symmetric_transforms(Point2D(primary.x, primary.y), primary.yaw_degrees, mode):
        mx, my = clamp_xy(pt.x, pt.y) if clamp_xy is not None else (pt.x, pt.y)
        swap_fac = _mode_swaps_factions(sub, be_base, nf_base)
        asset_b = _counterpart_id_for_partner(primary, def_map, swap_factions=swap_fac)
        cp_b = _counterpart_override_for_mirror(primary, asset_b, swap_fac)
        out.append(
            replace(
                primary,
                instance_id=_next_id("mprefab", used),
                asset_id=asset_b,
                x=float(mx),
                y=float(my),
                yaw_degrees=float(myaw) % 360.0,
                counterpart_asset_id=cp_b,
            )
        )
    return tuple(out)


def find_symmetric_mprefabs(
    instances: Sequence[MprefabInstance],
    definitions: Sequence[MprefabDefinition],
    instance_id: str,
    mode: SymmetryMode,
    *,
    tolerance_hu: float = 384.0,
) -> tuple[tuple[MprefabInstance, SymmetryMode], ...]:
    """Find matching symmetric partner ``(instance, submode)`` pairs for ``instance_id``."""

    if mode is SymmetryMode.OFF:
        return ()
    src = next((item for item in instances if item.instance_id == instance_id), None)
    if src is None:
        return ()
    def_map = {d.asset_id: d for d in definitions}
    src_bucket = mprefab_symmetry_bucket_key(
        src.asset_id, def_map, explicit_counterpart=src.counterpart_asset_id
    )
    matched = {src.instance_id}
    tol_sq = float(tolerance_hu) ** 2
    found: list[tuple[MprefabInstance, SymmetryMode]] = []
    for pt, _myaw, sub in mprefab_symmetric_transforms(Point2D(src.x, src.y), src.yaw_degrees, mode):
        best = min(
            (
                cand
                for cand in instances
                if cand.instance_id not in matched
                and mprefab_symmetry_bucket_key(
                    cand.asset_id, def_map, explicit_counterpart=cand.counterpart_asset_id
                )
                == src_bucket
                and ((cand.x - pt.x) ** 2 + (cand.y - pt.y) ** 2) <= tol_sq
            ),
            key=lambda cand: (cand.x - pt.x) ** 2 + (cand.y - pt.y) ** 2,
            default=None,
        )
        if best is not None:
            matched.add(best.instance_id)
            found.append((best, sub))
    return tuple(found)


__all__ = [
    "MprefabSymmetryMetrics",
    "MprefabSymmetryRepair",
    "find_symmetric_mprefabs",
    "measure_mprefabs_symmetry",
    "mirror_mprefab_instances",
    "mprefab_symmetric_transforms",
    "repair_mprefabs_symmetry",
]
