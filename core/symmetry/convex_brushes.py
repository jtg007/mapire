"""Pure-core symmetry measurement, mirroring, and repair for ``ProjectState.convex_brushes``.

Preserves exact half-space winding and Valve-220 Texture-Lock under ``MIRROR_X``, ``MIRROR_Y``,
``POINT_180``, and ``QUAD_XY`` while keeping ``terrain_invalidated = False`` (``convex_brushes``
sit outside ``generation_inputs``).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Callable

import numpy as np

from ..brush_entities import (
    BrushEntityRecord,
    clone_brush_entities_for_copied_brushes,
    prune_orphaned_brush_entities,
)
from ..convex_brush import ConvexBrush, next_convex_brush_id
from ..layout import Base, Faction, Point2D, SymmetryMode
from .geometry import axis_distance, symmetric_point
from .matching import _side_sign
from .types import SymmetryStrategy


@dataclass(frozen=True)
class ConvexBrushSymmetryMetrics:
    """Measured symmetry discrepancies for ``ProjectState.convex_brushes``."""

    max_error_hu: float = 0.0
    unmatched: int = 0


@dataclass(frozen=True)
class ConvexBrushSymmetryRepair:
    """Repaired ``convex_brushes`` and ``brush_entities`` tuples with report counters."""

    brushes: tuple[ConvexBrush, ...]
    brush_entities: tuple[BrushEntityRecord, ...] = ()
    balanced: int = 0
    snapped_axis: int = 0
    mirrored: int = 0
    mirrored_entity_pairs: tuple[tuple[str, str], ...] = ()


def _symmetry_matrix(mode: SymmetryMode) -> np.ndarray | None:
    if mode is SymmetryMode.MIRROR_X:
        return np.diag([-1.0, 1.0, 1.0])
    if mode is SymmetryMode.MIRROR_Y:
        return np.diag([1.0, -1.0, 1.0])
    if mode is SymmetryMode.POINT_180:
        return np.diag([-1.0, -1.0, 1.0])
    return None


def mirror_convex_brush_mode(
    brush: ConvexBrush,
    mode: SymmetryMode,
    *,
    new_brush_id: str,
) -> ConvexBrush | None:
    """Reflect *brush* around world origin ``(0, 0, 0)`` under *mode* with Texture-Lock."""
    mat = _symmetry_matrix(mode)
    if mat is None:
        return None
    return brush.transformed(
        mat,
        (0.0, 0.0, 0.0),
        pivot=(0.0, 0.0, 0.0),
        texture_lock=True,
        new_brush_id=new_brush_id,
    )


def _brush_entity_class_map(brush_entities: Sequence[BrushEntityRecord]) -> dict[str, str]:
    return {e.brush_entity_id: e.classname.strip().lower() for e in brush_entities}


def _brush_symmetry_key(brush: ConvexBrush, ent_cls_by_id: Mapping[str, str]) -> tuple[str, str]:
    return (brush.target_class, ent_cls_by_id.get(brush.brush_entity_id, ""))


def mirror_convex_brushes(
    brush: ConvexBrush,
    mode: SymmetryMode,
    existing: Sequence[ConvexBrush] = (),
    *,
    axis_tol_hu: float = 16.0,
    brush_entities: Sequence[BrushEntityRecord] = (),
) -> tuple[ConvexBrush, ...]:
    """Return deduplicated mirrored partner brush(es) for *brush* under *mode* (supports ``QUAD_XY``)."""
    if mode is SymmetryMode.OFF:
        return ()
    ent_cls = _brush_entity_class_map(brush_entities)
    src_key = _brush_symmetry_key(brush, ent_cls)
    sub_modes = (
        (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
        if mode is SymmetryMode.QUAD_XY
        else (mode,)
    )
    pool: list[ConvexBrush] = [*existing, brush]
    created: list[ConvexBrush] = []
    for sub in sub_modes:
        cand_id = next_convex_brush_id(pool)
        mirrored = mirror_convex_brush_mode(brush, sub, new_brush_id=cand_id)
        if mirrored is None:
            continue
        mx, my, mz = mirrored.origin
        if any(
            math.hypot(b.origin[0] - mx, b.origin[1] - my) <= axis_tol_hu
            and abs(b.origin[2] - mz) <= axis_tol_hu
            and _brush_symmetry_key(b, ent_cls) == src_key
            for b in pool
        ):
            continue
        pool.append(mirrored)
        created.append(mirrored)
    return tuple(created)


def measure_convex_brushes_symmetry(
    brushes: Sequence[ConvexBrush],
    mode: SymmetryMode,
    *,
    axis_tol: float,
    pair_tol: float,
    brush_entities: Sequence[BrushEntityRecord] = (),
) -> ConvexBrushSymmetryMetrics:
    """Measure position error and unmatched counts across ``ProjectState.convex_brushes``."""
    if not brushes or mode is SymmetryMode.OFF:
        return ConvexBrushSymmetryMetrics()
    if mode is SymmetryMode.QUAD_XY:
        mx = measure_convex_brushes_symmetry(
            brushes, SymmetryMode.MIRROR_X, axis_tol=axis_tol, pair_tol=pair_tol, brush_entities=brush_entities
        )
        my = measure_convex_brushes_symmetry(
            brushes, SymmetryMode.MIRROR_Y, axis_tol=axis_tol, pair_tol=pair_tol, brush_entities=brush_entities
        )
        return ConvexBrushSymmetryMetrics(
            max_error_hu=max(mx.max_error_hu, my.max_error_hu),
            unmatched=mx.unmatched + my.unmatched,
        )

    ent_cls = _brush_entity_class_map(brush_entities)
    used: set[int] = set()
    max_err = 0.0
    unmatched = 0
    for i, b in enumerate(brushes):
        if i in used:
            continue
        ox, oy, oz = b.origin
        pt = Point2D(ox, oy)
        if axis_distance(pt, mode) <= axis_tol:
            used.add(i)
            continue
        mirror_pt = symmetric_point(pt, mode)
        if mirror_pt is None:
            continue
        b_key = _brush_symmetry_key(b, ent_cls)
        best_j = -1
        best_d = pair_tol
        for j, cand in enumerate(brushes):
            if j == i or j in used or _brush_symmetry_key(cand, ent_cls) != b_key:
                continue
            d = math.hypot(cand.origin[0] - mirror_pt.x, cand.origin[1] - mirror_pt.y)
            dz = abs(cand.origin[2] - oz)
            err = math.hypot(d, dz)
            if err <= best_d:
                best_d = err
                best_j = j
        if best_j >= 0:
            used.add(i)
            used.add(best_j)
            max_err = max(max_err, best_d)
        else:
            unmatched += 1
    return ConvexBrushSymmetryMetrics(max_error_hu=max_err, unmatched=unmatched)


def repair_convex_brushes_symmetry(
    brushes: Sequence[ConvexBrush],
    mode: SymmetryMode,
    strategy: SymmetryStrategy,
    *,
    be_base: Base | None,
    nf_base: Base | None,
    source_base: Base | None,
    target_base: Base | None,
    source_faction: Faction | None,
    axis_tol: float,
    pair_tol: float,
    brush_entities: Sequence[BrushEntityRecord] = (),
    track_shift: Callable[[float], None] | None = None,
) -> ConvexBrushSymmetryRepair:
    """Repair ``ProjectState.convex_brushes`` (and ``brush_entities``) deterministically."""
    del be_base, nf_base, source_faction
    if not brushes or mode is SymmetryMode.OFF:
        pruned = prune_orphaned_brush_entities(brushes, brush_entities)
        return ConvexBrushSymmetryRepair(brushes=tuple(brushes), brush_entities=pruned)

    def _mirror_origin(orig: tuple[float, float, float]) -> tuple[float, float, float]:
        mp = symmetric_point(Point2D(orig[0], orig[1]), mode)
        return (orig if mp is None else (float(mp.x), float(mp.y), float(orig[2])))

    ent_cls = _brush_entity_class_map(brush_entities)
    ent_by_id = {e.brush_entity_id: e for e in brush_entities}
    origin_updates: dict[str, tuple[float, float, float]] = {}

    def _finalize_with_entities(
        out_brushes: list[ConvexBrush],
        mir_srcs: list[ConvexBrush],
        mir_partners: list[ConvexBrush],
    ) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...], tuple[tuple[str, str], ...]]:
        cur_ents: list[BrushEntityRecord] = [
            (replace(e, origin_hu=origin_updates[e.brush_entity_id]) if e.brush_entity_id in origin_updates else e)
            for e in brush_entities
        ]
        ent_pairs: list[tuple[str, str]] = []
        if mir_partners:
            rebound, new_ents = clone_brush_entities_for_copied_brushes(
                mir_srcs,
                mir_partners,
                brush_entities,
                cur_ents,
                mirror_origin_fn=_mirror_origin,
            )
            seen_pair: set[tuple[str, str]] = set()
            for src_b, reb_b in zip(mir_srcs, rebound):
                if src_b.brush_entity_id and reb_b.brush_entity_id and src_b.brush_entity_id != reb_b.brush_entity_id:
                    pair = (src_b.brush_entity_id, reb_b.brush_entity_id)
                    if pair not in seen_pair:
                        seen_pair.add(pair)
                        ent_pairs.append(pair)
            by_id = {b.brush_id: b for b in rebound}
            out_brushes = [by_id.get(b.brush_id, b) for b in out_brushes]
            cur_ents.extend(new_ents)
        out_brushes.sort(key=lambda b: b.brush_id)
        pruned_ents = prune_orphaned_brush_entities(out_brushes, cur_ents)
        return tuple(out_brushes), pruned_ents, tuple(ent_pairs)

    one_sided = strategy in (SymmetryStrategy.MIRROR_BE_TO_NF, SymmetryStrategy.MIRROR_NF_TO_BE)
    result: list[ConvexBrush] = []
    mir_srcs: list[ConvexBrush] = []
    mir_partners: list[ConvexBrush] = []
    balanced = 0
    snapped_axis = 0
    mirrored = 0

    if one_sided and source_base is not None:
        src_pt = Point2D(source_base.x, source_base.y)
        tgt_pt = Point2D(target_base.x, target_base.y) if target_base is not None else None
        src_sign = _side_sign(src_pt, mode, src_pt, tgt_pt)
        kept_sources: list[ConvexBrush] = []
        for b in brushes:
            pt = Point2D(b.origin[0], b.origin[1])
            if axis_distance(pt, mode) <= axis_tol:
                result.append(b)
                snapped_axis += 1
                continue
            if _side_sign(pt, mode, src_pt, tgt_pt) == src_sign:
                kept_sources.append(b)
                result.append(b)
        for src in kept_sources:
            partner_id = next_convex_brush_id(result)
            partner = mirror_convex_brush_mode(src, mode, new_brush_id=partner_id)
            if partner is not None:
                result.append(partner)
                mir_srcs.append(src)
                mir_partners.append(partner)
                mirrored += 1
        final_b, final_e, ent_pairs = _finalize_with_entities(result, mir_srcs, mir_partners)
        return ConvexBrushSymmetryRepair(
            final_b, brush_entities=final_e, balanced=balanced, snapped_axis=snapped_axis,
            mirrored=mirrored, mirrored_entity_pairs=ent_pairs,
        )

    used: set[int] = set()
    pool: list[ConvexBrush] = list(brushes)
    for i, b in enumerate(brushes):
        if i in used:
            continue
        ox, oy, oz = b.origin
        pt = Point2D(ox, oy)
        if axis_distance(pt, mode) <= axis_tol:
            used.add(i)
            result.append(b)
            snapped_axis += 1
            continue
        mirror_pt = symmetric_point(pt, mode)
        if mirror_pt is None:
            result.append(b)
            continue
        b_key = _brush_symmetry_key(b, ent_cls)
        best_j = -1
        best_d = pair_tol
        for j, cand in enumerate(brushes):
            if j == i or j in used or _brush_symmetry_key(cand, ent_cls) != b_key:
                continue
            d = math.hypot(cand.origin[0] - mirror_pt.x, cand.origin[1] - mirror_pt.y)
            dz = abs(cand.origin[2] - oz)
            err = math.hypot(d, dz)
            if err <= best_d:
                best_d = err
                best_j = j
        if best_j >= 0:
            used.add(i)
            used.add(best_j)
            cand = brushes[best_j]
            result.append(b)
            if best_d > 1e-3:
                repaired_partner = mirror_convex_brush_mode(b, mode, new_brush_id=cand.brush_id)
                if repaired_partner is not None:
                    if cand.brush_entity_id:
                        repaired_partner = replace(repaired_partner, brush_entity_id=cand.brush_entity_id)
                        src_ent = ent_by_id.get(b.brush_entity_id)
                        if src_ent is not None and src_ent.origin_hu is not None:
                            origin_updates[cand.brush_entity_id] = _mirror_origin(src_ent.origin_hu)
                    result.append(repaired_partner)
                    balanced += 1
                    if track_shift is not None:
                        track_shift(best_d)
                else:
                    result.append(cand)
            else:
                result.append(cand)
        else:
            used.add(i)
            result.append(b)
            partner_id = next_convex_brush_id(pool)
            partner = mirror_convex_brush_mode(b, mode, new_brush_id=partner_id)
            if partner is not None:
                pool.append(partner)
                result.append(partner)
                mir_srcs.append(b)
                mir_partners.append(partner)
                mirrored += 1

    final_b, final_e, ent_pairs = _finalize_with_entities(result, mir_srcs, mir_partners)
    return ConvexBrushSymmetryRepair(
        brushes=final_b,
        brush_entities=final_e,
        balanced=balanced,
        snapped_axis=snapped_axis,
        mirrored=mirrored,
        mirrored_entity_pairs=ent_pairs,
    )


__all__ = [
    "ConvexBrushSymmetryMetrics",
    "ConvexBrushSymmetryRepair",
    "measure_convex_brushes_symmetry",
    "mirror_convex_brush_mode",
    "mirror_convex_brushes",
    "repair_convex_brushes_symmetry",
]
