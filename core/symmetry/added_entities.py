"""Pure-core symmetry measurement & repair for ``ProjectState.added_entities`` (Etappe 4c.2).

Mirrors canonical Source point entities (``move_rope``, ``keyframe_rope``, ``path_track``,
``prop_dynamic_override``, ``point_spotlight``, ``info_overlay``, etc.) under ``MIRROR_X``,
``MIRROR_Y``, ``POINT_180``, and ``QUAD_XY`` while consistently rewriting ``targetname``,
``NextKey``, ``target``, ``altpath``, ``parentname``, and Entity I/O targets across both
``added_entities`` and mirrored ``brush_entities`` (zero cross-map rope/track pointers!).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Sequence

from ..brush_entities import BrushEntityRecord
from ..layout import Base, Faction, Point2D, SymmetryMode
from ..scene.overlay_types import AddedEntity
from ..scene.vmf_balance_audit import VmfMirrorAxis
from ..scene.vmf_symmetry_math import (
    build_mirrored_targetname_map,
    mirror_angles_3d,
    mirror_info_overlay_keyvalues,
    rewrite_mirrored_connections,
    rewrite_mirrored_link_keyvalues,
    swap_empires_faction_classname,
    swap_empires_faction_keyvalues,
    swap_empires_faction_model,
)
from .geometry import axis_distance, symmetric_point
from .matching import _side_sign
from .types import SymmetryStrategy


@dataclass(frozen=True)
class AddedEntitySymmetryMetrics:
    """Measured symmetry discrepancies for ``ProjectState.added_entities``."""

    max_error_hu: float = 0.0
    unmatched: int = 0


@dataclass(frozen=True)
class AddedEntitySymmetryRepair:
    """Repaired ``added_entities`` & updated ``brush_entities`` tuples with report counters."""

    added_entities: tuple[AddedEntity, ...]
    brush_entities: tuple[BrushEntityRecord, ...]
    balanced: int = 0
    snapped_axis: int = 0
    mirrored: int = 0


def _mode_to_vmf_axis(mode: SymmetryMode, *, swap_faction: bool = True) -> VmfMirrorAxis | None:
    if mode is SymmetryMode.MIRROR_X:
        return VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=0.0, center_y=0.0, swap_faction=swap_faction)
    if mode is SymmetryMode.MIRROR_Y:
        return VmfMirrorAxis(enabled=True, mode="mirror_y", center_x=0.0, center_y=0.0, swap_faction=swap_faction)
    if mode is SymmetryMode.POINT_180:
        return VmfMirrorAxis(enabled=True, mode="point_180", center_x=0.0, center_y=0.0, swap_faction=swap_faction)
    return None


def _entity_key(ent: AddedEntity) -> tuple[str, str]:
    return (ent.classname.strip().lower(), str(ent.model or "").strip().lower())


def _are_opposite_sides(a: Point2D, b: Point2D, mode: SymmetryMode, axis_tol: float) -> bool:
    """Return True iff *a* and *b* lie strictly on opposite sides of the symmetry axis."""
    if mode is SymmetryMode.MIRROR_X:
        return (a.x > axis_tol and b.x < -axis_tol) or (a.x < -axis_tol and b.x > axis_tol)
    if mode is SymmetryMode.MIRROR_Y:
        return (a.y > axis_tol and b.y < -axis_tol) or (a.y < -axis_tol and b.y > axis_tol)
    if mode is SymmetryMode.POINT_180:
        return (a.x * b.x + a.y * b.y) < 0.0
    return False


def _entities_directly_linked(a: AddedEntity, b: AddedEntity) -> bool:
    """Return True if *a* and *b* reference each other via targetname/target/NextKey/altpath/parentname."""
    akv = {str(k).strip().lower(): str(v).strip().lower() for k, v in a.keyvalues if str(v).strip()}
    bkv = {str(k).strip().lower(): str(v).strip().lower() for k, v in b.keyvalues if str(v).strip()}
    an = akv.get("targetname", "")
    bn = bkv.get("targetname", "")
    link_keys = ("target", "nextkey", "altpath", "parentname")
    if bn and any(akv.get(k) == bn for k in link_keys):
        return True
    if an and any(bkv.get(k) == an for k in link_keys):
        return True
    return False


def _next_added_id(pool: Sequence[AddedEntity]) -> str:
    used = {e.entity_id for e in pool}
    idx = len(pool) + 1
    while f"ent_{idx:04d}" in used:
        idx += 1
    return f"ent_{idx:04d}"


def measure_added_entities_symmetry(
    added_entities: Sequence[AddedEntity],
    mode: SymmetryMode,
    *,
    axis_tol: float,
    pair_tol: float,
) -> AddedEntitySymmetryMetrics:
    """Measure position error and unmatched counts across ``ProjectState.added_entities``."""
    if not added_entities or mode is SymmetryMode.OFF:
        return AddedEntitySymmetryMetrics()
    if mode is SymmetryMode.QUAD_XY:
        mx = measure_added_entities_symmetry(added_entities, SymmetryMode.MIRROR_X, axis_tol=axis_tol, pair_tol=pair_tol)
        my = measure_added_entities_symmetry(added_entities, SymmetryMode.MIRROR_Y, axis_tol=axis_tol, pair_tol=pair_tol)
        return AddedEntitySymmetryMetrics(
            max_error_hu=max(mx.max_error_hu, my.max_error_hu),
            unmatched=mx.unmatched + my.unmatched,
        )

    used: set[int] = set()
    max_err = 0.0
    unmatched = 0
    for i, ent in enumerate(added_entities):
        if i in used:
            continue
        ox, oy, oz = float(ent.origin[0]), float(ent.origin[1]), float(ent.origin[2])
        pt = Point2D(ox, oy)
        if axis_distance(pt, mode) <= axis_tol:
            used.add(i)
            continue
        mp = symmetric_point(pt, mode)
        if mp is None:
            continue
        ekey = _entity_key(ent)
        swap_key = (
            swap_empires_faction_classname(ent.classname).strip().lower(),
            swap_empires_faction_model(ent.model or "").strip().lower(),
        )
        valid_keys = frozenset((ekey, swap_key))
        best_j, best_d = -1, pair_tol
        for j, cand in enumerate(added_entities):
            if j == i or j in used or _entity_key(cand) not in valid_keys:
                continue
            if not _are_opposite_sides(pt, Point2D(float(cand.origin[0]), float(cand.origin[1])), mode, axis_tol):
                continue
            if _entities_directly_linked(ent, cand):
                continue
            err = math.hypot(math.hypot(cand.origin[0] - mp.x, cand.origin[1] - mp.y), abs(cand.origin[2] - oz))
            if err <= best_d:
                best_d, best_j = err, j
        if best_j >= 0:
            used.add(i)
            used.add(best_j)
            max_err = max(max_err, best_d)
        else:
            unmatched += 1
    return AddedEntitySymmetryMetrics(max_error_hu=max_err, unmatched=unmatched)


def repair_added_entities_symmetry(
    added_entities: Sequence[AddedEntity],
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
    mirrored_brush_entity_pairs: Sequence[tuple[str, str]] = (),
    swaps_factions: bool = True,
    track_shift: Callable[[float], None] | None = None,
) -> AddedEntitySymmetryRepair:
    """Repair ``ProjectState.added_entities`` & rewrite mirrored targetname/NextKey/target/parentname chains."""
    del be_base, nf_base
    eff_faction = source_faction if source_faction is not None else Faction.BE
    axis = _mode_to_vmf_axis(mode, swap_faction=swaps_factions)
    if axis is None or (not added_entities and not mirrored_brush_entity_pairs):
        return AddedEntitySymmetryRepair(tuple(added_entities), tuple(brush_entities))

    bent_by_id = {e.brush_entity_id: e for e in brush_entities}
    one_sided = strategy in (SymmetryStrategy.MIRROR_BE_TO_NF, SymmetryStrategy.MIRROR_NF_TO_BE)

    kept: list[AddedEntity] = []
    to_mirror: list[AddedEntity] = []
    balanced = 0
    snapped_axis = 0

    if one_sided and source_base is not None:
        for ent in added_entities:
            pt = Point2D(float(ent.origin[0]), float(ent.origin[1]))
            side = _side_sign(pt, mode, source_base, target_base, eff_faction, axis_tol)
            if side == 0:
                kept.append(ent)
                snapped_axis += 1
                continue
            if side > 0:
                kept.append(ent)
                to_mirror.append(ent)
    else:
        used: set[int] = set()
        for i, ent in enumerate(added_entities):
            if i in used:
                continue
            ox, oy, oz = float(ent.origin[0]), float(ent.origin[1]), float(ent.origin[2])
            pt = Point2D(ox, oy)
            if axis_distance(pt, mode) <= axis_tol:
                used.add(i)
                kept.append(ent)
                snapped_axis += 1
                continue
            mp = symmetric_point(pt, mode)
            if mp is None:
                kept.append(ent)
                continue
            ekey = _entity_key(ent)
            swap_key = (
                swap_empires_faction_classname(ent.classname).strip().lower(),
                swap_empires_faction_model(ent.model or "").strip().lower(),
            )
            valid_keys = frozenset((ekey, swap_key))
            best_j, best_d = -1, pair_tol
            for j, cand in enumerate(added_entities):
                if j == i or j in used or _entity_key(cand) not in valid_keys:
                    continue
                if not _are_opposite_sides(pt, Point2D(float(cand.origin[0]), float(cand.origin[1])), mode, axis_tol):
                    continue
                if _entities_directly_linked(ent, cand):
                    continue
                err = math.hypot(math.hypot(cand.origin[0] - mp.x, cand.origin[1] - mp.y), abs(cand.origin[2] - oz))
                if err <= best_d:
                    best_d, best_j = err, j
            if best_j >= 0:
                used.add(i)
                used.add(best_j)
                cand = added_entities[best_j]
                kept.append(ent)
                if best_d > 1e-3:
                    kept.append(replace(cand, origin=(round(float(mp.x), 4), round(float(mp.y), 4), round(oz, 4))))
                    balanced += 1
                    if track_shift is not None:
                        track_shift(best_d)
                else:
                    kept.append(cand)
            else:
                used.add(i)
                kept.append(ent)
                to_mirror.append(ent)

    # Build unified collision-free targetname rename map across mirrored point & brush entities
    src_names: list[str] = []
    turning_trains: set[str] = set()
    for src_eid, _mir_eid in mirrored_brush_entity_pairs:
        be = bent_by_id.get(src_eid)
        if be is not None and be.targetname:
            src_names.append(be.targetname)
            if be.classname.lower() == "func_tracktrain":
                try:
                    sf = int(round(float(be.get_property("spawnflags", "0") or "0")))
                except ValueError:
                    sf = 0
                if not (sf & 2) and be.get_property("orientationtype", "").strip() != "0":
                    turning_trains.add(be.targetname.lower())
    for ent in to_mirror:
        for k, v in ent.keyvalues:
            if str(k).strip().lower() == "targetname" and str(v).strip():
                src_names.append(str(v).strip())

    existing_names: list[str] = [e.targetname for e in brush_entities if e.targetname]
    for ent in kept:
        for k, v in ent.keyvalues:
            if str(k).strip().lower() == "targetname" and str(v).strip():
                existing_names.append(str(v).strip())

    rename_map = build_mirrored_targetname_map(src_names, existing_names, swap_faction=swaps_factions)

    # Rewrite newly mirrored brush entities (e.g. func_tracktrain targetname/target/parentname)
    mir_bent_ids = {mir_eid for _src_eid, mir_eid in mirrored_brush_entity_pairs}
    out_bents: list[BrushEntityRecord] = []
    for be in brush_entities:
        if be.brush_entity_id in mir_bent_ids and rename_map:
            out_bents.append(
                replace(
                    be,
                    properties=rewrite_mirrored_link_keyvalues(be.properties, rename_map),
                    connections=rewrite_mirrored_connections(be.connections, rename_map),
                )
            )
        else:
            out_bents.append(be)

    # Emit mirrored point entities with rewritten NextKey/target/altpath/parentname/connections & info_overlay basis
    pool = list(kept)
    mirrored_count = 0
    for ent in to_mirror:
        mp = symmetric_point(Point2D(float(ent.origin[0]), float(ent.origin[1])), mode)
        if mp is None:
            continue
        m_orig = (round(float(mp.x), 4), round(float(mp.y), 4), round(float(ent.origin[2]), 4))
        cname = swap_empires_faction_classname(ent.classname) if swaps_factions else ent.classname
        mdl = swap_empires_faction_model(ent.model or "") if swaps_factions else (ent.model or "")
        cl = cname.strip().lower()
        raw_ci = {str(k).strip().lower(): str(v) for k, v in ent.keyvalues}
        parent_l = raw_ci.get("parentname", "").strip().lower()
        mang = (0.0, 0.0, 0.0) if (parent_l and parent_l in turning_trains) else mirror_angles_3d(ent.angles, axis)
        kvs = (
            swap_empires_faction_keyvalues(cname, ent.keyvalues, suffix_targetname=False)
            if swaps_factions
            else ent.keyvalues
        )
        kvs = rewrite_mirrored_link_keyvalues(kvs, rename_map)
        if cl == "info_overlay":
            kvs = mirror_info_overlay_keyvalues(kvs, ent.origin, axis, m_orig)
        conns = rewrite_mirrored_connections(ent.connections, rename_map)
        new_ent = AddedEntity(
            entity_id=_next_added_id(pool),
            classname=cname,
            origin=m_orig,
            angles=mang,
            model=mdl,
            keyvalues=kvs,
            kind=ent.kind,
            connections=conns,
            scale=float(ent.scale),
        )
        pool.append(new_ent)
        mirrored_count += 1

    pool.sort(key=lambda e: e.entity_id)
    return AddedEntitySymmetryRepair(
        added_entities=tuple(pool),
        brush_entities=tuple(out_bents),
        balanced=balanced,
        snapped_axis=snapped_axis,
        mirrored=mirrored_count,
    )


__all__ = [
    "AddedEntitySymmetryMetrics",
    "AddedEntitySymmetryRepair",
    "measure_added_entities_symmetry",
    "repair_added_entities_symmetry",
]
