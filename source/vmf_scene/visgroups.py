"""Source-layer extraction and export preservation of base-VMF Hammer Visgroups (VMF 6a).

Reads the full hierarchical ``vmf.vis_tree`` plus per-solid and per-entity ``visgroup_ids``
from ``srctools.VMF`` and compiles them into a pure-core :class:`VmfBaseVisgroupIndex`.
Also collects original worldspawn-solid ``visgroupid`` assignments so non-destructive exports
preserve every base Hammer visgroup verbatim.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

from srctools import VMF
from srctools.vmf import VisGroup

from core.scene.vmf_visgroups import (
    VmfBaseVisgroupIndex,
    VmfVisgroupNode,
    build_visgroup_index,
)


def _int_id_set(raw: Iterable[object] | None) -> set[int]:
    out: set[int] = set()
    if not raw:
        return out
    for item in raw:
        try:
            out.add(int(item))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
    return out


def _vg_color_rgb(vg: VisGroup) -> tuple[int, int, int]:
    col = getattr(vg, "color", None)
    if col is None:
        return (180, 180, 180)
    try:
        return (
            max(0, min(255, int(round(float(col.x))))),
            max(0, min(255, int(round(float(col.y))))),
            max(0, min(255, int(round(float(col.z))))),
        )
    except (AttributeError, TypeError, ValueError):
        return (180, 180, 180)


def extract_vmf_visgroup_index(
    vmf: VMF,
    *,
    excluded_solid_ids: frozenset[int] = frozenset(),
    volume_visgroups: Mapping[str, Iterable[int]] = (),  # type: ignore[assignment]
) -> VmfBaseVisgroupIndex:
    """Extract hierarchical Hammer Visgroups & solid/entity memberships from *vmf*."""
    solid_counts: Counter[int] = Counter()
    entity_counts: Counter[int] = Counter()
    side_visgroups: dict[int, set[int]] = {}
    object_visgroups: dict[int, set[int]] = {}

    # Worldspawn solids
    for solid in vmf.brushes:
        try:
            sid_solid = int(solid.id)
        except (TypeError, ValueError):
            sid_solid = -1
        if sid_solid in excluded_solid_ids:
            continue
        vgs = _int_id_set(getattr(solid, "visgroup_ids", ()))
        if not vgs:
            continue
        for vg_id in vgs:
            solid_counts[vg_id] += 1
        for side in solid.sides:
            try:
                side_id = int(side.id)
            except (TypeError, ValueError):
                continue
            side_visgroups.setdefault(side_id, set()).update(vgs)

    # Entities & brush-entity solids (child solids inherit owner entity visgroups)
    for ent in vmf.entities:
        ent_vgs = _int_id_set(getattr(ent, "visgroup_ids", ()))
        try:
            ent_id = int(ent.id)
        except (TypeError, ValueError):
            ent_id = None

        if ent.solids:
            any_included_solid = False
            for solid in ent.solids:
                try:
                    sid_solid = int(solid.id)
                except (TypeError, ValueError):
                    sid_solid = -1
                if sid_solid in excluded_solid_ids:
                    continue
                any_included_solid = True
                eff_vgs = _int_id_set(getattr(solid, "visgroup_ids", ())) | ent_vgs
                if not eff_vgs:
                    continue
                for vg_id in eff_vgs:
                    solid_counts[vg_id] += 1
                for side in solid.sides:
                    try:
                        side_id = int(side.id)
                    except (TypeError, ValueError):
                        continue
                    side_visgroups.setdefault(side_id, set()).update(eff_vgs)
            if any_included_solid and ent_vgs and ent_id is not None:
                object_visgroups.setdefault(ent_id, set()).update(ent_vgs)
                for vg_id in ent_vgs:
                    entity_counts[vg_id] += 1
        elif ent_vgs and ent_id is not None:
            object_visgroups.setdefault(ent_id, set()).update(ent_vgs)
            for vg_id in ent_vgs:
                entity_counts[vg_id] += 1

    # Walk hierarchical vmf.vis_tree in deterministic pre-order
    nodes: list[VmfVisgroupNode] = []
    seen_vg_ids: set[int] = set()

    def _walk(groups: Sequence[VisGroup], parent_id: int | None) -> None:
        for vg in groups:
            try:
                vid = int(vg.id)
            except (TypeError, ValueError):
                continue
            if vid in seen_vg_ids:
                continue
            seen_vg_ids.add(vid)
            children = tuple(getattr(vg, "child_groups", ()) or ())
            child_ids: list[int] = []
            for ch in children:
                try:
                    cid = int(ch.id)
                except (TypeError, ValueError):
                    continue
                if cid != vid and cid not in child_ids:
                    child_ids.append(cid)
            nodes.append(
                VmfVisgroupNode(
                    visgroup_id=vid,
                    name=str(getattr(vg, "name", "") or f"Visgroup {vid}"),
                    color_rgb=_vg_color_rgb(vg),
                    parent_id=parent_id,
                    child_ids=tuple(child_ids),
                    solid_count=solid_counts.get(vid, 0),
                    entity_count=entity_counts.get(vid, 0),
                )
            )
            if children:
                _walk(children, vid)

    _walk(tuple(getattr(vmf, "vis_tree", ()) or ()), None)

    # Synthesize fallback root nodes for any referenced visgroup ID absent from vis_tree
    referenced = set(solid_counts.keys()) | set(entity_counts.keys())
    for vgs in volume_visgroups.values():
        referenced.update(_int_id_set(vgs))
    for missing_id in sorted(referenced - seen_vg_ids):
        nodes.append(
            VmfVisgroupNode(
                visgroup_id=missing_id,
                name=f"Visgroup #{missing_id}",
                color_rgb=(160, 175, 195),
                parent_id=None,
                child_ids=(),
                solid_count=solid_counts.get(missing_id, 0),
                entity_count=entity_counts.get(missing_id, 0),
            )
        )

    return build_visgroup_index(
        nodes,
        side_visgroups=side_visgroups,
        object_visgroups=object_visgroups,
        volume_visgroups=volume_visgroups,
    )


def collect_base_world_solid_visgroups(vmf: VMF) -> dict[int, tuple[int, ...]]:
    """Collect original worldspawn-solid ``visgroupid`` assignments so export preserves them verbatim."""
    out: dict[int, tuple[int, ...]] = {}
    for solid in vmf.brushes:
        vgs = sorted(_int_id_set(getattr(solid, "visgroup_ids", ())))
        if not vgs:
            continue
        try:
            sid = int(solid.id)
        except (TypeError, ValueError):
            continue
        out[sid] = tuple(vgs)
    return out


__all__ = [
    "collect_base_world_solid_visgroups",
    "extract_vmf_visgroup_index",
]
