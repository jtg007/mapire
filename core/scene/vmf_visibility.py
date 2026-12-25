"""Visgroup & Quick-Hide visibility filtering helpers for ``VmfOverlaySceneBackend``.

Behavior-neutral structural extraction from ``core/scene/vmf_backend.py`` keeping
both modules well under their line-count ratchets. Pure Core + NumPy only.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .interfaces import InspectionVolume, SceneObject, TriangleMeshData
from .vmf_materials import FaceMaterialOverride, apply_face_material_overrides_to_mesh
from .vmf_quick_hide import (
    VmfQuickHideState,
    filter_triangle_mesh_quick_hide,
    quick_hide_hidden_object_ids,
    quick_hide_prune,
)
from .vmf_visgroups import VmfBaseVisgroupIndex
from .vmf_world_brush_thaw import filter_triangle_mesh_excluding_sides


def compute_effective_hidden_side_ids(
    visgroups: VmfBaseVisgroupIndex | None,
    *,
    hidden_visgroup_ids: frozenset[int],
    isolated_visgroup_id: int | None,
    quick_hide: VmfQuickHideState,
    replaced_side_ids: frozenset[int] = frozenset(),
) -> frozenset[int]:
    """Combine active Hammer visgroup hidden sides, Quick-Hide hidden sides, and thawed replaced sides."""
    visgroup_active = bool(hidden_visgroup_ids or isolated_visgroup_id is not None)
    vg_hidden = (
        visgroups.hidden_side_ids(
            hidden_ids=hidden_visgroup_ids,
            isolated_id=isolated_visgroup_id,
        )
        if (visgroups is not None and visgroup_active)
        else frozenset()
    )
    return vg_hidden | quick_hide.hidden_side_ids | replaced_side_ids


def compute_effective_isolated_side_ids(
    visgroups: VmfBaseVisgroupIndex | None,
    *,
    hidden_visgroup_ids: frozenset[int],
    isolated_visgroup_id: int | None,
    quick_hide: VmfQuickHideState,
    replaced_side_ids: frozenset[int] = frozenset(),
) -> frozenset[int] | None:
    """Intersect active Hammer visgroup isolation with Quick-Hide isolation (excluding replaced sides)."""
    vg_iso: frozenset[int] | None = None
    if visgroups is not None and isolated_visgroup_id is not None:
        exp_h, iso_a = visgroups.resolve_filter_sets(
            hidden_ids=hidden_visgroup_ids,
            isolated_id=isolated_visgroup_id,
        )
        eff_a = (iso_a - exp_h) if iso_a is not None else frozenset()
        vg_iso = frozenset(
            int(sid)
            for sid, vgs in visgroups.side_visgroup_map().items()
            if bool(vgs & eff_a)
        )
    qh_iso = quick_hide.isolated_side_ids if quick_hide.isolated_active else None
    if vg_iso is None:
        eff_iso = qh_iso
    elif qh_iso is None:
        eff_iso = vg_iso
    else:
        eff_iso = vg_iso & qh_iso
    if eff_iso is not None and replaced_side_ids:
        return eff_iso - replaced_side_ids
    return eff_iso


def compute_filtered_display_mesh(
    base_mesh: TriangleMeshData,
    face_mat_overrides: tuple[FaceMaterialOverride, ...],
    *,
    visgroups: VmfBaseVisgroupIndex | None,
    hidden_visgroup_ids: frozenset[int],
    isolated_visgroup_id: int | None,
    quick_hide: VmfQuickHideState,
    replaced_side_ids: frozenset[int] = frozenset(),
) -> TriangleMeshData | None:
    """Apply non-destructive face material overrides, visgroup filter, Quick-Hide, and thawed-solid exclusion."""
    cur: TriangleMeshData | None = (
        apply_face_material_overrides_to_mesh(base_mesh, face_mat_overrides) if face_mat_overrides else None
    )
    if replaced_side_ids:
        src = cur if cur is not None else base_mesh
        filtered_rep = filter_triangle_mesh_excluding_sides(src, replaced_side_ids)
        if filtered_rep is not base_mesh:
            cur = filtered_rep
    visgroup_active = bool(hidden_visgroup_ids or isolated_visgroup_id is not None)
    if visgroups is not None and visgroup_active:
        src = cur if cur is not None else base_mesh
        filtered = visgroups.filter_triangle_mesh(
            src,
            hidden_ids=hidden_visgroup_ids,
            isolated_id=isolated_visgroup_id,
        )
        if filtered is not None and filtered is not base_mesh:
            cur = filtered
    if quick_hide.is_active:
        src = cur if cur is not None else base_mesh
        filtered_qh = filter_triangle_mesh_quick_hide(src, quick_hide)
        if filtered_qh is not base_mesh:
            cur = filtered_qh
    return cur


def compute_valid_mesh_side_ids(
    bvh: Any,
    cache: tuple[int, frozenset[int]] | None,
) -> tuple[frozenset[int], tuple[int, frozenset[int]]]:
    """Return cached non-negative Hammer side IDs present in ``bvh.mesh``."""
    bvh_id = id(bvh)
    if cache is not None and cache[0] == bvh_id:
        return cache[1], cache
    sids = bvh.mesh.source_ids
    valid = frozenset(int(x) for x in np.unique(sids[sids >= 0])) if sids.size > 0 else frozenset()
    new_cache = (bvh_id, valid)
    return valid, new_cache


def prune_backend_quick_hide_state(
    backend: Any,
    state: VmfQuickHideState,
    *,
    valid_sides: frozenset[int] | None,
) -> VmfQuickHideState:
    """Prune Quick-Hide references that no longer exist in *backend*."""
    from .vmf_object_adapters import iter_all_vmf_selection_refs

    valid_objs = frozenset(obj.object_id for obj in backend.objects.active_objects())
    valid_refs = (
        frozenset(iter_all_vmf_selection_refs(backend, include_entities=False))
        if (state.hidden_refs or state.isolated_refs)
        else None
    )
    return quick_hide_prune(
        state,
        valid_object_ids=valid_objs,
        valid_side_ids=valid_sides,
        valid_refs=valid_refs,
    )


def compute_hidden_object_ids(
    active_objects: Sequence[SceneObject],
    *,
    visgroups: VmfBaseVisgroupIndex | None,
    hidden_visgroup_ids: frozenset[int],
    isolated_visgroup_id: int | None,
    quick_hide: VmfQuickHideState,
) -> frozenset[str]:
    """Return union of object IDs hidden by Hammer visgroups or Quick-Hide."""
    visgroup_active = bool(hidden_visgroup_ids or isolated_visgroup_id is not None)
    vg_hidden = (
        visgroups.hidden_object_ids(
            active_objects,
            hidden_ids=hidden_visgroup_ids,
            isolated_id=isolated_visgroup_id,
        )
        if (visgroups is not None and visgroup_active)
        else frozenset()
    )
    qh_hidden = quick_hide_hidden_object_ids(active_objects, quick_hide) if quick_hide.is_active else frozenset()
    if not vg_hidden:
        return qh_hidden
    if not qh_hidden:
        return vg_hidden
    return vg_hidden | qh_hidden


def filter_visible_inspection_volumes(
    vols: tuple[InspectionVolume, ...],
    *,
    visgroups: VmfBaseVisgroupIndex | None,
    hidden_visgroup_ids: frozenset[int],
    isolated_visgroup_id: int | None,
) -> tuple[InspectionVolume, ...]:
    """Filter inspection volumes against active Hammer visgroups."""
    visgroup_active = bool(hidden_visgroup_ids or isolated_visgroup_id is not None)
    if visgroups is None or not visgroup_active:
        return vols
    hidden_vids = visgroups.hidden_volume_ids(
        vols,
        hidden_ids=hidden_visgroup_ids,
        isolated_id=isolated_visgroup_id,
    )
    return tuple(v for v in vols if v.volume_id not in hidden_vids) if hidden_vids else vols


def compute_vmf_inspection_volumes(
    base_volumes: tuple[InspectionVolume, ...],
    overlay: Any,
) -> tuple[InspectionVolume, ...]:
    """Combine base VMF inspection volumes with overlay block volumes and clip convex brushes."""
    replaced_sids = frozenset(int(s) for s in getattr(overlay, "replaced_world_solid_ids", ()))
    if replaced_sids:
        filtered_base = tuple(
            v
            for v in base_volumes
            if not (
                ":" in v.volume_id
                and v.volume_id.rsplit(":", 1)[-1].lstrip("-").isdigit()
                and int(v.volume_id.rsplit(":", 1)[-1]) in replaced_sids
            )
        )
    else:
        filtered_base = base_volumes
    overlay_vols = [
        InspectionVolume(
            volume_id=vol.volume_id,
            category=vol.category,
            classname="worldspawn",
            bounds_min=vol.bounds_min,
            bounds_max=vol.bounds_max,
            label=vol.label,
        )
        for vol in overlay.block_volumes()
    ]
    from ..brush_entities import brush_entities_map, effective_brush_physics_class

    ent_map = brush_entities_map(getattr(overlay, "brush_entities", ()))
    for brush in overlay.convex_brushes:
        pclass = effective_brush_physics_class(brush, ent_map)
        owner_rec = ent_map.get(brush.brush_entity_id) if brush.brush_entity_id else None
        eff_cls = owner_rec.classname if owner_rec is not None else brush.target_class
        if pclass == "player_only":
            overlay_vols.append(
                InspectionVolume(
                    volume_id=brush.brush_id,
                    category="playerclip",
                    classname=eff_cls,
                    bounds_min=brush.bounds_min,
                    bounds_max=brush.bounds_max,
                    label=brush.label or f"Playerclip ({brush.brush_id})",
                )
            )
        elif pclass == "solid" and all(
            f.material.endswith("/toolsclip") or f.material == "toolsclip" for f in brush.faces
        ):
            overlay_vols.append(
                InspectionVolume(
                    volume_id=brush.brush_id,
                    category="clip",
                    classname=eff_cls,
                    bounds_min=brush.bounds_min,
                    bounds_max=brush.bounds_max,
                    label=brush.label or f"Clip ({brush.brush_id})",
                )
            )
        elif owner_rec is not None and owner_rec.classname == "emp_comm_restrict":
            overlay_vols.append(
                InspectionVolume(
                    volume_id=brush.brush_id,
                    category="comm_restrict",
                    classname=owner_rec.classname,
                    bounds_min=brush.bounds_min,
                    bounds_max=brush.bounds_max,
                    label=owner_rec.targetname or brush.label or "emp_comm_restrict",
                )
            )
        elif owner_rec is not None and owner_rec.classname == "emp_eng_restrict":
            overlay_vols.append(
                InspectionVolume(
                    volume_id=brush.brush_id,
                    category="eng_restrict",
                    classname=owner_rec.classname,
                    bounds_min=brush.bounds_min,
                    bounds_max=brush.bounds_max,
                    label=owner_rec.targetname or brush.label or "emp_eng_restrict",
                )
            )
    if not overlay_vols:
        return filtered_base
    return filtered_base + tuple(overlay_vols)


__all__ = [
    "compute_effective_hidden_side_ids",
    "compute_effective_isolated_side_ids",
    "compute_filtered_display_mesh",
    "compute_hidden_object_ids",
    "compute_valid_mesh_side_ids",
    "compute_vmf_inspection_volumes",
    "filter_visible_inspection_volumes",
    "prune_backend_quick_hide_state",
]
