"""Pure-core Hammer++-style Quick-Hide (``H`` / ``Shift+H`` / ``Alt+H``) state & O(M) filters (Etappe 3).

Temporarily hides or isolates arbitrary selected entities and world/detail brush solids
purely on the view layer in ``O(M)`` time with **zero** ``TriangleBVH`` rebuild and
**zero** modification to the non-destructive ``VmfOverlayDocument`` or exported VMF.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

from .interfaces import SceneObject, TriangleMeshData

if TYPE_CHECKING:
    from .vmf_selection import VmfSelectionRef


@dataclass(frozen=True)
class VmfQuickHideState:
    """Immutable view-only Quick-Hide / Quick-Isolate filter for one VMF/BSP scene (all 7 object types + solids)."""

    hidden_object_ids: frozenset[str] = frozenset()
    hidden_side_ids: frozenset[int] = frozenset()
    hidden_refs: frozenset[Any] = frozenset()
    isolated_active: bool = False
    isolated_object_ids: frozenset[str] = frozenset()
    isolated_side_ids: frozenset[int] = frozenset()
    isolated_refs: frozenset[Any] = frozenset()

    @property
    def is_active(self) -> bool:
        return bool(
            self.isolated_active
            or self.hidden_object_ids
            or self.hidden_side_ids
            or self.hidden_refs
        )

    @property
    def hidden_entity_count(self) -> int:
        return len(self.hidden_object_ids)

    @property
    def hidden_side_count(self) -> int:
        return len(self.hidden_side_ids)

    @property
    def hidden_ref_count(self) -> int:
        return len(self.hidden_refs)

    def is_ref_hidden(self, ref: "VmfSelectionRef") -> bool:
        """Return True if *ref* (any of the 7 ``VmfSelectionRef`` kinds) is currently hidden."""
        if not self.is_active:
            return False
        if ref.kind == "entity":
            oid = str(ref.item_id)
            if self.isolated_active:
                in_iso = (oid in self.isolated_object_ids) or (ref in self.isolated_refs)
                return (not in_iso) or (oid in self.hidden_object_ids) or (ref in self.hidden_refs)
            return (oid in self.hidden_object_ids) or (ref in self.hidden_refs)
        if self.isolated_active:
            return (ref not in self.isolated_refs) or (ref in self.hidden_refs)
        return ref in self.hidden_refs

    def badge_label(self) -> str:
        if not self.is_active:
            return ""
        if self.isolated_active:
            return "Isolated · Alt+H"
        parts: list[str] = []
        if self.hidden_object_ids:
            parts.append(f"{len(self.hidden_object_ids)} ent")
        if self.hidden_refs:
            parts.append(f"{len(self.hidden_refs)} obj")
        if self.hidden_side_ids:
            parts.append("solids")
        detail = "+".join(parts) if parts else "items"
        return f"Hidden ({detail}) · Alt+H"


def build_solid_side_lookup(
    solid_side_groups: Sequence[tuple[int, tuple[int, ...]]],
) -> dict[int, frozenset[int]]:
    """Build an ``O(1)`` map from any Hammer ``side_id`` to all ``side_id``s of its owning solid."""
    lookup: dict[int, frozenset[int]] = {}
    for _solid_id, side_ids in solid_side_groups:
        grp = frozenset(int(sid) for sid in side_ids if int(sid) >= 0)
        if not grp:
            continue
        for sid in grp:
            existing = lookup.get(sid)
            lookup[sid] = grp if existing is None else (existing | grp)
    return lookup


def expand_side_ids_to_solids(
    side_ids: Iterable[int],
    side_to_solid_sides: Mapping[int, frozenset[int]] | None = None,
) -> frozenset[int]:
    """Expand picked brush face ``side_id``s to all faces of their owning world/detail solids."""
    expanded: set[int] = set()
    for raw in side_ids:
        sid = int(raw)
        if sid < 0:
            continue
        if side_to_solid_sides is not None and sid in side_to_solid_sides:
            expanded.update(side_to_solid_sides[sid])
        else:
            expanded.add(sid)
    return frozenset(expanded)


def _split_quick_hide_refs(refs: Iterable[Any]) -> tuple[frozenset[str], frozenset[Any]]:
    ent_ids: set[str] = set()
    non_ent_refs: set[Any] = set()
    for ref in refs:
        if ref is None:
            continue
        kind = getattr(ref, "kind", None)
        item_id = str(getattr(ref, "item_id", "") or "")
        if not kind or not item_id:
            continue
        if kind == "entity":
            ent_ids.add(item_id)
        else:
            non_ent_refs.add(ref)
    return frozenset(ent_ids), frozenset(non_ent_refs)


def quick_hide_apply_hide(
    state: VmfQuickHideState,
    *,
    object_ids: Iterable[str] = (),
    side_ids: Iterable[int] = (),
    refs: Iterable[Any] = (),
    side_to_solid_sides: Mapping[int, frozenset[int]] | None = None,
) -> VmfQuickHideState:
    """Add *object_ids*, unified *refs*, and owning solids of *side_ids* to Quick-Hide (``H``)."""
    ref_ent_ids, add_refs = _split_quick_hide_refs(refs)
    add_objs = frozenset(str(oid) for oid in object_ids if str(oid)) | ref_ent_ids
    add_sides = expand_side_ids_to_solids(side_ids, side_to_solid_sides)
    if not add_objs and not add_sides and not add_refs:
        return state
    if state.isolated_active:
        rem_objs = state.isolated_object_ids - add_objs
        rem_sides = state.isolated_side_ids - add_sides
        rem_refs = state.isolated_refs - add_refs
        return VmfQuickHideState(
            hidden_object_ids=state.hidden_object_ids | add_objs,
            hidden_side_ids=state.hidden_side_ids | add_sides,
            hidden_refs=state.hidden_refs | add_refs,
            isolated_active=True,
            isolated_object_ids=rem_objs,
            isolated_side_ids=rem_sides,
            isolated_refs=rem_refs,
        )
    return VmfQuickHideState(
        hidden_object_ids=state.hidden_object_ids | add_objs,
        hidden_side_ids=state.hidden_side_ids | add_sides,
        hidden_refs=state.hidden_refs | add_refs,
        isolated_active=False,
    )


def quick_hide_apply_isolate(
    state: VmfQuickHideState,
    *,
    object_ids: Iterable[str] = (),
    side_ids: Iterable[int] = (),
    refs: Iterable[Any] = (),
    side_to_solid_sides: Mapping[int, frozenset[int]] | None = None,
) -> VmfQuickHideState:
    """Isolate ONLY *object_ids*, unified *refs*, and owning solids of *side_ids* (``Shift+H``)."""
    ref_ent_ids, keep_refs = _split_quick_hide_refs(refs)
    keep_objs = frozenset(str(oid) for oid in object_ids if str(oid)) | ref_ent_ids
    keep_sides = expand_side_ids_to_solids(side_ids, side_to_solid_sides)
    if not keep_objs and not keep_sides and not keep_refs:
        return state
    return VmfQuickHideState(
        hidden_object_ids=frozenset(),
        hidden_side_ids=frozenset(),
        hidden_refs=frozenset(),
        isolated_active=True,
        isolated_object_ids=keep_objs,
        isolated_side_ids=keep_sides,
        isolated_refs=keep_refs,
    )


def quick_hide_unhide_all() -> VmfQuickHideState:
    """Reveal all Quick-Hidden / isolated entities, non-entities, and solids (``Alt+H``)."""
    return VmfQuickHideState()


def quick_hide_remap_object_ids(
    state: VmfQuickHideState,
    id_map: Mapping[str, str],
    drop_ids: frozenset[str] = frozenset(),
) -> VmfQuickHideState:
    """Remap/drop entity object IDs in *state* (e.g. after Hammer++ Smart-Rebase)."""
    if not state.is_active or (not id_map and not drop_ids):
        return state

    def _remap(ids: frozenset[str]) -> frozenset[str]:
        out: set[str] = set()
        for oid in ids:
            if oid in drop_ids:
                continue
            out.add(id_map.get(oid, oid))
        return frozenset(out)

    def _remap_refs(refs_set: frozenset[Any]) -> frozenset[Any]:
        if not refs_set:
            return refs_set
        out: set[Any] = set()
        for ref in refs_set:
            if getattr(ref, "kind", None) == "entity":
                oid = str(getattr(ref, "item_id", ""))
                if oid in drop_ids:
                    continue
                mapped = id_map.get(oid, oid)
                out.add(type(ref)("entity", mapped) if mapped != oid else ref)
            else:
                out.add(ref)
        return frozenset(out)

    new_hid = _remap(state.hidden_object_ids)
    new_hid_refs = _remap_refs(state.hidden_refs)
    new_iso = _remap(state.isolated_object_ids) if state.isolated_active else frozenset()
    new_iso_refs = _remap_refs(state.isolated_refs) if state.isolated_active else frozenset()
    if state.isolated_active and not new_iso and not state.isolated_side_ids and not new_iso_refs:
        return VmfQuickHideState()
    return VmfQuickHideState(
        hidden_object_ids=new_hid,
        hidden_side_ids=state.hidden_side_ids,
        hidden_refs=new_hid_refs,
        isolated_active=state.isolated_active,
        isolated_object_ids=new_iso,
        isolated_side_ids=state.isolated_side_ids,
        isolated_refs=new_iso_refs,
    )


def quick_hide_prune(
    state: VmfQuickHideState,
    *,
    valid_object_ids: frozenset[str] | None = None,
    valid_side_ids: frozenset[int] | None = None,
    valid_refs: frozenset[Any] | None = None,
) -> VmfQuickHideState:
    """Prune stale entity/non-entity/solid IDs from ``state``; auto-unhide if isolation empties."""
    if not state.is_active:
        return state
    hid_objs = (
        (state.hidden_object_ids & valid_object_ids)
        if valid_object_ids is not None
        else state.hidden_object_ids
    )
    hid_sides = (
        (state.hidden_side_ids & valid_side_ids)
        if valid_side_ids is not None
        else state.hidden_side_ids
    )
    hid_refs = (
        (state.hidden_refs & valid_refs)
        if valid_refs is not None
        else state.hidden_refs
    )
    if state.isolated_active:
        iso_objs = (
            (state.isolated_object_ids & valid_object_ids)
            if valid_object_ids is not None
            else state.isolated_object_ids
        )
        iso_sides = (
            (state.isolated_side_ids & valid_side_ids)
            if valid_side_ids is not None
            else state.isolated_side_ids
        )
        iso_refs = (
            (state.isolated_refs & valid_refs)
            if valid_refs is not None
            else state.isolated_refs
        )
        if not iso_objs and not iso_sides and not iso_refs:
            return VmfQuickHideState()
        return VmfQuickHideState(
            hidden_object_ids=hid_objs,
            hidden_side_ids=hid_sides,
            hidden_refs=hid_refs,
            isolated_active=True,
            isolated_object_ids=iso_objs,
            isolated_side_ids=iso_sides,
            isolated_refs=iso_refs,
        )
    return VmfQuickHideState(
        hidden_object_ids=hid_objs,
        hidden_side_ids=hid_sides,
        hidden_refs=hid_refs,
        isolated_active=False,
    )


def compute_quick_hide_side_mask(
    source_ids: np.ndarray,
    *,
    hidden_side_ids: frozenset[int] = frozenset(),
    isolated_side_ids: frozenset[int] | None = None,
) -> np.ndarray | None:
    """Return a boolean triangle-keep mask in ``O(M)`` or ``None`` when every triangle stays visible."""
    n = int(source_ids.shape[0])
    if n == 0:
        return None
    if isolated_side_ids is None and not hidden_side_ids:
        return None

    if isolated_side_ids is not None:
        if not isolated_side_ids:
            return np.zeros((n,), dtype=bool)
        iso_arr = np.fromiter(isolated_side_ids, dtype=np.int32, count=len(isolated_side_ids))
        keep = np.isin(source_ids, iso_arr)
    else:
        keep = np.ones((n,), dtype=bool)

    if hidden_side_ids:
        hid_arr = np.fromiter(hidden_side_ids, dtype=np.int32, count=len(hidden_side_ids))
        keep &= ~np.isin(source_ids, hid_arr)

    if bool(np.all(keep)):
        return None
    return keep


def filter_triangle_mesh_quick_hide(
    mesh: TriangleMeshData,
    state: VmfQuickHideState,
) -> TriangleMeshData:
    """Filter ``mesh`` triangles in ``O(M)`` without copying vertex arrays or rebuilding BVH."""
    if not state.is_active or mesh.triangle_count == 0:
        return mesh
    iso_sides = state.isolated_side_ids if state.isolated_active else None
    keep = compute_quick_hide_side_mask(
        mesh.source_ids,
        hidden_side_ids=state.hidden_side_ids,
        isolated_side_ids=iso_sides,
    )
    if keep is None:
        return mesh
    return TriangleMeshData(
        vertices=mesh.vertices,
        indices=np.ascontiguousarray(mesh.indices[keep], dtype=np.int32),
        surface_kinds=np.ascontiguousarray(mesh.surface_kinds[keep], dtype=np.uint8),
        source_ids=np.ascontiguousarray(mesh.source_ids[keep], dtype=np.int32),
        face_colors=np.ascontiguousarray(mesh.face_colors[keep], dtype=np.float32),
        vertex_normals=mesh.vertex_normals,
        vertex_uvs=mesh.vertex_uvs,
        vertex_alphas=mesh.vertex_alphas,
        material_ids=(
            np.ascontiguousarray(mesh.material_ids[keep], dtype=np.int32)
            if mesh.material_ids is not None
            else None
        ),
        material_names=mesh.material_names,
    )


def filter_material_batch_vertices_by_side_ids(
    vertices: np.ndarray,
    source_side_ids: np.ndarray | None,
    *,
    hidden_side_ids: frozenset[int] = frozenset(),
    isolated_side_ids: frozenset[int] | None = None,
) -> tuple[np.ndarray, int]:
    """Filter flat triangle-soup ``(3*M, C)`` batch vertices in ``O(M)`` using per-triangle ``source_side_ids``."""
    vcount = int(vertices.shape[0])
    if vcount == 0 or source_side_ids is None:
        return vertices, vcount
    m = int(source_side_ids.shape[0])
    if m * 3 != vcount:
        return vertices, vcount
    keep = compute_quick_hide_side_mask(
        source_side_ids,
        hidden_side_ids=hidden_side_ids,
        isolated_side_ids=isolated_side_ids,
    )
    if keep is None:
        return vertices, vcount
    if not np.any(keep):
        return np.empty((0, vertices.shape[1]), dtype=vertices.dtype), 0
    vert_mask = np.repeat(keep, 3)
    filtered = np.ascontiguousarray(vertices[vert_mask])
    return filtered, int(filtered.shape[0])


def quick_hide_hidden_object_ids(
    objects: Sequence[SceneObject],
    state: VmfQuickHideState,
) -> frozenset[str]:
    """Return object IDs hidden by ``state`` (for 2D/3D rendering, picking, and marquee)."""
    if not state.is_active:
        return frozenset()
    extra_hid = {
        str(getattr(r, "item_id", ""))
        for r in state.hidden_refs
        if getattr(r, "kind", None) == "entity" and getattr(r, "item_id", "")
    }
    if not state.isolated_active:
        return state.hidden_object_ids | extra_hid
    iso_objs = state.isolated_object_ids | {
        str(getattr(r, "item_id", ""))
        for r in state.isolated_refs
        if getattr(r, "kind", None) == "entity" and getattr(r, "item_id", "")
    }
    hidden: set[str] = set(state.hidden_object_ids) | extra_hid
    for obj in objects:
        if obj.object_id not in iso_objs:
            hidden.add(obj.object_id)
    return frozenset(hidden)


__all__ = [
    "VmfQuickHideState",
    "build_solid_side_lookup",
    "compute_quick_hide_side_mask",
    "expand_side_ids_to_solids",
    "filter_material_batch_vertices_by_side_ids",
    "filter_triangle_mesh_quick_hide",
    "quick_hide_apply_hide",
    "quick_hide_apply_isolate",
    "quick_hide_hidden_object_ids",
    "quick_hide_prune",
    "quick_hide_remap_object_ids",
    "quick_hide_unhide_all",
]
