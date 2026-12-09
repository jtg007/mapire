"""Pure-core base-VMF Hammer Visgroup tree model & non-destructive viewport filtering (VMF 6a).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
Visgroup visibility is strictly transient view state — never mutates the read-only base VMF,
never alters sidecar edits, and leaves original Hammer visgroups untouched on export.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from .interfaces import InspectionVolume, SceneObject, TriangleMeshData


@dataclass(frozen=True)
class VmfVisgroupNode:
    """One hierarchical Hammer Visgroup node extracted from the read-only base VMF."""

    visgroup_id: int
    name: str
    color_rgb: tuple[int, int, int] = (180, 180, 180)
    parent_id: int | None = None
    child_ids: tuple[int, ...] = ()
    solid_count: int = 0
    entity_count: int = 0

    def __post_init__(self) -> None:
        r = max(0, min(255, int(self.color_rgb[0])))
        g = max(0, min(255, int(self.color_rgb[1])))
        b = max(0, min(255, int(self.color_rgb[2])))
        object.__setattr__(self, "visgroup_id", int(self.visgroup_id))
        object.__setattr__(self, "name", str(self.name or f"Visgroup {self.visgroup_id}"))
        object.__setattr__(self, "color_rgb", (r, g, b))
        object.__setattr__(self, "parent_id", int(self.parent_id) if self.parent_id is not None else None)
        object.__setattr__(self, "child_ids", tuple(int(c) for c in self.child_ids))
        object.__setattr__(self, "solid_count", max(0, int(self.solid_count)))
        object.__setattr__(self, "entity_count", max(0, int(self.entity_count)))


@dataclass(frozen=True)
class VmfBaseVisgroupIndex:
    """Immutable visgroup hierarchy & element membership index for one loaded base VMF."""

    nodes: tuple[VmfVisgroupNode, ...] = ()
    root_ids: tuple[int, ...] = ()
    # Maps mesh triangle source_id (Hammer side_id) -> assigned visgroup IDs of owning solid/entity
    side_visgroups: tuple[tuple[int, tuple[int, ...]], ...] = ()
    # Maps base entity Hammer ID -> assigned visgroup IDs
    object_visgroups: tuple[tuple[int, tuple[int, ...]], ...] = ()
    # Maps InspectionVolume.volume_id -> assigned visgroup IDs
    volume_visgroups: tuple[tuple[str, tuple[int, ...]], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.nodes

    def nodes_by_id(self) -> dict[int, VmfVisgroupNode]:
        return {node.visgroup_id: node for node in self.nodes}

    def side_visgroup_map(self) -> dict[int, frozenset[int]]:
        return {int(sid): frozenset(vgs) for sid, vgs in self.side_visgroups if vgs}

    def object_visgroup_map(self) -> dict[int, frozenset[int]]:
        return {int(hid): frozenset(vgs) for hid, vgs in self.object_visgroups if vgs}

    def volume_visgroup_map(self) -> dict[str, frozenset[int]]:
        return {str(vid): frozenset(vgs) for vid, vgs in self.volume_visgroups if vgs}

    def descendant_ids(self, visgroup_id: int) -> frozenset[int]:
        """Return ``visgroup_id`` together with all recursive child visgroup IDs."""
        by_id = self.nodes_by_id()
        target = int(visgroup_id)
        if target not in by_id:
            return frozenset({target})
        seen: set[int] = set()
        stack: list[int] = [target]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            node = by_id.get(cur)
            if node is not None:
                for cid in node.child_ids:
                    if cid not in seen:
                        stack.append(cid)
        return frozenset(seen)

    def expand_hidden_ids(self, hidden_visgroup_ids: Iterable[int]) -> frozenset[int]:
        """Expand hidden visgroup IDs so hiding a parent hides all of its child visgroups."""
        expanded: set[int] = set()
        for raw_id in hidden_visgroup_ids:
            expanded.update(self.descendant_ids(int(raw_id)))
        return frozenset(expanded)

    def subtree_counts(self, visgroup_id: int) -> tuple[int, int]:
        """Return ``(total_solids, total_entities)`` across ``visgroup_id`` and its descendants."""
        by_id = self.nodes_by_id()
        desc = self.descendant_ids(visgroup_id)
        solids = sum(by_id[vid].solid_count for vid in desc if vid in by_id)
        ents = sum(by_id[vid].entity_count for vid in desc if vid in by_id)
        return (solids, ents)

    def is_membership_visible(
        self,
        assigned_vgs: frozenset[int],
        *,
        expanded_hidden: frozenset[int],
        isolated_allowed: frozenset[int] | None,
    ) -> bool:
        """Hammer-compatible visibility predicate for one solid, entity, or inspection volume.

        - In **Isolate** mode (``isolated_allowed is not None``): only elements belonging to
          at least one visgroup inside ``isolated_allowed - expanded_hidden`` are shown.
        - In **Normal** mode: elements with no visgroup remain visible; elements assigned to
          one or more visgroups are hidden iff *all* of their assigned visgroups are hidden.
        """
        if isolated_allowed is not None:
            if not assigned_vgs:
                return False
            effective_allowed = isolated_allowed - expanded_hidden
            return bool(assigned_vgs & effective_allowed)
        if not expanded_hidden or not assigned_vgs:
            return True
        return not assigned_vgs.issubset(expanded_hidden)

    def resolve_filter_sets(
        self,
        *,
        hidden_ids: Iterable[int] = (),
        isolated_id: int | None = None,
    ) -> tuple[frozenset[int], frozenset[int] | None]:
        expanded_hidden = self.expand_hidden_ids(hidden_ids)
        isolated_allowed = self.descendant_ids(isolated_id) if isolated_id is not None else None
        return expanded_hidden, isolated_allowed

    def hidden_side_ids(
        self,
        *,
        hidden_ids: Iterable[int] = (),
        isolated_id: int | None = None,
    ) -> frozenset[int]:
        """Return Hammer ``side_id``s hidden by the active visgroup filter (empty when inactive)."""
        expanded_hidden, isolated_allowed = self.resolve_filter_sets(
            hidden_ids=hidden_ids, isolated_id=isolated_id
        )
        if not expanded_hidden and isolated_allowed is None:
            return frozenset()
        hidden_sides: set[int] = set()
        for sid, vgs in self.side_visgroups:
            if not self.is_membership_visible(
                frozenset(vgs),
                expanded_hidden=expanded_hidden,
                isolated_allowed=isolated_allowed,
            ):
                hidden_sides.add(int(sid))
        return frozenset(hidden_sides)

    def filter_triangle_mesh(
        self,
        mesh: TriangleMeshData | None,
        *,
        hidden_ids: Iterable[int] = (),
        isolated_id: int | None = None,
    ) -> TriangleMeshData | None:
        """Return a view-filtered ``TriangleMeshData`` in O(M) without rebuilding BVH."""
        if mesh is None or mesh.triangle_count == 0:
            return mesh
        expanded_hidden, isolated_allowed = self.resolve_filter_sets(
            hidden_ids=hidden_ids, isolated_id=isolated_id
        )
        if not expanded_hidden and isolated_allowed is None:
            return mesh

        side_map = self.side_visgroup_map()
        sids = mesh.source_ids
        if isolated_allowed is not None:
            effective_allowed = isolated_allowed - expanded_hidden
            visible_sids = np.fromiter(
                (sid for sid, vgs in side_map.items() if bool(vgs & effective_allowed)),
                dtype=np.int32,
            )
            if visible_sids.size == 0:
                keep_mask = np.zeros((mesh.triangle_count,), dtype=bool)
            else:
                keep_mask = np.isin(sids, visible_sids)
        else:
            hidden_sids = np.fromiter(
                (sid for sid, vgs in side_map.items() if vgs.issubset(expanded_hidden)),
                dtype=np.int32,
            )
            if hidden_sids.size == 0:
                return mesh
            keep_mask = ~np.isin(sids, hidden_sids)

        if bool(np.all(keep_mask)):
            return mesh

        return TriangleMeshData(
            vertices=mesh.vertices,
            indices=mesh.indices[keep_mask],
            surface_kinds=mesh.surface_kinds[keep_mask],
            source_ids=mesh.source_ids[keep_mask],
            face_colors=mesh.face_colors[keep_mask] if mesh.face_colors is not None else None,
            vertex_normals=mesh.vertex_normals,
            vertex_uvs=mesh.vertex_uvs,
            vertex_alphas=mesh.vertex_alphas,
            material_ids=mesh.material_ids[keep_mask] if mesh.material_ids is not None else None,
            material_names=mesh.material_names,
        )

    def hidden_object_ids(
        self,
        objects: Sequence[SceneObject],
        *,
        hidden_ids: Iterable[int] = (),
        isolated_id: int | None = None,
    ) -> frozenset[str]:
        """Return ``SceneObject.object_id``s hidden by the active visgroup filter."""
        expanded_hidden, isolated_allowed = self.resolve_filter_sets(
            hidden_ids=hidden_ids, isolated_id=isolated_id
        )
        if not expanded_hidden and isolated_allowed is None:
            return frozenset()
        obj_map = self.object_visgroup_map()
        hidden: set[str] = set()
        for obj in objects:
            vgs = obj_map.get(int(obj.hammer_id), frozenset()) if obj.hammer_id is not None else frozenset()
            # Newly added/procedural Mapire overlay objects stay visible unless isolating a base visgroup
            if obj.origin_layer in ("added", "procedural_zone") and isolated_allowed is None:
                continue
            if not self.is_membership_visible(
                vgs,
                expanded_hidden=expanded_hidden,
                isolated_allowed=isolated_allowed,
            ):
                hidden.add(obj.object_id)
        return frozenset(hidden)

    def hidden_volume_ids(
        self,
        volumes: Sequence[InspectionVolume],
        *,
        hidden_ids: Iterable[int] = (),
        isolated_id: int | None = None,
    ) -> frozenset[str]:
        """Return ``InspectionVolume.volume_id``s hidden by the active visgroup filter."""
        expanded_hidden, isolated_allowed = self.resolve_filter_sets(
            hidden_ids=hidden_ids, isolated_id=isolated_id
        )
        if not expanded_hidden and isolated_allowed is None:
            return frozenset()
        vol_map = self.volume_visgroup_map()
        hidden: set[str] = set()
        for vol in volumes:
            vgs = vol_map.get(vol.volume_id, frozenset())
            if not self.is_membership_visible(
                vgs,
                expanded_hidden=expanded_hidden,
                isolated_allowed=isolated_allowed,
            ):
                hidden.add(vol.volume_id)
        return frozenset(hidden)


def build_visgroup_index(
    nodes: Sequence[VmfVisgroupNode],
    *,
    side_visgroups: Mapping[int, Iterable[int]] = (),  # type: ignore[assignment]
    object_visgroups: Mapping[int, Iterable[int]] = (),  # type: ignore[assignment]
    volume_visgroups: Mapping[str, Iterable[int]] = (),  # type: ignore[assignment]
) -> VmfBaseVisgroupIndex:
    """Build a canonical, deterministically ordered :class:`VmfBaseVisgroupIndex`."""
    node_list = tuple(nodes)
    known_ids = {n.visgroup_id for n in node_list}
    roots = tuple(n.visgroup_id for n in node_list if n.parent_id is None or n.parent_id not in known_ids)
    norm_sides = tuple(
        (int(sid), tuple(sorted({int(v) for v in vgs})))
        for sid, vgs in sorted(side_visgroups.items(), key=lambda kv: int(kv[0]))
        if vgs
    )
    norm_objs = tuple(
        (int(hid), tuple(sorted({int(v) for v in vgs})))
        for hid, vgs in sorted(object_visgroups.items(), key=lambda kv: int(kv[0]))
        if vgs
    )
    norm_vols = tuple(
        (str(vid), tuple(sorted({int(v) for v in vgs})))
        for vid, vgs in sorted(volume_visgroups.items(), key=lambda kv: str(kv[0]))
        if vgs
    )
    return VmfBaseVisgroupIndex(
        nodes=node_list,
        root_ids=roots,
        side_visgroups=norm_sides,
        object_visgroups=norm_objs,
        volume_visgroups=norm_vols,
    )


__all__ = [
    "VmfBaseVisgroupIndex",
    "VmfVisgroupNode",
    "build_visgroup_index",
]
