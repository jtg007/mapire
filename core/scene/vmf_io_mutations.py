"""Pure-core non-destructive Entity I/O overlay mutation helpers (structural extraction).

Behavior-neutral structural extraction from ``core/scene/vmf_io_graph.py`` keeping
both modules well under their line-count ratchets with zero Qt, OpenGL, ``srctools``,
``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .overlay import VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend
    from .vmf_io_graph import EntityIoOverride, EntityOutputEntry


def _next_io_entry_id(doc: "VmfOverlayDocument", hammer_id: int) -> str:
    used = {ov.entry_id for ov in doc.entity_io_overrides if ov.hammer_id == hammer_id and ov.entry_id}
    idx = 1
    while f"io_{hammer_id}_{idx:03d}" in used:
        idx += 1
    return f"io_{hammer_id}_{idx:03d}"


def add_entity_output_to_overlay(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    entry: "EntityOutputEntry",
) -> "VmfOverlayDocument | None":
    """Return an updated overlay adding *entry* to *object_id* (base entity, added entity, or brush entity)."""
    from .vmf_io_graph import EntityIoOverride

    doc = backend.overlay
    bent = doc.brush_entity_by_id(object_id) if hasattr(doc, "brush_entity_by_id") else None
    if bent is not None:
        return doc.with_brush_entity(bent.with_connections((*bent.connections, entry.as_pair())))

    obj = backend.objects.get(object_id)
    if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
        return None
    if obj.hammer_id is not None:
        eid = _next_io_entry_id(doc, obj.hammer_id)
        ov = EntityIoOverride(
            hammer_id=obj.hammer_id,
            op="add",
            output=entry.output,
            target=entry.target,
            input_name=entry.input_name,
            params=entry.params,
            delay=entry.delay,
            times=entry.times,
            entry_id=eid,
        )
        return doc.with_entity_io_overrides((*doc.entity_io_overrides, ov))

    existing = next((e for e in doc.added_entities if e.entity_id == object_id), None)
    if existing is None:
        return None
    new_conns = (*existing.connections, entry.as_pair())
    return doc.with_added_entity(replace(existing, connections=new_conns))


def update_entity_output_in_overlay(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    entry: "EntityOutputEntry",
    *,
    base_index: int | None = None,
    override_entry_id: str = "",
    added_index: int | None = None,
) -> "VmfOverlayDocument | None":
    """Return an updated overlay modifying one existing output row on *object_id*."""
    from .vmf_io_graph import EntityIoOverride

    doc = backend.overlay
    bent = doc.brush_entity_by_id(object_id) if hasattr(doc, "brush_entity_by_id") else None
    if bent is not None:
        if added_index is None:
            return None
        idx = int(added_index)
        if not (0 <= idx < len(bent.connections)):
            return None
        conns = list(bent.connections)
        conns[idx] = entry.as_pair()
        return doc.with_brush_entity(bent.with_connections(conns))

    obj = backend.objects.get(object_id)
    if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
        return None
    if obj.hammer_id is not None:
        hid = obj.hammer_id
        if base_index is not None:
            kept = [
                ov
                for ov in doc.entity_io_overrides
                if not (ov.hammer_id == hid and ov.base_index == int(base_index) and ov.op in ("replace", "remove"))
            ]
            kept.append(
                EntityIoOverride(
                    hammer_id=hid,
                    op="replace",
                    base_index=int(base_index),
                    output=entry.output,
                    target=entry.target,
                    input_name=entry.input_name,
                    params=entry.params,
                    delay=entry.delay,
                    times=entry.times,
                )
            )
            return doc.with_entity_io_overrides(tuple(kept))
        if override_entry_id:
            updated_list: list[EntityIoOverride] = []
            matched = False
            for ov in doc.entity_io_overrides:
                if ov.hammer_id == hid and ov.op == "add" and ov.entry_id == override_entry_id:
                    updated_list.append(
                        EntityIoOverride(
                            hammer_id=hid,
                            op="add",
                            output=entry.output,
                            target=entry.target,
                            input_name=entry.input_name,
                            params=entry.params,
                            delay=entry.delay,
                            times=entry.times,
                            entry_id=ov.entry_id,
                        )
                    )
                    matched = True
                else:
                    updated_list.append(ov)
            return doc.with_entity_io_overrides(tuple(updated_list)) if matched else None
        return None

    existing = next((e for e in doc.added_entities if e.entity_id == object_id), None)
    if existing is None or added_index is None:
        return None
    idx = int(added_index)
    if not (0 <= idx < len(existing.connections)):
        return None
    conns = list(existing.connections)
    conns[idx] = entry.as_pair()
    return doc.with_added_entity(replace(existing, connections=tuple(conns)))


def remove_entity_output_from_overlay(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    *,
    base_index: int | None = None,
    override_entry_id: str = "",
    added_index: int | None = None,
) -> "VmfOverlayDocument | None":
    """Return an updated overlay removing one output row non-destructively from *object_id*."""
    from .vmf_io_graph import EntityIoOverride

    doc = backend.overlay
    bent = doc.brush_entity_by_id(object_id) if hasattr(doc, "brush_entity_by_id") else None
    if bent is not None:
        if added_index is None:
            return None
        idx = int(added_index)
        if not (0 <= idx < len(bent.connections)):
            return None
        conns = tuple(c for i, c in enumerate(bent.connections) if i != idx)
        return doc.with_brush_entity(bent.with_connections(conns))

    obj = backend.objects.get(object_id)
    if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
        return None
    if obj.hammer_id is not None:
        hid = obj.hammer_id
        if base_index is not None:
            kept = [
                ov
                for ov in doc.entity_io_overrides
                if not (ov.hammer_id == hid and ov.base_index == int(base_index) and ov.op in ("replace", "remove"))
            ]
            kept.append(EntityIoOverride(hammer_id=hid, op="remove", base_index=int(base_index)))
            return doc.with_entity_io_overrides(tuple(kept))
        if override_entry_id:
            kept = [
                ov
                for ov in doc.entity_io_overrides
                if not (ov.hammer_id == hid and ov.op == "add" and ov.entry_id == override_entry_id)
            ]
            if len(kept) == len(doc.entity_io_overrides):
                return None
            return doc.with_entity_io_overrides(tuple(kept))
        return None

    existing = next((e for e in doc.added_entities if e.entity_id == object_id), None)
    if existing is None or added_index is None:
        return None
    idx = int(added_index)
    if not (0 <= idx < len(existing.connections)):
        return None
    conns = tuple(c for i, c in enumerate(existing.connections) if i != idx)
    return doc.with_added_entity(replace(existing, connections=conns))


def restore_base_output_in_overlay(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    base_index: int,
) -> "VmfOverlayDocument | None":
    """Revert a ``remove`` or ``replace`` I/O override at *base_index* back to the original base output."""
    obj = backend.objects.get(object_id)
    if obj is None or obj.hammer_id is None:
        return None
    doc = backend.overlay
    hid = obj.hammer_id
    kept = tuple(
        ov
        for ov in doc.entity_io_overrides
        if not (ov.hammer_id == hid and ov.base_index == int(base_index) and ov.op in ("replace", "remove"))
    )
    if len(kept) == len(doc.entity_io_overrides):
        return None
    return doc.with_entity_io_overrides(kept)


__all__ = [
    "add_entity_output_to_overlay",
    "remove_entity_output_from_overlay",
    "restore_base_output_in_overlay",
    "update_entity_output_in_overlay",
]
