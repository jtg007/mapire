"""Pure-core Entity I/O (Connections / Outputs) graph, non-destructive overrides & broken-target checks (VMF 4c).

Pure Python only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Literal, Sequence

from .interfaces import SceneObject
from .vmf_io_types import (
    EntityIoOverride,
    EntityIoOverrideOp,
    EntityOutputEntry,
    FORBIDDEN_IO_FIELD_CHARS,
    IoOriginState,
    ResolvedEntityOutput,
    SPECIAL_SOURCE_TARGETS,
    VmfIoGraph,
    VmfIoLink,
    _fmt_delay,
    apply_entity_io_overrides,
    find_io_entry_validation_error,
    format_connection_spec,
    parse_connection_spec,
    validate_io_field_value,
)

if TYPE_CHECKING:
    from .overlay import AddedEntity, VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend


@dataclass(frozen=True)
class _SceneIoIndex:
    """Cached O(N + E) targetname/classname and connection index for a single overlay revision."""

    cache_key: tuple[int, ...]
    by_tname: dict[str, tuple[SceneObject, ...]]
    by_cname: dict[str, tuple[SceneObject, ...]]
    deleted_tnames: frozenset[str]
    all_targetnames: tuple[str, ...]
    tname_by_oid: dict[str, str]
    obj_by_id: dict[str, SceneObject]
    io_overrides_by_hid: dict[int, tuple[EntityIoOverride, ...]]
    outgoing_by_oid: dict[str, tuple[ResolvedEntityOutput, ...]]
    incoming_by_oid: dict[str, tuple[ResolvedEntityOutput, ...]]
    broken_outputs: tuple[ResolvedEntityOutput, ...]
    total_output_count: int


def _object_targetname(obj: SceneObject) -> str:
    for k, v in obj.kv:
        if k.lower() == "targetname":
            return str(v).strip()
    return ""


def _build_target_indices(
    backend: "VmfOverlaySceneBackend",
) -> tuple[
    dict[str, tuple[SceneObject, ...]],
    dict[str, tuple[SceneObject, ...]],
    frozenset[str],
    tuple[str, ...],
    dict[str, str],
    dict[str, SceneObject],
    dict[int, tuple[EntityIoOverride, ...]],
]:
    """Index active targetnames, classnames, deleted-base targetnames, and I/O overrides in O(N + M_io)."""
    by_tname: dict[str, list[SceneObject]] = {}
    by_cname: dict[str, list[SceneObject]] = {}
    exact_tnames: set[str] = set()
    tname_by_oid: dict[str, str] = {}
    obj_by_id: dict[str, SceneObject] = {}

    for obj in backend.objects.active_objects():
        obj_by_id[obj.object_id] = obj
        cname_l = obj.classname.strip().lower()
        if cname_l:
            by_cname.setdefault(cname_l, []).append(obj)
        tn = _object_targetname(obj)
        if tn:
            tname_by_oid[obj.object_id] = tn
            exact_tnames.add(tn)
            by_tname.setdefault(tn.lower(), []).append(obj)

    overlay = backend.overlay
    if getattr(overlay, "brush_entities", ()):
        from ..brush_entities import brush_entity_to_virtual_scene_object, member_brushes_for_entity

        for rec in overlay.brush_entities:
            members = member_brushes_for_entity(overlay.convex_brushes, rec.brush_entity_id)
            if not members:
                continue
            vobj = brush_entity_to_virtual_scene_object(rec, members)
            obj_by_id[vobj.object_id] = vobj
            cname_l = vobj.classname.strip().lower()
            if cname_l:
                by_cname.setdefault(cname_l, []).append(vobj)
            tn = _object_targetname(vobj)
            if tn:
                tname_by_oid[vobj.object_id] = tn
                exact_tnames.add(tn)
                by_tname.setdefault(tn.lower(), []).append(vobj)
    deleted_tnames: set[str] = set()
    for hid in overlay.deleted_hammer_ids():
        base_obj = backend.base_object_by_hammer_id(hid)
        if base_obj is not None:
            tn = _object_targetname(base_obj)
            if tn:
                deleted_tnames.add(tn.lower())

    io_ov_map: dict[int, list[EntityIoOverride]] = {}
    for ov in overlay.entity_io_overrides:
        io_ov_map.setdefault(int(ov.hammer_id), []).append(ov)

    return (
        {k: tuple(v) for k, v in by_tname.items()},
        {k: tuple(v) for k, v in by_cname.items()},
        frozenset(deleted_tnames),
        tuple(sorted(exact_tnames, key=str.lower)),
        tname_by_oid,
        obj_by_id,
        {hid: tuple(ovs) for hid, ovs in io_ov_map.items()},
    )


def _match_target(
    target_raw: str,
    by_tname: dict[str, tuple[SceneObject, ...]],
    by_cname: dict[str, tuple[SceneObject, ...]],
    deleted_tnames: frozenset[str],
) -> tuple[tuple[SceneObject, ...], bool, bool, bool]:
    """Resolve *target_raw* returning ``(matched_objs, is_special, is_broken, deleted_match)``."""
    targ = str(target_raw or "").strip()
    if not targ:
        return (), False, True, False
    tl = targ.lower()
    if tl in SPECIAL_SOURCE_TARGETS or tl.startswith("!"):
        return (), True, False, False

    if "*" in tl or "?" in tl:
        matched: list[SceneObject] = []
        seen_ids: set[str] = set()
        for key, objs in by_tname.items():
            if fnmatchcase(key, tl):
                for obj in objs:
                    if obj.object_id not in seen_ids:
                        seen_ids.add(obj.object_id)
                        matched.append(obj)
        if matched:
            return tuple(matched), False, False, False
        del_hit = any(fnmatchcase(dt, tl) for dt in deleted_tnames)
        return (), False, True, del_hit

    direct = by_tname.get(tl)
    if direct:
        return direct, False, False, False
    # Source Engine also allows targeting entities by exact classname (e.g. "emp_info_params").
    cls_hits = by_cname.get(tl)
    if cls_hits:
        return cls_hits, False, False, False
    return (), False, True, (tl in deleted_tnames)


def _resolve_outputs_for_object(
    backend: "VmfOverlaySceneBackend",
    obj: SceneObject,
    by_tname: dict[str, tuple[SceneObject, ...]],
    by_cname: dict[str, tuple[SceneObject, ...]],
    deleted_tnames: frozenset[str],
    *,
    include_removed: bool = False,
    io_overrides_by_hid: dict[int, tuple[EntityIoOverride, ...]] | None = None,
    src_targetname: str | None = None,
) -> tuple[ResolvedEntityOutput, ...]:
    src_tname = src_targetname if src_targetname is not None else _object_targetname(obj)
    rows: list[ResolvedEntityOutput] = []

    if obj.hammer_id is not None:
        base_obj = backend.base_object_by_hammer_id(obj.hammer_id)
        base_conns = base_obj.connections if base_obj is not None else obj.connections
        if io_overrides_by_hid is not None:
            overrides = io_overrides_by_hid.get(obj.hammer_id, ())
        else:
            overrides = tuple(
                ov for ov in backend.overlay.entity_io_overrides if ov.hammer_id == obj.hammer_id
            )
        removed_by_idx: set[int] = set()
        replaced_by_idx: dict[int, EntityIoOverride] = {}
        added_ovs: list[EntityIoOverride] = []
        for ov in overrides:
            if ov.op == "remove" and ov.base_index is not None:
                removed_by_idx.add(ov.base_index)
                replaced_by_idx.pop(ov.base_index, None)
            elif ov.op == "replace" and ov.base_index is not None:
                removed_by_idx.discard(ov.base_index)
                replaced_by_idx[ov.base_index] = ov
            elif ov.op == "add":
                added_ovs.append(ov)

        for idx, (out_name, spec) in enumerate(base_conns):
            if idx in removed_by_idx:
                if include_removed:
                    parsed = parse_connection_spec(out_name, spec)
                    if parsed is not None:
                        rows.append(
                            ResolvedEntityOutput(
                                source_object_id=obj.object_id,
                                source_hammer_id=obj.hammer_id,
                                source_classname=obj.classname,
                                source_targetname=src_tname,
                                source_origin=obj.origin,
                                output=parsed.output,
                                target=parsed.target,
                                input_name=parsed.input_name,
                                params=parsed.params,
                                delay=parsed.delay,
                                times=parsed.times,
                                origin_state="removed",
                                base_index=idx,
                            )
                        )
                continue

            rep = replaced_by_idx.get(idx)
            if rep is not None:
                entry = rep.to_entry()
                state: IoOriginState = "replaced"
            else:
                entry = parse_connection_spec(out_name, spec)
                state = "base"
            if entry is None:
                continue
            matched, is_spec, is_broken, del_hit = _match_target(
                entry.target, by_tname, by_cname, deleted_tnames
            )
            rows.append(
                ResolvedEntityOutput(
                    source_object_id=obj.object_id,
                    source_hammer_id=obj.hammer_id,
                    source_classname=obj.classname,
                    source_targetname=src_tname,
                    source_origin=obj.origin,
                    output=entry.output,
                    target=entry.target,
                    input_name=entry.input_name,
                    params=entry.params,
                    delay=entry.delay,
                    times=entry.times,
                    origin_state=state,
                    base_index=idx,
                    target_object_ids=tuple(m.object_id for m in matched),
                    is_special_target=is_spec,
                    is_broken=is_broken,
                    deleted_target_match=del_hit,
                )
            )

        for ov in added_ovs:
            entry = ov.to_entry()
            if entry is None:
                continue
            matched, is_spec, is_broken, del_hit = _match_target(
                entry.target, by_tname, by_cname, deleted_tnames
            )
            rows.append(
                ResolvedEntityOutput(
                    source_object_id=obj.object_id,
                    source_hammer_id=obj.hammer_id,
                    source_classname=obj.classname,
                    source_targetname=src_tname,
                    source_origin=obj.origin,
                    output=entry.output,
                    target=entry.target,
                    input_name=entry.input_name,
                    params=entry.params,
                    delay=entry.delay,
                    times=entry.times,
                    origin_state="added",
                    override_entry_id=ov.entry_id,
                    target_object_ids=tuple(m.object_id for m in matched),
                    is_special_target=is_spec,
                    is_broken=is_broken,
                    deleted_target_match=del_hit,
                )
            )
    else:
        for a_idx, (out_name, spec) in enumerate(obj.connections):
            entry = parse_connection_spec(out_name, spec)
            if entry is None:
                continue
            matched, is_spec, is_broken, del_hit = _match_target(
                entry.target, by_tname, by_cname, deleted_tnames
            )
            rows.append(
                ResolvedEntityOutput(
                    source_object_id=obj.object_id,
                    source_hammer_id=None,
                    source_classname=obj.classname,
                    source_targetname=src_tname,
                    source_origin=obj.origin,
                    output=entry.output,
                    target=entry.target,
                    input_name=entry.input_name,
                    params=entry.params,
                    delay=entry.delay,
                    times=entry.times,
                    origin_state="added",
                    added_index=a_idx,
                    target_object_ids=tuple(m.object_id for m in matched),
                    is_special_target=is_spec,
                    is_broken=is_broken,
                    deleted_target_match=del_hit,
                )
            )

    return tuple(rows)


def _get_or_build_io_index(backend: "VmfOverlaySceneBackend") -> _SceneIoIndex:
    """Return a cached O(N + E) scene I/O index for *backend*'s current object-store revision."""
    store = backend.objects
    b_ents = getattr(backend.overlay, "brush_entities", ())
    cache_key = (id(store), int(store.overlay_revision), int(store.base_revision), int(getattr(backend, "convex_brush_revision", 0)), len(b_ents))
    cached = getattr(backend, "_cached_io_index", None)
    if isinstance(cached, _SceneIoIndex) and cached.cache_key == cache_key:
        return cached

    by_tname, by_cname, deleted_tnames, all_tnames, tname_by_oid, obj_by_id, io_ov_by_hid = (
        _build_target_indices(backend)
    )
    outgoing_by_oid: dict[str, tuple[ResolvedEntityOutput, ...]] = {}
    incoming_acc: dict[str, list[ResolvedEntityOutput]] = {}
    broken: list[ResolvedEntityOutput] = []
    total_outputs = 0

    for obj in obj_by_id.values():
        if not obj.connections:
            continue
        rows = _resolve_outputs_for_object(
            backend,
            obj,
            by_tname,
            by_cname,
            deleted_tnames,
            include_removed=False,
            io_overrides_by_hid=io_ov_by_hid,
            src_targetname=tname_by_oid.get(obj.object_id, ""),
        )
        if not rows:
            continue
        outgoing_by_oid[obj.object_id] = rows
        total_outputs += len(rows)
        for row in rows:
            if row.is_broken:
                broken.append(row)
            for tid in row.target_object_ids:
                incoming_acc.setdefault(tid, []).append(row)

    broken.sort(key=lambda r: (r.source_classname.lower(), r.source_object_id, r.output.lower(), r.target.lower()))
    idx = _SceneIoIndex(
        cache_key=cache_key,
        by_tname=by_tname,
        by_cname=by_cname,
        deleted_tnames=deleted_tnames,
        all_targetnames=all_tnames,
        tname_by_oid=tname_by_oid,
        obj_by_id=obj_by_id,
        io_overrides_by_hid=io_ov_by_hid,
        outgoing_by_oid=outgoing_by_oid,
        incoming_by_oid={k: tuple(v) for k, v in incoming_acc.items()},
        broken_outputs=tuple(broken),
        total_output_count=total_outputs,
    )
    try:
        setattr(backend, "_cached_io_index", idx)
    except (AttributeError, TypeError):
        pass
    return idx


def resolve_entity_connections(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    *,
    include_removed: bool = True,
) -> tuple[ResolvedEntityOutput, ...]:
    """Return resolved outgoing I/O rows (including optional removed base rows) for *object_id*."""
    idx = _get_or_build_io_index(backend)
    obj = idx.obj_by_id.get(object_id)
    if obj is None:
        return ()
    if not include_removed:
        return idx.outgoing_by_oid.get(object_id, ())
    if obj.hammer_id is None or obj.hammer_id not in idx.io_overrides_by_hid:
        return idx.outgoing_by_oid.get(object_id, ())
    return _resolve_outputs_for_object(
        backend,
        obj,
        idx.by_tname,
        idx.by_cname,
        idx.deleted_tnames,
        include_removed=True,
        io_overrides_by_hid=idx.io_overrides_by_hid,
        src_targetname=idx.tname_by_oid.get(object_id, ""),
    )


def resolve_incoming_connections(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
) -> tuple[ResolvedEntityOutput, ...]:
    """Return all active outgoing rows across the scene that target *object_id* (O(1) indexed)."""
    idx = _get_or_build_io_index(backend)
    if object_id not in idx.obj_by_id:
        return ()
    return idx.incoming_by_oid.get(object_id, ())


def detect_broken_io_targets(
    backend: "VmfOverlaySceneBackend",
) -> tuple[ResolvedEntityOutput, ...]:
    """Return every active entity output whose targetname matches zero active entities."""
    return _get_or_build_io_index(backend).broken_outputs


def build_vmf_io_graph(
    backend: "VmfOverlaySceneBackend",
    *,
    selected_object_ids: Sequence[str] = (),
    scope: Literal["selected", "all", "broken", "off"] = "selected",
    include_incoming: bool = True,
    include_outgoing: bool = True,
) -> VmfIoGraph:
    """Build the 2D/3D I/O link list and global broken-target inventory in O(N + E) / O(deg)."""
    idx = _get_or_build_io_index(backend)
    if scope == "off" or scope == "broken":
        return VmfIoGraph(
            links=(),
            broken_outputs=idx.broken_outputs,
            all_targetnames=idx.all_targetnames,
            total_output_count=idx.total_output_count,
        )

    obj_by_id = idx.obj_by_id
    tname_by_oid = idx.tname_by_oid
    sel_set = frozenset(str(oid) for oid in selected_object_ids if oid in obj_by_id)
    links: list[VmfIoLink] = []

    if scope == "selected":
        if not sel_set:
            return VmfIoGraph(
                links=(),
                broken_outputs=idx.broken_outputs,
                all_targetnames=idx.all_targetnames,
                total_output_count=idx.total_output_count,
            )
        seen_link_keys: set[tuple[str, str, str, str, str, float]] = set()
        if include_outgoing:
            for sid in sel_set:
                src = obj_by_id.get(sid)
                if src is None:
                    continue
                for row in idx.outgoing_by_oid.get(sid, ()):
                    for tid in row.target_object_ids:
                        tgt = obj_by_id.get(tid)
                        if tgt is None:
                            continue
                        lkey = (sid, tid, row.output, row.input_name, row.params, row.delay)
                        seen_link_keys.add(lkey)
                        links.append(
                            VmfIoLink(
                                source_object_id=src.object_id,
                                target_object_id=tgt.object_id,
                                source_classname=src.classname,
                                target_classname=tgt.classname,
                                source_label=row.source_targetname or src.label or src.classname,
                                target_label=tname_by_oid.get(tgt.object_id) or tgt.label or tgt.classname,
                                source_origin=src.origin,
                                target_origin=tgt.origin,
                                output=row.output,
                                input_name=row.input_name,
                                params=row.params,
                                delay=row.delay,
                                is_override=(row.origin_state != "base"),
                                direction_role="outgoing",
                            )
                        )
        if include_incoming:
            for tid in sel_set:
                tgt = obj_by_id.get(tid)
                if tgt is None:
                    continue
                for row in idx.incoming_by_oid.get(tid, ()):
                    src = obj_by_id.get(row.source_object_id)
                    if src is None:
                        continue
                    lkey = (src.object_id, tid, row.output, row.input_name, row.params, row.delay)
                    if lkey in seen_link_keys:
                        continue
                    seen_link_keys.add(lkey)
                    links.append(
                        VmfIoLink(
                            source_object_id=src.object_id,
                            target_object_id=tgt.object_id,
                            source_classname=src.classname,
                            target_classname=tgt.classname,
                            source_label=row.source_targetname or src.label or src.classname,
                            target_label=tname_by_oid.get(tgt.object_id) or tgt.label or tgt.classname,
                            source_origin=src.origin,
                            target_origin=tgt.origin,
                            output=row.output,
                            input_name=row.input_name,
                            params=row.params,
                            delay=row.delay,
                            is_override=(row.origin_state != "base"),
                            direction_role="incoming",
                        )
                    )
    else:
        for sid, rows in idx.outgoing_by_oid.items():
            src = obj_by_id.get(sid)
            if src is None:
                continue
            for row in rows:
                for tid in row.target_object_ids:
                    tgt = obj_by_id.get(tid)
                    if tgt is None:
                        continue
                    role: Literal["outgoing", "incoming", "scene"] = (
                        "outgoing" if sid in sel_set else ("incoming" if tid in sel_set else "scene")
                    )
                    links.append(
                        VmfIoLink(
                            source_object_id=src.object_id,
                            target_object_id=tgt.object_id,
                            source_classname=src.classname,
                            target_classname=tgt.classname,
                            source_label=row.source_targetname or src.label or src.classname,
                            target_label=tname_by_oid.get(tgt.object_id) or tgt.label or tgt.classname,
                            source_origin=src.origin,
                            target_origin=tgt.origin,
                            output=row.output,
                            input_name=row.input_name,
                            params=row.params,
                            delay=row.delay,
                            is_override=(row.origin_state != "base"),
                            direction_role=role,
                        )
                    )

    return VmfIoGraph(
        links=tuple(links),
        broken_outputs=idx.broken_outputs,
        all_targetnames=idx.all_targetnames,
        total_output_count=idx.total_output_count,
    )


# ---------------------------------------------------------------------------
# Pure Non-Destructive Overlay Mutation Helpers (re-exported from vmf_io_mutations)
# ---------------------------------------------------------------------------

from .vmf_io_mutations import (
    add_entity_output_to_overlay,
    remove_entity_output_from_overlay,
    restore_base_output_in_overlay,
    update_entity_output_in_overlay,
)


__all__ = [
    "EntityIoOverride",
    "EntityIoOverrideOp",
    "EntityOutputEntry",
    "FORBIDDEN_IO_FIELD_CHARS",
    "IoOriginState",
    "ResolvedEntityOutput",
    "SPECIAL_SOURCE_TARGETS",
    "VmfIoGraph",
    "VmfIoLink",
    "add_entity_output_to_overlay",
    "apply_entity_io_overrides",
    "build_vmf_io_graph",
    "detect_broken_io_targets",
    "find_io_entry_validation_error",
    "format_connection_spec",
    "parse_connection_spec",
    "remove_entity_output_from_overlay",
    "resolve_entity_connections",
    "resolve_incoming_connections",
    "restore_base_output_in_overlay",
    "update_entity_output_in_overlay",
    "validate_io_field_value",
]
