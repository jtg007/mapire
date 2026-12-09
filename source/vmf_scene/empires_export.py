"""Non-destructive VMF export helpers for Entity I/O overrides, brush prefabs, and decals (VMF 4b + 4c).

Keeps ``source/vmf_scene/exporter.py`` concise and focused while guaranteeing deterministic,
lossless ``srctools.VMF`` mutations under ``c_numeric_locale()``.
"""

from __future__ import annotations

from typing import Any, Sequence

from srctools import Output, VMF, Vec

from core.scene.overlay import AddedEntity
from core.scene.vmf_io_graph import EntityIoOverride, EntityOutputEntry
from core.scene.vmf_prefabs import DEFAULT_CAPTURE_TRIGGER_SIZE_HU


def _make_srctools_output(entry: EntityOutputEntry) -> Output:
    return Output(
        entry.output,
        entry.target,
        entry.input_name,
        entry.params,
        float(entry.delay),
        times=int(entry.times),
        comma_sep=True,
    )


def apply_entity_io_overrides_to_vmf(
    ent_by_id: dict[int, Any],
    io_overrides: Sequence[EntityIoOverride],
    *,
    visgroup_id: int | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Apply ``entity_io_overrides`` onto ``srctools`` entities in ``ent_by_id``.

    Returns ``(modified_entity_count, skipped_orphan_hammer_ids)``.
    Untouched base outputs on modified entities are preserved verbatim.
    """
    if not io_overrides:
        return 0, ()

    grouped: dict[int, list[EntityIoOverride]] = {}
    for ov in io_overrides:
        grouped.setdefault(int(ov.hammer_id), []).append(ov)

    modified = 0
    orphans: list[int] = []

    for hid in sorted(grouped.keys()):
        ent = ent_by_id.get(hid)
        if ent is None:
            orphans.append(hid)
            continue

        ops = grouped[hid]
        removed_indices: set[int] = set()
        replaced_by_idx: dict[int, EntityOutputEntry] = {}
        added_entries: list[EntityOutputEntry] = []

        for ov in ops:
            if ov.op == "remove" and ov.base_index is not None:
                removed_indices.add(int(ov.base_index))
                replaced_by_idx.pop(int(ov.base_index), None)
            elif ov.op == "replace" and ov.base_index is not None:
                entry = ov.to_entry()
                if entry is not None:
                    removed_indices.discard(int(ov.base_index))
                    replaced_by_idx[int(ov.base_index)] = entry
            elif ov.op == "add":
                entry = ov.to_entry()
                if entry is not None:
                    added_entries.append(entry)

        orig_outputs = list(ent.outputs)
        new_outputs: list[Output] = []
        changed = False

        for idx, existing_out in enumerate(orig_outputs):
            if idx in removed_indices:
                changed = True
                continue
            rep = replaced_by_idx.get(idx)
            if rep is not None:
                new_outputs.append(_make_srctools_output(rep))
                changed = True
            else:
                new_outputs.append(existing_out)

        for entry in added_entries:
            new_outputs.append(_make_srctools_output(entry))
            changed = True

        if changed:
            ent.outputs[:] = new_outputs
            if visgroup_id is not None:
                ent.visgroup_ids.add(int(visgroup_id))
            modified += 1

    return modified, tuple(orphans)


def attach_added_entity_brush_if_needed(
    vmf: VMF,
    ent: Any,
    added: AddedEntity,
) -> bool:
    """Attach a ``tools/toolstrigger`` prism brush to solid-class added entities (e.g. ``emp_cap_point``)."""
    kvs = added.keyvalues_dict()
    raw_size = kvs.get("_mapire_brush_size", "").strip()
    is_cap = added.classname.strip().lower() == "emp_cap_point"
    if not raw_size and not is_cap:
        return False

    sx, sy, sz = DEFAULT_CAPTURE_TRIGGER_SIZE_HU
    if raw_size:
        parts = raw_size.split()
        if len(parts) == 3:
            try:
                sx = max(32.0, float(parts[0]))
                sy = max(32.0, float(parts[1]))
                sz = max(32.0, float(parts[2]))
            except ValueError:
                pass
    mat = kvs.get("_mapire_brush_material", "").strip() or "tools/toolstrigger"
    ox, oy, oz = float(added.origin[0]), float(added.origin[1]), float(added.origin[2])
    hx, hy = 0.5 * sx, 0.5 * sy
    prism = vmf.make_prism(
        Vec(ox - hx, oy - hy, oz),
        Vec(ox + hx, oy + hy, oz + sz),
        mat=mat,
    )
    prism.solid.editor_color = Vec(240, 180, 40)
    ent.solids.append(prism.solid)
    return True


def ensure_added_overlay_sides(
    vmf: VMF,
    ent: Any,
    added: AddedEntity,
) -> None:
    """Ensure added ``info_overlay`` entities carry valid projected ``sides`` even if moved after placement."""
    if added.classname.strip().lower() != "info_overlay":
        return
    if str(ent.get("sides", "")).strip():
        return

    ox, oy, oz = float(added.origin[0]), float(added.origin[1]), float(added.origin[2])
    pad = 192.0
    matched: list[int] = []
    for solid in list(vmf.brushes) + [s for e in vmf.entities for s in e.solids]:
        for side in solid.sides:
            try:
                sid = int(side.id)
            except (TypeError, ValueError):
                continue
            pts = [(float(v.x), float(v.y), float(v.z)) for v in (side.planes or ())]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            if (
                max(xs) >= ox - pad
                and min(xs) <= ox + pad
                and max(ys) >= oy - pad
                and min(ys) <= oy + pad
                and max(zs) >= oz - pad
                and min(zs) <= oz + pad
            ):
                matched.append(sid)
    if matched:
        ent["sides"] = " ".join(str(sid) for sid in sorted(set(matched))[:16])


__all__ = [
    "apply_entity_io_overrides_to_vmf",
    "attach_added_entity_brush_if_needed",
    "ensure_added_overlay_sides",
]
