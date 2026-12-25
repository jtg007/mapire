"""Pure-domain VMF entity outliner queries, overlay diffing, and selection matching (VMF 1b/1c).

Strictly free of Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, and ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

from .interfaces import OriginLayer, SceneObject
from .vmf_backend import VmfOverlaySceneBackend

VmfOverlayDiffKind = Literal["moved", "kv_edited", "moved_and_kv", "deleted", "added"]

_LOGICAL_CLASS_PREFIXES: tuple[str, ...] = (
    "logic_",
    "env_",
    "info_",
    "emp_info_",
    "light_",
    "game_",
    "point_",
    "filter_",
    "math_",
    "path_",
    "ai_",
    "ambient_",
    "color_",
    "shadow_",
    "water_",
)
_LOGICAL_ROLES = frozenset(("overview", "light", "sky"))
_LAYER_ORDER: dict[str, int] = {"override": 0, "added": 1, "base": 2, "procedural_zone": 3}


@dataclass(frozen=True)
class VmfOutlinerFilter:
    """Filter criteria for searching active VMF scene objects."""

    search_text: str = ""
    role: str = "all"  # "all", "logical", "prop", "commander", "spawn", "resource", "cap_point", "building", "light", "overview", "crate", "instance", "entity"
    faction: str = "all"  # "all", "BE", "NF", "neutral"
    layer: str = "all"  # "all", "base", "override", "added", "procedural_zone"


@dataclass(frozen=True)
class VmfOutlinerItem:
    """One searchable, display-ready entity row in the VMF Outliner."""

    object_id: str
    classname: str
    targetname: str
    model: str
    kind: str
    faction: str | None
    origin_layer: OriginLayer
    hammer_id: int | None
    origin: tuple[float, float, float]
    label: str
    locked: bool
    is_logical: bool

    @property
    def model_basename(self) -> str:
        return Path(self.model).name if self.model else ""

    @property
    def display_title(self) -> str:
        detail = self.targetname or self.model_basename or self.label
        if detail and detail.lower() != self.classname.lower():
            return f"{self.classname} · {detail}"
        return self.classname


@dataclass(frozen=True)
class VmfOverlayDiffEntry:
    """One non-destructive overlay change (moved, KV-edited, deleted base, or added entity)."""

    diff_kind: VmfOverlayDiffKind
    object_id: str
    hammer_id: int | None
    classname: str
    label: str
    model: str
    origin: tuple[float, float, float]
    summary: str
    changed_kv_keys: tuple[str, ...] = ()

    @property
    def can_restore_base(self) -> bool:
        return self.hammer_id is not None and self.diff_kind in ("moved", "kv_edited", "moved_and_kv", "deleted")


def _extract_targetname(obj: SceneObject) -> str:
    for k, v in obj.kv:
        if str(k).lower() == "targetname":
            return str(v).strip()
    return ""


def is_logical_entity(obj: SceneObject) -> bool:
    """Return True if *obj* is an invisible/logical/controller entity (light, fog, logic_*, overview, etc.)."""

    if obj.kind in _LOGICAL_ROLES:
        return True
    cl = obj.classname.strip().lower()
    if cl.startswith(_LOGICAL_CLASS_PREFIXES) and cl not in ("emp_info_player_imp", "emp_info_player_nf", "info_player_start"):
        return True
    return obj.kind == "entity" and not obj.model


def _matches_role(obj: SceneObject, logical: bool, role: str) -> bool:
    r = str(role or "all").strip().lower()
    if r in ("", "all"):
        return True
    if r == "logical":
        return logical
    if r == "resource":
        return obj.kind in ("resource", "resource_prop")
    return obj.kind.lower() == r


def _matches_faction(obj: SceneObject, faction: str) -> bool:
    f = str(faction or "all").strip().upper()
    if f in ("", "ALL"):
        return True
    if f == "NEUTRAL":
        return obj.faction is None
    return (obj.faction or "").upper() == f


def _matches_layer(obj: SceneObject, layer: str) -> bool:
    lay = str(layer or "all").strip().lower()
    if lay in ("", "all"):
        return True
    return obj.origin_layer.lower() == lay


def query_vmf_entities(
    backend: VmfOverlaySceneBackend,
    flt: VmfOutlinerFilter | None = None,
) -> tuple[VmfOutlinerItem, ...]:
    """Search and filter all active VMF objects deterministically (including logical/invisible entities)."""

    f = flt if flt is not None else VmfOutlinerFilter()
    tokens = tuple(tok for tok in f.search_text.strip().lower().split() if tok)

    items: list[VmfOutlinerItem] = []
    for obj in backend.objects.active_objects():
        logical = is_logical_entity(obj)
        if not _matches_role(obj, logical, f.role):
            continue
        if not _matches_faction(obj, f.faction):
            continue
        if not _matches_layer(obj, f.layer):
            continue

        tname = _extract_targetname(obj)
        mdl = obj.model or ""
        if tokens:
            hid_str = f"#{obj.hammer_id}" if obj.hammer_id is not None else ""
            haystack = " ".join(
                (
                    obj.classname,
                    tname,
                    mdl,
                    obj.label,
                    obj.object_id,
                    obj.kind,
                    obj.faction or "",
                    obj.origin_layer,
                    hid_str,
                    str(obj.hammer_id) if obj.hammer_id is not None else "",
                )
            ).lower()
            if not all(tok in haystack for tok in tokens):
                continue

        items.append(
            VmfOutlinerItem(
                object_id=obj.object_id,
                classname=obj.classname,
                targetname=tname,
                model=mdl,
                kind=obj.kind,
                faction=obj.faction,
                origin_layer=obj.origin_layer,
                hammer_id=obj.hammer_id,
                origin=obj.origin,
                label=obj.label,
                locked=obj.locked,
                is_logical=logical,
            )
        )

    items.sort(
        key=lambda it: (
            _LAYER_ORDER.get(it.origin_layer, 9),
            it.classname.lower(),
            it.display_title.lower(),
            it.object_id,
        )
    )
    return tuple(items)


def compute_vmf_overlay_diff(backend: VmfOverlaySceneBackend) -> tuple[VmfOverlayDiffEntry, ...]:
    """Compute a deterministic list of all Moved / KV-Edited / Deleted / Added overlay entries."""

    doc = backend.overlay
    grouped: dict[int, list] = {}
    for ov in doc.entity_overrides:
        grouped.setdefault(int(ov.hammer_id), []).append(ov)
    io_grouped: dict[int, list] = {}
    for iov in doc.entity_io_overrides:
        io_grouped.setdefault(int(iov.hammer_id), []).append(iov)

    entries: list[VmfOverlayDiffEntry] = []

    for hid in sorted(set(grouped.keys()) | set(io_grouped.keys())):
        base_obj = backend.base_object_by_hammer_id(hid)
        if base_obj is None:
            continue
        ops = grouped.get(hid, [])
        io_ops = io_grouped.get(hid, [])
        if any(o.op == "delete" for o in ops):
            entries.append(
                VmfOverlayDiffEntry(
                    diff_kind="deleted",
                    object_id=base_obj.object_id,
                    hammer_id=hid,
                    classname=base_obj.classname,
                    label=base_obj.label or base_obj.classname,
                    model=base_obj.model or "",
                    origin=base_obj.origin,
                    summary=f"Deleted base #{hid}",
                )
            )
            continue

        move_op = next((o for o in reversed(ops) if o.op == "move"), None)
        scale_op = next((o for o in reversed(ops) if o.op == "scale" and o.scale is not None), None)
        kv_keys: list[str] = []
        for o in ops:
            if o.op == "set_kv":
                for k, _ in o.values:
                    if k not in kv_keys:
                        kv_keys.append(k)
        kv_keys.sort(key=lambda s: s.lower())

        active_obj = backend.objects.get(base_obj.object_id) or base_obj
        parts: list[str] = []
        if move_op is not None:
            dx = active_obj.origin[0] - base_obj.origin[0]
            dy = active_obj.origin[1] - base_obj.origin[1]
            dz = active_obj.origin[2] - base_obj.origin[2]
            da = (
                active_obj.angles[0] - base_obj.angles[0],
                active_obj.angles[1] - base_obj.angles[1],
                active_obj.angles[2] - base_obj.angles[2],
            )
            pos_moved = abs(dx) > 0.05 or abs(dy) > 0.05 or abs(dz) > 0.05
            ang_moved = abs(da[0]) > 0.05 or abs(da[1]) > 0.05 or abs(da[2]) > 0.05
            if pos_moved:
                parts.append(f"Δ({dx:+.0f}, {dy:+.0f}, {dz:+.0f})")
            if ang_moved:
                parts.append(
                    f"rot({active_obj.angles[0]:.0f}°, {active_obj.angles[1]:.0f}°, {active_obj.angles[2]:.0f}°)"
                )
            if not parts:
                parts.append("Moved")
        if scale_op is not None and scale_op.scale is not None:
            parts.append(f"scale {float(scale_op.scale):.2f}×")
        if kv_keys:
            sample = ", ".join(kv_keys[:4])
            more = f" +{len(kv_keys) - 4}" if len(kv_keys) > 4 else ""
            parts.append(f"KVs: {sample}{more}")
        if io_ops:
            parts.append(f"I/O: {len(io_ops)} edit{'s' if len(io_ops) != 1 else ''}")

        if move_op is not None and (kv_keys or io_ops or scale_op is not None):
            dkind: VmfOverlayDiffKind = "moved_and_kv"
        elif move_op is not None:
            dkind = "moved"
        else:
            dkind = "kv_edited"

        entries.append(
            VmfOverlayDiffEntry(
                diff_kind=dkind,
                object_id=active_obj.object_id,
                hammer_id=hid,
                classname=active_obj.classname,
                label=active_obj.label or active_obj.classname,
                model=active_obj.model or "",
                origin=active_obj.origin,
                summary=" · ".join(parts) or dkind,
                changed_kv_keys=tuple(kv_keys),
            )
        )

    for added in sorted(doc.added_entities, key=lambda e: e.entity_id):
        label = added.keyvalues_dict().get("targetname") or (
            Path(added.model).stem if added.model else added.classname
        )
        entries.append(
            VmfOverlayDiffEntry(
                diff_kind="added",
                object_id=added.entity_id,
                hammer_id=None,
                classname=added.classname,
                label=label,
                model=added.model,
                origin=added.origin,
                summary=f"Added {added.entity_id}",
            )
        )

    order = {"deleted": 0, "moved_and_kv": 1, "moved": 2, "kv_edited": 3, "added": 4}
    entries.sort(key=lambda e: (order.get(e.diff_kind, 9), e.classname.lower(), e.object_id))
    return tuple(entries)


def select_matching_object_ids(
    backend: VmfOverlaySceneBackend,
    seed_ids: Sequence[str],
    *,
    by: Literal["model", "classname"],
) -> tuple[str, ...]:
    """Return all editable active object IDs sharing the same model or classname as *seed_ids*."""

    targets: set[str] = set()
    for oid in seed_ids:
        obj = backend.objects.get(oid)
        if obj is None:
            continue
        if by == "model":
            if obj.model:
                targets.add(obj.model.strip().replace("\\", "/").lower())
        else:
            if obj.classname:
                targets.add(obj.classname.strip().lower())
    if not targets:
        return ()

    matched: list[str] = []
    for obj in backend.objects.active_objects():
        if obj.locked or obj.origin_layer == "procedural_zone":
            continue
        if by == "model":
            cand = (obj.model or "").strip().replace("\\", "/").lower()
        else:
            cand = obj.classname.strip().lower()
        if cand and cand in targets:
            matched.append(obj.object_id)

    matched.sort()
    return tuple(matched)


def vmf_objects_in_world_box(
    backend: VmfOverlaySceneBackend,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    include_props: bool = True,
    max_z: float | None = None,
) -> tuple[str, ...]:
    """Return all editable active VMF object IDs whose XY origin falls inside the world box."""

    from .vmf_selection import PICKABLE_VMF_ENTITY_KINDS

    min_x, max_x = (min(float(x0), float(x1)), max(float(x0), float(x1)))
    min_y, max_y = (min(float(y0), float(y1)), max(float(y0), float(y1)))
    prop_kinds = frozenset(("prop", "resource_prop", "building", "crate"))
    cut_z = float(max_z) if max_z is not None else None
    hidden_vg = backend.visgroup_hidden_object_ids() if hasattr(backend, "visgroup_hidden_object_ids") else frozenset()

    hits: list[str] = []
    for obj in backend.objects.active_objects():
        if obj.locked or obj.origin_layer == "procedural_zone" or obj.object_id in hidden_vg:
            continue
        if obj.kind not in PICKABLE_VMF_ENTITY_KINDS:
            continue
        if cut_z is not None and float(obj.origin[2]) > cut_z:
            continue
        if (not include_props) and obj.kind in prop_kinds:
            continue
        ox, oy = float(obj.origin[0]), float(obj.origin[1])
        if min_x <= ox <= max_x and min_y <= oy <= max_y:
            hits.append(obj.object_id)

    hits.sort()
    return tuple(hits)


__all__ = [
    "VmfOutlinerFilter",
    "VmfOutlinerItem",
    "VmfOverlayDiffEntry",
    "VmfOverlayDiffKind",
    "compute_vmf_overlay_diff",
    "is_logical_entity",
    "query_vmf_entities",
    "select_matching_object_ids",
    "vmf_objects_in_world_box",
]
