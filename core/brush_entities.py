"""Pure-core FGD Multi-Solid Brush-Entity domain model, group ops, and physics hygiene (Etappe 3C.1).

Allows grouping ``1..N`` :class:`ConvexBrush` solids under a single :class:`BrushEntityRecord`
so VMF export writes ONE Source ``entity { "classname" "..." solid { ... } solid { ... } }``
block (zero edict waste) with full FGD keyvalues, optional hinge/pivot ``origin_hu``, and
comma-/``\\x1b``-sanitized Entity I/O connections shared across procedural and VMF workflows.

Pure Python + stdlib only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

from .convex_brush import ConvexBrush, upsert_convex_brush
from .convex_brush_uv import (
    BrushPhysicsClass,
    TOOL_AREAPORTAL,
    TOOL_HINT,
    TOOL_OCCLUDER,
    TOOL_TRIGGER,
    material_basename,
    normalize_brush_material,
)

if TYPE_CHECKING:
    from .scene.interfaces import SceneObject

_UNSAFE_VMF_CHARS = frozenset('"\r\n{}')
_UNSET: Any = object()

DEFAULT_TIE_BRUSH_CLASSNAME: str = "func_detail"

# Brush-entity classes that carry an explicit pivot/origin (auto-initialized from compound AABB center).
ORIGIN_PIVOT_BRUSH_CLASSES: frozenset[str] = frozenset(
    (
        "func_door_rotating",
        "func_rotating",
        "func_brush",
        "func_physbox",
        "func_movelinear",
        "func_button",
        "func_breakable",
        "func_tracktrain",
    )
)

# SolidClasses that are strictly non-solid to vehicles & infantry in playtest / tactics probes.
NONSOLID_BRUSH_ENTITY_CLASSES: frozenset[str] = frozenset(
    (
        "func_precipitation",
        "func_viscluster",
        "func_areaportal",
        "func_areaportalwindow",
        "func_illusionary",
        "emp_cap_point",
        "emp_comm_restrict",
        "emp_eng_restrict",
        "emp_mine_restrict",
        "emp_infantry_restrict",
        "emp_no_build",
    )
)

# Volume SolidClasses with an optional 1-click recommended tool-texture helper.
VOLUME_CLASS_TOOL_MATERIALS: dict[str, str] = {
    "func_areaportal": TOOL_AREAPORTAL,
    "func_areaportalwindow": TOOL_AREAPORTAL,
    "func_viscluster": TOOL_TRIGGER,
    "func_precipitation": TOOL_TRIGGER,
    "func_occluder": TOOL_OCCLUDER,
    "emp_cap_point": TOOL_TRIGGER,
    "emp_comm_restrict": TOOL_TRIGGER,
    "emp_eng_restrict": TOOL_TRIGGER,
    "emp_mine_restrict": TOOL_TRIGGER,
    "emp_infantry_restrict": TOOL_TRIGGER,
    "emp_no_build": TOOL_TRIGGER,
}


class BrushEntityError(ValueError):
    """Structured domain validation error for brush-entity operations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


def recommended_tool_material_for_brush_class(classname: str) -> str | None:
    """Return the Source tool texture recommended for pure volume brush entities, or ``None``."""
    low = str(classname or "").strip().lower()
    if low.startswith("trigger_"):
        return TOOL_TRIGGER
    return VOLUME_CLASS_TOOL_MATERIALS.get(low)


def class_uses_pivot_origin(classname: str) -> bool:
    """Return True if *classname* conventionally carries an explicit pivot/origin in Hammer."""
    return str(classname or "").strip().lower() in ORIGIN_PIVOT_BRUSH_CLASSES


def brush_has_hint_face(brush: ConvexBrush) -> bool:
    """Return True if any face of *brush* uses ``tools/toolshint``."""
    return any(material_basename(f.material) == "toolshint" for f in brush.faces)


def validate_brush_entity_classname(classname: str) -> str:
    """Validate and normalize a non-worldspawn Source SolidClass name."""
    raw = str(classname or "").strip()
    if not raw:
        raise BrushEntityError("INVALID_CLASSNAME", "Brush entity classname must be non-empty.")
    if any(ch in _UNSAFE_VMF_CHARS for ch in raw) or any(ch.isspace() for ch in raw):
        raise BrushEntityError(
            "INVALID_CLASSNAME",
            f"Brush entity classname {raw!r} contains forbidden whitespace or VMF delimiters.",
        )
    low = raw.lower()
    if low == "worldspawn":
        raise BrushEntityError(
            "INVALID_CLASSNAME",
            "Use move_brushes_to_world (Ctrl+Shift+W) to move brushes back to worldspawn.",
        )
    return low


def sanitize_brush_entity_properties(
    raw: Mapping[str, Any] | Iterable[tuple[str, Any]] | None,
) -> tuple[tuple[str, str], ...]:
    """Validate and canonically sort Source FGD keyvalues (case-insensitive dedupe)."""
    if raw is None:
        return ()
    items = raw.items() if isinstance(raw, Mapping) else raw
    merged: dict[str, str] = {}
    low_to_key: dict[str, str] = {}
    for k_raw, v_raw in items:
        ks = str(k_raw or "").strip()
        if not ks:
            continue
        kl = ks.lower()
        if kl in ("classname", "id", "hammerid", "origin"):
            continue
        vs = str(v_raw if v_raw is not None else "")
        if any(ch in _UNSAFE_VMF_CHARS for ch in ks) or any(ch in _UNSAFE_VMF_CHARS for ch in vs):
            raise BrushEntityError(
                "UNSAFE_KV_CHARS",
                f"Property {ks!r} contains forbidden VMF characters (quotes, braces, or newlines).",
            )
        prev = low_to_key.get(kl)
        if prev is not None and prev != ks:
            del merged[prev]
        merged[ks] = vs
        low_to_key[kl] = ks
    return tuple(sorted(merged.items(), key=lambda kv: kv[0].lower()))


def sanitize_brush_entity_connections(
    raw: Iterable[Any] | None,
) -> tuple[tuple[str, str], ...]:
    """Validate and canonically format Entity I/O outputs with strict comma/``\\x1b`` sanitizing."""
    if raw is None:
        return ()
    from .scene.vmf_io_types import (
        EntityOutputEntry,
        parse_connection_spec,
        validate_io_field_value,
    )

    out: list[tuple[str, str]] = []
    for item in raw:
        if isinstance(item, EntityOutputEntry):
            out.append(item.as_pair())
            continue
        if isinstance(item, Mapping):
            try:
                entry = EntityOutputEntry(
                    output=str(item.get("output") or ""),
                    target=str(item.get("target") or ""),
                    input_name=str(item.get("input_name") or item.get("input") or ""),
                    params=str(item.get("params") or ""),
                    delay=float(item.get("delay", 0.0)),
                    times=int(item.get("times", -1)),
                )
            except (TypeError, ValueError) as exc:
                raise BrushEntityError("INVALID_IO_CONNECTION", str(exc)) from exc
            out.append(entry.as_pair())
            continue
        if isinstance(item, (list, tuple)) and len(item) == 2:
            out_name, spec = str(item[0] or "").strip(), str(item[1] or "")
            # Reject embedded ESC/extra comma shifts by parsing & re-validating strictly.
            try:
                validate_io_field_value("output", out_name)
            except ValueError as exc:
                raise BrushEntityError("INVALID_IO_CONNECTION", str(exc)) from exc
            sep = "\x1b" if "\x1b" in spec else ","
            parts = spec.split(sep)
            if len(parts) > 5:
                raise BrushEntityError(
                    "INVALID_IO_CONNECTION",
                    f"Connection spec {spec!r} has {len(parts)} delimiter-separated fields (possible stray ',' or ESC).",
                )
            parsed = parse_connection_spec(out_name, spec)
            if parsed is None:
                raise BrushEntityError(
                    "INVALID_IO_CONNECTION",
                    f"Invalid Entity I/O connection ({out_name!r}, {spec!r}).",
                )
            out.append(parsed.as_pair())
            continue
        raise BrushEntityError(
            "INVALID_IO_CONNECTION",
            f"Unsupported Entity I/O entry format: {item!r}",
        )
    return tuple(out)


def _normalize_origin_hu(
    raw: Sequence[float] | None,
) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise BrushEntityError("INVALID_ORIGIN", f"origin_hu must be a 3-element [x, y, z] vector, got {raw!r}.")
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in vals):
        raise BrushEntityError("INVALID_ORIGIN", f"origin_hu contains non-finite values: {raw!r}.")
    return (round(vals[0], 4), round(vals[1], 4), round(vals[2], 4))


@dataclass(frozen=True)
class BrushEntityRecord:
    """One FGD multi-solid brush entity grouping ``1..N`` :class:`ConvexBrush` solids."""

    brush_entity_id: str
    classname: str = DEFAULT_TIE_BRUSH_CLASSNAME
    properties: tuple[tuple[str, str], ...] = ()
    origin_hu: tuple[float, float, float] | None = None
    connections: tuple[tuple[str, str], ...] = ()
    source_base_entity_id: int | None = None

    def __post_init__(self) -> None:
        eid = str(self.brush_entity_id or "").strip()
        if not eid:
            raise BrushEntityError("INVALID_ID", "BrushEntityRecord requires a non-empty brush_entity_id.")
        cname = validate_brush_entity_classname(self.classname)
        props = sanitize_brush_entity_properties(self.properties)
        orig = _normalize_origin_hu(self.origin_hu)
        conns = sanitize_brush_entity_connections(self.connections)
        src_eid = int(self.source_base_entity_id) if self.source_base_entity_id is not None else None
        object.__setattr__(self, "brush_entity_id", eid)
        object.__setattr__(self, "classname", cname)
        object.__setattr__(self, "properties", props)
        object.__setattr__(self, "origin_hu", orig)
        object.__setattr__(self, "connections", conns)
        object.__setattr__(self, "source_base_entity_id", src_eid)

    def properties_dict(self) -> dict[str, str]:
        return dict(self.properties)

    def get_property(self, key: str, default: str = "") -> str:
        kl = str(key or "").strip().lower()
        for k, v in self.properties:
            if k.lower() == kl:
                return v
        return default

    @property
    def targetname(self) -> str:
        return self.get_property("targetname", "").strip()

    def with_properties(
        self,
        updates: Mapping[str, Any] | Iterable[tuple[str, Any]],
        *,
        replace_all: bool = False,
    ) -> "BrushEntityRecord":
        if replace_all:
            return replace(self, properties=sanitize_brush_entity_properties(updates))
        # Merge case-insensitively; explicit None value deletes key.
        items = updates.items() if isinstance(updates, Mapping) else updates
        drop_keys: set[str] = set()
        set_pairs: list[tuple[str, str]] = []
        for k, v in items:
            ks = str(k or "").strip()
            if not ks:
                continue
            if v is None:
                drop_keys.add(ks.lower())
            else:
                set_pairs.append((ks, str(v)))
        kept = [(k, v) for k, v in self.properties if k.lower() not in drop_keys]
        from .scene.overlay_types import merge_kv_case_insensitive

        merged = merge_kv_case_insensitive(kept, set_pairs)
        return replace(self, properties=sanitize_brush_entity_properties(merged))

    def with_origin(self, origin_hu: Sequence[float] | None) -> "BrushEntityRecord":
        return replace(self, origin_hu=_normalize_origin_hu(origin_hu))

    def with_connections(self, connections: Iterable[Any]) -> "BrushEntityRecord":
        return replace(self, connections=sanitize_brush_entity_connections(connections))

    def translated(self, dx: float, dy: float, dz: float) -> "BrushEntityRecord":
        if self.origin_hu is None:
            return self
        return replace(
            self,
            origin_hu=(
                round(self.origin_hu[0] + float(dx), 4),
                round(self.origin_hu[1] + float(dy), 4),
                round(self.origin_hu[2] + float(dz), 4),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.brush_entity_id,
            "classname": self.classname,
        }
        if self.properties:
            out["properties"] = dict(self.properties)
        if self.origin_hu is not None:
            out["origin_hu"] = [
                round(float(self.origin_hu[0]), 4),
                round(float(self.origin_hu[1]), 4),
                round(float(self.origin_hu[2]), 4),
            ]
        if self.connections:
            out["connections"] = [[o, s] for o, s in self.connections]
        if self.source_base_entity_id is not None:
            out["source_base_entity_id"] = int(self.source_base_entity_id)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BrushEntityRecord":
        if not isinstance(data, Mapping):
            raise ValueError("BrushEntityRecord JSON entry must be an object.")
        eid = str(data.get("id") or data.get("brush_entity_id") or "").strip()
        cname = str(data.get("classname") or DEFAULT_TIE_BRUSH_CLASSNAME).strip()
        raw_props = data.get("properties") if data.get("properties") is not None else data.get("keyvalues")
        props = sanitize_brush_entity_properties(raw_props)
        raw_orig = data.get("origin_hu") if "origin_hu" in data else data.get("origin")
        orig = _normalize_origin_hu(raw_orig) if raw_orig is not None else None
        raw_conns = data.get("connections")
        conns = sanitize_brush_entity_connections(raw_conns) if raw_conns is not None else ()
        raw_src = data.get("source_base_entity_id")
        src_eid = int(raw_src) if raw_src is not None else None
        return cls(
            brush_entity_id=eid,
            classname=cname,
            properties=props,
            origin_hu=orig,
            connections=conns,
            source_base_entity_id=src_eid,
        )


def brush_entities_map(
    brush_entities: Sequence[BrushEntityRecord] | Mapping[str, BrushEntityRecord] | None,
) -> dict[str, BrushEntityRecord]:
    if not brush_entities:
        return {}
    if isinstance(brush_entities, Mapping):
        return {str(k): v for k, v in brush_entities.items() if isinstance(v, BrushEntityRecord)}
    return {e.brush_entity_id: e for e in brush_entities}


def effective_brush_physics_class(
    brush: ConvexBrush,
    brush_entities: Sequence[BrushEntityRecord] | Mapping[str, BrushEntityRecord] | None = None,
) -> BrushPhysicsClass:
    """Classify runtime collision for *brush* honoring owning :class:`BrushEntityRecord` semantics.

    Triggers, weather, visclusters, areaportals, illusionary brushes, Empires restriction/cap
    volumes, and ``func_brush`` with ``Solidity == "1"`` (*Never Solid*) strictly classify as
    ``"nonsolid"`` so neither vehicles nor infantry ever snag on them.
    """
    eid = str(getattr(brush, "brush_entity_id", "") or "").strip()
    if eid and brush_entities:
        rec = (
            brush_entities.get(eid)
            if isinstance(brush_entities, Mapping)
            else next((e for e in brush_entities if e.brush_entity_id == eid), None)
        )
        if rec is not None:
            cl = rec.classname.lower()
            if cl.startswith("trigger_") or cl in NONSOLID_BRUSH_ENTITY_CLASSES:
                return "nonsolid"
            if cl == "func_brush":
                sol = rec.get_property("Solidity", "").strip()
                if sol == "1":
                    return "nonsolid"
    return brush.physics_class


def compound_brushes_aabb(
    brushes: Sequence[ConvexBrush],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    if not brushes:
        return None
    min_x = min(b.bounds_min[0] for b in brushes)
    min_y = min(b.bounds_min[1] for b in brushes)
    min_z = min(b.bounds_min[2] for b in brushes)
    max_x = max(b.bounds_max[0] for b in brushes)
    max_y = max(b.bounds_max[1] for b in brushes)
    max_z = max(b.bounds_max[2] for b in brushes)
    return (float(min_x), float(min_y), float(min_z)), (float(max_x), float(max_y), float(max_z))


def compound_brushes_center(brushes: Sequence[ConvexBrush]) -> tuple[float, float, float]:
    bb = compound_brushes_aabb(brushes)
    if bb is None:
        return (0.0, 0.0, 0.0)
    bmin, bmax = bb
    return (
        round(0.5 * (bmin[0] + bmax[0]), 4),
        round(0.5 * (bmin[1] + bmax[1]), 4),
        round(0.5 * (bmin[2] + bmax[2]), 4),
    )


def member_brushes_for_entity(
    brushes: Sequence[ConvexBrush],
    brush_entity_id: str,
) -> tuple[ConvexBrush, ...]:
    eid = str(brush_entity_id or "").strip()
    if not eid:
        return ()
    return tuple(b for b in brushes if b.brush_entity_id == eid)


def next_brush_entity_id(existing: Sequence[BrushEntityRecord]) -> str:
    used = {e.brush_entity_id for e in existing}
    idx = 1
    while f"bentity_{idx:03d}" in used:
        idx += 1
    return f"bentity_{idx:03d}"


def upsert_brush_entity(
    existing: Sequence[BrushEntityRecord],
    record: BrushEntityRecord,
) -> tuple[BrushEntityRecord, ...]:
    kept = [e for e in existing if e.brush_entity_id != record.brush_entity_id]
    kept.append(record)
    kept.sort(key=lambda e: e.brush_entity_id)
    return tuple(kept)


def prune_orphaned_brush_entities(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
) -> tuple[BrushEntityRecord, ...]:
    """Remove any :class:`BrushEntityRecord` that no longer owns at least one :class:`ConvexBrush`."""
    if not brush_entities:
        return ()
    active_ids = {b.brush_entity_id for b in brushes if b.brush_entity_id}
    kept = tuple(e for e in brush_entities if e.brush_entity_id in active_ids)
    return kept if len(kept) != len(brush_entities) else tuple(brush_entities)


def tie_brushes_to_entity(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    brush_ids: Sequence[str],
    *,
    classname: str = DEFAULT_TIE_BRUSH_CLASSNAME,
    properties: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
    origin_hu: Sequence[float] | None = None,
    connections: Iterable[Any] | None = None,
    target_entity_id: str | None = None,
    apply_tool_material: bool = False,
    explicit_classname: bool = False,
) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...], BrushEntityRecord]:
    """Bind ``1..N`` brushes to a new or co-selected multi-solid :class:`BrushEntityRecord` (``Ctrl+T``)."""
    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    for raw_id in brush_ids:
        bid = str(raw_id or "").strip()
        if bid and bid not in seen_ids:
            seen_ids.add(bid)
            ordered_ids.append(bid)
    if not ordered_ids:
        raise BrushEntityError("EMPTY_SELECTION", "Select at least one ConvexBrush to tie to an entity.")

    by_id = {b.brush_id: b for b in brushes}
    selected: list[ConvexBrush] = []
    for bid in ordered_ids:
        br = by_id.get(bid)
        if br is None:
            raise BrushEntityError("BRUSH_NOT_FOUND", f"ConvexBrush {bid!r} not found.")
        selected.append(br)

    # Hard VBSP Hygiene Guard: hint brushes MUST remain in worldspawn.
    hint_ids = [b.brush_id for b in selected if brush_has_hint_face(b)]
    if hint_ids:
        raise BrushEntityError(
            "HINT_MUST_BE_WORLDSPAWN",
            f"Brush(es) {', '.join(hint_ids)} contain tools/toolshint and must remain in worldspawn "
            "(vbsp.exe ignores hint faces inside func_detail or brush entities).",
        )

    ent_map = brush_entities_map(brush_entities)
    reuse_rec: BrushEntityRecord | None = None
    if target_entity_id:
        tid = str(target_entity_id).strip()
        reuse_rec = ent_map.get(tid)
        if reuse_rec is None:
            raise BrushEntityError("BRUSH_ENTITY_NOT_FOUND", f"BrushEntityRecord {tid!r} not found.")
    elif not explicit_classname and properties is None and connections is None and origin_hu is None:
        # Hammer ergonomics: if selecting loose brushes together with ONE existing brush entity, add them to it.
        co_eids = sorted({b.brush_entity_id for b in selected if b.brush_entity_id and b.brush_entity_id in ent_map})
        has_ungrouped = any(not b.brush_entity_id for b in selected)
        if len(co_eids) == 1 and has_ungrouped:
            reuse_rec = ent_map[co_eids[0]]

    if reuse_rec is not None:
        eff_classname = validate_brush_entity_classname(classname) if explicit_classname else reuse_rec.classname
        eid = reuse_rec.brush_entity_id
        member_pool = list(selected) + [
            b for b in brushes if b.brush_entity_id == eid and b.brush_id not in seen_ids
        ]
        eff_origin = (
            _normalize_origin_hu(origin_hu)
            if origin_hu is not None
            else (
                reuse_rec.origin_hu
                if reuse_rec.origin_hu is not None
                else (compound_brushes_center(member_pool) if class_uses_pivot_origin(eff_classname) else None)
            )
        )
        updated_rec = replace(reuse_rec, classname=eff_classname, origin_hu=eff_origin)
        if properties is not None:
            updated_rec = updated_rec.with_properties(properties)
        if connections is not None:
            updated_rec = updated_rec.with_connections(connections)
        record = updated_rec
    else:
        eff_classname = validate_brush_entity_classname(classname)
        eid = next_brush_entity_id(brush_entities)
        eff_origin = (
            _normalize_origin_hu(origin_hu)
            if origin_hu is not None
            else (compound_brushes_center(selected) if class_uses_pivot_origin(eff_classname) else None)
        )
        record = BrushEntityRecord(
            brush_entity_id=eid,
            classname=eff_classname,
            properties=sanitize_brush_entity_properties(properties),
            origin_hu=eff_origin,
            connections=sanitize_brush_entity_connections(connections),
        )

    rec_tool_mat = recommended_tool_material_for_brush_class(record.classname) if apply_tool_material else None
    cur_brushes = tuple(brushes)
    for br in selected:
        updated = replace(br, target_class="func_detail", brush_entity_id=record.brush_entity_id)
        if rec_tool_mat is not None:
            updated = updated.with_all_materials(rec_tool_mat)
        cur_brushes = upsert_convex_brush(cur_brushes, updated)

    cur_entities = upsert_brush_entity(brush_entities, record)
    cur_entities = prune_orphaned_brush_entities(cur_brushes, cur_entities)
    return cur_brushes, cur_entities, record


def move_brushes_to_world(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    *,
    brush_ids: Sequence[str] = (),
    brush_entity_id: str | None = None,
) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...], tuple[str, ...]]:
    """Detach selected brushes (or an entire brush entity) back to ``worldspawn`` (``Ctrl+Shift+W``)."""
    target_ids: set[str] = {str(b).strip() for b in brush_ids if str(b).strip()}
    if brush_entity_id:
        eid = str(brush_entity_id).strip()
        for b in brushes:
            if b.brush_entity_id == eid:
                target_ids.add(b.brush_id)
    if not target_ids:
        raise BrushEntityError("EMPTY_SELECTION", "Select at least one brush or brush entity to move to world.")

    cur_brushes = tuple(brushes)
    detached: list[str] = []
    by_id = {b.brush_id: b for b in cur_brushes}
    for bid in sorted(target_ids):
        br = by_id.get(bid)
        if br is None:
            raise BrushEntityError("BRUSH_NOT_FOUND", f"ConvexBrush {bid!r} not found.")
        if br.brush_entity_id or br.target_class != "worldspawn":
            cur_brushes = upsert_convex_brush(
                cur_brushes,
                replace(br, target_class="worldspawn", brush_entity_id=""),
            )
            detached.append(bid)
    cur_entities = prune_orphaned_brush_entities(cur_brushes, brush_entities)
    return cur_brushes, cur_entities, tuple(detached)


def update_brush_entity(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    brush_entity_id: str,
    *,
    classname: str | None = None,
    properties: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
    replace_properties: bool = False,
    origin_hu: Any = _UNSET,
    connections: Iterable[Any] | None = None,
    add_brush_ids: Sequence[str] = (),
    remove_brush_ids: Sequence[str] = (),
    apply_tool_material: bool = False,
) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...], BrushEntityRecord | None]:
    """Modify an existing :class:`BrushEntityRecord` (class, FGD KVs, pivot, I/O, or membership)."""
    eid = str(brush_entity_id or "").strip()
    ent_map = brush_entities_map(brush_entities)
    existing = ent_map.get(eid)
    if existing is None:
        raise BrushEntityError("BRUSH_ENTITY_NOT_FOUND", f"BrushEntityRecord {eid!r} not found.")

    cur_brushes = tuple(brushes)
    by_id = {b.brush_id: b for b in cur_brushes}

    add_set = [str(bid).strip() for bid in add_brush_ids if str(bid).strip()]
    for bid in add_set:
        br = by_id.get(bid)
        if br is None:
            raise BrushEntityError("BRUSH_NOT_FOUND", f"ConvexBrush {bid!r} not found.")
        if brush_has_hint_face(br):
            raise BrushEntityError(
                "HINT_MUST_BE_WORLDSPAWN",
                f"Brush {bid} contains tools/toolshint and cannot be added to a brush entity.",
            )
        cur_brushes = upsert_convex_brush(
            cur_brushes, replace(br, target_class="func_detail", brush_entity_id=eid)
        )
        by_id[bid] = next(b for b in cur_brushes if b.brush_id == bid)

    for raw_rm in remove_brush_ids:
        bid = str(raw_rm).strip()
        if not bid:
            continue
        br = by_id.get(bid)
        if br is None:
            raise BrushEntityError("BRUSH_NOT_FOUND", f"ConvexBrush {bid!r} not found.")
        if br.brush_entity_id == eid:
            cur_brushes = upsert_convex_brush(
                cur_brushes, replace(br, target_class="worldspawn", brush_entity_id="")
            )

    members = member_brushes_for_entity(cur_brushes, eid)
    if not members:
        return cur_brushes, prune_orphaned_brush_entities(cur_brushes, brush_entities), None

    next_cls = validate_brush_entity_classname(classname) if classname is not None else existing.classname
    if origin_hu is _UNSET:
        next_orig = (
            existing.origin_hu
            if existing.origin_hu is not None
            else (compound_brushes_center(members) if class_uses_pivot_origin(next_cls) else None)
        )
    else:
        next_orig = _normalize_origin_hu(origin_hu)

    updated = replace(existing, classname=next_cls, origin_hu=next_orig)
    if properties is not None:
        updated = updated.with_properties(properties, replace_all=replace_properties)
    if connections is not None:
        updated = updated.with_connections(connections)

    if apply_tool_material:
        rec_mat = recommended_tool_material_for_brush_class(updated.classname)
        if rec_mat is not None:
            for br in members:
                cur_brushes = upsert_convex_brush(cur_brushes, br.with_all_materials(rec_mat))

    cur_entities = upsert_brush_entity(brush_entities, updated)
    cur_entities = prune_orphaned_brush_entities(cur_brushes, cur_entities)
    final_rec = next((e for e in cur_entities if e.brush_entity_id == eid), None)
    return cur_brushes, cur_entities, final_rec


def translate_brush_entities_for_moved_brushes(
    moved_brush_ids: Iterable[str],
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    dx: float,
    dy: float,
    dz: float,
) -> tuple[BrushEntityRecord, ...]:
    """Translate ``origin_hu`` on any entity whose entire member set moved by ``(dx, dy, dz)``."""
    if not brush_entities or (abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(dz) < 1e-9):
        return tuple(brush_entities)
    moved_set = {str(bid) for bid in moved_brush_ids}
    if not moved_set:
        return tuple(brush_entities)
    members_by_eid: dict[str, set[str]] = {}
    for b in brushes:
        if b.brush_entity_id:
            members_by_eid.setdefault(b.brush_entity_id, set()).add(b.brush_id)
    changed = False
    out: list[BrushEntityRecord] = []
    for rec in brush_entities:
        mset = members_by_eid.get(rec.brush_entity_id)
        if rec.origin_hu is not None and mset and mset <= moved_set:
            out.append(rec.translated(dx, dy, dz))
            changed = True
        else:
            out.append(rec)
    return tuple(out) if changed else tuple(brush_entities)


def brush_entity_to_virtual_scene_object(
    record: BrushEntityRecord,
    member_brushes: Sequence[ConvexBrush],
) -> "SceneObject":
    """Project a :class:`BrushEntityRecord` into a virtual :class:`SceneObject` for FGD/I/O UI."""
    from .scene.interfaces import SceneObject

    bb = compound_brushes_aabb(member_brushes)
    if record.origin_hu is not None:
        origin = record.origin_hu
    elif bb is not None:
        origin = (
            0.5 * (bb[0][0] + bb[1][0]),
            0.5 * (bb[0][1] + bb[1][1]),
            0.5 * (bb[0][2] + bb[1][2]),
        )
    else:
        origin = (0.0, 0.0, 0.0)
    bmin = (
        (bb[0][0] - origin[0], bb[0][1] - origin[1], bb[0][2] - origin[2])
        if bb is not None
        else (-32.0, -32.0, -32.0)
    )
    bmax = (
        (bb[1][0] - origin[0], bb[1][1] - origin[1], bb[1][2] - origin[2])
        if bb is not None
        else (32.0, 32.0, 32.0)
    )
    tname = record.targetname
    label = tname or f"{record.classname} ({len(member_brushes)} solid{'s' if len(member_brushes) != 1 else ''})"
    return SceneObject(
        object_id=record.brush_entity_id,
        kind="trigger" if record.classname.startswith("trigger_") else "brush_entity",
        classname=record.classname,
        origin=origin,
        angles=(0.0, 0.0, 0.0),
        bounds_min=bmin,
        bounds_max=bmax,
        origin_layer="added",
        kv=record.properties,
        connections=record.connections,
        hammer_id=None,
        label=label,
    )


def clone_brush_entities_for_copied_brushes(
    source_brushes: Sequence[ConvexBrush],
    cloned_brushes: Sequence[ConvexBrush],
    source_entities: Sequence[BrushEntityRecord],
    existing_entities: Sequence[BrushEntityRecord],
    *,
    delta_xyz: tuple[float, float, float] | None = None,
    per_brush_deltas: Sequence[tuple[float, float, float]] | None = None,
    mirror_origin_fn: Callable[[tuple[float, float, float]], tuple[float, float, float]] | None = None,
    mirror_props_fn: Callable[[str, tuple[tuple[str, str], ...]], tuple[tuple[str, str], ...]] | None = None,
) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...]]:
    """Clone referenced :class:`BrushEntityRecord`s for copied/mirrored brushes without mutating originals.

    Groups all cloned brushes originating from the same ``src.brush_entity_id`` under ONE fresh
    ``BrushEntityRecord``, translates/mirrors ``origin_hu`` cleanly, and clears any thawed base IDs.
    """
    if len(source_brushes) != len(cloned_brushes):
        raise ValueError("source_brushes and cloned_brushes must have equal length.")
    src_map = brush_entities_map(source_entities)
    pool: list[BrushEntityRecord] = list(existing_entities)
    group_deltas: dict[str, list[tuple[float, float, float]]] = {}
    if per_brush_deltas is not None:
        for src_b, dxyz in zip(source_brushes, per_brush_deltas):
            if src_b.brush_entity_id:
                group_deltas.setdefault(src_b.brush_entity_id, []).append(dxyz)

    old_to_new: dict[str, str] = {}
    new_records: list[BrushEntityRecord] = []
    rebound: list[ConvexBrush] = []
    for src_b, new_b in zip(source_brushes, cloned_brushes):
        old_eid = src_b.brush_entity_id
        if old_eid and old_eid in src_map:
            new_eid = old_to_new.get(old_eid)
            if new_eid is None:
                orig_rec = src_map[old_eid]
                new_eid = next_brush_entity_id(pool)
                new_origin = orig_rec.origin_hu
                if new_origin is not None:
                    if mirror_origin_fn is not None:
                        mo = mirror_origin_fn(new_origin)
                        new_origin = (round(float(mo[0]), 4), round(float(mo[1]), 4), round(float(mo[2]), 4))
                    elif old_eid in group_deltas:
                        ds = group_deltas[old_eid]
                        n = float(len(ds))
                        new_origin = (
                            round(new_origin[0] + sum(d[0] for d in ds) / n, 4),
                            round(new_origin[1] + sum(d[1] for d in ds) / n, 4),
                            round(new_origin[2] + sum(d[2] for d in ds) / n, 4),
                        )
                    elif delta_xyz is not None:
                        new_origin = (
                            round(new_origin[0] + float(delta_xyz[0]), 4),
                            round(new_origin[1] + float(delta_xyz[1]), 4),
                            round(new_origin[2] + float(delta_xyz[2]), 4),
                        )
                new_props = (
                    mirror_props_fn(orig_rec.classname, orig_rec.properties)
                    if mirror_props_fn is not None
                    else orig_rec.properties
                )
                cloned_rec = replace(
                    orig_rec,
                    brush_entity_id=new_eid,
                    origin_hu=new_origin,
                    properties=new_props,
                    source_base_entity_id=None,
                )
                pool.append(cloned_rec)
                new_records.append(cloned_rec)
                old_to_new[old_eid] = new_eid
            rebound.append(replace(new_b, brush_entity_id=new_eid, source_base_solid_id=None))
        else:
            rebound.append(replace(new_b, brush_entity_id="", source_base_solid_id=None))
    return tuple(rebound), tuple(new_records)


def summarize_brush_entity(
    record: BrushEntityRecord,
    brushes: Sequence[ConvexBrush],
) -> dict[str, Any]:
    """Return a compact agent-readable summary dict for one :class:`BrushEntityRecord`."""
    members = member_brushes_for_entity(brushes, record.brush_entity_id)
    bb = compound_brushes_aabb(members)
    return {
        "brush_entity_id": record.brush_entity_id,
        "classname": record.classname,
        "targetname": record.targetname,
        "brush_ids": [b.brush_id for b in members],
        "solid_count": len(members),
        "origin_hu": [round(v, 2) for v in record.origin_hu] if record.origin_hu is not None else None,
        "bounds_min": [round(v, 2) for v in bb[0]] if bb is not None else None,
        "bounds_max": [round(v, 2) for v in bb[1]] if bb is not None else None,
        "properties": dict(record.properties),
        "io_count": len(record.connections),
        "connections": [[o, s] for o, s in record.connections],
        **({"source_base_entity_id": int(record.source_base_entity_id)} if record.source_base_entity_id is not None else {}),
    }


from .brush_entity_fgd_specs import builtin_solid_entity_specs


__all__ = [
    "BrushEntityError",
    "BrushEntityRecord",
    "DEFAULT_TIE_BRUSH_CLASSNAME",
    "NONSOLID_BRUSH_ENTITY_CLASSES",
    "ORIGIN_PIVOT_BRUSH_CLASSES",
    "VOLUME_CLASS_TOOL_MATERIALS",
    "brush_entities_map",
    "brush_entity_to_virtual_scene_object",
    "brush_has_hint_face",
    "builtin_solid_entity_specs",
    "class_uses_pivot_origin",
    "clone_brush_entities_for_copied_brushes",
    "compound_brushes_aabb",
    "compound_brushes_center",
    "effective_brush_physics_class",
    "member_brushes_for_entity",
    "move_brushes_to_world",
    "next_brush_entity_id",
    "prune_orphaned_brush_entities",
    "recommended_tool_material_for_brush_class",
    "sanitize_brush_entity_connections",
    "sanitize_brush_entity_properties",
    "summarize_brush_entity",
    "tie_brushes_to_entity",
    "translate_brush_entities_for_moved_brushes",
    "update_brush_entity",
    "upsert_brush_entity",
    "validate_brush_entity_classname",
]
