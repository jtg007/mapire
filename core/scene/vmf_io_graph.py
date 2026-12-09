"""Pure-core Entity I/O (Connections / Outputs) graph, non-destructive overrides & broken-target checks (VMF 4c).

Pure Python only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
import math
from typing import TYPE_CHECKING, Any, Literal, Sequence

from .interfaces import SceneObject

if TYPE_CHECKING:
    from .overlay import AddedEntity, VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

EntityIoOverrideOp = Literal["add", "remove", "replace"]
_VALID_IO_OPS = frozenset(("add", "remove", "replace"))
IoOriginState = Literal["base", "added", "replaced", "removed"]

# Source Engine special / built-in targetnames that never correspond to a placed entity's targetname.
SPECIAL_SOURCE_TARGETS = frozenset(
    {
        "!activator",
        "!caller",
        "!self",
        "!player",
        "!pvsplayer",
        "!picker",
        "!speechtarget",
        "worldspawn",
        "player",
    }
)


def _fmt_delay(delay: float) -> str:
    val = round(max(0.0, float(delay)), 4)
    if abs(val) < 1e-6:
        return "0"
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class EntityOutputEntry:
    """One Source Engine Entity I/O output connection."""

    output: str
    target: str
    input_name: str
    params: str = ""
    delay: float = 0.0
    times: int = -1

    def __post_init__(self) -> None:
        out_name = str(self.output or "").strip()
        targ = str(self.target or "").strip()
        inp = str(self.input_name or "").strip()
        if not out_name:
            raise ValueError("EntityOutputEntry.output must be non-empty")
        if not inp:
            raise ValueError("EntityOutputEntry.input_name must be non-empty")
        delay = float(self.delay)
        if not math.isfinite(delay) or delay < 0.0:
            delay = 0.0
        times = int(self.times)
        if times == 0:
            times = -1
        object.__setattr__(self, "output", out_name)
        object.__setattr__(self, "target", targ)
        object.__setattr__(self, "input_name", inp)
        object.__setattr__(self, "params", str(self.params or ""))
        object.__setattr__(self, "delay", round(delay, 4))
        object.__setattr__(self, "times", times)

    def format_spec(self) -> str:
        """Format as standard comma-separated VMF connection value ``target,input,params,delay,times``."""
        return f"{self.target},{self.input_name},{self.params},{_fmt_delay(self.delay)},{int(self.times)}"

    def as_pair(self) -> tuple[str, str]:
        return (self.output, self.format_spec())


def format_connection_spec(
    target: str,
    input_name: str,
    params: str = "",
    delay: float = 0.0,
    times: int = -1,
) -> str:
    """Format a Source Engine I/O connection spec string."""
    return f"{str(target).strip()},{str(input_name).strip()},{str(params or '')},{_fmt_delay(delay)},{int(times)}"


def parse_connection_spec(output_name: str, spec: str) -> EntityOutputEntry | None:
    """Parse a comma- or ESC-separated (``\\x1b``) VMF connection string into an :class:`EntityOutputEntry`."""
    out_clean = str(output_name or "").strip()
    raw = str(spec or "").strip()
    if not out_clean or not raw:
        return None
    sep = "\x1b" if "\x1b" in raw else ","
    parts = [p.strip() for p in raw.split(sep)]
    if len(parts) < 2:
        return None
    target = parts[0]
    input_name = parts[1]
    if not input_name:
        return None
    params = parts[2] if len(parts) >= 3 else ""
    delay = 0.0
    if len(parts) >= 4 and parts[3]:
        try:
            delay = max(0.0, float(parts[3]))
        except ValueError:
            delay = 0.0
    times = -1
    if len(parts) >= 5 and parts[4]:
        try:
            times = int(float(parts[4]))
        except ValueError:
            times = -1
    if times == 0:
        times = -1
    return EntityOutputEntry(
        output=out_clean,
        target=target,
        input_name=input_name,
        params=params,
        delay=delay,
        times=times,
    )


@dataclass(frozen=True)
class EntityIoOverride:
    """Non-destructive sidecar patch modifying outputs on a base-VMF entity by Hammer ID."""

    hammer_id: int
    op: EntityIoOverrideOp
    base_index: int | None = None
    output: str = ""
    target: str = ""
    input_name: str = ""
    params: str = ""
    delay: float = 0.0
    times: int = -1
    entry_id: str = ""

    def __post_init__(self) -> None:
        if self.op not in _VALID_IO_OPS:
            raise ValueError(f"Unsupported entity_io_override op: {self.op!r}")
        hid = int(self.hammer_id)
        object.__setattr__(self, "hammer_id", hid)
        if self.op in ("remove", "replace"):
            if self.base_index is None or int(self.base_index) < 0:
                raise ValueError(f"EntityIoOverride(op={self.op!r}) requires non-negative base_index")
            object.__setattr__(self, "base_index", int(self.base_index))
        else:
            object.__setattr__(self, "base_index", None)
        if self.op in ("add", "replace"):
            if not str(self.output or "").strip() or not str(self.input_name or "").strip():
                raise ValueError(f"EntityIoOverride(op={self.op!r}) requires non-empty output and input_name")
        delay = float(self.delay)
        if not math.isfinite(delay) or delay < 0.0:
            delay = 0.0
        times = int(self.times)
        if times == 0:
            times = -1
        object.__setattr__(self, "output", str(self.output or "").strip())
        object.__setattr__(self, "target", str(self.target or "").strip())
        object.__setattr__(self, "input_name", str(self.input_name or "").strip())
        object.__setattr__(self, "params", str(self.params or ""))
        object.__setattr__(self, "delay", round(delay, 4))
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "entry_id", str(self.entry_id or "").strip())

    def to_entry(self) -> EntityOutputEntry | None:
        if self.op == "remove":
            return None
        return EntityOutputEntry(
            output=self.output,
            target=self.target,
            input_name=self.input_name,
            params=self.params,
            delay=self.delay,
            times=self.times,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "hammer_id": int(self.hammer_id),
            "op": self.op,
        }
        if self.base_index is not None:
            out["base_index"] = int(self.base_index)
        if self.entry_id:
            out["entry_id"] = self.entry_id
        if self.op in ("add", "replace"):
            out["output"] = self.output
            out["target"] = self.target
            out["input_name"] = self.input_name
            if self.params:
                out["params"] = self.params
            if abs(self.delay) > 1e-6:
                out["delay"] = round(float(self.delay), 4)
            if self.times != -1:
                out["times"] = int(self.times)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EntityIoOverride":
        if not isinstance(data, dict):
            raise ValueError("EntityIoOverride entry must be a JSON object")
        op = str(data.get("op") or "").strip()
        if op not in _VALID_IO_OPS:
            raise ValueError(f"Unknown entity_io_override op: {op!r}")
        hid = int(data["hammer_id"])
        raw_idx = data.get("base_index")
        bidx = int(raw_idx) if raw_idx is not None else None
        return cls(
            hammer_id=hid,
            op=op,  # type: ignore[arg-type]
            base_index=bidx,
            output=str(data.get("output") or ""),
            target=str(data.get("target") or ""),
            input_name=str(data.get("input_name") or data.get("input") or ""),
            params=str(data.get("params") or ""),
            delay=float(data.get("delay", 0.0)),
            times=int(data.get("times", -1)),
            entry_id=str(data.get("entry_id") or ""),
        )


def apply_entity_io_overrides(
    base_connections: Sequence[tuple[str, str]],
    overrides: Sequence[EntityIoOverride],
) -> tuple[tuple[str, str], ...]:
    """Deterministically apply ``overrides`` for one base entity to its raw base connections."""
    if not overrides:
        return tuple((str(k), str(v)) for k, v in base_connections)

    removed_indices: set[int] = set()
    replaced_by_idx: dict[int, EntityOutputEntry] = {}
    added_entries: list[EntityOutputEntry] = []

    for ov in overrides:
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

    effective: list[tuple[str, str]] = []
    for idx, (out_name, spec) in enumerate(base_connections):
        if idx in removed_indices:
            continue
        rep = replaced_by_idx.get(idx)
        if rep is not None:
            effective.append(rep.as_pair())
        else:
            effective.append((str(out_name), str(spec)))
    for entry in added_entries:
        effective.append(entry.as_pair())
    return tuple(effective)


@dataclass(frozen=True)
class ResolvedEntityOutput:
    """One inspected entity output row (base, replaced, added, or removed) with resolved targets."""

    source_object_id: str
    source_hammer_id: int | None
    source_classname: str
    source_targetname: str
    source_origin: tuple[float, float, float]
    output: str
    target: str
    input_name: str
    params: str
    delay: float
    times: int
    origin_state: IoOriginState
    base_index: int | None = None
    added_index: int | None = None
    override_entry_id: str = ""
    target_object_ids: tuple[str, ...] = ()
    is_special_target: bool = False
    is_broken: bool = False
    deleted_target_match: bool = False

    def format_spec(self) -> str:
        return format_connection_spec(self.target, self.input_name, self.params, self.delay, self.times)

    def format_summary(self) -> str:
        param_txt = f"({self.params})" if self.params else ""
        delay_txt = f" +{ _fmt_delay(self.delay) }s" if self.delay > 1e-6 else ""
        once_txt = " [once]" if self.times == 1 else (f" [{self.times}x]" if self.times > 1 else "")
        return f"{self.output} → {self.target or '(empty)'}.{self.input_name}{param_txt}{delay_txt}{once_txt}"


@dataclass(frozen=True)
class VmfIoLink:
    """One resolved 3D/2D visual I/O connection arrow from a source entity to a target entity."""

    source_object_id: str
    target_object_id: str
    source_classname: str
    target_classname: str
    source_label: str
    target_label: str
    source_origin: tuple[float, float, float]
    target_origin: tuple[float, float, float]
    output: str
    input_name: str
    params: str = ""
    delay: float = 0.0
    is_override: bool = False
    direction_role: Literal["outgoing", "incoming", "scene"] = "scene"


@dataclass(frozen=True)
class VmfIoGraph:
    """Complete Entity I/O link graph & broken-target diagnostic snapshot for a VMF scene."""

    links: tuple[VmfIoLink, ...]
    broken_outputs: tuple[ResolvedEntityOutput, ...]
    all_targetnames: tuple[str, ...]
    total_output_count: int = 0

    @property
    def broken_count(self) -> int:
        return len(self.broken_outputs)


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
]:
    """Index active targetnames, classnames, and deleted-base targetnames (case-insensitive)."""
    by_tname: dict[str, list[SceneObject]] = {}
    by_cname: dict[str, list[SceneObject]] = {}
    exact_tnames: set[str] = set()

    for obj in backend.objects.active_objects():
        cname_l = obj.classname.strip().lower()
        if cname_l:
            by_cname.setdefault(cname_l, []).append(obj)
        tn = _object_targetname(obj)
        if tn:
            exact_tnames.add(tn)
            by_tname.setdefault(tn.lower(), []).append(obj)

    deleted_tnames: set[str] = set()
    deleted_hids = backend.overlay.deleted_hammer_ids()
    for hid in deleted_hids:
        base_obj = backend.base_object_by_hammer_id(hid)
        if base_obj is not None:
            tn = _object_targetname(base_obj)
            if tn:
                deleted_tnames.add(tn.lower())

    return (
        {k: tuple(v) for k, v in by_tname.items()},
        {k: tuple(v) for k, v in by_cname.items()},
        frozenset(deleted_tnames),
        tuple(sorted(exact_tnames, key=str.lower)),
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
) -> tuple[ResolvedEntityOutput, ...]:
    src_tname = _object_targetname(obj)
    rows: list[ResolvedEntityOutput] = []

    if obj.hammer_id is not None:
        base_obj = backend.base_object_by_hammer_id(obj.hammer_id)
        base_conns = base_obj.connections if base_obj is not None else obj.connections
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


def resolve_entity_connections(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    *,
    include_removed: bool = True,
) -> tuple[ResolvedEntityOutput, ...]:
    """Return resolved outgoing I/O rows (including optional removed base rows) for *object_id*."""
    obj = backend.objects.get(object_id)
    if obj is None:
        return ()
    by_tname, by_cname, deleted_tnames, _all_tn = _build_target_indices(backend)
    return _resolve_outputs_for_object(
        backend,
        obj,
        by_tname,
        by_cname,
        deleted_tnames,
        include_removed=include_removed,
    )


def resolve_incoming_connections(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
) -> tuple[ResolvedEntityOutput, ...]:
    """Return all active outgoing rows across the scene that target *object_id*."""
    target_obj = backend.objects.get(object_id)
    if target_obj is None:
        return ()
    by_tname, by_cname, deleted_tnames, _all_tn = _build_target_indices(backend)
    incoming: list[ResolvedEntityOutput] = []
    for obj in backend.objects.active_objects():
        if not obj.connections:
            continue
        for row in _resolve_outputs_for_object(
            backend, obj, by_tname, by_cname, deleted_tnames, include_removed=False
        ):
            if object_id in row.target_object_ids:
                incoming.append(row)
    return tuple(incoming)


def detect_broken_io_targets(
    backend: "VmfOverlaySceneBackend",
) -> tuple[ResolvedEntityOutput, ...]:
    """Return every active entity output whose targetname matches zero active entities."""
    by_tname, by_cname, deleted_tnames, _all_tn = _build_target_indices(backend)
    broken: list[ResolvedEntityOutput] = []
    for obj in backend.objects.active_objects():
        if not obj.connections:
            continue
        for row in _resolve_outputs_for_object(
            backend, obj, by_tname, by_cname, deleted_tnames, include_removed=False
        ):
            if row.is_broken:
                broken.append(row)
    broken.sort(key=lambda r: (r.source_classname.lower(), r.source_object_id, r.output.lower(), r.target.lower()))
    return tuple(broken)


def build_vmf_io_graph(
    backend: "VmfOverlaySceneBackend",
    *,
    selected_object_ids: Sequence[str] = (),
    scope: Literal["selected", "all", "broken", "off"] = "selected",
    include_incoming: bool = True,
    include_outgoing: bool = True,
) -> VmfIoGraph:
    """Build the 2D/3D I/O link list and global broken-target inventory for *backend*."""
    by_tname, by_cname, deleted_tnames, all_tnames = _build_target_indices(backend)
    active_objs = backend.objects.active_objects()
    obj_by_id = {o.object_id: o for o in active_objs}
    sel_set = frozenset(str(oid) for oid in selected_object_ids if oid in obj_by_id)

    links: list[VmfIoLink] = []
    broken: list[ResolvedEntityOutput] = []
    total_outputs = 0

    for obj in active_objs:
        if not obj.connections:
            continue
        rows = _resolve_outputs_for_object(
            backend, obj, by_tname, by_cname, deleted_tnames, include_removed=False
        )
        total_outputs += len(rows)
        for row in rows:
            if row.is_broken:
                broken.append(row)
            if scope == "off" or scope == "broken":
                continue
            for tid in row.target_object_ids:
                tgt = obj_by_id.get(tid)
                if tgt is None:
                    continue
                if scope == "selected":
                    if not sel_set:
                        continue
                    is_out = include_outgoing and (obj.object_id in sel_set)
                    is_in = include_incoming and (tid in sel_set)
                    if not (is_out or is_in):
                        continue
                    role: Literal["outgoing", "incoming", "scene"] = "outgoing" if is_out else "incoming"
                else:
                    role = "outgoing" if obj.object_id in sel_set else (
                        "incoming" if tid in sel_set else "scene"
                    )
                links.append(
                    VmfIoLink(
                        source_object_id=obj.object_id,
                        target_object_id=tgt.object_id,
                        source_classname=obj.classname,
                        target_classname=tgt.classname,
                        source_label=row.source_targetname or obj.label or obj.classname,
                        target_label=_object_targetname(tgt) or tgt.label or tgt.classname,
                        source_origin=obj.origin,
                        target_origin=tgt.origin,
                        output=row.output,
                        input_name=row.input_name,
                        params=row.params,
                        delay=row.delay,
                        is_override=(row.origin_state != "base"),
                        direction_role=role,
                    )
                )

    broken.sort(key=lambda r: (r.source_classname.lower(), r.source_object_id, r.output.lower(), r.target.lower()))
    return VmfIoGraph(
        links=tuple(links),
        broken_outputs=tuple(broken),
        all_targetnames=all_tnames,
        total_output_count=total_outputs,
    )


# ---------------------------------------------------------------------------
# Pure Non-Destructive Overlay Mutation Helpers (1-Undo Atomic)
# ---------------------------------------------------------------------------


def _next_io_entry_id(doc: "VmfOverlayDocument", hammer_id: int) -> str:
    used = {ov.entry_id for ov in doc.entity_io_overrides if ov.hammer_id == hammer_id and ov.entry_id}
    idx = 1
    while f"io_{hammer_id}_{idx:03d}" in used:
        idx += 1
    return f"io_{hammer_id}_{idx:03d}"


def add_entity_output_to_overlay(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    entry: EntityOutputEntry,
) -> "VmfOverlayDocument | None":
    """Return an updated overlay adding *entry* to *object_id* (base entity or added entity)."""
    obj = backend.objects.get(object_id)
    if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
        return None
    doc = backend.overlay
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
    entry: EntityOutputEntry,
    *,
    base_index: int | None = None,
    override_entry_id: str = "",
    added_index: int | None = None,
) -> "VmfOverlayDocument | None":
    """Return an updated overlay modifying one existing output row on *object_id*."""
    obj = backend.objects.get(object_id)
    if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
        return None
    doc = backend.overlay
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
    obj = backend.objects.get(object_id)
    if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
        return None
    doc = backend.overlay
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
    "EntityIoOverride",
    "EntityIoOverrideOp",
    "EntityOutputEntry",
    "IoOriginState",
    "ResolvedEntityOutput",
    "SPECIAL_SOURCE_TARGETS",
    "VmfIoGraph",
    "VmfIoLink",
    "add_entity_output_to_overlay",
    "apply_entity_io_overrides",
    "build_vmf_io_graph",
    "detect_broken_io_targets",
    "format_connection_spec",
    "parse_connection_spec",
    "remove_entity_output_from_overlay",
    "resolve_entity_connections",
    "resolve_incoming_connections",
    "restore_base_output_in_overlay",
    "update_entity_output_in_overlay",
]
