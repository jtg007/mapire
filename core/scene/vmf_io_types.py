"""Pure-core Entity I/O data types, sanitizers, and override application helpers.

Behavior-neutral structural extraction from ``core/scene/vmf_io_graph.py`` keeping
both modules well below their 1,000-line ratchets with zero Qt, OpenGL, ``srctools``,
``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence

EntityIoOverrideOp = Literal["add", "remove", "replace"]
_VALID_IO_OPS = frozenset(("add", "remove", "replace"))
FORBIDDEN_IO_FIELD_CHARS: tuple[str, ...] = (",", "\x1b")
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


def validate_io_field_value(field_name: str, value: str) -> str:
    """Reject Source SDK 2013 connection delimiters (``,`` and ``\\x1b``) inside I/O fields."""
    text = str(value or "")
    if "," in text:
        raise ValueError(
            f"Entity I/O {field_name} must not contain ',' (Source 2013 connection delimiter)"
        )
    if "\x1b" in text:
        raise ValueError(
            f"Entity I/O {field_name} must not contain ESC (\\x1b, Source connection delimiter)"
        )
    return text


def find_io_entry_validation_error(
    *,
    output: str,
    target: str,
    input_name: str,
    params: str,
) -> str | None:
    """Return a clear user-facing validation error if any I/O field contains ``,`` or ``\\x1b``."""
    for label, raw in (
        ("Output", output),
        ("Target", target),
        ("Input", input_name),
        ("Parameter", params),
    ):
        text = str(raw or "")
        if "," in text:
            return f"{label} cannot contain ',' (comma shifts Source 2013 connections columns)."
        if "\x1b" in text:
            return f"{label} cannot contain ESC (\\x1b, reserved Source I/O field delimiter)."
    return None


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
        out_name = validate_io_field_value("output", str(self.output or "").strip())
        targ = validate_io_field_value("target", str(self.target or "").strip())
        inp = validate_io_field_value("input_name", str(self.input_name or "").strip())
        params_raw = validate_io_field_value("params", str(self.params or ""))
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
        object.__setattr__(self, "params", params_raw)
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
    targ = validate_io_field_value("target", str(target or "").strip())
    inp = validate_io_field_value("input_name", str(input_name or "").strip())
    par = validate_io_field_value("params", str(params or ""))
    return f"{targ},{inp},{par},{_fmt_delay(delay)},{int(times)}"


def parse_connection_spec(output_name: str, spec: str) -> EntityOutputEntry | None:
    """Parse a comma- or ESC-separated (``\\x1b``) VMF connection string into an :class:`EntityOutputEntry`."""
    out_clean = str(output_name or "").strip()
    raw = str(spec or "").strip("\r\n")
    if not out_clean or not raw.strip():
        return None
    sep = "\x1b" if "\x1b" in raw else ","
    raw_parts = raw.split(sep)
    if len(raw_parts) < 2:
        return None
    target = raw_parts[0].strip()
    input_name = raw_parts[1].strip()
    if not input_name:
        return None
    params = raw_parts[2] if len(raw_parts) >= 3 else ""
    delay = 0.0
    if len(raw_parts) >= 4 and raw_parts[3].strip():
        try:
            delay = max(0.0, float(raw_parts[3].strip()))
        except ValueError:
            delay = 0.0
    times = -1
    if len(raw_parts) >= 5 and raw_parts[4].strip():
        try:
            times = int(float(raw_parts[4].strip()))
        except ValueError:
            times = -1
    if times == 0:
        times = -1
    try:
        return EntityOutputEntry(
            output=out_clean,
            target=target,
            input_name=input_name,
            params=params,
            delay=delay,
            times=times,
        )
    except ValueError:
        return None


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
        out_clean = str(self.output or "").strip()
        targ_clean = str(self.target or "").strip()
        inp_clean = str(self.input_name or "").strip()
        params_raw = str(self.params or "")
        if self.op in ("add", "replace"):
            out_clean = validate_io_field_value("output", out_clean)
            targ_clean = validate_io_field_value("target", targ_clean)
            inp_clean = validate_io_field_value("input_name", inp_clean)
            params_raw = validate_io_field_value("params", params_raw)
            if not out_clean or not inp_clean:
                raise ValueError(f"EntityIoOverride(op={self.op!r}) requires non-empty output and input_name")
        delay = float(self.delay)
        if not math.isfinite(delay) or delay < 0.0:
            delay = 0.0
        times = int(self.times)
        if times == 0:
            times = -1
        object.__setattr__(self, "output", out_clean)
        object.__setattr__(self, "target", targ_clean)
        object.__setattr__(self, "input_name", inp_clean)
        object.__setattr__(self, "params", params_raw)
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
        delay_txt = f" +{_fmt_delay(self.delay)}s" if self.delay > 1e-6 else ""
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
    "_fmt_delay",
    "apply_entity_io_overrides",
    "find_io_entry_validation_error",
    "format_connection_spec",
    "parse_connection_spec",
    "validate_io_field_value",
]
