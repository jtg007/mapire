"""Pure-core hanging cable / rope catenary & parabola builder (``move_rope`` / ``keyframe_rope``, Etappe 4c.2).

Builds Source-2013-compliant single or multi-wire bundled cables (power lines, cable-car
carry/haul ropes, suspension cables) strictly on top of canonical :class:`AddedEntity`
nodes (zero new scene object types):
- Start node ``move_rope`` -> subsequent nodes ``keyframe_rope`` linked via ``targetname`` & ``NextKey``.
- Clean 40-player Empires multiplayer defaults: ``RopeMaterial`` (``cable/cable.vmt``),
  ``Width`` (``1..8``), ``Subdiv`` (``2..4``), ``TextureScale`` (``"1"``), ``Collide`` (``"0"``).
- Exact invertible ``sag_hu <-> Slack`` parabolic arc-length mathematics so newly built
  ropes hit exact physical midpoint sag AND loaded base-VMF ropes reconstruct accurate 3D sag
  curves from their Source ``Slack`` KV and span distance.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Iterable, Mapping, Sequence

from .convex_brush_commands import ReplaceAddedEntities
from .project_state import ProjectState
from .scene.overlay import AddedEntity, VmfOverlayDocument

DEFAULT_ROPE_MATERIAL: str = "cable/cable.vmt"
CURATED_ROPE_MATERIALS: tuple[str, ...] = (
    "cable/cable.vmt",
    "cable/rope.vmt",
    "cable/chain.vmt",
    "cable/steelcable.vmt",
    "cable/redlaser1.vmt",
)
DEFAULT_ROPE_WIDTH_HU: float = 2.0
MIN_ROPE_WIDTH_HU: float = 0.5
MAX_ROPE_WIDTH_HU: float = 16.0
DEFAULT_ROPE_SUBDIV: int = 3
MIN_ROPE_SUBDIV: int = 1
MAX_ROPE_SUBDIV: int = 8
DEFAULT_ROPE_SAG_HU: float = 32.0
MIN_ROPE_SPAN_HU: float = 1.0
ROPE_CLASSNAMES: frozenset[str] = frozenset(("move_rope", "keyframe_rope"))

_PREFIX_CLEAN_RE = re.compile(r"[^a-zA-Z0-9_]+")


class RopeCatenaryError(ValueError):
    """Structured domain validation error for rope/cable spans."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


def _fmt_num(val: float, decimals: int = 3) -> str:
    v = float(val)
    if abs(v) < 1e-6:
        return "0"
    r = round(v)
    if abs(v - r) <= 1e-5:
        return str(int(r))
    text = f"{v:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _kv_ci(pairs: Iterable[tuple[str, str]] | Mapping[str, str]) -> dict[str, str]:
    items = pairs.items() if isinstance(pairs, Mapping) else pairs
    return {str(k).strip().lower(): str(v) for k, v in items}


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _sanitize_prefix(raw: str) -> str:
    cleaned = _PREFIX_CLEAN_RE.sub("_", str(raw or "").strip()).strip("_").lower()
    if not cleaned:
        return "rope"
    return (f"r_{cleaned}" if cleaned[0].isdigit() else cleaned)[:32]


def _normalize_rope_material(raw: str) -> str:
    cleaned = str(raw or "").strip().replace("\\", "/").lstrip("/")
    if cleaned.lower().startswith("materials/"):
        cleaned = cleaned[10:]
    if not cleaned:
        cleaned = DEFAULT_ROPE_MATERIAL
    if any(ch in cleaned for ch in ('"', "\n", "\r", "{", "}")):
        raise RopeCatenaryError("INVALID_ROPE_MATERIAL", f"RopeMaterial contains forbidden VMF characters: {raw!r}")
    if not cleaned.lower().endswith(".vmt"):
        cleaned = f"{cleaned}.vmt"
    return cleaned.lower()


# ---------------------------------------------------------------------------
# Exact Parabolic Arc-Length Mathematics: sag_hu <-> Source Slack
# ---------------------------------------------------------------------------


def parabolic_arc_length_hu(span_hu: float, sag_hu: float) -> float:
    """Return the exact arc length (HU) of a parabola over chord *span_hu* with midpoint drop *sag_hu*."""
    span = float(span_hu)
    sag = max(0.0, float(sag_hu))
    if span <= 1e-6:
        return 0.0
    if sag <= 1e-9:
        return span
    a = (4.0 * sag) / span
    return 0.5 * span * (math.sqrt(1.0 + a * a) + math.asinh(a) / a)


def slack_from_sag_hu(span_hu: float, sag_hu: float) -> float:
    """Compute Source ``Slack`` extra cable length (HU) required for midpoint drop *sag_hu* over *span_hu*."""
    span = float(span_hu)
    sag = max(0.0, float(sag_hu))
    if span <= 1e-6 or sag <= 1e-9:
        return 0.0
    return max(0.0, parabolic_arc_length_hu(span, sag) - span)


def sag_hu_from_slack(span_hu: float, slack_hu: float) -> float:
    """Invert :func:`slack_from_sag_hu` to recover physical midpoint drop ``sag_hu`` from Source ``Slack``."""
    span = float(span_hu)
    slack = float(slack_hu)
    if span <= 1e-6 or not math.isfinite(slack) or slack <= 1e-9:
        return 0.0
    # Upper bound: an extreme V-fold has extra length sqrt(span^2 + 4*sag^2) - span;
    # parabola arc length is strictly larger than V-fold for the same sag, so V-fold inverse bounds sag cleanly.
    lo = 0.0
    hi = max(1.0, 0.5 * math.sqrt((span + slack) ** 2 - span * span))
    while slack_from_sag_hu(span, hi) < slack:
        hi *= 2.0
        if hi > span * 16.0:
            break
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if slack_from_sag_hu(span, mid) < slack:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_rope_parabola_points(
    start_hu: tuple[float, float, float],
    end_hu: tuple[float, float, float],
    sag_hu: float,
    *,
    samples: int = 16,
) -> tuple[tuple[float, float, float], ...]:
    """Sample ``samples + 1`` points along a hanging cable parabola from *start_hu* to *end_hu*.

    At ``t = 0.5`` (exact center sample when ``samples`` is even), ``z = 0.5*(z0 + z1) - sag_hu``.
    """
    n = max(2, int(samples))
    sag = max(0.0, float(sag_hu))
    x0, y0, z0 = float(start_hu[0]), float(start_hu[1]), float(start_hu[2])
    dx = float(end_hu[0]) - x0
    dy = float(end_hu[1]) - y0
    dz = float(end_hu[2]) - z0
    pts: list[tuple[float, float, float]] = []
    for i in range(n + 1):
        t = i / n
        drop = 4.0 * sag * t * (1.0 - t)
        pts.append((x0 + dx * t, y0 + dy * t, z0 + dz * t - drop))
    return tuple(pts)


def _compute_wire_anchors(
    anchors_hu: tuple[tuple[float, float, float], ...],
    offset: tuple[float, ...],
) -> tuple[tuple[float, float, float], ...]:
    """Offset an anchor polyline by either a 3D ``(dx, dy, dz)`` or 2D ``(lateral_hu, dz_hu)`` offset."""
    if len(offset) == 3:
        dx, dy, dz = float(offset[0]), float(offset[1]), float(offset[2])
        return tuple((round(p[0] + dx, 3), round(p[1] + dy, 3), round(p[2] + dz, 3)) for p in anchors_hu)
    # 2D cross-arm offset: (lateral_hu perpendicular to span tangent in XY, vertical dz_hu)
    lat, dz = float(offset[0]), float(offset[1])
    n = len(anchors_hu)
    out: list[tuple[float, float, float]] = []
    for i, pt in enumerate(anchors_hu):
        if i == 0:
            tx, ty = anchors_hu[1][0] - pt[0], anchors_hu[1][1] - pt[1]
        elif i == n - 1:
            tx, ty = pt[0] - anchors_hu[n - 2][0], pt[1] - anchors_hu[n - 2][1]
        else:
            tx, ty = anchors_hu[i + 1][0] - anchors_hu[i - 1][0], anchors_hu[i + 1][1] - anchors_hu[i - 1][1]
        tlen = math.hypot(tx, ty)
        if tlen < 1e-6:
            nx, ny = 0.0, 1.0
        else:
            nx, ny = -ty / tlen, tx / tlen
        out.append((round(pt[0] + nx * lat, 3), round(pt[1] + ny * lat, 3), round(pt[2] + dz, 3)))
    return tuple(out)


@dataclass(frozen=True)
class RopeSpanSpec:
    """Declarative specification for a single or multi-wire ``move_rope`` / ``keyframe_rope`` chain."""

    anchors_hu: tuple[tuple[float, float, float], ...]
    sag_hu: float | None = DEFAULT_ROPE_SAG_HU
    slack: float | None = None
    width_hu: float = DEFAULT_ROPE_WIDTH_HU
    rope_material: str = DEFAULT_ROPE_MATERIAL
    subdiv: int = DEFAULT_ROPE_SUBDIV
    texture_scale: float = 1.0
    collide: bool = False
    parallel_offsets_hu: tuple[tuple[float, ...], ...] = ()
    prefix: str = "rope"
    dangling: bool = False
    breakable: bool = False

    def normalized(self) -> "RopeSpanSpec":
        if len(self.anchors_hu) < 2:
            raise RopeCatenaryError("TOO_FEW_ANCHORS", "Rope span requires at least 2 anchors_hu.")
        pts: list[tuple[float, float, float]] = []
        for idx, raw_pt in enumerate(self.anchors_hu):
            if not isinstance(raw_pt, (list, tuple)) or len(raw_pt) != 3:
                raise RopeCatenaryError("INVALID_ANCHOR", f"Anchor[{idx}] must be [x, y, z].")
            pt = (float(raw_pt[0]), float(raw_pt[1]), float(raw_pt[2]))
            if not all(math.isfinite(c) for c in pt):
                raise RopeCatenaryError("INVALID_ANCHOR", f"Anchor[{idx}] has non-finite coordinates.")
            if pts and _dist3(pts[-1], pt) < MIN_ROPE_SPAN_HU:
                raise RopeCatenaryError("ZERO_LENGTH_SPAN", f"Anchor[{idx}] is < {MIN_ROPE_SPAN_HU} HU from prior anchor.")
            pts.append((round(pt[0], 3), round(pt[1], 3), round(pt[2], 3)))

        sag = None if self.sag_hu is None else float(self.sag_hu)
        slack = None if self.slack is None else float(self.slack)
        if sag is None and slack is None:
            sag = DEFAULT_ROPE_SAG_HU
        if sag is not None and (not math.isfinite(sag) or sag < 0.0):
            raise RopeCatenaryError("INVALID_SAG", f"sag_hu must be finite and >= 0, got {self.sag_hu!r}.")
        if slack is not None and (not math.isfinite(slack) or slack < 0.0):
            raise RopeCatenaryError("INVALID_SLACK", f"slack must be finite and >= 0, got {self.slack!r}.")

        width = float(self.width_hu)
        if not math.isfinite(width) or width < MIN_ROPE_WIDTH_HU or width > MAX_ROPE_WIDTH_HU:
            raise RopeCatenaryError(
                "INVALID_WIDTH",
                f"width_hu must be in [{MIN_ROPE_WIDTH_HU}, {MAX_ROPE_WIDTH_HU}], got {self.width_hu!r}.",
            )
        subdiv = max(MIN_ROPE_SUBDIV, min(MAX_ROPE_SUBDIV, int(self.subdiv)))
        tex_scale = float(self.texture_scale)
        if not math.isfinite(tex_scale) or tex_scale <= 0.0:
            raise RopeCatenaryError("INVALID_TEXTURE_SCALE", f"texture_scale must be > 0, got {self.texture_scale!r}.")

        offsets: list[tuple[float, ...]] = []
        for idx, raw_off in enumerate(self.parallel_offsets_hu):
            if not isinstance(raw_off, (list, tuple)) or len(raw_off) not in (2, 3):
                raise RopeCatenaryError(
                    "INVALID_PARALLEL_OFFSET",
                    f"parallel_offsets_hu[{idx}] must be [lateral, dz] or [dx, dy, dz].",
                )
            vals = tuple(round(float(v), 3) for v in raw_off)
            if not all(math.isfinite(v) for v in vals):
                raise RopeCatenaryError("INVALID_PARALLEL_OFFSET", f"parallel_offsets_hu[{idx}] has non-finite values.")
            offsets.append(vals)

        return RopeSpanSpec(
            anchors_hu=tuple(pts),
            sag_hu=None if sag is None else round(sag, 3),
            slack=None if slack is None else round(slack, 3),
            width_hu=round(width, 3),
            rope_material=_normalize_rope_material(self.rope_material),
            subdiv=subdiv,
            texture_scale=round(tex_scale, 3),
            collide=bool(self.collide),
            parallel_offsets_hu=tuple(offsets),
            prefix=_sanitize_prefix(self.prefix),
            dangling=bool(self.dangling),
            breakable=bool(self.breakable),
        )


@dataclass(frozen=True)
class RopeBuildResult:
    """Structured result of creating 1..M ``move_rope -> keyframe_rope`` cable chains."""

    prefix: str
    wire_count: int
    entity_ids: tuple[str, ...]
    wire_targetnames: tuple[tuple[str, ...], ...]
    sag_hu_per_segment: tuple[float, ...]
    slack_per_segment: tuple[int, ...]
    added_dynamic_edicts: int
    next_added_entities: tuple[AddedEntity, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix,
            "wire_count": int(self.wire_count),
            "entity_ids": list(self.entity_ids),
            "wire_targetnames": [list(chain) for chain in self.wire_targetnames],
            "sag_hu_per_segment": [round(v, 3) for v in self.sag_hu_per_segment],
            "slack_per_segment": [int(v) for v in self.slack_per_segment],
            "added_dynamic_edicts": int(self.added_dynamic_edicts),
        }


def _next_entity_id(existing: Sequence[AddedEntity], prefix: str = "rope") -> str:
    used = {e.entity_id for e in existing}
    idx = len(existing) + 1
    while f"{prefix}_{idx:04d}" in used:
        idx += 1
    return f"{prefix}_{idx:04d}"


def _allocate_unique_rope_prefix(
    base_prefix: str,
    added_entities: Sequence[AddedEntity],
    extra_targetnames: Iterable[str],
    wire_count: int,
    n_anchors: int,
) -> str:
    used: set[str] = {str(n).strip().lower() for n in extra_targetnames if str(n).strip()}
    for ae in added_entities:
        tn = _kv_ci(ae.keyvalues).get("targetname", "").strip().lower()
        if tn:
            used.add(tn)
    cand, suffix = base_prefix, 1
    while True:
        probe: set[str] = set()
        for w in range(wire_count):
            w_tag = f"{cand}_w{w}" if wire_count > 1 else cand
            for i in range(n_anchors):
                probe.add(f"{w_tag}_{i:02d}")
        if not (probe & used):
            return cand
        suffix += 1
        cand = f"{base_prefix}_{suffix}"


def build_rope_span_collections(
    added_entities: Sequence[AddedEntity],
    spec: RopeSpanSpec,
    *,
    existing_targetnames: Iterable[str] = (),
) -> RopeBuildResult:
    """Create canonical ``move_rope`` + ``keyframe_rope`` chains for *spec*."""
    cfg = spec.normalized()
    offsets = cfg.parallel_offsets_hu if cfg.parallel_offsets_hu else ((0.0, 0.0, 0.0),)
    n_wires = len(offsets)
    n_anchors = len(cfg.anchors_hu)
    prefix = _allocate_unique_rope_prefix(cfg.prefix, added_entities, existing_targetnames, n_wires, n_anchors)

    cur_added = list(added_entities)
    created_ids: list[str] = []
    wire_chains: list[tuple[str, ...]] = []
    seg_sags: list[float] = []
    seg_slacks: list[int] = []

    for w_idx, off in enumerate(offsets):
        wire_pts = _compute_wire_anchors(cfg.anchors_hu, off)
        w_tag = f"{prefix}_w{w_idx}" if n_wires > 1 else prefix
        names = tuple(f"{w_tag}_{i:02d}" for i in range(n_anchors))
        wire_chains.append(names)

        for i, pt in enumerate(wire_pts):
            cname = "move_rope" if i == 0 else "keyframe_rope"
            eid = _next_entity_id(cur_added, prefix="rp")
            next_key = names[i + 1] if i + 1 < n_anchors else ""

            if next_key:
                span = _dist3(pt, wire_pts[i + 1])
                if cfg.slack is not None:
                    slack_f = float(cfg.slack)
                    sag_f = sag_hu_from_slack(span, slack_f)
                else:
                    sag_f = float(cfg.sag_hu if cfg.sag_hu is not None else DEFAULT_ROPE_SAG_HU)
                    slack_f = slack_from_sag_hu(span, sag_f)
                slack_int = int(round(slack_f))
                if w_idx == 0:
                    seg_sags.append(round(sag_f, 3))
                    seg_slacks.append(slack_int)
            else:
                sag_f = 0.0
                slack_int = 0

            kvs: list[tuple[str, str]] = [
                ("targetname", names[i]),
                ("RopeMaterial", cfg.rope_material),
                ("Width", _fmt_num(cfg.width_hu)),
                ("Slack", str(slack_int)),
                ("Subdiv", str(int(cfg.subdiv))),
                ("TextureScale", _fmt_num(cfg.texture_scale)),
                ("Collide", "1" if cfg.collide else "0"),
                ("Type", "0"),
                ("Dangling", "1" if cfg.dangling else "0"),
                ("Breakable", "1" if cfg.breakable else "0"),
                ("MoveSpeed", "64"),
            ]
            if next_key:
                kvs.append(("NextKey", next_key))
                kvs.append(("_mapire_sag_hu", _fmt_num(sag_f, 4)))

            cur_added.append(
                AddedEntity(
                    entity_id=eid,
                    classname=cname,
                    origin=pt,
                    angles=(0.0, 0.0, 0.0),
                    keyvalues=tuple(kvs),
                    kind="entity",
                )
            )
            created_ids.append(eid)

    return RopeBuildResult(
        prefix=prefix,
        wire_count=n_wires,
        entity_ids=tuple(created_ids),
        wire_targetnames=tuple(wire_chains),
        sag_hu_per_segment=tuple(seg_sags),
        slack_per_segment=tuple(seg_slacks),
        added_dynamic_edicts=len(created_ids),
        next_added_entities=tuple(cur_added),
    )


def build_rope_span_for_vmf(
    doc: VmfOverlayDocument,
    spec: RopeSpanSpec,
    *,
    base_objects: Sequence[Any] = (),
) -> tuple[VmfOverlayDocument, RopeBuildResult]:
    """Create a hanging cable bundle on a :class:`VmfOverlayDocument` (1 atomic Undo)."""
    base_names = [_kv_ci(getattr(o, "kv", ())).get("targetname", "") for o in base_objects]
    res = build_rope_span_collections(doc.added_entities, spec, existing_targetnames=base_names)
    return replace(doc, added_entities=res.next_added_entities), res


def build_rope_span_for_procedural(
    state: ProjectState,
    spec: RopeSpanSpec,
) -> tuple[ReplaceAddedEntities, ProjectState, RopeBuildResult]:
    """Create a hanging cable bundle on a procedural :class:`ProjectState` (1 atomic Undo)."""
    res = build_rope_span_collections(state.added_entities, spec)
    cmd = ReplaceAddedEntities(res.next_added_entities)
    return cmd, cmd.apply(state), res


# ---------------------------------------------------------------------------
# Pure-Core 3D Render Data Extractor (works for both new & loaded base-VMF ropes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RopeSpanRenderSpec:
    """Resolved 3D hanging cable curve between two linked ``move_rope``/``keyframe_rope`` nodes."""

    start_entity_id: str
    end_entity_id: str
    start_hu: tuple[float, float, float]
    end_hu: tuple[float, float, float]
    sag_hu: float
    width_hu: float
    rope_material: str
    samples_xyz: tuple[tuple[float, float, float], ...]


def extract_rope_spans_for_render(
    point_entities: Sequence[tuple[str, str, tuple[float, float, float], Mapping[str, str]]],
    *,
    samples_per_span: int = 16,
) -> tuple[RopeSpanRenderSpec, ...]:
    """Resolve all linked ``move_rope`` / ``keyframe_rope`` spans into live 3D sag parabolas."""
    by_name: dict[str, tuple[str, tuple[float, float, float], Mapping[str, str]]] = {}
    rope_nodes: list[tuple[str, tuple[float, float, float], Mapping[str, str]]] = []

    for eid, cname, orig, kvs in point_entities:
        if cname.strip().lower() not in ROPE_CLASSNAMES:
            continue
        p = (float(orig[0]), float(orig[1]), float(orig[2]))
        rope_nodes.append((eid, p, kvs))
        tn = str(kvs.get("targetname", "") or "").strip().lower()
        if tn and tn not in by_name:
            by_name[tn] = (eid, p, kvs)

    spans: list[RopeSpanRenderSpec] = []
    for eid, start_p, kvs in rope_nodes:
        nxt = str(kvs.get("nextkey", "") or "").strip().lower()
        if not nxt or nxt not in by_name:
            continue
        end_eid, end_p, _end_kvs = by_name[nxt]
        span = _dist3(start_p, end_p)
        if span < 0.5:
            continue
        raw_sag = str(kvs.get("_mapire_sag_hu", "") or "").strip()
        sag_val: float | None = None
        if raw_sag:
            try:
                cand = float(raw_sag)
                if math.isfinite(cand) and cand >= 0.0:
                    sag_val = cand
            except ValueError:
                sag_val = None
        if sag_val is None:
            try:
                slack_val = float(str(kvs.get("slack", "25") or "25"))
            except ValueError:
                slack_val = 25.0
            sag_val = sag_hu_from_slack(span, max(0.0, slack_val))
        try:
            width_val = max(0.5, float(str(kvs.get("width", str(DEFAULT_ROPE_WIDTH_HU)) or DEFAULT_ROPE_WIDTH_HU)))
        except ValueError:
            width_val = DEFAULT_ROPE_WIDTH_HU
        mat = str(kvs.get("ropematerial", DEFAULT_ROPE_MATERIAL) or DEFAULT_ROPE_MATERIAL)
        pts = sample_rope_parabola_points(start_p, end_p, sag_val, samples=samples_per_span)
        spans.append(
            RopeSpanRenderSpec(
                start_entity_id=eid,
                end_entity_id=end_eid,
                start_hu=start_p,
                end_hu=end_p,
                sag_hu=sag_val,
                width_hu=width_val,
                rope_material=mat,
                samples_xyz=pts,
            )
        )
    return tuple(spans)


__all__ = [
    "CURATED_ROPE_MATERIALS",
    "DEFAULT_ROPE_MATERIAL",
    "DEFAULT_ROPE_SAG_HU",
    "DEFAULT_ROPE_SUBDIV",
    "DEFAULT_ROPE_WIDTH_HU",
    "MAX_ROPE_SUBDIV",
    "MAX_ROPE_WIDTH_HU",
    "MIN_ROPE_SPAN_HU",
    "MIN_ROPE_SUBDIV",
    "MIN_ROPE_WIDTH_HU",
    "ROPE_CLASSNAMES",
    "RopeBuildResult",
    "RopeCatenaryError",
    "RopeSpanRenderSpec",
    "RopeSpanSpec",
    "build_rope_span_collections",
    "build_rope_span_for_procedural",
    "build_rope_span_for_vmf",
    "extract_rope_spans_for_render",
    "parabolic_arc_length_hu",
    "sag_hu_from_slack",
    "sample_rope_parabola_points",
    "slack_from_sag_hu",
]
