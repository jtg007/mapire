"""Binary-safe `< 1 s` Valve BSP (v19-v21) Lump-0 Entity Hotpatcher (Mapire 3.1 Etappe 4.1).

Replaces ONLY ``Lump 0`` (``LUMP_ENTITIES``) of a compiled Source 2013 ``.bsp`` while
leaving all other 63 lumps — HDR/LDR lightmaps (Lump 8/53), VVIS (Lump 4), physics (Lump 29),
static props (``Lump 35`` with absolute ``sprp`` offsets), and ``Lump 40`` (``pakfile`` ZIP
with custom ``.mprefab``/``.glb`` assets) — 100 % bit-identical.

Guardrail: permits point-entity edits/additions and keyvalue/I/O edits on existing baked
``*model`` brush entities; rejects uncompiled brush entities or modified world/brush solids
with ``BSP_RECOMPILE_REQUIRED_BRUSH_GEOMETRY_CHANGED``.

Zero Qt, OpenGL, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
import re
import struct
import tempfile
import time
from typing import Any, Mapping, Sequence

from core.atomic_io import atomic_write_bytes
from core.convex_brush_uv import cw_3pt_to_outward_plane
from core.scene.vmf_io_types import parse_connection_spec
from core.scene.vmf_math import fmt_vec3, parse_vec3_opt

from .compiler.pakfile import BSP_IDENT, HEADER_LUMPS, HEADER_SIZE, LUMP_ENTITIES, LUMP_PAKFILE
from .overlay_vmf import _reconstruct_solid_face_polygons

LUMP_MODELS, LUMP_BRUSHES = 14, 18
_DMODEL_BYTES, _DBRUSH_BYTES = 48, 12
_ESC_SEP, _AABB_TOL_HU = "\x1b", 4.0

ERR_INVALID_BSP = "INVALID_BSP_FILE"
ERR_UNSAFE_ENTITY_TEXT = "UNSAFE_ENTITY_TEXT"
ERR_ENTITY_NOT_FOUND = "ENTITY_NOT_FOUND"
ERR_BRUSH_GEOMETRY_CHANGED = "BSP_RECOMPILE_REQUIRED_BRUSH_GEOMETRY_CHANGED"

_ENTITY_BLOCK_RE = re.compile(r"\{([^{}]*)\}", re.S)
_KV_LINE_RE = re.compile(r'"([^"]*)"\s+"([^"]*)"')
_FORBIDDEN_CHARS = frozenset('"\r\n\x00{}')
_COMPILE_ONLY_CLASSES = frozenset({
    "func_detail", "func_viscluster", "func_instance", "func_instance_parms",
    "func_occluder", "prop_static", "info_overlay", "env_cubemap",
})
_BRUSH_EXACT_CLASSES = frozenset({
    "worldspawn", "game_zone_player", "momentary_rot_button",
    "emp_capture_zone", "emp_nf_build_zone", "emp_imp_build_zone",
})


class BspEntityPatchError(ValueError):
    """Structured diagnostic raised when a BSP Lump-0 hotpatch cannot safely proceed."""

    def __init__(self, code: str, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = str(code)
        self.message = str(message)
        self.details: dict[str, Any] = dict(details) if details else {}

    def to_dict(self) -> dict[str, Any]:
        return {"ok": False, "error_code": self.code, "error": self.message, "details": self.details}


@dataclass(frozen=True)
class BspLumpPatchResult:
    """Structured telemetry returned by :func:`patch_bsp_entities`."""

    ok: bool; bsp_path: Path; backup_path: Path | None; elapsed_ms: float
    old_lump0_bytes: int; new_lump0_bytes: int; lump0_offset: int; placement_mode: str
    entities_before: int; entities_after: int; modified_entities: int; added_entities: int
    deleted_entities: int; preserved_other_lumps: int; pakfile_bytes: int; pakfile_sha256: str
    dry_run: bool = False
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["bsp_path"] = str(self.bsp_path)
        out["backup_path"] = str(self.backup_path) if self.backup_path else None
        out["elapsed_ms"] = round(float(self.elapsed_ms), 3)
        out["warnings"] = list(self.warnings)
        return out


def read_bsp_raw_lumps(bsp_path: str | Path) -> tuple[int, bytes, list[tuple[int, int, int, int]]]:
    """Read and validate a Source BSP header (v19-v21), returning ``(version, data, lumps)``."""
    path = Path(bsp_path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise BspEntityPatchError(ERR_INVALID_BSP, f"Cannot read BSP {path}: {exc}") from exc
    if len(data) < HEADER_SIZE or data[:4] != BSP_IDENT:
        raise BspEntityPatchError(ERR_INVALID_BSP, f"Not a valid Source VBSP file: {path}")
    (version,) = struct.unpack_from("<i", data, 4)
    if version not in (19, 20, 21):
        raise BspEntityPatchError(ERR_INVALID_BSP, f"Unsupported BSP version {version}: {path}")
    lumps = [struct.unpack_from("<iiii", data, 8 + i * 16) for i in range(HEADER_LUMPS)]
    for idx, (off, length, _v, _f) in enumerate(lumps):
        if off < 0 or length < 0 or off + length > len(data):
            raise BspEntityPatchError(ERR_INVALID_BSP, f"BSP lump {idx} lies outside file bounds: {path}")
    return version, data, lumps


def parse_bsp_entity_lump(raw: bytes) -> list[list[tuple[str, str]]]:
    """Parse Lump-0 bytes into ordered ``[(key, value), ...]`` lists preserving duplicate I/O keys."""
    text = raw.split(b"\x00", 1)[0].decode("utf-8", errors="surrogateescape")
    return [_KV_LINE_RE.findall(block) for block in _ENTITY_BLOCK_RE.findall(text)]


def serialize_bsp_entity_lump(entities: Sequence[Sequence[tuple[str, str]]]) -> bytes:
    """Serialize entity keyvalue lists into a null-terminated Source BSP Lump-0 byte payload."""
    parts: list[str] = []
    for ent in entities:
        lines = ["{"]
        for k, v in ent:
            ks, vs = str(k), str(v)
            if not ks.strip() or any(c in _FORBIDDEN_CHARS for c in ks) or any(c in _FORBIDDEN_CHARS for c in vs):
                raise BspEntityPatchError(ERR_UNSAFE_ENTITY_TEXT, f"Invalid/unsafe BSP entity keyvalue: {ks!r}")
            lines.append(f'"{ks}" "{vs}"')
        lines.append("}")
        parts.append("\n".join(lines))
    return (("\n".join(parts) + "\n") if parts else "").encode("utf-8", errors="surrogateescape") + b"\x00"


def patch_bsp_lump0_bytes(
    bsp_path: str | Path,
    new_lump0: bytes,
    *,
    create_backup: bool = True,
    output_path: str | Path | None = None,
) -> tuple[int, str, Path | None, bytes]:
    """Atomically replace Lump 0 while keeping all 63 other lumps bit-identical."""
    src_path = Path(bsp_path)
    dst_path = Path(output_path) if output_path is not None else src_path
    _version, data, lumps = read_bsp_raw_lumps(src_path)
    payload = new_lump0 if new_lump0.endswith(b"\x00") else (new_lump0 + b"\x00")
    old_off, old_len, old_ver, old_fourcc = lumps[LUMP_ENTITIES]

    following = [off for idx, (off, ln, _, _) in enumerate(lumps) if idx != LUMP_ENTITIES and ln > 0 and off >= old_off]
    next_off = min(following) if following else len(data)
    at_tail = old_len > 0 and old_off >= HEADER_SIZE and (old_off + old_len >= len(data) - 3) and not following

    if at_tail:
        base = data[:old_off]
        lead_pad = (-len(base)) % 4
        new_off = len(base) + lead_pad
        out = bytearray(base) + bytearray(b"\x00" * lead_pad) + payload + b"\x00" * ((-len(payload)) % 4)
        mode = "tail_reuse"
    elif old_off >= HEADER_SIZE and len(payload) <= (next_off - old_off):
        out = bytearray(data)
        out[old_off : old_off + len(payload)] = payload
        clear_end = min(next_off, old_off + max(old_len, len(payload)))
        if old_off + len(payload) < clear_end:
            out[old_off + len(payload) : clear_end] = b"\x00" * (clear_end - (old_off + len(payload)))
        new_off, mode = old_off, "in_place"
    else:
        # Relocate Lump 0 to 4-byte-aligned EOF so Lumps 1..63 (incl. Lump 35 absolute sprp & Lump 40 pakfile)
        # remain at their exact original byte offsets and 100 % bit-identical.
        out = bytearray(data)
        if old_off >= HEADER_SIZE and old_len > 0 and old_off + old_len <= len(out):
            out[old_off : old_off + old_len] = b"\x00" * old_len
        out.extend(b"\x00" * ((-len(out)) % 4))
        new_off = len(out)
        out.extend(payload)
        out.extend(b"\x00" * ((-len(payload)) % 4))
        mode = "relocated_tail"

    struct.pack_into("<iiii", out, 8 + LUMP_ENTITIES * 16, new_off, len(payload), old_ver, old_fourcc)
    final_bytes = bytes(out)
    backup_path: Path | None = None
    if create_backup and dst_path.resolve() == src_path.resolve():
        backup_path = src_path.with_name(src_path.name + ".bak")
        atomic_write_bytes(backup_path, data)
    atomic_write_bytes(dst_path, final_bytes)
    return new_off, mode, backup_path, final_bytes


def _first_kv(pairs: Sequence[tuple[str, str]], key_lower: str) -> str:
    return next((v for k, v in pairs if k.lower() == key_lower), "")


def _upsert_kv(pairs: list[tuple[str, str]], key: str, value: str) -> None:
    kl = key.lower()
    for i, (ek, _) in enumerate(pairs):
        if ek.lower() == kl:
            pairs[i] = (ek, value)
            return
    pairs.append((key, value))


def _is_brush_classname(classname: str) -> bool:
    cl = str(classname or "").strip().lower()
    return bool(cl) and (cl in _BRUSH_EXACT_CLASSES or cl.startswith(("func_", "trigger_")))


def _parse_dmodels(data: bytes, lumps: Sequence[tuple[int, int, int, int]]) -> list[tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]]:
    off, ln, _, _ = lumps[LUMP_MODELS]
    return [(v[:3], v[3:6], v[6:9]) for i in range(ln // _DMODEL_BYTES) for v in (struct.unpack_from("<9f", data, off + i * _DMODEL_BYTES),)]


def _format_bsp_connection(raw_conn: Any) -> tuple[str, str]:
    if isinstance(raw_conn, Mapping):
        spec_in = f"{raw_conn.get('target', '')},{raw_conn.get('input_name') or raw_conn.get('input', '')},{raw_conn.get('params', '')},{float(raw_conn.get('delay', 0.0))},{int(raw_conn.get('times', -1))}"
        entry = parse_connection_spec(str(raw_conn.get("output") or ""), spec_in)
    elif isinstance(raw_conn, (list, tuple)) and len(raw_conn) == 2:
        entry = parse_connection_spec(str(raw_conn[0]), str(raw_conn[1]))
    else:
        entry = None
    if entry is None:
        raise BspEntityPatchError(ERR_UNSAFE_ENTITY_TEXT, f"Invalid connection specification: {raw_conn!r}")
    delay_s = f"{entry.delay:g}" if abs(entry.delay) > 1e-6 else "0"
    return entry.output, _ESC_SEP.join((entry.target, entry.input_name, entry.params, delay_s, str(entry.times)))


_PATCH_DIRECTIVE_KEYS = frozenset({"_set_connections", "_add_connections", "_delete_keys"})


def _apply_override(ent: list[tuple[str, str]], patch: Mapping[str, Any], valid_models: set[int]) -> list[tuple[str, str]]:
    out = list(ent)
    if patch.get("_delete_keys") is not None:
        del_keys = {str(dk).strip().lower() for dk in patch["_delete_keys"]}
        out = [(k, v) for k, v in out if k.lower() not in del_keys]
    if patch.get("_set_connections") is not None:
        out = [(k, v) for k, v in out if _ESC_SEP not in v and not (k.lower().startswith("on") and v.count(",") >= 4)]
        out.extend(_format_bsp_connection(c) for c in patch["_set_connections"])
    if patch.get("_add_connections") is not None:
        out.extend(_format_bsp_connection(c) for c in patch["_add_connections"])
    for k, v in patch.items():
        ks, vs = str(k), str(v)
        if ks in _PATCH_DIRECTIVE_KEYS:
            continue
        if ks.lower() == "model" and vs.startswith("*") and (not vs[1:].isdigit() or int(vs[1:]) not in valid_models):
            raise BspEntityPatchError(ERR_BRUSH_GEOMETRY_CHANGED, f"Brush model {vs!r} is not baked in BSP; vbsp.exe recompile required.", details={"requested_model": vs, "baked_models": sorted(valid_models)})
        _upsert_kv(out, ks, vs)
    return out


def _vmf_solids_clipped_aabb(solids: Sequence[Any]) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    pts: list[tuple[float, float, float]] = []
    for sol in solids:
        planes = []
        for side in getattr(sol, "sides", ()):
            p0, p1, p2 = side.planes
            try:
                planes.append(cw_3pt_to_outward_plane((float(p0.x), float(p0.y), float(p0.z)), (float(p1.x), float(p1.y), float(p1.z)), (float(p2.x), float(p2.y), float(p2.z))))
            except ValueError:
                continue
        for poly in _reconstruct_solid_face_polygons(planes).values():
            pts.extend(poly)
    return (tuple(min(p[i] for p in pts) for i in range(3)), tuple(max(p[i] for p in pts) for i in range(3))) if pts else None  # type: ignore[return-value]


def _aabb_matches(a: tuple[tuple[float, ...], tuple[float, ...]], bmin: tuple[float, ...], bmax: tuple[float, ...], shift: tuple[float, ...]) -> bool:
    return all(abs((bmin[i] + shift[i]) - a[0][i]) <= _AABB_TOL_HU and abs((bmax[i] + shift[i]) - a[1][i]) <= _AABB_TOL_HU for i in range(3))


def _sync_from_vmf(
    old_entities: Sequence[Sequence[tuple[str, str]]], vmf_path: Path, *,
    dmodels: Sequence[tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]],
    bsp_brushes: int, overlay_path: Path | None,
) -> tuple[list[list[tuple[str, str]]], int, int, int]:
    from core.scene.overlay import load_overlay_sidecar
    from .vmf_scene.exporter import export_vmf_with_overlay, parse_vmf_file

    if overlay_path is not None:
        with tempfile.TemporaryDirectory(prefix="mapire_bsp_patch_") as tmpd:
            merged = Path(tmpd) / "merged.vmf"
            export_vmf_with_overlay(vmf_path, load_overlay_sidecar(overlay_path), merged)
            vmf = parse_vmf_file(merged)
    else:
        vmf = parse_vmf_file(vmf_path)

    world_detail = list(vmf.brushes) + [s for e in vmf.entities if str(e.get("classname", "")).strip().lower() == "func_detail" for s in e.solids]
    total_solids = len(world_detail) + sum(len(e.solids) for e in vmf.entities if e.solids and str(e.get("classname", "")).strip().lower() not in _COMPILE_ONLY_CLASSES)
    if bsp_brushes > 0 and total_solids > bsp_brushes:
        raise BspEntityPatchError(ERR_BRUSH_GEOMETRY_CHANGED, f"VMF has {total_solids} solids vs {bsp_brushes} baked BSP brushes; vbsp.exe recompile required.", details={"vmf_solids": total_solids, "bsp_brushes": bsp_brushes})
    if dmodels and world_detail and (waabb := _vmf_solids_clipped_aabb(world_detail)) is not None:
        bmin, bmax, _ = dmodels[0]
        if any(waabb[0][i] < bmin[i] - _AABB_TOL_HU or waabb[1][i] > bmax[i] + _AABB_TOL_HU for i in range(3)):
            raise BspEntityPatchError(ERR_BRUSH_GEOMETRY_CHANGED, "World/func_detail geometry exceeds compiled BSP bounds; vbsp.exe recompile required.")

    baked = [(i, m, _first_kv(e, "classname").lower(), _first_kv(e, "targetname").lower(), list(e)) for i, e in enumerate(old_entities) if (m := _first_kv(e, "model").strip()).startswith("*") and m[1:].isdigit()]
    used: set[int] = set()
    ws = list(old_entities[0]) if old_entities and _first_kv(old_entities[0], "classname").lower() == "worldspawn" else [("classname", "worldspawn")]
    for k, v in vmf.spawn.items():
        if str(k).lower() != "id":
            _upsert_kv(ws, str(k), str(v))

    new_ents: list[list[tuple[str, str]]] = [ws]
    unmatched: list[str] = []
    for ent in vmf.entities:
        cls, cls_l = str(ent.get("classname", "")).strip(), str(ent.get("classname", "")).strip().lower()
        if not cls or cls_l in _COMPILE_ONLY_CLASSES:
            continue
        pairs: list[tuple[str, str]] = [("classname", cls)] + ([("hammerid", str(ent.id))] if ent.id else [])
        pairs.extend((str(k), str(v)) for k, v in ent.items() if str(k).lower() not in ("classname", "id", "hammerid", "model"))
        if bool(ent.solids) or _is_brush_classname(cls_l):
            tn_l, hid = str(ent.get("targetname", "")).strip().lower(), str(ent.id or "")
            aabb = _vmf_solids_clipped_aabb(ent.solids) if ent.solids else None
            claimed = next((b for pred in (lambda x: bool(hid) and x[2] == cls_l and _first_kv(x[4], "hammerid") == hid, lambda x: bool(tn_l) and x[2] == cls_l and x[3] == tn_l, lambda x: x[2] == cls_l) for b in baked if b[0] not in used and pred(b)), None)
            if claimed is None:
                unmatched.append(f"{cls}({ent.get('targetname', '') or ent.id})")
                continue
            used.add(claimed[0])
            mdl, midx = claimed[1], int(claimed[1][1:])
            if aabb is not None and 0 < midx < len(dmodels):
                mmin, mmax, morg = dmodels[midx]
                eorg = parse_vec3_opt(_first_kv(claimed[4], "origin")) or (0.0, 0.0, 0.0)
                if not (_aabb_matches(aabb, mmin, mmax, eorg) or _aabb_matches(aabb, mmin, mmax, morg)):
                    raise BspEntityPatchError(ERR_BRUSH_GEOMETRY_CHANGED, f"Brush entity {cls} ({ent.get('targetname', mdl)}) geometry changed vs baked {mdl}; vbsp.exe recompile required.", details={"classname": cls, "targetname": str(ent.get("targetname", "")), "model": mdl})
            pairs.append(("model", mdl))
        elif ent.get("model"):
            pairs.append(("model", str(ent["model"])))
        for out in ent.outputs:
            delay_s = f"{float(out.delay):g}" if abs(float(out.delay)) > 1e-6 else "0"
            pairs.append((str(out.output), _ESC_SEP.join((str(out.target), str(out.input), str(out.params), delay_s, str(int(out.times))))))
        new_ents.append(pairs)

    if unmatched:
        raise BspEntityPatchError(ERR_BRUSH_GEOMETRY_CHANGED, f"Uncompiled brush entities without baked *model: {', '.join(unmatched)}; vbsp.exe recompile required.", details={"unmatched_brush_entities": unmatched})
    mod = sum(1 for a, b in zip(old_entities, new_ents) if a != b) + abs(len(new_ents) - len(old_entities))
    return new_ents, mod, max(0, len(new_ents) - len(old_entities)), max(0, len(old_entities) - len(new_ents))


def _match_selector(ent: Sequence[tuple[str, str]], idx: int, sel: str, sel_l: str) -> bool:
    cls_l, tn_l, hid = _first_kv(ent, "classname").lower(), _first_kv(ent, "targetname").lower(), _first_kv(ent, "hammerid").strip()
    return (
        (sel_l.startswith("hammerid:") and hid == sel.split(":", 1)[1].strip())
        or ("#" in sel_l and sel_l == f"{cls_l}#{idx}")
        or (bool(tn_l) and tn_l == sel_l)
        or (sel_l == "worldspawn" and cls_l == "worldspawn")
    )


def patch_bsp_entities(
    bsp_path: str | Path,
    *,
    entity_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    add_entities: Sequence[Mapping[str, Any]] | None = None,
    delete_targetnames: Sequence[str] | None = None,
    vmf_path: str | Path | None = None,
    overlay_path: str | Path | None = None,
    create_backup: bool = True,
    output_path: str | Path | None = None,
    strict_targets: bool = True,
    dry_run: bool = False,
) -> BspLumpPatchResult:
    """Hotpatch ``Lump 0`` of a compiled Source 2013 ``.bsp`` in ``< 1 s`` with strict brush guardrails."""
    t0 = time.perf_counter()
    src_path = Path(bsp_path).expanduser().resolve()
    dst_path = Path(output_path).expanduser().resolve() if output_path is not None else src_path
    _ver, data, lumps = read_bsp_raw_lumps(src_path)
    old_lump0 = data[lumps[LUMP_ENTITIES][0] : lumps[LUMP_ENTITIES][0] + lumps[LUMP_ENTITIES][1]]
    old_entities = parse_bsp_entity_lump(old_lump0)
    dmodels = _parse_dmodels(data, lumps)
    valid_models = (set(range(1, len(dmodels))) if len(dmodels) > 1 else set()) | {
        int(m[1:]) for e in old_entities if (m := _first_kv(e, "model").strip()).startswith("*") and m[1:].isdigit()
    }
    bsp_brushes = lumps[LUMP_BRUSHES][1] // _DBRUSH_BYTES if lumps[LUMP_BRUSHES][1] >= _DBRUSH_BYTES else 0

    warnings: list[str] = []
    if vmf_path is not None:
        entities, modified, added, deleted = _sync_from_vmf(
            old_entities, Path(vmf_path).expanduser().resolve(), dmodels=dmodels, bsp_brushes=bsp_brushes,
            overlay_path=Path(overlay_path).expanduser().resolve() if overlay_path is not None else None,
        )
    else:
        entities, modified, added, deleted = [list(e) for e in old_entities], 0, 0, 0

    if delete_targetnames:
        del_set = {str(t).strip().lower() for t in delete_targetnames if str(t).strip()}
        before_n = len(entities)
        entities = [e for e in entities if _first_kv(e, "classname").lower() == "worldspawn" or _first_kv(e, "targetname").lower() not in del_set]
        deleted += before_n - len(entities)

    for selector, patch in (entity_overrides or {}).items():
        if not isinstance(patch, Mapping):
            raise BspEntityPatchError(ERR_UNSAFE_ENTITY_TEXT, f"Override for {selector!r} must be a mapping.")
        sel, sel_l, matched_any = str(selector).strip(), str(selector).strip().lower(), False
        for idx, ent in enumerate(entities):
            if _match_selector(ent, idx, sel, sel_l):
                entities[idx] = _apply_override(ent, patch, valid_models)
                modified += 1
                matched_any = True
        if not matched_any and strict_targets:
            raise BspEntityPatchError(ERR_ENTITY_NOT_FOUND, f"Selector {selector!r} matched 0 entities in BSP Lump 0.", details={"selector": selector})

    for raw_ent in add_entities or ():
        if not isinstance(raw_ent, Mapping) or not str(raw_ent.get("classname") or "").strip():
            raise BspEntityPatchError(ERR_UNSAFE_ENTITY_TEXT, "Each add_entities item must have non-empty 'classname'.")
        cls, kvs = str(raw_ent["classname"]).strip(), dict(raw_ent.get("keyvalues") or {})
        mdl = str(raw_ent.get("model") or kvs.get("model") or "").strip()
        if (raw_ent.get("solids") or _is_brush_classname(cls)) and not (mdl.startswith("*") and mdl[1:].isdigit() and int(mdl[1:]) in valid_models):
            raise BspEntityPatchError(ERR_BRUSH_GEOMETRY_CHANGED, f"Cannot add brush entity {cls!r} without baked *model in BSP; vbsp.exe recompile required.", details={"classname": cls, "model": mdl})
        if cls.lower() == "prop_static":
            warnings.append("prop_static is baked into LUMP_GAME_LUMP (sprp); Lump-0 entry is ignored by Source.")
        pairs: list[tuple[str, str]] = [("classname", cls)]
        for fk in ("origin", "angles"):
            if raw_ent.get(fk) is not None:
                pairs.append((fk, fmt_vec3(raw_ent[fk]) if isinstance(raw_ent[fk], (list, tuple)) else str(raw_ent[fk])))
        for fk, val in (("targetname", raw_ent.get("targetname")), ("model", mdl)):
            if val:
                pairs.append((fk, str(val)))
        pairs.extend((str(k), str(v)) for k, v in kvs.items() if str(k).lower() not in ("classname", "origin", "angles", "targetname", "model"))
        pairs.extend(_format_bsp_connection(c) for c in (raw_ent.get("connections") or ()))
        entities.append(pairs)
        added += 1

    new_lump0 = serialize_bsp_entity_lump(entities)
    pak_off, pak_len, _, _ = lumps[LUMP_PAKFILE]
    pak_sha = hashlib.sha256(data[pak_off : pak_off + pak_len]).hexdigest()
    new_off, mode, backup = (lumps[LUMP_ENTITIES][0], "dry_run", None) if dry_run else patch_bsp_lump0_bytes(src_path, new_lump0, create_backup=create_backup, output_path=dst_path)[:3]
    return BspLumpPatchResult(True, dst_path, backup, (time.perf_counter() - t0) * 1000.0, len(old_lump0), len(new_lump0), new_off, mode, len(old_entities), len(entities), modified, added, deleted, HEADER_LUMPS - 1, pak_len, pak_sha, dry_run, tuple(warnings))


__all__ = [
    "BspEntityPatchError", "BspLumpPatchResult", "ERR_BRUSH_GEOMETRY_CHANGED",
    "ERR_ENTITY_NOT_FOUND", "ERR_INVALID_BSP", "ERR_UNSAFE_ENTITY_TEXT",
    "parse_bsp_entity_lump", "patch_bsp_entities", "patch_bsp_lump0_bytes",
    "read_bsp_raw_lumps", "serialize_bsp_entity_lump",
]
