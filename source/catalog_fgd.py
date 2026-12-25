"""Recursive FGD discovery, ``@include`` & ``@BaseClass`` flattener (Stage 5A).

Layer rule: lives strictly in ``source/`` (zero ``ui/``, Qt, or ``tools/`` imports).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

from srctools.fgd import EntityDef, EntityTypes, FGD, FGDParseError, ValueTypes
from srctools.filesys import VirtualFileSystem

from core.catalog_schemas import FgdClassKind, FgdEntitySchema, FgdIoPort
from core.scene.entity_catalog import (
    EntityKvChoice,
    EntityKvSpec,
    EntitySpawnflagBit,
    default_entity_metadata_catalog,
)
from core.scene.vmf_audit import is_banned_prop_model_path
from core.source_paths import normalize_model_path

from .game_paths import find_empires_game_dir, steam_library_paths
from .vmf_scene._locale import c_numeric_locale
from .vmf_scene.fgd_mapping import _VERIFIED_EMPIRES_DEFAULT_MODELS, _infer_role_and_faction

_INCLUDE_RE = re.compile(r'^\s*@include\s+"([^"]+)"', re.IGNORECASE)
_DANGLING_PLUS_RE = re.compile(r'"([ \t]*)\+[ \t]*\r?\n(?=[ \t]*(?:\r?\n|\]|[A-Za-z_@]))')
_HEADER_DECL_RE = re.compile(r"@(BaseClass|PointClass|SolidClass|NPCClass|FilterClass)\b([^=]*)=\s*([A-Za-z0-9_]+)", re.IGNORECASE)
_SIZE_RE = re.compile(
    r"size\(\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*,\s*"
    r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)
_STUDIO_RE = re.compile(r'studio\(\s*"([^"]+)"\s*\)', re.IGNORECASE)
_PLAYER_SPAWN_BBOX = ((-16.0, -16.0, 0.0), (16.0, 16.0, 72.0))
_SDK2013_BIN_RELPATHS = (
    Path("steamapps/common/Empires/bin"),
    Path("steamapps/common/Source SDK Base 2013 Multiplayer/bin"),
    Path("steamapps/common/Source SDK Base 2013 Singleplayer/bin"),
    Path("steamapps/common/Half-Life 2/bin"),
)
BBoxPair = tuple[tuple[float, float, float], tuple[float, float, float]]


def _find_file_ci(directory: Path, filename: str) -> Path | None:
    direct = directory / filename
    if direct.is_file():
        return direct
    if not directory.is_dir():
        return None
    target_l = filename.lower()
    try:
        for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and entry.name.lower() == target_l:
                return entry
    except OSError:
        return None
    return None


def discover_fgd_search_dirs(
    game_dir: str | Path | None = None,
    *,
    extra_dirs: Sequence[str | Path] = (),
) -> tuple[Path, ...]:
    """Return ordered deduplicated directories where Empires / Source 2013 FGDs live."""
    raw_dirs: list[Path] = [Path(d) for d in extra_dirs if d]
    gd = Path(game_dir) if game_dir is not None else find_empires_game_dir()
    if gd is not None:
        raw_dirs.extend((gd.parent / "bin", gd / "bin", gd))
    for lib in steam_library_paths():
        raw_dirs.extend(lib / rel for rel in _SDK2013_BIN_RELPATHS)
    out: list[Path] = []
    seen: set[str] = set()
    for cand in raw_dirs:
        if not cand.is_dir():
            continue
        try:
            key = str(cand.resolve()).lower()
        except OSError:
            key = str(cand).lower()
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return tuple(out)


def resolve_primary_fgd_paths(
    game_dir: str | Path | None = None,
    *,
    explicit_fgd_paths: Sequence[str | Path] = (),
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Resolve root FGD file(s) and search directories deterministically."""
    if explicit_fgd_paths:
        roots = tuple(Path(p).expanduser().resolve() for p in explicit_fgd_paths if Path(p).expanduser().is_file())
        return roots, discover_fgd_search_dirs(game_dir, extra_dirs=tuple(dict.fromkeys(p.parent for p in roots)))
    search_dirs = discover_fgd_search_dirs(game_dir)
    for name in ("empires.fgd", "hl2mp.fgd", "halflife2.fgd", "base.fgd"):
        for directory in search_dirs:
            found = _find_file_ci(directory, name)
            if found is not None:
                return (found.resolve(),), search_dirs
    return (), search_dirs


def collect_recursive_fgd_files(root_files: Sequence[Path], search_dirs: Sequence[Path]) -> tuple[Path, ...]:
    """Recursively expand ``@include`` directives with cycle protection (leaves first)."""
    visited: set[Path] = set()
    ordered: list[Path] = []

    def _visit(path: Path) -> None:
        try:
            canon = path.resolve()
        except OSError:
            canon = path
        if canon in visited or not canon.is_file():
            return
        visited.add(canon)
        try:
            text = canon.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        for line in text.splitlines():
            m = _INCLUDE_RE.match(line)
            if not m:
                continue
            inc_name = Path(m.group(1).strip().replace("\\", "/")).name
            for d in (canon.parent, *search_dirs):
                target = _find_file_ci(d, inc_name)
                if target is not None:
                    _visit(target)
                    break
        ordered.append(canon)

    for root in root_files:
        _visit(root)
    return tuple(ordered)


def _sanitize_fgd_text(raw_text: str) -> str:
    cleaned = "\n".join(line for line in raw_text.splitlines() if not _INCLUDE_RE.match(line)) + "\n"
    return _DANGLING_PLUS_RE.sub('"\n', cleaned)


def _extract_header_hints(text: str) -> tuple[dict[str, str], dict[str, BBoxPair], dict[str, str], dict[str, str]]:
    kinds: dict[str, str] = {}
    bboxes: dict[str, BBoxPair] = {}
    studios: dict[str, str] = {}
    casings: dict[str, str] = {}
    for m in _HEADER_DECL_RE.finditer(text):
        raw_kind, header, cname = m.group(1).lower(), m.group(2), m.group(3)
        key = cname.lower()
        kinds[key], casings[key] = raw_kind, cname
        if (sm := _SIZE_RE.search(header)) is not None:
            v = tuple(float(sm.group(i)) for i in range(1, 7))
            bboxes[key] = ((min(v[0], v[3]), min(v[1], v[4]), min(v[2], v[5])), (max(v[0], v[3]), max(v[1], v[4]), max(v[2], v[5])))
        if (stm := _STUDIO_RE.search(header)) is not None and stm.group(1).strip():
            studios[key] = stm.group(1).strip().replace("\\", "/")
    return kinds, bboxes, studios, casings


def _normalize_vtype(vtype: ValueTypes | str) -> str:
    if isinstance(vtype, ValueTypes):
        val = str(vtype.value).strip().lower()
        return "boolean" if val in ("bool", "boolean") else ("integer" if val in ("int", "integer") else (val or vtype.name.lower()))
    return str(vtype).strip().lower() or "string"


def _pick_untagged(tag_map: object) -> object | None:
    if not isinstance(tag_map, Mapping) or not tag_map:
        return None
    val = tag_map.get(frozenset())
    return val if val is not None else next(iter(tag_map.values()))


def _extract_helper_bbox(ed: EntityDef) -> BBoxPair | None:
    for helper in getattr(ed, "helpers", ()):
        bmin, bmax = getattr(helper, "bbox_min", None), getattr(helper, "bbox_max", None)
        if bmin is not None and bmax is not None:
            try:
                p0, p1 = (float(bmin.x), float(bmin.y), float(bmin.z)), (float(bmax.x), float(bmax.y), float(bmax.z))
                return ((min(p0[0], p1[0]), min(p0[1], p1[1]), min(p0[2], p1[2])), (max(p0[0], p1[0]), max(p0[1], p1[1]), max(p0[2], p1[2])))
            except (AttributeError, TypeError, ValueError):
                continue
    return None


def _extract_helper_studio(ed: EntityDef) -> str | None:
    for helper in getattr(ed, "helpers", ()):
        mdl = getattr(helper, "model", None)
        if isinstance(mdl, str) and mdl.strip():
            return mdl.strip().replace("\\", "/")
    return None


def _flatten_entity_inheritance(
    fgd: FGD,
    ed: EntityDef,
    *,
    header_bboxes: Mapping[str, BBoxPair],
    header_studios: Mapping[str, str],
) -> tuple[dict[str, object], dict[int, EntitySpawnflagBit], dict[str, FgdIoPort], dict[str, FgdIoPort], BBoxPair | None, str | None, list[str]]:
    visited: set[str] = set()
    raw_kvs: dict[str, object] = {}
    spawnflags: dict[int, EntitySpawnflagBit] = {}
    inputs: dict[str, FgdIoPort] = {}
    outputs: dict[str, FgdIoPort] = {}
    bbox: BBoxPair | None = None
    studio_model: str | None = None
    base_names: list[str] = []

    def _walk(cur: EntityDef, *, is_root: bool) -> None:
        nonlocal bbox, studio_model
        key = str(cur.classname).lower()
        if key in visited:
            return
        visited.add(key)
        for base_ref in getattr(cur, "bases", ()):
            bname = base_ref.classname if hasattr(base_ref, "classname") else str(base_ref)
            if is_root and bname not in base_names:
                base_names.append(bname)
            base_ed = fgd.entities.get(bname.lower())
            if base_ed is not None:
                _walk(base_ed, is_root=False)
            else:
                bkey = bname.lower()
                if bkey in header_bboxes and bbox is None:
                    bbox = header_bboxes[bkey]
                if bkey in header_studios and studio_model is None:
                    studio_model = header_studios[bkey]
        if (own_bbox := _extract_helper_bbox(cur) or header_bboxes.get(key)) is not None:
            bbox = own_bbox
        if own_model := (_extract_helper_studio(cur) or header_studios.get(key)):
            studio_model = own_model
        for k, tag_map in getattr(cur, "keyvalues", {}).items():
            if (kv_def := _pick_untagged(tag_map)) is None:
                continue
            kl = str(k).lower()
            if getattr(kv_def, "type", ValueTypes.STRING) is ValueTypes.SPAWNFLAGS or kl == "spawnflags":
                for opt in getattr(kv_def, "options", None) or ():
                    bit = int(getattr(opt, "bitflag", 0) or 0)
                    if bit > 0:
                        spawnflags[bit] = EntitySpawnflagBit(bit, str(getattr(opt, "name", "") or "").strip() or f"Flag {bit}", bool(getattr(opt, "default", False)))
            raw_kvs[kl] = kv_def
        for port_attr, target_map in (("inputs", inputs), ("outputs", outputs)):
            for k, tag_map in getattr(cur, port_attr, {}).items():
                if (io_def := _pick_untagged(tag_map)) is None:
                    continue
                pname = str(getattr(io_def, "name", k) or k).strip()
                target_map[pname.lower()] = FgdIoPort(pname, _normalize_vtype(getattr(io_def, "type", ValueTypes.VOID)), str(getattr(io_def, "desc", "") or "").strip())

    _walk(ed, is_root=True)
    return raw_kvs, spawnflags, inputs, outputs, bbox, studio_model, base_names


def _convert_kv_map(raw_kvs: Mapping[str, object]) -> tuple[EntityKvSpec, ...]:
    specs: list[EntityKvSpec] = []
    for kl in sorted(raw_kvs.keys()):
        if kl == "spawnflags":
            continue
        kv_def = raw_kvs[kl]
        vtype = getattr(kv_def, "type", ValueTypes.STRING)
        choices = (
            tuple(EntityKvChoice(str(getattr(o, "value", "") or ""), str(getattr(o, "name", "") or "").strip()) for o in (getattr(kv_def, "options", None) or ()))
            if vtype is ValueTypes.CHOICES
            else ()
        )
        specs.append(EntityKvSpec(
            name=str(getattr(kv_def, "name", kl) or kl), value_type=_normalize_vtype(vtype),
            display_name=str(getattr(kv_def, "disp_name", "") or "").strip(),
            default=str(getattr(kv_def, "default", "") or ""), description=str(getattr(kv_def, "desc", "") or "").strip(),
            choices=choices, read_only=bool(getattr(kv_def, "readonly", False)),
        ))
    return tuple(specs)


def _entity_type_to_kind(ed: EntityDef, header_kind: str | None) -> FgdClassKind:
    if header_kind == "solidclass" or ed.type is EntityTypes.BRUSH:
        return "solid"
    if header_kind == "npcclass" or ed.type is EntityTypes.NPC:
        return "npc"
    if header_kind == "filterclass" or ed.type is EntityTypes.FILTER:
        return "filter"
    return "point"


def load_fgd_entity_schemas(
    game_dir: str | Path | None = None,
    *,
    explicit_fgd_paths: Sequence[str | Path] = (),
    model_validator: Callable[[str], tuple[bool, str | None]] | None = None,
    include_builtin_fallbacks: bool = True,
) -> tuple[dict[str, FgdEntitySchema], tuple[Path, ...]]:
    """Parse FGD files recursively and return ``(schemas_by_lower_name, loaded_fgd_paths)``."""
    roots, search_dirs = resolve_primary_fgd_paths(game_dir, explicit_fgd_paths=explicit_fgd_paths)
    fgd_files = collect_recursive_fgd_files(roots, search_dirs)
    fgd = FGD()
    header_kinds: dict[str, str] = {}
    header_bboxes: dict[str, BBoxPair] = {}
    header_studios: dict[str, str] = {}
    header_casings: dict[str, str] = {}

    with c_numeric_locale():
        for path in fgd_files:
            try:
                raw_text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            hk, hb, hs, hc = _extract_header_hints(raw_text)
            header_kinds.update(hk)
            header_bboxes.update(hb)
            header_studios.update(hs)
            header_casings.update(hc)
            try:
                vfs = VirtualFileSystem({path.name: _sanitize_fgd_text(raw_text)})
                fgd.parse_file(vfs, vfs[path.name], eval_bases=False, ignore_unknown_valuetype=True)
            except (FGDParseError, OSError, KeyError, ValueError):
                continue

    def _check_mdl(mdl: str | None) -> tuple[bool | None, str | None]:
        if not mdl or not mdl.lower().endswith(".mdl"):
            return None, None
        if model_validator is not None:
            return model_validator(mdl)
        return (False, "banned_broken_model") if is_banned_prop_model_path(mdl) else (None, None)

    schemas: dict[str, FgdEntitySchema] = {}
    for key_l, ed in fgd.entities.items():
        if ed.type is EntityTypes.BASE or header_kinds.get(key_l) == "baseclass":
            continue
        raw_kvs, sf_map, inp_map, out_map, bbox, studio_mdl, bases = _flatten_entity_inheritance(
            fgd, ed, header_bboxes=header_bboxes, header_studios=header_studios
        )
        ck = _entity_type_to_kind(ed, header_kinds.get(key_l))
        role, faction = _infer_role_and_faction(key_l, ck == "solid")
        kv_specs = _convert_kv_map(raw_kvs)
        default_mdl = studio_mdl or next((kv.default.strip().replace("\\", "/") for kv in kv_specs if kv.name.lower() == "model" and kv.default.strip()), None) or _VERIFIED_EMPIRES_DEFAULT_MODELS.get(key_l)
        if default_mdl:
            default_mdl = normalize_model_path(default_mdl, ensure_mdl_suffix=False, lowercase=False)
        if bbox is None and (key_l.startswith("emp_info_player_") or key_l.startswith("info_player_")):
            bbox = _PLAYER_SPAWN_BBOX
        mdl_valid, mdl_reason = _check_mdl(default_mdl)
        schemas[key_l] = FgdEntitySchema(
            classname=header_casings.get(key_l) or str(ed.classname or key_l),
            class_kind=ck, is_solid=(ck == "solid"), role=role, faction=faction,
            description=(ed.desc or "").strip(),
            bbox_min_hu=bbox[0] if bbox else None, bbox_max_hu=bbox[1] if bbox else None,
            bbox_size_hu=(bbox[1][0] - bbox[0][0], bbox[1][1] - bbox[0][1], bbox[1][2] - bbox[0][2]) if bbox else None,
            default_model=default_mdl or None, model_valid_in_vpk=mdl_valid, model_invalid_reason=mdl_reason,
            base_classes=tuple(bases), keyvalues=kv_specs,
            spawnflags=tuple(sf_map[b] for b in sorted(sf_map.keys())),
            inputs=tuple(inp_map[k] for k in sorted(inp_map.keys())),
            outputs=tuple(out_map[k] for k in sorted(out_map.keys())),
        )

    if include_builtin_fallbacks:
        builtins = default_entity_metadata_catalog()
        for cname in builtins.all_classnames():
            meta = builtins.get(cname)
            if meta is None or (key_l := meta.classname.lower()) in schemas:
                continue
            mdl_valid, mdl_reason = _check_mdl(meta.default_model)
            schemas[key_l] = FgdEntitySchema(
                classname=meta.classname, class_kind="solid" if meta.is_solid else "point",
                is_solid=bool(meta.is_solid), role=meta.role, faction=meta.faction,
                description=meta.description, default_model=meta.default_model,
                model_valid_in_vpk=mdl_valid, model_invalid_reason=mdl_reason,
                keyvalues=meta.keyvalues, spawnflags=meta.spawnflags,
            )
    return schemas, fgd_files


__all__ = ["collect_recursive_fgd_files", "discover_fgd_search_dirs", "load_fgd_entity_schemas", "resolve_primary_fgd_paths"]
