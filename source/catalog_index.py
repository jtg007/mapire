"""Fast unified VPK/Filesystem + FGD catalog indexer with RAM & SHA-256 cache (Stage 5A).

Layer rule: lives strictly in ``source/`` (zero ``ui/``, Qt, or ``tools/`` imports).
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading
from typing import BinaryIO, Sequence

from core.app_paths import user_cache_dir
from core.atomic_io import atomic_write_text
from core.catalog_schemas import (
    CATALOG_CACHE_SCHEMA_VERSION,
    MaterialIndexEntry,
    PropModelIndexEntry,
    UnifiedCatalogIndex,
)
from core.scene.vmf_audit import is_banned_prop_model_path
from core.source_paths import normalize_material_name, normalize_model_path

from .alpine_brush_pack import alpine_custom_material_dir_stamp, list_alpine_custom_vmt_paths
from .catalog_fgd import collect_recursive_fgd_files, load_fgd_entity_schemas, resolve_primary_fgd_paths
from .game_paths import find_empires_game_dir
from .material_catalog import MaterialCatalogError, _VPKDirectory, read_vpk_directory, vmt_parameters, vmt_shader
from .vmf_scene.asset_bounds import read_mdl_header_bounds

_EMBEDDED_ARCHIVE = 0x7FFF
_SKIP_MATERIAL_PREFIXES = (
    "models/", "vgui/", "hud/", "console/", "debug/", "hlmv/",
    "particle/", "particles/", "postprocess/", "shadertest/", "voice/", "sprites/",
)
_TAG_KEYWORDS = (
    ("concrete", ("concrete", "cement", "cinder", "formwork", "plinth", "tunnel", "liner")),
    ("metal", ("metal", "steel", "iron", "grate", "chainlink", "corrugated", "vent", "pipe", "blastdoor")),
    ("rock", ("rock", "cliff", "stone", "boulder", "granite", "slate")),
    ("snow", ("snow", "frost", "glacier", "ice", "alpine", "winter")),
    ("ice", ("ice", "glacier", "frost")),
    ("wood", ("wood", "plank", "timber", "crate", "plywood", "bark")),
    ("dirt", ("dirt", "mud", "soil", "earth", "gravel", "rubble")),
    ("grass", ("grass", "foliage", "moss", "meadow", "forest")),
    ("sand", ("sand", "desert", "beach", "dune")),
    ("water", ("water", "slime", "river", "ocean")),
    ("glass", ("glass", "window")),
    ("brick", ("brick", "masonry")),
    ("tile", ("tile", "ceramic", "mosaic")),
    ("plaster", ("plaster", "stucco", "drywall")),
    ("asphalt", ("asphalt", "road", "pavement", "tarmac")),
    ("imperial", ("imperial", "/imp_", "imp_", "brenodi")),
    ("brenodi", ("imperial", "/imp_", "imp_", "brenodi")),
    ("nf", ("/nf_", "nf/", "nf_", "northern")),
    ("trim", ("trim", "border", "molding", "edge", "beam")),
    ("tool", ("tools/",)),
    ("decal", ("decals/", "overlay", "decal", "graffiti", "sign")),
    ("sky", ("skybox/",)),
    ("wall", ("wall", "facade", "bunker")),
    ("floor", ("floor", "ground", "paving")),
    ("roof", ("roof", "ceiling")),
    ("dev", ("dev/",)),
)
_PROP_TAG_KEYWORDS = (
    ("imperial", ("imperial", "imp_")),
    ("brenodi", ("imperial", "imp_")),
    ("nf", ("/nf/", "nf_")),
    ("crate", ("crate", "box", "ammo", "supply")),
    ("rock", ("rock", "cliff", "boulder", "stone")),
    ("tree", ("tree", "pine", "spruce", "oak", "birch", "palm")),
    ("foliage", ("tree", "bush", "shrub", "fern", "foliage", "grass", "plant")),
    ("building", ("building", "barracks", "refinery", "armory", "radar", "factory", "bunker", "tower")),
    ("vehicle", ("vehicle", "tank", "apc", "jeep", "truck", "car", "wreck", "command")),
    ("barricade", ("wall", "barricade", "fence", "gate", "sandbag", "barrier", "fort")),
    ("industrial", ("barrel", "drum", "pipe", "tank", "generator", "machinery", "container")),
)

_RAM_CACHE_LOCK = threading.Lock()
_RAM_INDEX_BY_FP: OrderedDict[str, UnifiedCatalogIndex] = OrderedDict()
_RAM_FAST_KEY_TO_FP: dict[tuple[object, ...], str] = {}
_MAX_RAM_INDEXES = 6


class _VpkBatchReader:
    """Pooled-handle reader over one :class:`_VPKDirectory` (closes all file handles cleanly)."""

    def __init__(self, directory: _VPKDirectory) -> None:
        self._dir = directory
        self._prefix = directory.path.name[: -len("_dir.vpk")]
        self._handles: dict[int, BinaryIO] = {}

    def __enter__(self) -> "_VpkBatchReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except OSError:
                pass
        self._handles.clear()

    def read_bytes(self, name: str, *, max_bytes: int | None = None) -> bytes | None:
        entry = self._dir.entries.get(name)
        if entry is None:
            return None
        pre = entry.preload
        if max_bytes is not None and len(pre) >= max_bytes:
            return pre[:max_bytes]
        if entry.length == 0:
            return pre
        want = entry.length if max_bytes is None else min(entry.length, max(0, max_bytes - len(pre)))
        if want <= 0:
            return pre
        idx = entry.archive_index
        fh = self._handles.get(idx)
        if fh is None:
            arch = self._dir.path if idx == _EMBEDDED_ARCHIVE else self._dir.path.with_name(f"{self._prefix}_{idx:03d}.vpk")
            try:
                fh = arch.open("rb")
            except OSError:
                return None
            self._handles[idx] = fh
        try:
            fh.seek((self._dir.tree_end + entry.offset) if idx == _EMBEDDED_ARCHIVE else entry.offset)
            chunk = fh.read(want)
        except OSError:
            return None
        return pre + chunk


def derive_material_tags(
    material_name: str,
    shader: str,
    surfaceprop: str | None,
    surfaceprop2: str | None,
    *,
    extra_tags: Sequence[str] = (),
) -> tuple[str, ...]:
    """Derive compact semantic faction/material tags from VMT name, shader, and ``$surfaceprop``."""
    hay = f"{material_name} {surfaceprop or ''} {surfaceprop2 or ''}".lower()
    tags: list[str] = []
    for t in extra_tags:
        clean = str(t).strip().lower()
        if clean and clean not in tags:
            tags.append(clean)
    if material_name.lower().startswith("mapire_alpine_moon/") and "custom_alpine" not in tags:
        tags.append("custom_alpine")
    if shader.lower() == "worldvertextransition" and "blend" not in tags:
        tags.append("blend")
    for tag, needles in _TAG_KEYWORDS:
        if any(n in hay for n in needles) and tag not in tags:
            tags.append(tag)
    for sp_raw in (surfaceprop, surfaceprop2):
        if sp_raw and (sp := sp_raw.strip().lower()) and sp not in tags and len(sp) <= 24:
            tags.append(sp)
    return tuple(tags)


def _derive_prop_tags(model_path: str, has_phy: bool) -> tuple[str, ...]:
    low = model_path.lower()
    tags = [tag for tag, needles in _PROP_TAG_KEYWORDS if any(n in low for n in needles)]
    if has_phy:
        tags.append("physics")
    return tuple(dict.fromkeys(tags))


def _discover_vpk_sources(game_dir: Path | None, *, include_shared_hl2: bool = True) -> list[tuple[str, Path]]:
    if game_dir is None or not game_dir.is_dir():
        return []
    found: list[tuple[str, Path]] = [("empires_vpk", p) for p in sorted(game_dir.glob("*_dir.vpk"))]
    if include_shared_hl2:
        for sub, label in (("hl2mp", "hl2mp_vpk"), ("hl2", "hl2_vpk")):
            sub_dir = game_dir.parent / sub
            if sub_dir.is_dir():
                found.extend((label, p) for p in sorted(sub_dir.glob("*_dir.vpk")) if "sound" not in p.name.lower())
    return found


def _discover_custom_alpine_vmt_files(
    custom_material_roots: Sequence[str | Path] = (),
) -> list[tuple[str, Path]]:
    found: dict[str, Path] = {}
    for mat_name, vmt_path in list_alpine_custom_vmt_paths():
        found.setdefault(mat_name, vmt_path)
    for raw_root in custom_material_roots:
        root = Path(raw_root).expanduser()
        mat_root = (root / "materials") if (root / "materials").is_dir() else root
        if not mat_root.is_dir():
            continue
        for vmt_path in sorted(mat_root.rglob("*.vmt")):
            try:
                rel = vmt_path.relative_to(mat_root).as_posix().lower()
            except ValueError:
                continue
            if any(rel.startswith(pref) for pref in _SKIP_MATERIAL_PREFIXES) or rel.startswith("skybox/"):
                continue
            mat_name = normalize_material_name(rel)
            if mat_name:
                found[mat_name] = vmt_path
    return sorted(found.items())


def _compute_fingerprint(
    game_dir: Path | None,
    fgd_files: Sequence[Path],
    vpk_sources: Sequence[tuple[str, Path]],
    include_shared_hl2: bool,
    custom_alpine_vmts: Sequence[tuple[str, Path]] = (),
) -> str:
    h = hashlib.sha256()
    h.update(f"v{CATALOG_CACHE_SCHEMA_VERSION}|hl2={int(include_shared_hl2)}|".encode("utf-8"))
    if game_dir is not None:
        h.update(f"gd:{game_dir.resolve()}|".encode("utf-8"))
        for sub in ("materials", "models"):
            d = game_dir / sub
            if d.is_dir():
                try:
                    h.update(f"dir:{sub}:{d.stat().st_mtime_ns}|".encode("utf-8"))
                except OSError:
                    pass
    for fp in fgd_files:
        try:
            st = fp.stat()
            h.update(f"fgd:{fp.resolve()}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            h.update(f"fgd:{fp}|".encode("utf-8"))
    for _lbl, vp in vpk_sources:
        try:
            st = vp.stat()
            h.update(f"vpk:{vp.resolve()}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            h.update(f"vpk:{vp}|".encode("utf-8"))
    for mat_name, vmt_path in custom_alpine_vmts:
        try:
            st = vmt_path.stat()
            h.update(f"custom:{mat_name}:{vmt_path.resolve()}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            h.update(f"custom:{mat_name}:{vmt_path}|".encode("utf-8"))
    return h.hexdigest()[:24]


def _record_vmt(
    materials: dict[str, MaterialIndexEntry],
    mat_name: str,
    text: str,
    *,
    source: str,
    extra_tags: Sequence[str] = (),
) -> None:
    shader = vmt_shader(text) or "Unknown"
    params = vmt_parameters(text)
    sp1, sp2 = params.get("$surfaceprop"), params.get("$surfaceprop2")
    materials[mat_name] = MaterialIndexEntry(
        material=mat_name, shader=shader, surfaceprop=sp1, surfaceprop2=sp2,
        tags=derive_material_tags(mat_name, shader, sp1, sp2, extra_tags=extra_tags),
        source=source, is_blend=(shader.lower() == "worldvertextransition"), is_tool=mat_name.startswith("tools/"),
    )


def _build_prop_entry(rel_path: str, hdr_bytes: bytes, all_model_files: set[str], *, source: str) -> PropModelIndexEntry:
    stem = rel_path[:-4]
    has_vvd = (stem + ".vvd") in all_model_files
    has_vtx = (stem + ".dx90.vtx") in all_model_files or (stem + ".dx80.vtx") in all_model_files
    has_phy = (stem + ".phy") in all_model_files
    banned = is_banned_prop_model_path(rel_path)
    hdr_bounds = read_mdl_header_bounds(hdr_bytes)
    bmin, bmax = (hdr_bounds[0], hdr_bounds[1]) if hdr_bounds is not None else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    dims = (max(0.0, bmax[0] - bmin[0]), max(0.0, bmax[1] - bmin[1]), max(0.0, bmax[2] - bmin[2]))
    if banned:
        valid_mdl, reason = False, "banned_broken_model"
    elif hdr_bounds is None:
        valid_mdl, reason = False, "corrupt_mdl_header"
    elif not (has_vvd and has_vtx):
        valid_mdl, reason = False, "missing_vvd_or_vtx"
    else:
        valid_mdl, reason = True, None
    return PropModelIndexEntry(
        model_path=rel_path, bbox_min_hu=bmin, bbox_max_hu=bmax, dimensions_hu=dims,
        has_phy_collision=has_phy, valid_mdl=valid_mdl, is_banned=banned,
        invalid_reason=reason, tags=_derive_prop_tags(rel_path, has_phy), source=source,
    )


def _scan_vpk_and_loose_assets(
    game_dir: Path | None,
    vpk_sources: Sequence[tuple[str, Path]],
    custom_alpine_vmts: Sequence[tuple[str, Path]] = (),
) -> tuple[dict[str, MaterialIndexEntry], dict[str, PropModelIndexEntry]]:
    materials: dict[str, MaterialIndexEntry] = {}
    props: dict[str, PropModelIndexEntry] = {}
    for mat_name, vmt_path in custom_alpine_vmts:
        try:
            _record_vmt(
                materials,
                mat_name,
                vmt_path.read_bytes().decode("latin-1", errors="replace"),
                source="custom_alpine",
                extra_tags=("custom_alpine",),
            )
        except OSError:
            continue
    vpk_dirs: list[tuple[str, _VPKDirectory]] = []
    all_model_files: set[str] = set()
    for src_label, vp in vpk_sources:
        try:
            vd = read_vpk_directory(vp)
        except (MaterialCatalogError, OSError):
            continue
        vpk_dirs.append((src_label, vd))
        all_model_files.update(e for e in vd.entries if e.startswith("models/"))

    loose_models: list[tuple[str, Path]] = []
    if game_dir is not None and (game_dir / "models").is_dir():
        mroot = game_dir / "models"
        for p in sorted(mroot.rglob("*")):
            if not p.is_file():
                continue
            try:
                rel = f"models/{p.relative_to(mroot).as_posix().lower()}"
            except ValueError:
                continue
            all_model_files.add(rel)
            if rel.endswith(".mdl"):
                loose_models.append((rel, p))

    if game_dir is not None and (game_dir / "materials").is_dir():
        mat_root = game_dir / "materials"
        for vmt_path in sorted(mat_root.rglob("*.vmt")):
            try:
                rel = vmt_path.relative_to(mat_root).as_posix().lower()
            except ValueError:
                continue
            if any(rel.startswith(pref) for pref in _SKIP_MATERIAL_PREFIXES):
                continue
            mat_name = normalize_material_name(rel)
            if not mat_name or mat_name in materials:
                continue
            try:
                _record_vmt(materials, mat_name, vmt_path.read_bytes().decode("latin-1", errors="replace"), source="loose")
            except OSError:
                continue

    for rel, mdl_path in loose_models:
        if rel in props:
            continue
        try:
            with mdl_path.open("rb") as fh:
                hdr = fh.read(256)
        except OSError:
            hdr = b""
        props[rel] = _build_prop_entry(rel, hdr, all_model_files, source="loose")

    for src_label, vd in vpk_dirs:
        with _VpkBatchReader(vd) as reader:
            for entry_name in vd.entries:
                if entry_name.startswith("materials/") and entry_name.endswith(".vmt"):
                    sub = entry_name[len("materials/") :]
                    if any(sub.startswith(pref) for pref in _SKIP_MATERIAL_PREFIXES) or (mat_name := sub[:-4]) in materials:
                        continue
                    if (raw := reader.read_bytes(entry_name)) is not None:
                        _record_vmt(materials, mat_name, raw.decode("latin-1", errors="replace"), source=src_label)
                elif entry_name.startswith("models/") and entry_name.endswith(".mdl") and entry_name not in props:
                    props[entry_name] = _build_prop_entry(entry_name, reader.read_bytes(entry_name, max_bytes=256) or b"", all_model_files, source=src_label)
    return materials, props


def clear_catalog_ram_cache() -> None:
    """Clear the process-wide warm RAM catalog cache."""
    with _RAM_CACHE_LOCK:
        _RAM_INDEX_BY_FP.clear()
        _RAM_FAST_KEY_TO_FP.clear()


def _store_ram_index(fast_key: tuple[object, ...], fp: str, index: UnifiedCatalogIndex) -> None:
    with _RAM_CACHE_LOCK:
        _RAM_INDEX_BY_FP[fp] = index
        _RAM_INDEX_BY_FP.move_to_end(fp)
        _RAM_FAST_KEY_TO_FP[fast_key] = fp
        while len(_RAM_INDEX_BY_FP) > _MAX_RAM_INDEXES:
            evicted_fp, _ = _RAM_INDEX_BY_FP.popitem(last=False)
            for k in [fk for fk, v in _RAM_FAST_KEY_TO_FP.items() if v == evicted_fp]:
                _RAM_FAST_KEY_TO_FP.pop(k, None)


def get_or_build_catalog_index(
    game_dir: str | Path | None = None,
    *,
    explicit_fgd_paths: Sequence[str | Path] = (),
    custom_material_roots: Sequence[str | Path] = (),
    include_shared_hl2: bool = True,
    use_disk_cache: bool = True,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
    verify_disk_freshness: bool = False,
) -> UnifiedCatalogIndex:
    """Return a warm in-RAM :class:`UnifiedCatalogIndex` (< 0.05 ms warm) backed by SHA-256 disk cache."""
    gd_key = str(Path(game_dir).expanduser()) if game_dir is not None else None
    fgd_key = tuple(str(Path(p).expanduser()) for p in explicit_fgd_paths)
    custom_roots_key = tuple(str(Path(p).expanduser()) for p in custom_material_roots)
    alpine_stamp = alpine_custom_material_dir_stamp()
    fast_key: tuple[object, ...] = (gd_key, fgd_key, custom_roots_key, bool(include_shared_hl2), alpine_stamp)

    if not force_rebuild and not verify_disk_freshness:
        with _RAM_CACHE_LOCK:
            fp_hit = _RAM_FAST_KEY_TO_FP.get(fast_key)
            if fp_hit is not None and (cached := _RAM_INDEX_BY_FP.get(fp_hit)) is not None:
                _RAM_INDEX_BY_FP.move_to_end(fp_hit)
                return cached

    resolved_gd = Path(game_dir).expanduser() if game_dir is not None else find_empires_game_dir()
    if resolved_gd is not None and not resolved_gd.is_dir():
        resolved_gd = None
    roots, search_dirs = resolve_primary_fgd_paths(resolved_gd, explicit_fgd_paths=explicit_fgd_paths)
    fgd_files = collect_recursive_fgd_files(roots, search_dirs)
    vpk_sources = _discover_vpk_sources(resolved_gd, include_shared_hl2=include_shared_hl2)
    custom_alpine_vmts = _discover_custom_alpine_vmt_files(custom_material_roots)
    fp = _compute_fingerprint(resolved_gd, fgd_files, vpk_sources, include_shared_hl2, custom_alpine_vmts)

    if not force_rebuild:
        with _RAM_CACHE_LOCK:
            if (cached := _RAM_INDEX_BY_FP.get(fp)) is not None:
                _RAM_INDEX_BY_FP.move_to_end(fp)
                _RAM_FAST_KEY_TO_FP[fast_key] = fp
                return cached

    cache_file: Path | None = None
    if use_disk_cache:
        cdir = Path(cache_dir) if cache_dir is not None else (user_cache_dir("mapire") / "catalog_index_v1")
        cache_file = cdir / f"catalog_{fp}.json"
        if not force_rebuild and cache_file.is_file():
            try:
                loaded = UnifiedCatalogIndex.from_cache_dict(json.loads(cache_file.read_text(encoding="utf-8")))
                if loaded is not None and loaded.fingerprint == fp:
                    _store_ram_index(fast_key, fp, loaded)
                    return loaded
            except (OSError, ValueError, KeyError, TypeError):
                pass

    materials, props = _scan_vpk_and_loose_assets(resolved_gd, vpk_sources, custom_alpine_vmts)

    def _validate_model(raw_model: str) -> tuple[bool, str | None]:
        norm = normalize_model_path(raw_model, ensure_mdl_suffix=True)
        if not norm:
            return False, "empty_model_path"
        if is_banned_prop_model_path(norm):
            return False, "banned_broken_model"
        entry = props.get(norm)
        return ((False, "missing_in_vpk") if props else (True, None)) if entry is None else (entry.valid_mdl, entry.invalid_reason)

    entities, loaded_fgds = load_fgd_entity_schemas(
        resolved_gd, explicit_fgd_paths=explicit_fgd_paths, model_validator=_validate_model, include_builtin_fallbacks=True
    )
    index = UnifiedCatalogIndex(
        fingerprint=fp, game_dir=str(resolved_gd) if resolved_gd is not None else None,
        fgd_paths=tuple(str(p) for p in loaded_fgds), entities=entities, materials=materials, props=props,
    )
    _store_ram_index(fast_key, fp, index)
    if cache_file is not None:
        try:
            atomic_write_text(cache_file, json.dumps(index.to_cache_dict(), separators=(",", ":"), ensure_ascii=False), encoding="utf-8", newline="\n")
        except OSError:
            pass
    return index


__all__ = ["clear_catalog_ram_cache", "derive_material_tags", "get_or_build_catalog_index"]
