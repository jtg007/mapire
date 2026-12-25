"""3-Tier read-only VPK/BSP stock-prop extraction, SHA-256 cache & isolated ``studiomdl`` rebake.

Implements Etappe 2 — Stage C (``docs/glb_import_and_true_scaling_spec.md``):
- Strictly Source 2013 MP compliant: NO ``uniformscale`` on ``prop_static``, NO
  ``prop_dynamic`` edict workaround, and **STRICTLY ZERO in-place binary patching of ``.phy`` files**.
- Resolves source ``.mdl``/``.vvd``/``.dx90.vtx``/optional ``.phy`` read-only via Mapire's 3-tier
  asset chain (unpacked map asset folder -> companion ``.bsp`` pakfile -> Empires/HL2 VPKs).
- Preserves ``$cdmaterials``, material names/UVs, ``$surfaceprop``, ``$opaque``/``$mostlyopaque``/
  ``$alphatest`` hints, and full ``$texturegroup "skinfamilies"`` skin tables with **0 copied VPK
  ``.vmt``/``.vtf`` textures** (zero texture bloat in ``.bsp`` pakfiles).
- Preserves nonsolid props (props without ``.phy`` stay nonsolid with zero artificial collision)
  and compiles convex IVP ``.phy`` hulls via native-accelerated ``transform_mesh_scale_normals`` +
  f64 ``audit_convex_collision_hulls`` + ``$collisionmodel { $concave $maxconvexpieces N }``.
- Caches each unique ``(source_binaries_sha256, scale_0.05, recipe_version)`` atomically under
  ``user_cache_dir("mapire") / "baked_models"`` with compact ``<= 63``-byte ``$modelname`` and
  0 writes to ``empires/``.

Strictly Qt-/UI-/tools-free (``source/`` layer, < 1,000 lines).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import threading
from time import monotonic
from typing import Any, Callable, Mapping, Sequence
import zipfile

from srctools import Keyvalues, VMF
from srctools.bsp import BSP

from core.atomic_io import atomic_write_bytes, atomic_write_text
from core.layout import decode_prop_model_ref
from core.props import PropPlacement, PropSettings, all_prop_placements
from core.scene.interfaces import SceneObject
from core.scene.overlay import VmfOverlayDocument
from core.scene.vmf_cordon import VmfCordonBox
from core.scene.vmf_math import parse_vec3_opt
from core.stock_prop_scaling import (
    STOCK_PROP_BAKE_RECIPE_VERSION,
    StockPropBakeStatusKind,
    StockPropScaleError,
    compute_scaled_stock_prop_cache_key,
    is_foliage_prop_model,
    is_identity_prop_scale,
    normalize_canonical_prop_model_path,
    parse_prop_skin_index,
    quantize_stock_prop_scale,
    scaled_stock_prop_model_path,
    scaled_stock_prop_qc_modelname,
    scaled_stock_prop_variant_id,
    validate_scalable_stock_prop,
    validate_stock_prop_scale,
)
from core.terrain.archetypes import landscape_profile

from .compiler.launcher import current_host_platform, find_studiomdl_executable
from .game_paths import find_empires_game_dir
from .mdl_read import GameModelLibrary, _parse_mdl_metadata, game_model_library
from .mprefab_scale_bake import (
    BAKE_META_FILENAME,
    BakeStatusEntry,
    MprefabScaleBakeError,
    _REQUIRED_MODEL_SUFFIXES,
    _run_studiomdl_isolated,
    _verify_compiled_model_binaries,
    default_mprefab_bake_cache_root,
)
from .mprefab_scale_extract import (
    ScaledMprefabGeometry,
    extract_visual_geometry_from_bytes,
    parse_phy_convex_hulls,
    scale_and_audit_mprefab_geometry,
)
from .prop_catalog import (
    _local_slope,
    effective_allowed_spawn_models,
    maybe_promote_tree_cluster,
    resolve_prop_model,
)
from .vmf_scene.asset_bounds import _discover_companion_bsp, _discover_map_asset_dirs
from .vmf_scene._locale import c_numeric_locale

_ALPHA_HINT_RE = re.compile(r'^\s*"?\$(?:alphatest|translucent)"?\s+"?1"?\b', re.IGNORECASE | re.MULTILINE)
_VTX_CANDIDATE_SUFFIXES: tuple[str, ...] = (".dx90.vtx", ".dx80.vtx", ".vtx")
_SCALED_STOCK_PROP_PATH_RE = re.compile(r"models/mapire_scaled/sp_[a-z0-9_]+\.mdl", re.IGNORECASE)
_ALLOWED_PAK_SUFFIXES: tuple[str, ...] = (".mdl", ".vvd", ".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".vtx", ".phy")


class StockPropScaleBakeError(MprefabScaleBakeError):
    """Raised when resolving, auditing, or ``studiomdl``-baking a scaled stock prop fails."""


@dataclass(frozen=True)
class ResolvedStockPropBinaries:
    """Raw read-only StudioMDL binaries loaded from one tier of the 3-tier asset chain."""

    canonical_model_path: str
    origin_tier: str  # "map_folder" | "bsp_pakfile" | "game_dir"
    mdl_bytes: bytes
    vvd_bytes: bytes
    vtx_bytes: bytes
    vtx_suffix: str
    phy_bytes: bytes | None
    source_sha256: str
    has_alpha_material_hint: bool = False


@dataclass(frozen=True)
class ScaledStockPropBakeResult:
    """Verified compiled binaries & metadata for one ``(canonical_model, scale)`` variant."""

    canonical_model_path: str
    scale: float
    cache_key: str
    variant_id: str
    model_path: str
    cache_dir: Path
    cache_hit: bool
    bake_duration_seconds: float
    pak_files: dict[str, bytes]
    hull_count: int
    has_phy: bool
    skin_family_count: int
    is_foliage: bool
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]
    checksum: int
    origin_tier: str = "game_dir"


@dataclass(frozen=True)
class ResolvedScaledStockPropBatch:
    """Deduplicated scaled stock-prop batch for export, staging, VRAD foliage.rad & BSP pakfile."""

    model_path_overrides: dict[tuple[str, float], str]
    extra_pak_files: dict[str, bytes]
    foliage_model_paths: tuple[str, ...]
    results: tuple[ScaledStockPropBakeResult, ...]


class StockPropBakeStatusRegistry:
    """Thread-safe RAM-only status registry so UI & MCP queries report cache state with 0 disk I/O."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, float], BakeStatusEntry] = {}

    @staticmethod
    def _key(model_path: str, scale: float) -> tuple[str, float]:
        q_scale = validate_stock_prop_scale(scale, strict_grid=False)
        norm = normalize_canonical_prop_model_path(model_path)
        return (norm, q_scale)

    def get(self, model_path: str, scale: float) -> BakeStatusEntry:
        try:
            q_scale = validate_stock_prop_scale(scale, strict_grid=False)
        except StockPropScaleError:
            return BakeStatusEntry(status="failed", error="Invalid prop scale")
        if is_identity_prop_scale(q_scale):
            return BakeStatusEntry(status="identity")
        key = self._key(model_path, q_scale)
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                return hit
        return BakeStatusEntry(status="unbaked")

    def set(
        self,
        model_path: str,
        scale: float,
        status: StockPropBakeStatusKind,
        *,
        model_path_baked: str = "",
        cache_key: str = "",
        error: str = "",
    ) -> None:
        q_scale = validate_stock_prop_scale(scale, strict_grid=False)
        if is_identity_prop_scale(q_scale):
            return
        key = self._key(model_path, q_scale)
        with self._lock:
            self._entries[key] = BakeStatusEntry(
                status=status,
                model_path=str(model_path_baked),
                cache_key=str(cache_key),
                error=str(error),
            )

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_GLOBAL_STOCK_PROP_BAKE_REGISTRY = StockPropBakeStatusRegistry()


def get_stock_prop_bake_status_registry() -> StockPropBakeStatusRegistry:
    """Return the process-wide zero-I/O RAM status registry for stock-prop scaled bakes."""

    return _GLOBAL_STOCK_PROP_BAKE_REGISTRY


# ------------------------------------------------------------------ 3-Tier Read-Only Resolution


def compute_stock_prop_source_sha256(
    canonical_model_path: str,
    mdl_bytes: bytes,
    vvd_bytes: bytes,
    vtx_bytes: bytes,
    phy_bytes: bytes | None,
) -> str:
    """Compute a deterministic SHA-256 hex digest over raw stock-prop binaries."""

    norm = normalize_canonical_prop_model_path(canonical_model_path)
    hasher = hashlib.sha256()
    hasher.update(b"stock_prop:v1\0")
    hasher.update(norm.encode("utf-8"))
    for tag, payload in (
        (b"mdl", mdl_bytes),
        (b"vvd", vvd_bytes),
        (b"vtx", vtx_bytes),
        (b"phy", phy_bytes or b""),
    ):
        hasher.update(b"\0")
        hasher.update(tag)
        hasher.update(b":")
        hasher.update(str(len(payload)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(payload)
    return hasher.hexdigest()


def _detect_alpha_vmt_hint(
    mdl_bytes: bytes,
    read_material_fn: Callable[[str], bytes | None] | None,
) -> bool:
    if read_material_fn is None:
        return False
    try:
        tex_names, cd_dirs, _skin_map, _bodyparts = _parse_mdl_metadata(mdl_bytes, skin=0)
    except Exception:
        return False
    for tn in tex_names:
        clean_t = str(tn or "").strip().replace("\\", "/").strip("/")
        if not clean_t:
            continue
        candidates: list[str] = []
        if "/" in clean_t:
            candidates.append(f"materials/{clean_t}.vmt")
        for cd in cd_dirs:
            clean_cd = str(cd or "").strip().replace("\\", "/").strip("/")
            candidates.append(f"materials/{clean_cd}/{clean_t}.vmt" if clean_cd else f"materials/{clean_t}.vmt")
        for cand in candidates:
            raw = read_material_fn(cand)
            if raw is None:
                continue
            text = raw.decode("latin-1", errors="replace")
            if _ALPHA_HINT_RE.search(text):
                return True
            break
    return False


def _read_case_insensitive_disk_file(root: Path, rel_posix: str) -> bytes | None:
    direct = root / rel_posix
    if direct.is_file():
        try:
            return direct.read_bytes()
        except OSError:
            return None
    # Case-insensitive fallback on Linux for mixed-case community asset folders
    parts = [p for p in rel_posix.split("/") if p]
    cur = root
    for part in parts:
        nxt = cur / part
        if nxt.exists():
            cur = nxt
            continue
        if not cur.is_dir():
            return None
        target_low = part.lower()
        found = next((child for child in cur.iterdir() if child.name.lower() == target_low), None)
        if found is None:
            return None
        cur = found
    if cur.is_file():
        try:
            return cur.read_bytes()
        except OSError:
            return None
    return None


def _load_binaries_from_reader(
    norm: str,
    stem: str,
    origin_tier: str,
    tier_label: str,
    read_model_fn: Callable[[str], bytes | None],
    read_material_fn: Callable[[str], bytes | None] | None,
) -> ResolvedStockPropBinaries | None:
    mdl_b = read_model_fn(norm)
    if mdl_b is None:
        return None
    vvd_b = read_model_fn(stem + ".vvd")
    vtx_b: bytes | None = None
    vtx_suf = ".dx90.vtx"
    for suf in _VTX_CANDIDATE_SUFFIXES:
        vtx_b = read_model_fn(stem + suf)
        if vtx_b is not None:
            vtx_suf = suf
            break
    if vvd_b is None or vtx_b is None:
        raise StockPropScaleBakeError(
            f"{tier_label} contains '{norm}' but is missing companion .vvd/.dx90.vtx"
        )
    phy_b = read_model_fn(stem + ".phy")
    alpha_hint = _detect_alpha_vmt_hint(mdl_b, read_material_fn)
    return ResolvedStockPropBinaries(
        canonical_model_path=norm,
        origin_tier=origin_tier,
        mdl_bytes=mdl_b,
        vvd_bytes=vvd_b,
        vtx_bytes=vtx_b,
        vtx_suffix=vtx_suf,
        phy_bytes=phy_b,
        source_sha256=compute_stock_prop_source_sha256(norm, mdl_b, vvd_b, vtx_b, phy_b),
        has_alpha_material_hint=alpha_hint,
    )


def resolve_stock_prop_model_binaries(
    model_path: str,
    *,
    source_vmf_path: str | Path | None = None,
    bsp_path: str | Path | None = None,
    extra_asset_dirs: Sequence[str | Path] = (),
    game_dir: str | Path | None = None,
    model_library: GameModelLibrary | None = None,
) -> ResolvedStockPropBinaries:
    """Resolve ``.mdl``/``.vvd``/``.vtx``/optional ``.phy`` strictly read-only via the 3-tier chain."""

    norm = normalize_canonical_prop_model_path(model_path)
    if not norm or not norm.endswith(".mdl"):
        raise StockPropScaleBakeError(f"Invalid stock prop model path: {model_path!r}")
    stem = norm[:-4]

    vmf_p = Path(source_vmf_path) if source_vmf_path is not None else None
    gd_p = Path(game_dir) if game_dir is not None else find_empires_game_dir()

    # Tier 1: Unpacked map asset folders + explicit extra_asset_dirs
    asset_dirs: list[Path] = []
    for d in (*extra_asset_dirs, *_discover_map_asset_dirs(vmf_p)):
        dp = Path(d)
        if dp.is_dir() and dp not in asset_dirs:
            asset_dirs.append(dp)
    for base_dir in asset_dirs:
        reader = lambda rel, bd=base_dir: _read_case_insensitive_disk_file(bd, rel)
        hit = _load_binaries_from_reader(norm, stem, "map_folder", f"Map folder '{base_dir}'", reader, reader)
        if hit is not None:
            return hit

    # Tier 2: Companion .bsp pakfile
    resolved_bsp = Path(bsp_path) if bsp_path is not None else _discover_companion_bsp(vmf_p, gd_p)
    if resolved_bsp is not None and resolved_bsp.is_file():
        pak: zipfile.ZipFile | None = None
        try:
            pak = BSP(resolved_bsp).pakfile
            if pak is not None:
                name_map = {n.replace("\\", "/").lstrip("/").lower(): n for n in pak.namelist()}

                def _read_pak(rel: str) -> bytes | None:
                    actual = name_map.get(rel.replace("\\", "/").lstrip("/").lower())
                    return pak.read(actual) if (actual is not None and pak is not None) else None

                hit = _load_binaries_from_reader(
                    norm, stem, "bsp_pakfile", f"Companion BSP '{resolved_bsp.name}'", _read_pak, _read_pak
                )
                if hit is not None:
                    return hit
        except StockPropScaleBakeError:
            raise
        except (OSError, ValueError, zipfile.BadZipFile, KeyError):
            pass
        finally:
            if pak is not None:
                try:
                    pak.close()
                except OSError:
                    pass

    # Tier 3: Empires game_dir loose files + Empires & HL2 VPKs
    lib = model_library
    if lib is None and gd_p is not None and gd_p.is_dir():
        lib = game_model_library(gd_p)
    if lib is not None:
        hit = _load_binaries_from_reader(
            norm, stem, "game_dir", "Game/VPK asset", lib._read_model_file, lib._read_material_file
        )
        if hit is not None:
            return hit

    raise StockPropScaleBakeError(
        f"Stock prop model '{norm}' not found across map folders, companion BSP, or Empires/HL2 VPKs"
    )


# ------------------------------------------------------------------ Cache Read/Write & Isolated Rebake


def _try_load_cached_stock_prop(
    variant_dir: Path,
    *,
    expected_cache_key: str,
    model_stem_posix: str,
    canonical_model_path: str,
    scale: float,
    variant_id: str,
) -> ScaledStockPropBakeResult | None:
    meta_path = variant_dir / BAKE_META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    if str(meta.get("cache_key") or "") != expected_cache_key:
        return None
    if int(meta.get("recipe_version", -1)) != STOCK_PROP_BAKE_RECIPE_VERSION:
        return None
    if str(meta.get("kind") or "") != "stock_prop":
        return None

    declared_files = meta.get("files")
    if not isinstance(declared_files, list) or not declared_files:
        return None
    pak_files: dict[str, bytes] = {}
    for rel_posix in declared_files:
        if not isinstance(rel_posix, str) or not rel_posix:
            return None
        if not rel_posix.lower().endswith(_ALLOWED_PAK_SUFFIXES):
            return None
        disk_path = variant_dir / Path(rel_posix).name
        if not disk_path.is_file():
            return None
        try:
            pak_files[rel_posix] = disk_path.read_bytes()
        except OSError:
            return None
    for req_suf in _REQUIRED_MODEL_SUFFIXES:
        if (model_stem_posix + req_suf) not in pak_files:
            return None

    bmin_raw = meta.get("bounds_min_hu") or [0.0, 0.0, 0.0]
    bmax_raw = meta.get("bounds_max_hu") or [0.0, 0.0, 0.0]
    return ScaledStockPropBakeResult(
        canonical_model_path=canonical_model_path,
        scale=scale,
        cache_key=expected_cache_key,
        variant_id=variant_id,
        model_path=f"{model_stem_posix}.mdl",
        cache_dir=variant_dir,
        cache_hit=True,
        bake_duration_seconds=0.0,
        pak_files=pak_files,
        hull_count=int(meta.get("hull_count", 0)),
        has_phy=bool(meta.get("has_phy", (model_stem_posix + ".phy") in pak_files)),
        skin_family_count=int(meta.get("skin_family_count", 1)),
        is_foliage=bool(meta.get("is_foliage", is_foliage_prop_model(canonical_model_path))),
        bounds_min_hu=(float(bmin_raw[0]), float(bmin_raw[1]), float(bmin_raw[2])),
        bounds_max_hu=(float(bmax_raw[0]), float(bmax_raw[1]), float(bmax_raw[2])),
        checksum=int(meta.get("checksum", 0)),
        origin_tier=str(meta.get("origin_tier") or "game_dir"),
    )


def bake_scaled_stock_prop(
    model_path: str,
    scale: float,
    *,
    skin: int = 0,
    kind_id: str | None = None,
    source_vmf_path: str | Path | None = None,
    bsp_path: str | Path | None = None,
    extra_asset_dirs: Sequence[str | Path] = (),
    cache_root: str | Path | None = None,
    game_dir: str | Path | None = None,
    model_library: GameModelLibrary | None = None,
    compiler_executable: str | Path | None = None,
    studiomdl_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
    configured_launcher: tuple[str, ...] | None = None,
    host_platform: str | None = None,
    timeout_seconds: float = 120.0,
    force_rebake: bool = False,
    compile_runner: Callable[[str, str, ScaledMprefabGeometry], dict[str, bytes]] | None = None,
    registry: StockPropBakeStatusRegistry | None = None,
    pre_resolved: ResolvedStockPropBinaries | None = None,
) -> ScaledStockPropBakeResult:
    """Resolve (from SHA-256 cache) or compile a scaled stock-prop variant via isolated ``studiomdl``."""

    t0 = monotonic()
    q_scale = validate_scalable_stock_prop(
        "prop_static",
        model_path,
        scale,
        skin=skin,
        require_model=True,
        strict_grid=False,
    )
    if is_identity_prop_scale(q_scale):
        raise StockPropScaleBakeError("Identity scale (1.00) uses the zero-overhead fast path without rebake")

    canonical = normalize_canonical_prop_model_path(model_path)
    reg = registry if registry is not None else _GLOBAL_STOCK_PROP_BAKE_REGISTRY
    resolved = (
        pre_resolved
        if pre_resolved is not None
        else resolve_stock_prop_model_binaries(
            canonical,
            source_vmf_path=source_vmf_path,
            bsp_path=bsp_path,
            extra_asset_dirs=extra_asset_dirs,
            game_dir=game_dir,
            model_library=model_library,
        )
    )
    cache_key = compute_scaled_stock_prop_cache_key(resolved.source_sha256, q_scale)
    variant_id = scaled_stock_prop_variant_id(canonical, q_scale, cache_key)
    qc_modelname = scaled_stock_prop_qc_modelname(canonical, q_scale, cache_key)
    baked_model_path = scaled_stock_prop_model_path(canonical, q_scale, cache_key)
    model_stem = baked_model_path[:-4]
    variant_dir = default_mprefab_bake_cache_root(cache_root) / variant_id
    foliage_flag = is_foliage_prop_model(canonical, kind_id=kind_id)

    if not force_rebake:
        cached = _try_load_cached_stock_prop(
            variant_dir,
            expected_cache_key=cache_key,
            model_stem_posix=model_stem,
            canonical_model_path=canonical,
            scale=q_scale,
            variant_id=variant_id,
        )
        if cached is not None:
            reg.set(canonical, q_scale, "cached", model_path_baked=cached.model_path, cache_key=cache_key)
            return ScaledStockPropBakeResult(
                canonical_model_path=cached.canonical_model_path,
                scale=cached.scale,
                cache_key=cached.cache_key,
                variant_id=cached.variant_id,
                model_path=cached.model_path,
                cache_dir=cached.cache_dir,
                cache_hit=True,
                bake_duration_seconds=monotonic() - t0,
                pak_files=cached.pak_files,
                hull_count=cached.hull_count,
                has_phy=cached.has_phy,
                skin_family_count=cached.skin_family_count,
                is_foliage=foliage_flag or cached.is_foliage,
                bounds_min_hu=cached.bounds_min_hu,
                bounds_max_hu=cached.bounds_max_hu,
                checksum=cached.checksum,
                origin_tier=resolved.origin_tier,
            )

    reg.set(canonical, q_scale, "baking", model_path_baked=baked_model_path, cache_key=cache_key)
    try:
        visual = extract_visual_geometry_from_bytes(
            resolved.mdl_bytes,
            resolved.vvd_bytes,
            resolved.vtx_bytes,
            label=canonical,
            force_non_opaque=resolved.has_alpha_material_hint or foliage_flag,
        )
        # Preserve nonsolid props strictly: if original has no .phy, compile NO collision model!
        collision = parse_phy_convex_hulls(resolved.phy_bytes) if resolved.phy_bytes is not None else None
        geom = scale_and_audit_mprefab_geometry(visual, collision, q_scale)

        if compile_runner is not None:
            compiled_files = dict(compile_runner(qc_modelname, variant_id, geom))
        else:
            sm_path = find_studiomdl_executable(
                game_dir=game_dir,
                compiler_executable=compiler_executable,
                explicit_studiomdl=studiomdl_executable,
            )
            if sm_path is None:
                raise StockPropScaleBakeError(
                    "studiomdl.exe not found (set Empires game_dir/bin or MAPIRE_STUDIOMDL_EXE)"
                )
            compiled_files = _run_studiomdl_isolated(
                qc_modelname=qc_modelname,
                variant_id=variant_id,
                geom=geom,
                studiomdl_path=sm_path,
                host_platform=host_platform or current_host_platform(),
                configured_launcher=configured_launcher,
                wine_executable=wine_executable,
                timeout_seconds=timeout_seconds,
            )

        # Zero texture bloat invariant: only compiled StudioMDL binaries belong in pak_files!
        clean_compiled = {
            rel.replace("\\", "/").lstrip("/").lower(): payload
            for rel, payload in compiled_files.items()
            if rel.replace("\\", "/").lstrip("/").lower().endswith(_ALLOWED_PAK_SUFFIXES)
        }
        expect_collision = geom.collision_vertices_f32 is not None
        if not expect_collision:
            clean_compiled.pop(model_stem + ".phy", None)

        expected_hulls = geom.collision_audit.hull_count if geom.collision_audit is not None else 0
        checksum, bmin, bmax, actual_hulls = _verify_compiled_model_binaries(
            clean_compiled,
            model_stem_posix=model_stem,
            expect_collision=expect_collision,
            expected_hull_count=expected_hulls,
        )
        skin_count = max(1, len(geom.skin_families))

        # Atomic cache commit: binaries first, bake_meta.json last as commit marker.
        variant_dir.mkdir(parents=True, exist_ok=True)
        for rel_posix, payload in sorted(clean_compiled.items()):
            atomic_write_bytes(variant_dir / Path(rel_posix).name, payload)
        meta_payload = {
            "kind": "stock_prop",
            "canonical_model_path": canonical,
            "scale": q_scale,
            "source_sha256": resolved.source_sha256,
            "cache_key": cache_key,
            "recipe_version": STOCK_PROP_BAKE_RECIPE_VERSION,
            "variant_id": variant_id,
            "model_path": baked_model_path,
            "checksum": checksum,
            "hull_count": actual_hulls,
            "has_phy": bool(expect_collision and (model_stem + ".phy") in clean_compiled),
            "skin_family_count": skin_count,
            "is_foliage": foliage_flag,
            "origin_tier": resolved.origin_tier,
            "bounds_min_hu": list(bmin),
            "bounds_max_hu": list(bmax),
            "files": sorted(clean_compiled.keys()),
        }
        atomic_write_text(
            variant_dir / BAKE_META_FILENAME,
            json.dumps(meta_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        reg.set(canonical, q_scale, "cached", model_path_baked=baked_model_path, cache_key=cache_key)
        return ScaledStockPropBakeResult(
            canonical_model_path=canonical,
            scale=q_scale,
            cache_key=cache_key,
            variant_id=variant_id,
            model_path=baked_model_path,
            cache_dir=variant_dir,
            cache_hit=False,
            bake_duration_seconds=monotonic() - t0,
            pak_files=clean_compiled,
            hull_count=actual_hulls,
            has_phy=bool(expect_collision and (model_stem + ".phy") in clean_compiled),
            skin_family_count=skin_count,
            is_foliage=foliage_flag,
            bounds_min_hu=bmin,
            bounds_max_hu=bmax,
            checksum=checksum,
            origin_tier=resolved.origin_tier,
        )
    except Exception as exc:
        reg.set(canonical, q_scale, "failed", model_path_baked=baked_model_path, cache_key=cache_key, error=str(exc))
        if isinstance(exc, (StockPropScaleBakeError, StockPropScaleError)):
            raise
        raise StockPropScaleBakeError(str(exc)) from exc


# ------------------------------------------------------------------ Batch Resolvers (Procedural & VMF)


def _bake_unique_stock_prop_batch(
    unique_reqs: Mapping[tuple[str, float], tuple[int, str | None]],
    **bake_kwargs: Any,
) -> ResolvedScaledStockPropBatch:
    overrides: dict[tuple[str, float], str] = {}
    extra_pak: dict[str, bytes] = {}
    foliage_paths: list[str] = []
    results: list[ScaledStockPropBakeResult] = []
    for (canon, q_scale), (skin, kind_id) in sorted(unique_reqs.items()):
        res = bake_scaled_stock_prop(canon, q_scale, skin=skin, kind_id=kind_id, **bake_kwargs)
        overrides[(canon, q_scale)] = res.model_path
        extra_pak.update(res.pak_files)
        if res.is_foliage and res.model_path not in foliage_paths:
            foliage_paths.append(res.model_path)
        results.append(res)
    return ResolvedScaledStockPropBatch(
        model_path_overrides=overrides,
        extra_pak_files=extra_pak,
        foliage_model_paths=tuple(sorted(foliage_paths)),
        results=tuple(results),
    )


def resolve_scaled_stock_props_for_procedural(
    state: Any,
    field: Any,
    profile: Any | None = None,
    *,
    cache_root: str | Path | None = None,
    game_dir: str | Path | None = None,
    compiler_executable: str | Path | None = None,
    studiomdl_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
    configured_launcher: tuple[str, ...] | None = None,
    host_platform: str | None = None,
    compile_runner: Callable[[str, str, ScaledMprefabGeometry], dict[str, bytes]] | None = None,
    registry: StockPropBakeStatusRegistry | None = None,
) -> ResolvedScaledStockPropBatch:
    """Resolve & deduplicate all scaled procedural/manual stock props (fast-path when all are 1.00)."""

    has_manual_scaled = any(not is_identity_prop_scale(p.scale) for p in state.manual_props)
    has_override_scaled = any(
        ov.replacement is not None and not is_identity_prop_scale(ov.replacement.scale)
        for ov in state.generated_prop_overrides
    )
    if not has_manual_scaled and not has_override_scaled:
        return ResolvedScaledStockPropBatch(
            model_path_overrides={}, extra_pak_files={}, foliage_model_paths=(), results=()
        )

    lprofile = landscape_profile(state.terrain_settings.style)
    ecology = lprofile.ecology
    prop_density = float(getattr(profile, "prop_density", 0.0)) if profile is not None else 0.0
    prop_seed_off = int(getattr(profile, "prop_seed_offset", 0)) if profile is not None else 0
    placements = all_prop_placements(
        state, field, PropSettings(density=prop_density, seed_offset=prop_seed_off)
    )

    unique_reqs: dict[tuple[str, float], tuple[int, str | None]] = {}
    half_w = float(field.world_width_hu) * 0.5 if field is not None else float(state.map_width_hu) * 0.5
    half_h = float(field.world_height_hu) * 0.5 if field is not None else float(state.map_height_hu) * 0.5
    for p in placements:
        sc = float(getattr(p, "scale", 1.0))
        if is_identity_prop_scale(sc):
            continue
        q_scale = quantize_stock_prop_scale(sc)
        decoded_path, decoded_id = decode_prop_model_ref(p.model_path)
        eff_allowed = effective_allowed_spawn_models(
            state.allowed_spawn_models, kind_id=p.kind_id, is_manual=(p.zone == "manual")
        )
        entry = resolve_prop_model(
            p.kind_id, p.variant, ecology=ecology, model_path=decoded_path, model_id=decoded_id,
            category_models=state.prop_category_models, allowed_spawn_models=eff_allowed,
            catalog_version=state.prop_catalog_version,
        )
        px_c = max(-half_w, min(half_w, float(p.x)))
        py_c = max(-half_h, min(half_h, float(p.y)))
        local_slope = _local_slope(field, px_c, py_c) if field is not None else 0.0
        entry = maybe_promote_tree_cluster(
            entry, kind_id=p.kind_id, zone=p.zone, variant=p.variant, slope=local_slope,
            px_clamped=px_c, py_clamped=py_c, half_w=half_w, half_h=half_h, ecology=ecology,
            explicit_model=decoded_path or decoded_id, category_models=state.prop_category_models,
            allowed_spawn_models=eff_allowed, catalog_version=state.prop_catalog_version,
        )
        canon = normalize_canonical_prop_model_path(entry.model)
        unique_reqs.setdefault((canon, q_scale), (int(entry.skin), p.kind_id))

    return _bake_unique_stock_prop_batch(
        unique_reqs,
        cache_root=cache_root, game_dir=game_dir, compiler_executable=compiler_executable,
        studiomdl_executable=studiomdl_executable, wine_executable=wine_executable,
        configured_launcher=configured_launcher, host_platform=host_platform,
        compile_runner=compile_runner, registry=registry,
    )


def _cordon_contains_origin(cordon: VmfCordonBox | None, origin: tuple[float, float, float] | None) -> bool:
    if cordon is None or not cordon.enabled or origin is None:
        return True
    return cordon.contains_point(origin, pad_hu=16.0)


def _load_base_prop_meta_from_vmf(
    source_vmf_path: Path,
    needed_hids: set[int],
) -> dict[int, tuple[str, str, int, tuple[float, float, float] | None]]:
    """Read ``(classname, model, skin, origin)`` for specific Hammer IDs from *source_vmf_path*."""

    out: dict[int, tuple[str, str, int, tuple[float, float, float] | None]] = {}
    if not needed_hids or not source_vmf_path.is_file():
        return out
    with c_numeric_locale():
        text = source_vmf_path.read_text(encoding="utf-8", errors="replace")
        vmf = VMF.parse(Keyvalues.parse(text, str(source_vmf_path)))
    for ent in vmf.entities:
        try:
            hid = int(ent.id)
        except (TypeError, ValueError):
            continue
        if hid not in needed_hids:
            continue
        cl = str(ent.get("classname", "") or "").strip()
        mdl = str(ent.get("model", "") or "").strip()
        skin = parse_prop_skin_index(ent.get("skin", "0"))
        orig = parse_vec3_opt(str(ent.get("origin", "") or ""))
        out[hid] = (cl, mdl, skin, orig)
    return out


def resolve_scaled_stock_props_for_vmf(
    source_vmf_path: str | Path,
    overlay: VmfOverlayDocument,
    *,
    base_by_hammer_id: Mapping[int, SceneObject] | None = None,
    bsp_path: str | Path | None = None,
    extra_asset_dirs: Sequence[str | Path] = (),
    apply_cordon: bool = False,
    cache_root: str | Path | None = None,
    game_dir: str | Path | None = None,
    compiler_executable: str | Path | None = None,
    studiomdl_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
    configured_launcher: tuple[str, ...] | None = None,
    host_platform: str | None = None,
    compile_runner: Callable[[str, str, ScaledMprefabGeometry], dict[str, bytes]] | None = None,
    registry: StockPropBakeStatusRegistry | None = None,
) -> ResolvedScaledStockPropBatch:
    """Resolve & deduplicate all scaled ``prop_static`` entities in a VMF overlay (Cordon-aware)."""

    deleted_hids = overlay.deleted_hammer_ids()
    scale_by_hid: dict[int, float] = {}
    move_origin_by_hid: dict[int, tuple[float, float, float]] = {}
    kv_by_hid: dict[int, dict[str, str]] = {}
    for ov in overlay.entity_overrides:
        if ov.hammer_id in deleted_hids:
            continue
        if ov.op == "scale" and ov.scale is not None and not is_identity_prop_scale(ov.scale):
            scale_by_hid[ov.hammer_id] = quantize_stock_prop_scale(ov.scale)
        elif ov.op == "move" and ov.origin is not None:
            move_origin_by_hid[ov.hammer_id] = ov.origin
        elif ov.op == "set_kv":
            d = kv_by_hid.setdefault(ov.hammer_id, {})
            for k, v in ov.values:
                d[str(k).lower()] = str(v)

    scaled_added = [
        e for e in overlay.added_entities if not is_identity_prop_scale(e.scale)
    ]
    if not scale_by_hid and not scaled_added:
        return ResolvedScaledStockPropBatch(
            model_path_overrides={}, extra_pak_files={}, foliage_model_paths=(), results=()
        )

    src_vmf = Path(source_vmf_path)
    cordon = overlay.cordon if (apply_cordon and overlay.cordon is not None and overlay.cordon.enabled) else None

    vmf_base_meta: dict[int, tuple[str, str, int, tuple[float, float, float] | None]] = {}
    missing_hids = {
        hid for hid in scale_by_hid if (base_by_hammer_id is None or hid not in base_by_hammer_id)
    }
    if missing_hids:
        vmf_base_meta = _load_base_prop_meta_from_vmf(src_vmf, missing_hids)

    unique_reqs: dict[tuple[str, float], tuple[int, str | None]] = {}
    for hid, q_scale in sorted(scale_by_hid.items()):
        if base_by_hammer_id is not None and hid in base_by_hammer_id:
            bobj = base_by_hammer_id[hid]
            cname = bobj.classname
            orig_mdl = bobj.model or ""
            orig_skin = parse_prop_skin_index(None, bobj.kv)
            eff_orig = move_origin_by_hid.get(hid, bobj.origin)
        elif hid in vmf_base_meta:
            cname, orig_mdl, orig_skin, base_orig = vmf_base_meta[hid]
            eff_orig = move_origin_by_hid.get(hid, base_orig)
        else:
            continue
        kv_patch = kv_by_hid.get(hid, {})
        eff_mdl = kv_patch.get("model") or orig_mdl
        eff_skin = parse_prop_skin_index(kv_patch.get("skin", orig_skin))
        if not _cordon_contains_origin(cordon, eff_orig):
            continue
        validate_scalable_stock_prop(cname, eff_mdl, q_scale, skin=eff_skin, require_model=True)
        canon = normalize_canonical_prop_model_path(eff_mdl)
        unique_reqs.setdefault((canon, q_scale), (eff_skin, None))

    for added in sorted(scaled_added, key=lambda e: e.entity_id):
        if not _cordon_contains_origin(cordon, added.origin):
            continue
        q_scale = quantize_stock_prop_scale(added.scale)
        eff_skin = parse_prop_skin_index(None, added.keyvalues)
        validate_scalable_stock_prop(added.classname, added.model, q_scale, skin=eff_skin, require_model=True)
        canon = normalize_canonical_prop_model_path(added.model)
        unique_reqs.setdefault((canon, q_scale), (eff_skin, None))

    return _bake_unique_stock_prop_batch(
        unique_reqs,
        source_vmf_path=src_vmf, bsp_path=bsp_path, extra_asset_dirs=extra_asset_dirs,
        cache_root=cache_root, game_dir=game_dir, compiler_executable=compiler_executable,
        studiomdl_executable=studiomdl_executable, wine_executable=wine_executable,
        configured_launcher=configured_launcher, host_platform=host_platform,
        compile_runner=compile_runner, registry=registry,
    )


def filter_stock_prop_pak_files_for_vmf(
    vmf_path: str | Path,
    extra_pak_files: Mapping[str, bytes],
) -> dict[str, bytes]:
    """Keep only ``models/mapire_scaled/sp_*`` pak binaries actually referenced in *vmf_path*."""

    if not extra_pak_files:
        return {}
    p = Path(vmf_path)
    if not p.is_file():
        return dict(extra_pak_files)
    text = p.read_text(encoding="utf-8", errors="replace")
    used_stems = {m.group(0).lower()[:-4] for m in _SCALED_STOCK_PROP_PATH_RE.finditer(text)}
    out: dict[str, bytes] = {}
    for rel, payload in extra_pak_files.items():
        low = rel.replace("\\", "/").lstrip("/").lower()
        if low.startswith("models/mapire_scaled/sp_"):
            if any(low.startswith(stem + ".") for stem in used_stems):
                out[rel] = payload
        else:
            out[rel] = payload
    return out


__all__ = [
    "ResolvedScaledStockPropBatch",
    "ResolvedStockPropBinaries",
    "ScaledStockPropBakeResult",
    "StockPropBakeStatusRegistry",
    "StockPropScaleBakeError",
    "bake_scaled_stock_prop",
    "compute_stock_prop_source_sha256",
    "filter_stock_prop_pak_files_for_vmf",
    "get_stock_prop_bake_status_registry",
    "resolve_scaled_stock_props_for_procedural",
    "resolve_scaled_stock_props_for_vmf",
    "resolve_stock_prop_model_binaries",
]
