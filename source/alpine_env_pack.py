"""Read-only discovery, auto-3D cliff-overhang embedding & Cycles asset bridge for ``Mountain Fortress``.

Consumes the external Cycles-baked alpine assets from sibling ``../mapire-asset-forge/dist/``
strictly **read-only** (never writing outside the Mapire repository or isolated temp staging
directories), and falls back cleanly with zero errors when the sibling repository is absent
(e.g. GitHub Actions CI or standalone releases).

Layer boundaries: ``source/`` module — imports ``core/`` and ``source/`` only (zero Qt, OpenGL,
``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Sequence

from core import HeightField, MprefabDefinition, Point2D, ProjectState, TerrainStyle
from core.terrain.alpine_geology import AlpineCliffOverhangPlacement, plan_alpine_cliff_overhangs
from core.terrain.cloud_abyss_ring import (
    ALPINE_CLOUD_BANK_ASSET_ID,
    ALPINE_VISTA_PEAK_ASSET_ID,
    CLOUD_ABYSS_HURT_TOP_Z_HU,
    CloudAbyssScenePlan,
    plan_cloud_abyss_scene,
)
from core.terrain.mountain_fortress import plan_mountain_fortress_layout
from .compiler.fs_utils import atomic_replace, safe_unlink
from .mprefab_bundle import (
    find_asset_forge_dist_dir,
    load_mprefab_bundle,
    load_mprefab_parsed_model,
    resolve_isolated_mprefab_compile_context,
    resolve_mprefab_fade_distances,
    stage_isolated_compile_game_dir,
)
from .skybox_2d import SKYBOX_FACE_SUFFIXES
from .vmf.document import VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

ALPINE_CLIFF_OVERHANG_IDS: tuple[str, ...] = (
    "alpine_cliff_overhang_01",
    "alpine_cliff_overhang_02",
)
ALPINE_SKYBOX_MPREFAB_IDS: tuple[str, ...] = (
    "alpine_vista_peak_01",
    "alpine_cloud_bank_01",
)
ALL_ALPINE_MPREFAB_IDS: tuple[str, ...] = (
    *ALPINE_CLIFF_OVERHANG_IDS,
    *ALPINE_SKYBOX_MPREFAB_IDS,
)

ALPINE_MOON_PACK_DIRNAME: str = "alpine_moon_env"
ALPINE_MOON_SKYNAME: str = "mapire_alpine_moon"
ALPINE_MOON_MATERIAL_PREFIX: str = "mapire_alpine_moon/"
ALPINE_MOON_MAIN_MATERIAL: str = "mapire_alpine_moon/blend_alpine_snow_slate_01"
ALPINE_MOON_ROAD_MATERIAL: str = "mapire_alpine_moon/blend_alpine_snow_road_01"
ALPINE_MOON_GLACIER_ICE_MATERIAL: str = "mapire_alpine_moon/alpine_glacier_ice_blend"
ALPINE_MOON_SKYBOX3D_MATERIAL: str = "mapire_alpine_moon/blend_alpine_snow_slate_01_skybox3d"
ALPINE_MOON_FARZ_MIN_HU: int = 65536
ALPINE_MOON_SEAMLESS_SKYBOX_3D_SCALE: float = (1.0 / 640.0) * (16.0 / 3.2)

_ALPINE_MOON_REQUIRED_MATERIAL_FILES: tuple[str, ...] = (
    "alpine_slate_01.vtf",
    "alpine_slate_01_normal.vtf",
    "alpine_snow_crust_01.vtf",
    "alpine_snow_crust_01_normal.vtf",
    "alpine_pass_road_01.vtf",
    "alpine_pass_road_01_normal.vtf",
    "alpine_snow_blendmodulate_01.vtf",
    "blend_alpine_snow_slate_01.vmt",
    "blend_alpine_snow_road_01.vmt",
)

# Env var allowing tests / CI to force offline fallback even when ../mapire-asset-forge exists locally.
DISABLE_EXTERNAL_ALPINE_PACK_ENV: str = "MAPIRE_DISABLE_EXTERNAL_ALPINE_PACK"


@dataclass(frozen=True)
class AlpineMoonEnvManifest:
    """Validated read-only manifest for the Cycles-baked ``alpine_moon_env`` pack."""

    pack_dir: Path
    pack_id: str
    skyname: str
    sun_pitch_degrees: float
    sun_yaw_degrees: float
    moon_elevation_deg: float
    moon_azimuth_deg: float
    sun_light: str
    ambient_light: str
    sun_light_hdr: str
    ambient_light_hdr: str
    sun_spread_angle: float
    env_sun_color: str
    fog_color: str
    fog_color2: str
    fog_start_hu: float
    fog_end_hu: float
    fog_max_density: float
    farz_min_hu: int
    skybox_total_bytes: int
    terrain_total_bytes: int
    total_game_assets_bytes: int


@dataclass(frozen=True)
class AlpineCustomPackBudget:
    """Custom pakfile byte budget summary for external high-end Cycles alpine assets."""

    pack_id: str
    available: bool
    skybox_bytes: int
    terrain_bytes: int
    mprefab_bytes: int
    total_bytes: int
    file_count: int
    mprefab_ids: tuple[str, ...] = ()

    @property
    def total_mb(self) -> float:
        return round(self.total_bytes / (1024.0 * 1024.0), 3)


@dataclass(frozen=True)
class AlpineMprefabBundleRef:
    """Cached read-only metadata for one discovered alpine ``.mprefab`` bundle."""

    asset_id: str
    bundle_path: Path
    model_path: str
    definition: MprefabDefinition
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]
    collision_mode: str
    mtime_ns: int


@dataclass(frozen=True)
class AutoAlpineMprefabInstance:
    """One resolved world-space instance of an auto-embedded alpine ``.mprefab`` asset."""

    asset_id: str
    bundle_path: Path
    model_path: str
    definition: MprefabDefinition
    x: float
    y: float
    z: float
    yaw_degrees: float
    skin: int = 0
    solid: int = 6
    scale: float = 1.0
    disableshadows: bool = False
    zone: str = "pass_wall"
    bounds_min_hu: tuple[float, float, float] = (-340.0, -140.0, -64.0)
    bounds_max_hu: tuple[float, float, float] = (340.0, 140.0, 544.0)


_BUNDLE_META_LOCK = threading.Lock()
_BUNDLE_META_CACHE: dict[tuple[str, int], AlpineMprefabBundleRef] = {}
_ENV_MANIFEST_LOCK = threading.Lock()
_ENV_MANIFEST_CACHE: dict[tuple[str, int], AlpineMoonEnvManifest | None] = {}


def find_alpine_asset_dist_dir(dist_dir: str | Path | None = None) -> Path | None:
    """Locate the read-only ``../mapire-asset-forge/dist`` folder (or ``None`` when absent/disabled)."""

    if dist_dir is not None:
        p = Path(dist_dir)
        return p.resolve() if p.is_dir() else None
    if os.environ.get(DISABLE_EXTERNAL_ALPINE_PACK_ENV, "").strip().lower() in ("1", "true", "yes"):
        return None
    return find_asset_forge_dist_dir()


def _alpine_moon_pack_dir(dist_dir: str | Path | None = None) -> Path | None:
    root = find_alpine_asset_dist_dir(dist_dir)
    if root is None:
        return None
    pack_dir = root / ALPINE_MOON_PACK_DIRNAME
    return pack_dir if pack_dir.is_dir() else None


def load_alpine_moon_manifest(dist_dir: str | Path | None = None) -> AlpineMoonEnvManifest | None:
    """Load and validate ``alpine_moon_env/env_manifest.json`` (read-only), or ``None`` if absent."""

    pack_dir = _alpine_moon_pack_dir(dist_dir)
    if pack_dir is None:
        return None
    manifest_path = pack_dir / "env_manifest.json"
    try:
        st = manifest_path.stat()
    except OSError:
        return None
    cache_key = (str(manifest_path.resolve()), int(st.st_mtime_ns))
    with _ENV_MANIFEST_LOCK:
        if cache_key in _ENV_MANIFEST_CACHE:
            return _ENV_MANIFEST_CACHE[cache_key]

    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        skyname = str(raw.get("skyname", ALPINE_MOON_SKYNAME)).strip() or ALPINE_MOON_SKYNAME
        sky_dir = pack_dir / "skybox" / "materials" / "skybox"
        mat_dir = pack_dir / "materials" / "mapire_alpine_moon"
        sky_ok = all(
            (sky_dir / f"{skyname}{face}.vtf").is_file() and (sky_dir / f"{skyname}{face}.vmt").is_file()
            for face in SKYBOX_FACE_SUFFIXES
        )
        mat_ok = all((mat_dir / fname).is_file() for fname in _ALPINE_MOON_REQUIRED_MATERIAL_FILES)
        if not (sky_ok and mat_ok):
            manifest: AlpineMoonEnvManifest | None = None
        else:
            le = raw.get("light_environment", {})
            rec = raw.get("recommended_rgb", {})
            fog = raw.get("env_fog_controller", {})
            sky_info = raw.get("skybox", {})
            ter_info = raw.get("terrain_materials", {})
            size_info = raw.get("size_summary", {})
            fog_c1 = str(fog.get("fogcolor") or rec.get("fog_color") or "28 51 73").strip()
            fog_c2 = str(rec.get("fog_color2") or "14 33 51").strip()
            manifest = AlpineMoonEnvManifest(
                pack_dir=pack_dir.resolve(),
                pack_id=str(raw.get("pack_id", ALPINE_MOON_PACK_DIRNAME)),
                skyname=skyname,
                sun_pitch_degrees=float(raw.get("sun_pitch", le.get("pitch", -26.0))),
                sun_yaw_degrees=float(raw.get("sun_yaw", 252.0)),
                moon_elevation_deg=float(raw.get("moon_elevation_deg", 26.0)),
                moon_azimuth_deg=float(raw.get("moon_azimuth_deg", 72.0)),
                sun_light=str(le.get("_light", "196 218 250 265")).strip(),
                ambient_light=str(le.get("_ambient", "46 68 112 125")).strip(),
                sun_light_hdr=str(le.get("_lightHDR", "196 218 250 210")).strip(),
                ambient_light_hdr=str(le.get("_ambientHDR", "46 68 112 95")).strip(),
                sun_spread_angle=float(le.get("SunSpreadAngle", 2.0)),
                env_sun_color=str(rec.get("env_sun_color", "224 236 255")).strip(),
                fog_color=fog_c1,
                fog_color2=fog_c2,
                fog_start_hu=float(fog.get("fogstart", 1600.0)),
                fog_end_hu=float(fog.get("fogend", 24000.0)),
                fog_max_density=float(fog.get("fogmaxdensity", 0.86)),
                farz_min_hu=max(ALPINE_MOON_FARZ_MIN_HU, int(fog.get("farz_min_hu", ALPINE_MOON_FARZ_MIN_HU))),
                skybox_total_bytes=int(sky_info.get("total_bytes", 0)),
                terrain_total_bytes=int(ter_info.get("total_bytes", 0)),
                total_game_assets_bytes=int(size_info.get("total_game_assets_bytes", 0)),
            )
    except (OSError, ValueError, TypeError, KeyError):
        manifest = None

    with _ENV_MANIFEST_LOCK:
        _ENV_MANIFEST_CACHE[cache_key] = manifest
    return manifest


def is_alpine_moon_env_available(dist_dir: str | Path | None = None) -> bool:
    """True when the read-only Cycles ``alpine_moon_env`` skybox + terrain pack is present."""

    return load_alpine_moon_manifest(dist_dir=dist_dir) is not None


def alpine_moon_skybox3d_vmt_text() -> str:
    """Return the Source-2013-DX9-safe 1:16 3D-skybox VMT twin for ``blend_alpine_snow_slate_01``.

    Avoids ``$seamless_scale`` whenever ``$blendmodulatetexture`` / tangent-space ``$bumpmap``
    are active so Source 2013 DX9 never disables blend modulation or normal maps.
    """

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        '\t"$basetexture" "mapire_alpine_moon/alpine_snow_crust_01"\n'
        '\t"$basetexture2" "mapire_alpine_moon/alpine_slate_01"\n'
        '\t"$basetexturetransform" "center .5 .5 scale 5 5 rotate 0 translate 0 0"\n'
        '\t"$basetexturetransform2" "center .5 .5 scale 5 5 rotate 0 translate 0 0"\n'
        '\t"$blendmodulatetexture" "mapire_alpine_moon/alpine_snow_blendmodulate_01"\n'
        '\t"$surfaceprop" "snow"\n'
        '\t"$surfaceprop2" "rock"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def _norm_mat_key(name: str, ext: str) -> str:
    key = name.replace("\\", "/").strip().lstrip("/").lower()
    if key.startswith("materials/"):
        key = key[len("materials/"):]
    if key.endswith(ext):
        key = key[: -len(ext)]
    return key


def _resolve_alpine_moon_asset_path(
    name: str,
    ext: str,
    dist_dir: str | Path | None = None,
) -> tuple[str, Path | None]:
    key = _norm_mat_key(name, ext)
    if not (key.startswith(ALPINE_MOON_MATERIAL_PREFIX) or key.startswith(f"skybox/{ALPINE_MOON_SKYNAME}")):
        return key, None
    manifest = load_alpine_moon_manifest(dist_dir=dist_dir)
    if key.startswith(ALPINE_MOON_MATERIAL_PREFIX):
        rel = key[len(ALPINE_MOON_MATERIAL_PREFIX):]
        if manifest is not None and (cand := manifest.pack_dir / "materials" / "mapire_alpine_moon" / f"{rel}{ext}").is_file():
            return key, cand
        from .alpine_brush_pack import resolve_alpine_brush_material_path

        return key, resolve_alpine_brush_material_path(rel, ext, dist_dir=dist_dir)
    if manifest is None:
        return key, None
    return key, manifest.pack_dir / "skybox" / "materials" / "skybox" / f"{key[len('skybox/'):]}{ext}"


def read_alpine_moon_vmt_text(material_name: str, *, dist_dir: str | Path | None = None) -> str | None:
    """Read a VMT from the read-only ``alpine_moon_env`` pack (or its 3D-skybox twin)."""

    key, candidate = _resolve_alpine_moon_asset_path(material_name, ".vmt", dist_dir=dist_dir)
    if key == ALPINE_MOON_SKYBOX3D_MATERIAL and load_alpine_moon_manifest(dist_dir=dist_dir) is not None:
        return alpine_moon_skybox3d_vmt_text()
    if candidate is None or not candidate.is_file():
        return None
    try:
        text = candidate.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = candidate.read_text(encoding="latin-1", errors="replace")
    except OSError:
        return None
    if key == ALPINE_MOON_ROAD_MATERIAL:
        from .alpine_fortress_dressing import rewrite_alpine_road_vmt

        return rewrite_alpine_road_vmt(text)
    return text


def read_alpine_moon_vtf_bytes(texture_name: str, *, dist_dir: str | Path | None = None) -> bytes | None:
    """Read raw VTF bytes from the read-only ``alpine_moon_env`` pack (terrain or skybox)."""

    key, candidate = _resolve_alpine_moon_asset_path(texture_name, ".vtf", dist_dir=dist_dir)
    if candidate is None or not candidate.is_file():
        return None
    try:
        if key == f"{ALPINE_MOON_MATERIAL_PREFIX}alpine_pass_road_01":
            slate_path = candidate.parent / "alpine_slate_01.vtf"
            if slate_path.is_file():
                from .alpine_fortress_dressing import build_isotropic_alpine_road_vtf

                return build_isotropic_alpine_road_vtf(slate_path.read_bytes())
        return candidate.read_bytes()
    except OSError:
        return None


def list_alpine_moon_material_names(*, dist_dir: str | Path | None = None) -> tuple[str, ...]:
    """Return sorted material names provided by ``alpine_moon_env`` and the alpine brush pack."""

    from .alpine_brush_pack import list_alpine_custom_vmt_paths

    names = {mat_name for mat_name, _ in list_alpine_custom_vmt_paths(dist_dir=dist_dir)}
    manifest = load_alpine_moon_manifest(dist_dir=dist_dir)
    if manifest is not None:
        names.add(ALPINE_MOON_SKYBOX3D_MATERIAL)
        for face in SKYBOX_FACE_SUFFIXES:
            names.add(f"skybox/{manifest.skyname}{face}")
    return tuple(sorted(names))


def collect_alpine_moon_env_files(*, dist_dir: str | Path | None = None) -> dict[str, bytes]:
    """Return all game-relative ``materials/...`` files of ``alpine_moon_env`` as ``{rel_posix: bytes}``."""

    manifest = load_alpine_moon_manifest(dist_dir=dist_dir)
    if manifest is None:
        return {}
    files: dict[str, bytes] = {}
    sky_dir = manifest.pack_dir / "skybox" / "materials" / "skybox"
    for face in SKYBOX_FACE_SUFFIXES:
        for ext in (".vtf", ".vmt"):
            src = sky_dir / f"{manifest.skyname}{face}{ext}"
            if src.is_file():
                files[f"materials/skybox/{manifest.skyname}{face}{ext}".lower()] = src.read_bytes()
    mat_dir = manifest.pack_dir / "materials" / "mapire_alpine_moon"
    if mat_dir.is_dir():
        from .alpine_fortress_dressing import build_isotropic_alpine_road_vtf, rewrite_alpine_road_vmt

        slate_src = mat_dir / "alpine_slate_01.vtf"
        slate_bytes = slate_src.read_bytes() if slate_src.is_file() else None
        for src in sorted(mat_dir.iterdir()):
            if src.is_file() and src.suffix.lower() in (".vtf", ".vmt"):
                rel = f"materials/mapire_alpine_moon/{src.name.lower()}"
                lname = src.name.lower()
                if lname == "blend_alpine_snow_road_01.vmt":
                    payload = rewrite_alpine_road_vmt(src.read_text(encoding="utf-8", errors="replace")).encode("utf-8")
                elif lname == "alpine_pass_road_01.vtf" and slate_bytes is not None:
                    payload = build_isotropic_alpine_road_vtf(slate_bytes)
                else:
                    payload = src.read_bytes()
                files[rel] = payload
    files[f"materials/{ALPINE_MOON_SKYBOX3D_MATERIAL}.vmt"] = alpine_moon_skybox3d_vmt_text().encode("utf-8")
    from .alpine_brush_pack import collect_alpine_brush_pack_files

    for rel, payload in collect_alpine_brush_pack_files(dist_dir=dist_dir).items():
        files.setdefault(rel, payload)
    return files


def stage_alpine_moon_env_assets(
    staging_root: str | Path,
    *,
    dist_dir: str | Path | None = None,
) -> tuple[Path, ...]:
    """Atomically stage all ``alpine_moon_env`` skybox & terrain files inside an isolated staging dir."""

    entries = collect_alpine_moon_env_files(dist_dir=dist_dir)
    if not entries:
        return ()
    root = Path(staging_root)
    written: list[Path] = []
    for rel, payload in sorted(entries.items()):
        target = root / Path(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.is_file() and target.read_bytes() == payload):
            fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                atomic_replace(tmp_path, target)
            except BaseException:
                safe_unlink(tmp_path, ignore_errors=True)
                raise
        written.append(target)
    return tuple(written)


def should_activate_alpine_moon_env(
    state: ProjectState,
    *,
    dist_dir: str | Path | None = None,
) -> bool:
    """True when ``Mountain Fortress`` should activate ``alpine_moon_env`` without clobbering overrides."""

    if state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS:
        return False
    if state.skybox is not None:
        return False
    if state.textures is not None and state.textures.atmosphere is not None:
        return False
    return is_alpine_moon_env_available(dist_dir=dist_dir)


def apply_alpine_moon_env_profile(
    profile: Any,
    state: ProjectState,
    *,
    soundscape: str | None = None,
    dist_dir: str | Path | None = None,
) -> Any:
    """Return ``profile`` configured with ``alpine_moon_env`` when active, else unchanged."""

    if not should_activate_alpine_moon_env(state, dist_dir=dist_dir):
        return profile
    manifest = load_alpine_moon_manifest(dist_dir=dist_dir)
    if manifest is None:
        return profile
    from .alpine_fortress_dressing import (
        ALPINE_POLAR_NIGHT_AMBIENT,
        ALPINE_POLAR_NIGHT_AMBIENT_HDR,
        ALPINE_POLAR_NIGHT_SHADOW_COLOR,
        ALPINE_TONEMAP_BLOOM_SCALE,
        ALPINE_TONEMAP_MAX_EXPOSURE,
        ALPINE_TONEMAP_MIN_EXPOSURE,
    )

    updates: dict[str, Any] = {
        "skyname": manifest.skyname,
        "sun_pitch_degrees": float(manifest.sun_pitch_degrees),
        "sun_yaw_degrees": float(manifest.sun_yaw_degrees),
        "sun_light": manifest.sun_light,
        "ambient_light": ALPINE_POLAR_NIGHT_AMBIENT,
        "sun_light_hdr": manifest.sun_light_hdr,
        "ambient_light_hdr": ALPINE_POLAR_NIGHT_AMBIENT_HDR,
        "sun_spread_angle": float(manifest.sun_spread_angle),
        "env_sun_enabled": False,
        "env_sun_color": manifest.env_sun_color,
        "fog_enabled": True,
        "fog_color": manifest.fog_color,
        "fog_color2": manifest.fog_color2,
        "fog_start_hu": float(manifest.fog_start_hu),
        "fog_end_hu": float(manifest.fog_end_hu),
        "fog_max_density": float(manifest.fog_max_density),
        "farz_min_hu": int(manifest.farz_min_hu),
        "preserve_fog_distances": True,
        "shadow_color": ALPINE_POLAR_NIGHT_SHADOW_COLOR,
        "tonemap_min_exposure": ALPINE_TONEMAP_MIN_EXPOSURE,
        "tonemap_max_exposure": ALPINE_TONEMAP_MAX_EXPOSURE,
        "tonemap_bloom_scale": ALPINE_TONEMAP_BLOOM_SCALE,
    }
    if soundscape is not None:
        updates["soundscape"] = soundscape
    return replace(profile, **updates)


def should_use_alpine_moon_terrain_materials(
    state: ProjectState,
    *,
    dist_dir: str | Path | None = None,
) -> bool:
    """True when ``Mountain Fortress`` should use the 1K Cycles terrain materials (no user slot override)."""

    if state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS:
        return False
    if state.textures is not None and state.textures.has_surface_overrides():
        return False
    return is_alpine_moon_env_available(dist_dir=dist_dir)


def _load_bundle_ref(bundle_path: Path) -> AlpineMprefabBundleRef | None:
    try:
        st = bundle_path.stat()
    except OSError:
        return None
    key = (str(bundle_path.resolve()), int(st.st_mtime_ns))
    with _BUNDLE_META_LOCK:
        cached = _BUNDLE_META_CACHE.get(key)
        if cached is not None:
            return cached
    try:
        loaded = load_mprefab_bundle(bundle_path)
    except Exception:
        return None
    defn = loaded.definition
    ref = AlpineMprefabBundleRef(
        asset_id=defn.asset_id,
        bundle_path=bundle_path.resolve(),
        model_path=defn.model_path.replace("\\", "/").lstrip("/").lower(),
        definition=defn,
        bounds_min_hu=defn.bounds_min_hu,
        bounds_max_hu=defn.bounds_max_hu,
        collision_mode=defn.collision_mode,
        mtime_ns=int(st.st_mtime_ns),
    )
    with _BUNDLE_META_LOCK:
        _BUNDLE_META_CACHE[key] = ref
    return ref


def discover_alpine_mprefab_bundles(
    asset_ids: tuple[str, ...] = ALL_ALPINE_MPREFAB_IDS,
    *,
    dist_dir: str | Path | None = None,
) -> dict[str, AlpineMprefabBundleRef]:
    """Discover available read-only alpine ``.mprefab`` bundles in ``../mapire-asset-forge/dist``."""

    root = find_alpine_asset_dist_dir(dist_dir)
    if root is None:
        return {}
    found: dict[str, AlpineMprefabBundleRef] = {}
    for asset_id in asset_ids:
        for cand in (root / f"{asset_id}.mprefab", root / asset_id):
            if cand.exists():
                ref = _load_bundle_ref(cand)
                if ref is not None:
                    found[asset_id] = ref
                    break
    return found


def load_alpine_mprefab_parsed_model(
    model_path: str,
    *,
    skin: int = 0,
    max_texture_px: int = 512,
    dist_dir: str | Path | None = None,
) -> Any | None:
    """Decode a StudioMDL ``ParsedModel`` from an available read-only alpine ``.mprefab`` bundle."""

    norm = model_path.replace("\\", "/").lstrip("/").lower()
    if "alpine_" not in norm:
        return None
    from core.terrain.alpine_fortress_layout import FORTRESS_PACK_ASSET_IDS

    bundles = discover_alpine_mprefab_bundles((*ALL_ALPINE_MPREFAB_IDS, *FORTRESS_PACK_ASSET_IDS), dist_dir=dist_dir)
    for ref in bundles.values():
        if ref.model_path == norm:
            return load_mprefab_parsed_model(
                ref.bundle_path,
                model_path=ref.model_path,
                skin=max(0, int(skin)),
                max_texture_px=max(64, int(max_texture_px)),
            )
    return None


def resolve_auto_alpine_cliff_overhangs(
    state: ProjectState,
    field: HeightField,
    *,
    dist_dir: str | Path | None = None,
    max_pairs: int = 16,
) -> tuple[AutoAlpineMprefabInstance, ...]:
    """Resolve symmetric hangar-flanking & sheer-cliff ``alpine_cliff_overhang_01/02`` instances."""

    from .alpine_fortress_dressing import resolve_fortress_cliff_overhang_instances

    return resolve_fortress_cliff_overhang_instances(state, field, dist_dir=dist_dir, max_pairs=max_pairs)


def materialize_auto_alpine_cliff_overhangs_vmf(
    state: ProjectState,
    field: HeightField,
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    z_offset_hu: float = 0.0,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
    max_prop_budget: int = 256,
    dist_dir: str | Path | None = None,
) -> tuple[VMFEntity, ...]:
    """Emit VMF ``prop_static`` entities for auto-embedded 3D cliff overhangs (Preview = Export)."""

    if max_prop_budget <= 0:
        return ()
    instances = resolve_auto_alpine_cliff_overhangs(state, field, dist_dir=dist_dir)
    if not instances:
        return ()
    from .mprefab_export import build_mprefab_info_lighting_entity

    entities: list[VMFEntity] = []
    for inst in instances[: max(0, int(max_prop_budget))]:
        fade_min, fade_max = resolve_mprefab_fade_distances(
            inst.definition, fog_end_hu=fog_end_hu, fog_max_density=float(fog_max_density),
        )
        prop_id = ids.allocate()
        wz = inst.z + float(z_offset_hu)
        props_list: list[tuple[str, str]] = [
            ("model", inst.model_path),
            ("origin", f"{format_float(inst.x)} {format_float(inst.y)} {format_float(wz)}"),
            ("angles", f"0 {format_float(inst.yaw_degrees % 360.0)} 0"),
            ("skin", str(int(inst.skin))),
            ("solid", str(int(inst.solid))),
            ("disableshadows", "1" if inst.disableshadows else "0"),
            ("disableselfshadowing", "0"),
            ("ignorenormals", "0"),
            ("disablevertexlighting", "0"),
            ("fademindist", format_float(fade_min)),
            ("fademaxdist", format_float(fade_max)),
            ("fadescale", "1"),
        ]
        light_pair = build_mprefab_info_lighting_entity(
            ids=ids, prop_entity_id=prop_id, asset_id=inst.asset_id,
            origin_xyz=(inst.x, inst.y, wz), yaw_degrees=inst.yaw_degrees,
            bounds_min_hu=inst.bounds_min_hu, bounds_max_hu=inst.bounds_max_hu, visgroup_id=visgroup_id,
        )
        if light_pair is not None:
            props_list.append(("lightingorigin", light_pair[0]))
            entities.append(light_pair[1])
        entities.append(
            VMFEntity(entity_id=prop_id, classname="prop_static", properties=tuple(props_list), solids=(), visgroup_id=visgroup_id)
        )
    return tuple(entities)


def _skybox_prop_entity(
    ids: DeterministicIdAllocator,
    model_path: str,
    ox: float,
    oy: float,
    oz: float,
    yaw_degrees: float,
    *,
    unlit_cloud: bool,
    visgroup_id: int | None,
) -> VMFEntity:
    flag = "1" if unlit_cloud else "0"
    return VMFEntity(
        entity_id=ids.allocate(),
        classname="prop_static",
        properties=(
            ("model", model_path),
            ("origin", f"{format_float(ox)} {format_float(oy)} {format_float(oz)}"),
            ("angles", f"0 {format_float(yaw_degrees % 360.0)} 0"),
            ("skin", "0"),
            ("solid", "0"),
            ("fademindist", "-1"),
            ("fademaxdist", "0"),
            ("fadescale", "1"),
            ("disableshadows", "1"),
            ("disableselfshadowing", flag),
            ("ignorenormals", flag),
        ),
        visgroup_id=visgroup_id,
    )


def materialize_cloud_abyss_skybox_props_vmf(
    cloud_plan: CloudAbyssScenePlan,
    *,
    sky_z: float,
    scale: float,
    z_offset_hu: float,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    dist_dir: str | Path | None = None,
) -> tuple[VMFEntity, ...]:
    """Emit 1:16 ``prop_static`` entities in ``sky_camera`` space for Cloud Abyss peaks & clouds."""

    bundles = discover_alpine_mprefab_bundles(ALPINE_SKYBOX_MPREFAB_IDS, dist_dir=dist_dir)
    if not bundles:
        return ()
    inv_scale = 1.0 / max(float(scale), 1e-6)
    z_off = float(z_offset_hu)
    entities: list[VMFEntity] = []
    for asset_id, items, is_cloud in (
        (ALPINE_VISTA_PEAK_ASSET_ID, cloud_plan.vista_peaks, False),
        (ALPINE_CLOUD_BANK_ASSET_ID, cloud_plan.cloud_banks, True),
    ):
        ref = bundles.get(asset_id)
        if ref is None:
            continue
        for item in items:
            entities.append(
                _skybox_prop_entity(
                    ids,
                    ref.model_path,
                    item.x_hu * inv_scale,
                    item.y_hu * inv_scale,
                    float(sky_z) + (item.z_hu + z_off) * inv_scale,
                    item.yaw_degrees,
                    unlit_cloud=is_cloud,
                    visgroup_id=visgroup_id,
                )
            )
    return tuple(entities)


def build_alpine_abyss_trigger_hurt_entity(
    field: HeightField,
    *,
    ids: DeterministicIdAllocator,
    z_offset_hu: float = 0.0,
    visgroup_id: int | None = None,
    targetname: str = "tg_alpine_abyss_hurt",
    top_z_world_hu: float | None = None,
) -> VMFEntity:
    """Emit a deep-abyss ``trigger_hurt`` brush volume beneath ``Mountain Fortress`` cliffs."""

    from .vmf.brush import box_solid

    hx, hy = float(field.world_width_hu) * 0.5, float(field.world_height_hu) * 0.5
    top_z = (
        float(top_z_world_hu)
        if top_z_world_hu is not None
        else float(CLOUD_ABYSS_HURT_TOP_Z_HU) + float(z_offset_hu)
    )
    bot_z = min(float(field.values.min()) + float(z_offset_hu) - 320.0, top_z - 512.0)
    ent_id = ids.allocate()
    solid_first_id = ids.allocate()
    for _ in range(6):
        ids.allocate()
    brush = box_solid(
        next_id=solid_first_id, min_x_hu=-hx, max_x_hu=hx, min_y_hu=-hy, max_y_hu=hy,
        min_z_hu=bot_z, max_z_hu=top_z, material="TOOLS/TOOLSTRIGGER",
    )
    return VMFEntity(
        entity_id=ent_id,
        classname="trigger_hurt",
        properties=(
            ("targetname", str(targetname)), ("damage", "500"), ("damagecap", "500"),
            ("damagetype", "32"), ("damagemodel", "0"), ("nodmgforce", "0"),
            ("StartDisabled", "0"), ("spawnflags", "1"),
        ),
        solids=(brush,),
        visgroup_id=visgroup_id,
    )


def _auto_instance_from_ref(
    ref: AlpineMprefabBundleRef,
    x: float,
    y: float,
    z: float,
    yaw_degrees: float,
    *,
    zone: str,
    scale: float = 1.0,
    solid: int = 0,
    disableshadows: bool = True,
) -> AutoAlpineMprefabInstance:
    return AutoAlpineMprefabInstance(
        asset_id=ref.asset_id, bundle_path=ref.bundle_path, model_path=ref.model_path,
        definition=ref.definition, x=float(x), y=float(y), z=float(z),
        yaw_degrees=float(yaw_degrees) % 360.0, skin=0, solid=int(solid), scale=float(scale),
        disableshadows=bool(disableshadows), zone=zone,
        bounds_min_hu=ref.bounds_min_hu, bounds_max_hu=ref.bounds_max_hu,
    )


def resolve_cloud_abyss_preview_instances(
    state: ProjectState,
    field: HeightField,
    *,
    fog_end_hu: float = 24000.0,
    scale: float = 16.0,
    dist_dir: str | Path | None = None,
) -> tuple[AutoAlpineMprefabInstance, ...]:
    """Resolve world-scale 3D-viewport preview instances for Cloud Abyss peaks & cloud banks."""

    if state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS or not bool(getattr(state, "skybox_3d_enabled", True)):
        return ()
    bundles = discover_alpine_mprefab_bundles(ALPINE_SKYBOX_MPREFAB_IDS, dist_dir=dist_dir)
    if not bundles:
        return ()
    manifest = load_alpine_moon_manifest(dist_dir=dist_dir)
    moon_az = manifest.moon_azimuth_deg if manifest is not None else 72.0
    cloud_plan = plan_cloud_abyss_scene(field, seed=int(state.seed), fog_end_hu=float(fog_end_hu), moon_azimuth_deg=moon_az)
    out: list[AutoAlpineMprefabInstance] = []
    for asset_id, items, zone in (
        (ALPINE_VISTA_PEAK_ASSET_ID, cloud_plan.vista_peaks, "skybox_peak"),
        (ALPINE_CLOUD_BANK_ASSET_ID, cloud_plan.cloud_banks, "skybox_cloud"),
    ):
        ref = bundles.get(asset_id)
        if ref is None:
            continue
        for item in items:
            out.append(_auto_instance_from_ref(ref, item.x_hu, item.y_hu, item.z_hu, item.yaw_degrees, zone=zone, scale=scale))
    return tuple(out)


def collect_auto_alpine_mprefab_bundle_paths(
    state: ProjectState,
    *,
    dist_dir: str | Path | None = None,
) -> tuple[Path, ...]:
    """Return deduplicated ``.mprefab`` paths automatically embedded by ``Mountain Fortress``."""

    if state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS:
        return ()
    wanted = (
        ALL_ALPINE_MPREFAB_IDS
        if bool(getattr(state, "skybox_3d_enabled", True))
        else ALPINE_CLIFF_OVERHANG_IDS
    )
    bundles = discover_alpine_mprefab_bundles(wanted, dist_dir=dist_dir)
    return tuple(sorted({ref.bundle_path for ref in bundles.values()}))


def resolve_alpine_compile_context(
    state: ProjectState,
    real_game_dir: Path,
    staging_parent_dir: Path,
    user_bundle_paths: Sequence[Path],
    launcher: Sequence[str],
    base_pak_roots: Sequence[Path],
    *,
    dist_dir: str | Path | None = None,
    extra_game_files: dict[str, bytes] | None = None,
) -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    """Stage isolated compile game dir for user ``.mprefab``s + automatic alpine Cycles assets.

    Guarantees 0 writes to ``real_game_dir`` while giving VBSP/VVIS/VRAD and ``pack_custom_assets``
    full access to ``alpine_moon_env`` skybox/terrain assets and all 4 alpine ``.mprefab`` bundles.
    """

    auto_bundles = collect_auto_alpine_mprefab_bundle_paths(state, dist_dir=dist_dir)
    seen: set[Path] = set()
    merged_bundles: list[Path] = []
    for raw in (*user_bundle_paths, *auto_bundles):
        resolved = Path(raw).resolve()
        if resolved not in seen:
            seen.add(resolved)
            merged_bundles.append(resolved)

    from .alpine_brush_pack import project_state_uses_alpine_materials

    need_moon_env = is_alpine_moon_env_available(dist_dir=dist_dir) and (
        project_state_uses_alpine_materials(state)
        or should_activate_alpine_moon_env(state, dist_dir=dist_dir)
        or should_use_alpine_moon_terrain_materials(state, dist_dir=dist_dir)
    )
    if not merged_bundles and not need_moon_env and not extra_game_files:
        return resolve_isolated_mprefab_compile_context(
            real_game_dir, staging_parent_dir, (), launcher, base_pak_roots
        )

    uses_wine = any("wine" in arg.lower() for arg in launcher)
    stage = stage_isolated_compile_game_dir(
        real_game_dir=real_game_dir,
        staging_game_dir=staging_parent_dir / "_mprefab_game",
        bundle_paths=tuple(merged_bundles),
        uses_wine=uses_wine,
        extra_game_files=extra_game_files,
    )
    if need_moon_env:
        stage_alpine_moon_env_assets(stage.staging_game_dir, dist_dir=dist_dir)
    return stage.staging_game_dir, (stage.staging_game_dir, *base_pak_roots), stage.bundle_paths


def estimate_alpine_custom_pack_budget(
    state: ProjectState,
    *,
    dist_dir: str | Path | None = None,
) -> AlpineCustomPackBudget | None:
    """Return custom BSP pakfile byte accounting for ``Mountain Fortress`` Cycles assets."""

    if state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS:
        return None
    env_files = (
        collect_alpine_moon_env_files(dist_dir=dist_dir)
        if (
            should_activate_alpine_moon_env(state, dist_dir=dist_dir)
            or should_use_alpine_moon_terrain_materials(state, dist_dir=dist_dir)
        )
        else {}
    )
    skybox_bytes = sum(len(data) for rel, data in env_files.items() if rel.startswith("materials/skybox/"))
    terrain_bytes = sum(len(data) for rel, data in env_files.items() if rel.startswith("materials/mapire_alpine_moon/"))

    bundles = discover_alpine_mprefab_bundles(
        ALL_ALPINE_MPREFAB_IDS if bool(getattr(state, "skybox_3d_enabled", True)) else ALPINE_CLIFF_OVERHANG_IDS,
        dist_dir=dist_dir,
    )
    mprefab_files: dict[str, bytes] = {}
    if bundles:
        from .mprefab_bundle import list_mprefab_game_files

        for ref in bundles.values():
            for rel, payload in list_mprefab_game_files(ref.bundle_path).items():
                mprefab_files[rel] = payload
    mprefab_bytes = sum(len(data) for data in mprefab_files.values())
    all_keys = set(env_files) | set(mprefab_files)
    total_bytes = skybox_bytes + terrain_bytes + mprefab_bytes
    return AlpineCustomPackBudget(
        pack_id=ALPINE_MOON_PACK_DIRNAME,
        available=bool(all_keys),
        skybox_bytes=skybox_bytes,
        terrain_bytes=terrain_bytes,
        mprefab_bytes=mprefab_bytes,
        total_bytes=total_bytes,
        file_count=len(all_keys),
        mprefab_ids=tuple(sorted(bundles.keys())),
    )


__all__ = [
    "ALL_ALPINE_MPREFAB_IDS",
    "ALPINE_CLIFF_OVERHANG_IDS",
    "ALPINE_MOON_FARZ_MIN_HU",
    "ALPINE_MOON_GLACIER_ICE_MATERIAL",
    "ALPINE_MOON_MAIN_MATERIAL",
    "ALPINE_MOON_MATERIAL_PREFIX",
    "ALPINE_MOON_PACK_DIRNAME",
    "ALPINE_MOON_ROAD_MATERIAL",
    "ALPINE_MOON_SKYBOX3D_MATERIAL",
    "ALPINE_MOON_SKYNAME",
    "ALPINE_SKYBOX_MPREFAB_IDS",
    "AlpineCustomPackBudget",
    "AlpineMoonEnvManifest",
    "AlpineMprefabBundleRef",
    "AutoAlpineMprefabInstance",
    "DISABLE_EXTERNAL_ALPINE_PACK_ENV",
    "alpine_moon_skybox3d_vmt_text",
    "apply_alpine_moon_env_profile",
    "build_alpine_abyss_trigger_hurt_entity",
    "collect_alpine_moon_env_files",
    "collect_auto_alpine_mprefab_bundle_paths",
    "discover_alpine_mprefab_bundles",
    "estimate_alpine_custom_pack_budget",
    "find_alpine_asset_dist_dir",
    "is_alpine_moon_env_available",
    "list_alpine_moon_material_names",
    "load_alpine_moon_manifest",
    "load_alpine_mprefab_parsed_model",
    "materialize_auto_alpine_cliff_overhangs_vmf",
    "materialize_cloud_abyss_skybox_props_vmf",
    "read_alpine_moon_vmt_text",
    "read_alpine_moon_vtf_bytes",
    "resolve_alpine_compile_context",
    "resolve_auto_alpine_cliff_overhangs",
    "resolve_cloud_abyss_preview_instances",
    "should_activate_alpine_moon_env",
    "should_use_alpine_moon_terrain_materials",
    "stage_alpine_moon_env_assets",
]
