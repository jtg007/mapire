"""True-to-game GPU preview asset loader for loaded Source VMFs (D-160b).

Reuses the D-158 VTF/VMT/StudioMDL pipeline (``source/vtf_read.py``,
``source/mdl_read.py``, ``source/material_catalog.py``, ``source/terrain_materials.py``)
with 3-tier asset lookup (map asset folder -> companion ``.bsp`` pakfile ->
Empires client VPKs + ``hl2_textures_dir.vpk``) and semantic Empires-VPK
texture fallbacks when custom community materials are not packed beside the VMF.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import zipfile

import numpy as np
from PIL import Image
from srctools.bsp import BSP

from core.scene import SceneBackend, SceneObject, TriangleMeshData, VmfOverlaySceneBackend, resolve_vmf_atmosphere

from ..game_paths import find_empires_game_dir
from ..material_catalog import MaterialCatalog, read_vpk_directory
from ..mdl_read import GameModelLibrary, ScopedModelLibrary, game_model_library
from ..preview_assets import PropInstance, SkyboxCubemap
from ..terrain_appearance import SUN_GAIN_PER_BRIGHTNESS, AMBIENT_GAIN_PER_BRIGHTNESS, parse_blend_material, AppearanceError
from ..terrain_materials import (
    ALPINE_ROAD_BASETEXTURE2,
    ALPINE_ROCK_BASETEXTURE2,
    ALPINE_SNOW_BASETEXTURE,
    CLIFF_BASETEXTURE,
    CLIFF_BASETEXTURE2,
    COAST_ROCK_BASETEXTURE2,
    COAST_SAND_BASETEXTURE2,
    DIRT_BASETEXTURE2,
    MESA_CLIFF_BASETEXTURE2,
    MESA_FLOOR_BASETEXTURE,
    SEAMLESS_CLIFF_GRASS_SCALE,
)
from ..vtf_read import VTFError, read_header, read_vtf_mip
from .asset_bounds import _discover_companion_bsp, _discover_map_asset_dirs

_CONCRETE_VPK_TEX = "common/concrete/concretewall05b"
_DEFAULT_DAY_SKY = "empsky_day3_"
_SEAMLESS_RE = re.compile(r'^\s*"?\$seamless_scale"?\s+"?([0-9.eE+-]+)"?', re.IGNORECASE | re.MULTILINE)
_TRANSPARENT_VMT_RE = re.compile(
    r'^\s*"?\$(?:additive|translucent|decal)"?\s+"?1"?\b',
    re.IGNORECASE | re.MULTILINE,
)


def _is_transparent_overlay_material(mat_name: str, vmt_text: str | None) -> bool:
    """Return True for additive/translucent/decal FX strips (e.g. ``desert/shore_wave_*``)
    that would render as dark opaque bands if drawn in the solid opaque terrain pass."""
    if vmt_text is not None and _TRANSPARENT_VMT_RE.search(vmt_text):
        return True
    low = mat_name.lower()
    return any(tok in low for tok in ("shore_wave", "water_foam", "decals/", "overlays/"))


@dataclass(frozen=True)
class VmfMaterialBatch:
    """One static GPU draw batch of VMF triangles sharing a resolved VMT material."""

    material_name: str
    # Interleaved float32 (V, 9): x, y, z, nx, ny, nz, u, v, alpha
    vertices: np.ndarray
    vertex_count: int
    rgba0: np.ndarray | None  # uint8 (h, w, 4) or None
    rgba1: np.ndarray | None  # uint8 (h, w, 4) or None (WorldVertexTransition layer 2)
    tex0_inv_size: tuple[float, float]  # (1/full_w, 1/full_h)
    tex1_inv_size: tuple[float, float]
    scale0: float = 1.0
    scale1: float = 1.0
    seamless_scale: float = 0.0  # > 0 enables triplanar world projection
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    is_displacement: bool = False
    source_vertex_indices: np.ndarray | None = None  # int32 (V,) into TriangleMeshData for fast live sculpt VBO updates
    source_side_ids: np.ndarray | None = None        # int32 (M,) per-triangle Hammer side_id for O(M) Quick-Hide/Visgroup filtering


@dataclass(frozen=True)
class VmfWaterGeometry:
    """Water surface triangles formatted for ``WATER_VERT``/``WATER_FRAG`` (x, y, z, depth_hu)."""

    vertices: np.ndarray  # float32 (V, 4)
    vertex_count: int
    water_level_hu: float
    tropical: bool = False


@dataclass(frozen=True)
class VmfAtmosphere:
    """Calibrated sun, ambient, and fog settings extracted from VMF entities."""

    sun_dir: tuple[float, float, float]
    sun_rgb: tuple[float, float, float]
    sun_gain: float
    ambient_rgb: tuple[float, float, float]
    ambient_gain: float
    fog_rgb: tuple[float, float, float]
    zenith_rgb: tuple[float, float, float]
    fog_start: float
    fog_end: float


@dataclass(frozen=True)
class VmfPreviewPackage:
    """Complete immutable true-to-game preview bundle for one loaded VMF scene."""

    skybox: SkyboxCubemap | None
    atmosphere: VmfAtmosphere
    material_batches: tuple[VmfMaterialBatch, ...]
    water: VmfWaterGeometry | None
    prop_groups: dict[str, tuple[PropInstance, ...]]
    fallback_objects: tuple[SceneObject, ...]
    resolved_material_count: int
    fallback_material_count: int
    resolved_prop_count: int
    model_library: ScopedModelLibrary | GameModelLibrary | None = None


class _TieredAssetReader:
    """Reads ``materials/...`` bytes across map folder -> .bsp pakfile -> Empires VPK -> HL2 VPK."""

    def __init__(
        self,
        vmf_path: Path | None,
        bsp_path: Path | None,
        game_dir: Path | None,
    ) -> None:
        self._dirs: tuple[Path, ...] = tuple(_discover_map_asset_dirs(vmf_path)) if vmf_path else ()
        self._bsp_pak: zipfile.ZipFile | None = None
        self._bsp_map: dict[str, str] = {}
        resolved_bsp = bsp_path if (bsp_path and bsp_path.is_file()) else _discover_companion_bsp(vmf_path, game_dir)
        if resolved_bsp is not None and resolved_bsp.is_file():
            try:
                pak = BSP(resolved_bsp).pakfile
                if pak is not None:
                    self._bsp_pak = pak
                    self._bsp_map = {n.replace("\\", "/").lstrip("/").lower(): n for n in pak.namelist()}
            except (OSError, ValueError, zipfile.BadZipFile, KeyError):
                self._bsp_pak = None

        self._catalog: MaterialCatalog | None = None
        self._dl_dir: Path | None = None
        self._hl2_vpks = []
        if game_dir is not None and game_dir.is_dir():
            try:
                self._catalog = MaterialCatalog(game_dir)
            except Exception:
                self._catalog = None
            dl = game_dir / "download"
            if dl.is_dir():
                self._dl_dir = dl
            for hl2_name in ("hl2_misc_dir.vpk", "hl2_textures_dir.vpk"):
                hl2_vpk_path = game_dir.parent / "hl2" / hl2_name
                if hl2_vpk_path.is_file():
                    try:
                        self._hl2_vpks.append(read_vpk_directory(hl2_vpk_path))
                    except Exception:
                        pass

    def read(self, rel_path: str) -> bytes | None:
        key = rel_path.replace("\\", "/").lstrip("/").lower()
        for base in self._dirs:
            cand = base / key
            if cand.is_file():
                try:
                    return cand.read_bytes()
                except OSError:
                    pass
        if self._bsp_pak is not None:
            actual = self._bsp_map.get(key)
            if actual is not None:
                try:
                    return self._bsp_pak.read(actual)
                except (OSError, KeyError, zipfile.BadZipFile):
                    pass
        if self._catalog is not None:
            raw = self._catalog.read_file(key)
            if raw is not None:
                return raw
        if self._dl_dir is not None:
            dl_cand = self._dl_dir / key
            if dl_cand.is_file():
                try:
                    return dl_cand.read_bytes()
                except OSError:
                    pass
        for vpk in self._hl2_vpks:
            if key in vpk.entries:
                try:
                    return vpk.read(key)
                except OSError:
                    pass
        if key.startswith(("materials/mapire_alpine_moon/", "materials/skybox/mapire_alpine_moon")):
            from ..alpine_brush_pack import read_alpine_custom_asset_bytes

            custom_raw = read_alpine_custom_asset_bytes(key)
            if custom_raw is not None:
                return custom_raw
        return None

    def close(self) -> None:
        if self._bsp_pak is not None:
            try:
                self._bsp_pak.close()
            except OSError:
                pass
            self._bsp_pak = None


def _load_vtf_rgba_and_size(
    reader: _TieredAssetReader,
    tex_name: str,
    cache: dict[str, tuple[np.ndarray, int, int] | None],
    *,
    max_size: int = 512,
) -> tuple[np.ndarray, int, int] | None:
    norm = tex_name.strip().replace("\\", "/").lstrip("/").lower()
    if norm.startswith("materials/"):
        norm = norm[len("materials/"):]
    if norm.endswith(".vtf"):
        norm = norm[:-4]
    if not norm:
        return None
    if norm in cache:
        return cache[norm]
    raw = reader.read(f"materials/{norm}.vtf")
    if raw is None:
        cache[norm] = None
        return None
    try:
        hdr = read_header(raw)
        rgba = np.ascontiguousarray(read_vtf_mip(raw, max_size=max_size))
        res = (rgba, max(1, int(hdr.width)), max(1, int(hdr.height)))
    except VTFError:
        res = None
    cache[norm] = res
    return res


def _semantic_fallback_textures(
    mat_name: str,
    is_displacement: bool,
) -> tuple[str, str | None, float, tuple[float, float, float]]:
    """Map an unpacked custom material name to verified Empires VPK VTFs + optional triplanar scale."""
    low = mat_name.lower()
    # Explicit dual-blend patterns (e.g. grass2sand, blend_rock_grass, grass2dirt, rockweeds)
    if ("grass" in low and "sand" in low) or "grass2sand" in low:
        if low.find("sand") < low.find("grass"):
            return COAST_SAND_BASETEXTURE2, CLIFF_BASETEXTURE, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
        return CLIFF_BASETEXTURE, COAST_SAND_BASETEXTURE2, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
    if ("grass" in low and ("dirt" in low or "mud" in low or "gravel" in low)) or "grass2dirt" in low:
        if low.find("dirt") >= 0 and low.find("dirt") < low.find("grass"):
            return DIRT_BASETEXTURE2, CLIFF_BASETEXTURE, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
        return CLIFF_BASETEXTURE, DIRT_BASETEXTURE2, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
    if ("rock" in low or "cliff" in low) and ("grass" in low or "weed" in low or "moss" in low):
        if low.find("rock") >= 0 and (low.find("grass") < 0 or low.find("rock") < low.find("grass")):
            return CLIFF_BASETEXTURE2, CLIFF_BASETEXTURE, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
        return CLIFF_BASETEXTURE, CLIFF_BASETEXTURE2, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
    if "snow" in low and ("rock" in low or "cliff" in low):
        return ALPINE_SNOW_BASETEXTURE, ALPINE_ROCK_BASETEXTURE2, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
    if "sand" in low or "beach" in low or "shore" in low or "dune" in low:
        return COAST_SAND_BASETEXTURE2, None, (SEAMLESS_CLIFF_GRASS_SCALE if is_displacement else 0.0), (1.0, 1.0, 1.0)
    if "snow" in low or "ice" in low:
        return ALPINE_SNOW_BASETEXTURE, None, (SEAMLESS_CLIFF_GRASS_SCALE if is_displacement else 0.0), (1.0, 1.0, 1.0)
    if "rock" in low or "cliff" in low or "stone" in low or "boulder" in low:
        return COAST_ROCK_BASETEXTURE2, None, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
    if "gravel" in low or "pebble" in low:
        return MESA_FLOOR_BASETEXTURE, None, (SEAMLESS_CLIFF_GRASS_SCALE if is_displacement else 0.0), (0.92, 0.90, 0.88)
    if "dirt" in low or "mud" in low or "earth" in low or "soil" in low:
        return DIRT_BASETEXTURE2, None, (SEAMLESS_CLIFF_GRASS_SCALE if is_displacement else 0.0), (1.0, 1.0, 1.0)
    if "grass" in low or "foliage" in low or "jungle" in low or "meadow" in low:
        return CLIFF_BASETEXTURE, None, (SEAMLESS_CLIFF_GRASS_SCALE if is_displacement else 0.0), (1.0, 1.0, 1.0)
    if "road" in low or "asphalt" in low or "pave" in low:
        return ALPINE_ROAD_BASETEXTURE2, None, 0.0, (0.95, 0.95, 0.95)
    if "wood" in low or "plank" in low or "dock" in low or "timber" in low:
        return _CONCRETE_VPK_TEX, None, 0.0, (0.82, 0.64, 0.45)
    if "metal" in low or "steel" in low or "iron" in low or "hull" in low or "carrier" in low or "ship" in low:
        return _CONCRETE_VPK_TEX, None, 0.0, (0.76, 0.80, 0.85)
    if "brick" in low or "roof" in low or "tile" in low:
        return _CONCRETE_VPK_TEX, None, 0.0, (0.88, 0.66, 0.56)
    if is_displacement:
        return CLIFF_BASETEXTURE, CLIFF_BASETEXTURE2, SEAMLESS_CLIFF_GRASS_SCALE, (1.0, 1.0, 1.0)
    return _CONCRETE_VPK_TEX, None, 0.0, (0.92, 0.93, 0.91)


def _resize_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return np.ascontiguousarray(rgb)
    pil = Image.fromarray(rgb, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(pil, dtype=np.uint8))


def _normalize_skybox_faces(decoded: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Ensure all 6 skybox faces share one identical square ``(size, size, 3)`` shape.

    HL2 skyboxes (e.g. ``sky_day01_01``) store side faces at half height (``512x256``,
    upper hemisphere down to the horizon) and ``dn`` as ``4x4``. Uploading mismatched
    face dimensions directly into ``GL_TEXTURE_CUBE_MAP`` corrupts the cubemap.
    """
    target = max(max(int(arr.shape[0]), int(arr.shape[1])) for arr in decoded.values())
    target = max(4, target)
    dn_mean = decoded["dn"].reshape(-1, 3).mean(axis=0).astype(np.float32)

    out: dict[str, np.ndarray] = {}
    for suffix, rgb in decoded.items():
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if suffix in ("rt", "lf", "bk", "ft") and h < w:
            # Upper-hemisphere HL2 side face: scale top half to (target, target//2) and
            # smoothly fade the lower hemisphere from the horizon row down to dn_mean.
            top_h = max(1, int(round(target * (h / float(w)))))
            top = _resize_rgb(rgb, target, top_h)
            canvas = np.empty((target, target, 3), dtype=np.uint8)
            canvas[:top_h] = top
            rem = target - top_h
            if rem > 0:
                horizon_row = top[-1].astype(np.float32)[None, :, :]  # (1, target, 3)
                t = np.linspace(0.0, 1.0, rem, dtype=np.float32)[:, None, None]
                blended = horizon_row * (1.0 - t) + dn_mean[None, None, :] * t
                canvas[top_h:] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
            out[suffix] = np.ascontiguousarray(canvas)
        else:
            out[suffix] = _resize_rgb(rgb, target, target)
    return out


def _load_vmf_skybox(
    reader: _TieredAssetReader,
    skyname: str | None,
    *,
    max_face_px: int = 512,
) -> SkyboxCubemap | None:
    candidates: list[str] = []
    if skyname and skyname.strip():
        candidates.append(skyname.strip())
    if _DEFAULT_DAY_SKY not in candidates:
        candidates.append(_DEFAULT_DAY_SKY)

    for cand in candidates:
        decoded: dict[str, np.ndarray] = {}
        ok = True
        for suffix in ("rt", "lf", "up", "dn", "bk", "ft"):
            raw = reader.read(f"materials/skybox/{cand}{suffix}.vtf")
            if raw is None:
                ok = False
                break
            try:
                rgba = read_vtf_mip(raw, max_size=max_face_px)
            except VTFError:
                ok = False
                break
            decoded[suffix] = np.ascontiguousarray(rgba[..., :3])
        if ok:
            norm = _normalize_skybox_faces(decoded)
            return SkyboxCubemap(
                skyname=cand,
                pos_x=norm["rt"],
                neg_x=norm["lf"],
                pos_y=np.ascontiguousarray(np.rot90(norm["up"], k=1)),
                neg_y=np.ascontiguousarray(np.rot90(norm["dn"], k=-1)),
                pos_z=norm["bk"],
                neg_z=norm["ft"],
            )
    return None


def _build_atmosphere(
    backend: VmfOverlaySceneBackend,
    skybox: SkyboxCubemap | None = None,
) -> VmfAtmosphere:
    base = backend.base_data
    sun_dir = base.sun_direction if base.sun_direction is not None else (0.45, -0.35, 0.82)
    slen = math.sqrt(sun_dir[0] ** 2 + sun_dir[1] ** 2 + sun_dir[2] ** 2)
    if slen > 1e-6:
        sun_dir = (sun_dir[0] / slen, sun_dir[1] / slen, sun_dir[2] / slen)
    if sun_dir[2] < 0.15:
        sun_dir = (sun_dir[0], sun_dir[1], max(0.35, abs(sun_dir[2])))
        slen2 = math.sqrt(sun_dir[0] ** 2 + sun_dir[1] ** 2 + sun_dir[2] ** 2)
        sun_dir = (sun_dir[0] / slen2, sun_dir[1] / slen2, sun_dir[2] / slen2)

    sun_rgb = base.sun_rgb if base.sun_rgb is not None else (1.0, 0.94, 0.80)
    sun_br = float(base.sun_brightness) if base.sun_brightness is not None else 420.0
    # Match Source DX9 overbright + auto-exposure (and normal preview ~1.31 / 0.89) so maps with
    # low LDR light_environment values (e.g. tropicvendetta 200/30) stay naturally lit without black props.
    sun_gain = max(1.15, min(1.65, sun_br * SUN_GAIN_PER_BRIGHTNESS))

    amb_rgb = base.ambient_rgb if base.ambient_rgb is not None else (0.68, 0.78, 0.88)
    amb_br = float(base.ambient_brightness) if base.ambient_brightness is not None else 170.0
    amb_gain = max(0.78, min(1.10, amb_br * AMBIENT_GAIN_PER_BRIGHTNESS))

    fog_rgb = base.fog_rgb if base.fog_rgb is not None else (0.66, 0.77, 0.86)
    if skybox is not None:
        # Sample skybox horizon band so neutral-grey/unspecified VMF fog blends cleanly into the real sky
        h = skybox.neg_z.shape[0]
        band = skybox.neg_z[max(0, h // 3) : max(1, (h * 5) // 9)]
        sky_hor = tuple(float(v) / 255.0 for v in band.reshape(-1, 3).mean(axis=0))
        is_neutral_grey = abs(fog_rgb[0] - fog_rgb[1]) < 0.03 and abs(fog_rgb[1] - fog_rgb[2]) < 0.03
        if base.fog_rgb is None or is_neutral_grey:
            fog_rgb = (
                fog_rgb[0] * 0.25 + sky_hor[0] * 0.75,
                fog_rgb[1] * 0.25 + sky_hor[1] * 0.75,
                fog_rgb[2] * 0.25 + sky_hor[2] * 0.75,
            )
    zenith_rgb = (
        max(0.18, fog_rgb[0] * 0.45),
        max(0.35, fog_rgb[1] * 0.68),
        min(0.95, fog_rgb[2] * 1.05),
    )
    fog_start = float(base.fog_start) if base.fog_start is not None else 12000.0
    fog_end = float(base.fog_end) if base.fog_end is not None else 55000.0
    return VmfAtmosphere(
        sun_dir=sun_dir,
        sun_rgb=sun_rgb,
        sun_gain=sun_gain,
        ambient_rgb=amb_rgb,
        ambient_gain=amb_gain,
        fog_rgb=fog_rgb,
        zenith_rgb=zenith_rgb,
        fog_start=fog_start,
        fog_end=fog_end,
    )


def build_vmf_preview_package(
    backend: SceneBackend,
    *,
    game_dir: str | Path | None = None,
    max_texture_px: int = 512,
    reuse_skybox: SkyboxCubemap | None = None,
    reuse_model_library: ScopedModelLibrary | GameModelLibrary | None = None,
) -> VmfPreviewPackage | None:
    """Compile a static true-to-game GPU preview package for a loaded ``VmfOverlaySceneBackend``."""
    if not isinstance(backend, VmfOverlaySceneBackend):
        return None
    base = backend.base_data
    tmesh = backend.surface.triangle_mesh
    if tmesh is None:
        return None

    gd = Path(game_dir) if game_dir is not None else find_empires_game_dir()
    vmf_p = Path(base.source_vmf_path) if base.source_vmf_path else None
    bsp_p = Path(base.bsp_path) if base.bsp_path else None
    reader = _TieredAssetReader(vmf_p, bsp_p, gd)
    vtf_cache: dict[str, tuple[np.ndarray, int, int] | None] = {}

    try:
        ov = backend.overlay.world_overrides
        eff_skyname = (ov.skyname if ov is not None and ov.skyname else None) or base.skyname
        skybox = reuse_skybox if reuse_skybox is not None else _load_vmf_skybox(reader, eff_skyname, max_face_px=max_texture_px)
        atmosphere = _build_atmosphere(backend, skybox)
        if ov is not None and not ov.is_empty:
            resolved_atm = resolve_vmf_atmosphere(backend)
            atmosphere = VmfAtmosphere(
                sun_dir=resolved_atm.sun_dir,
                sun_rgb=resolved_atm.sun_rgb,
                sun_gain=resolved_atm.sun_gain,
                ambient_rgb=resolved_atm.ambient_rgb,
                ambient_gain=resolved_atm.ambient_gain,
                fog_rgb=resolved_atm.fog_rgb,
                zenith_rgb=resolved_atm.zenith_rgb,
                fog_start=resolved_atm.fog_start_hu,
                fog_end=resolved_atm.fog_end_hu,
            )

        verts = tmesh.vertices
        idx = tmesh.indices
        m = tmesh.triangle_count
        kinds = tmesh.surface_kinds

        # Prepare per-vertex channels (smooth normals, UVs, blend alphas)
        v_norms = tmesh.vertex_normals
        v_uvs = tmesh.vertex_uvs
        v_alphas = tmesh.vertex_alphas
        mat_ids = tmesh.material_ids
        mat_names = tmesh.material_names

        # 1) Water geometry (routed to reflective WATER_VERT/WATER_FRAG shader: x, y, z, depth_hu)
        water_geom: VmfWaterGeometry | None = None
        water_mask = kinds == TriangleMeshData.KIND_WATER
        if np.any(water_mask):
            w_tris = idx[water_mask]
            # Subdivide large water quads once/twice so shoreline depth transitions look smooth
            w_v0 = verts[w_tris[:, 0]]
            w_v1 = verts[w_tris[:, 1]]
            w_v2 = verts[w_tris[:, 2]]
            # 2-level midpoint subdivision (each water triangle -> 16 triangles) for smooth coastal depth
            for _ in range(2):
                m01 = 0.5 * (w_v0 + w_v1)
                m12 = 0.5 * (w_v1 + w_v2)
                m20 = 0.5 * (w_v2 + w_v0)
                w_v0, w_v1, w_v2 = (
                    np.vstack((w_v0, m01, m20, m01)),
                    np.vstack((m01, w_v1, m12, m12)),
                    np.vstack((m20, m12, w_v2, m20)),
                )
            w_pos = np.empty((w_v0.shape[0] * 3, 3), dtype=np.float32)
            w_pos[0::3] = w_v0
            w_pos[1::3] = w_v1
            w_pos[2::3] = w_v2
            hf = backend.surface.primary_heightfield
            gx = np.clip((w_pos[:, 0] - hf.min_x_hu) / hf.world_width_hu * (hf.grid_width - 1), 0.0, hf.grid_width - 1.0)
            gy = np.clip((w_pos[:, 1] - hf.min_y_hu) / hf.world_height_hu * (hf.grid_height - 1), 0.0, hf.grid_height - 1.0)
            bed_z = hf.values[np.round(gy).astype(np.int32), np.round(gx).astype(np.int32)]
            depth = np.clip(w_pos[:, 2] - bed_z, 6.0, 480.0).astype(np.float32)
            w_arr = np.empty((w_pos.shape[0], 4), dtype=np.float32)
            w_arr[:, 0:3] = w_pos
            w_arr[:, 3] = depth
            water_level = float(np.median(w_pos[:, 2]))
            is_trop = any(
                any(k in mn for k in ("caribbean", "tropic", "island", "lagoon"))
                for mn in mat_names
            )
            water_geom = VmfWaterGeometry(
                vertices=np.ascontiguousarray(w_arr),
                vertex_count=int(w_arr.shape[0]),
                water_level_hu=water_level,
                tropical=is_trop,
            )

        # 2) Solid & displacement triangles grouped by (material_id, is_displacement)
        batches: list[VmfMaterialBatch] = []
        resolved_mats = 0
        fallback_mats = 0
        solid_mask = ~water_mask
        if m > 0 and np.any(solid_mask):
            if v_norms is None:
                # Compute flat normals per triangle if absent
                p0, p1, p2 = verts[idx[:, 0]], verts[idx[:, 1]], verts[idx[:, 2]]
                fn = np.cross(p1 - p0, p2 - p0)
                fl = np.linalg.norm(fn, axis=1, keepdims=True)
                fn = np.where(fl > 1e-6, fn / np.maximum(fl, 1e-6), np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
            else:
                fn = None

            if mat_ids is None or not mat_names:
                tri_mat_ids = np.zeros((m,), dtype=np.int32)
                mat_names = ("",)
            else:
                tri_mat_ids = mat_ids

            is_disp_tri = kinds == TriangleMeshData.KIND_DISPLACEMENT
            solid_indices = np.nonzero(solid_mask)[0]
            # Group key = mat_id * 2 + int(is_disp)
            group_keys = tri_mat_ids[solid_indices].astype(np.int64) * 2 + is_disp_tri[solid_indices].astype(np.int64)
            order = np.argsort(group_keys, kind="mergesort")
            sorted_keys = group_keys[order]
            sorted_tris = solid_indices[order]
            uniq_keys, split_pos = np.unique(sorted_keys, return_index=True)
            tri_groups = np.split(sorted_tris, split_pos[1:])

            for gkey, tri_ids in zip(uniq_keys.tolist(), tri_groups):
                mid = int(gkey // 2)
                is_disp = bool(gkey & 1)
                mname = mat_names[mid] if 0 <= mid < len(mat_names) else ""

                # Resolve real VMT -> VTF(s), else semantic Empires-VPK fallback
                vmt_raw = reader.read(f"materials/{mname}.vmt") if mname else None
                vmt_text = vmt_raw.decode("utf-8", errors="replace") if vmt_raw is not None else None
                if _is_transparent_overlay_material(mname, vmt_text):
                    continue

                flat_i = idx[tri_ids].ravel()
                v_pos = verts[flat_i]
                if v_norms is not None:
                    vn = v_norms[flat_i]
                else:
                    assert fn is not None
                    vn = np.repeat(fn[tri_ids], 3, axis=0)
                if v_uvs is not None:
                    uv = v_uvs[flat_i]
                else:
                    uv = v_pos[:, :2] * 4.0
                if v_alphas is not None:
                    al = v_alphas[flat_i].copy()
                else:
                    al = np.zeros((flat_i.size,), dtype=np.float32)

                rgba0: np.ndarray | None = None
                rgba1: np.ndarray | None = None
                inv0 = (1.0 / 512.0, 1.0 / 512.0)
                inv1 = (1.0 / 512.0, 1.0 / 512.0)
                scale0 = 1.0
                scale1 = 1.0
                seamless = 0.0
                tint = (1.0, 1.0, 1.0)

                used_fallback = False
                eff_tex0 = ""
                eff_tex1: str | None = None
                if vmt_text is not None:
                    try:
                        bm = parse_blend_material(vmt_text)
                        t0 = _load_vtf_rgba_and_size(reader, bm.base, vtf_cache, max_size=max_texture_px)
                        if t0 is not None:
                            rgba0, fw0, fh0 = t0
                            inv0 = (1.0 / float(fw0), 1.0 / float(fh0))
                            scale0 = float(bm.scale)
                            eff_tex0 = bm.base
                            resolved_mats += 1
                        if bm.base2:
                            t1 = _load_vtf_rgba_and_size(reader, bm.base2, vtf_cache, max_size=max_texture_px)
                            if t1 is not None:
                                rgba1, fw1, fh1 = t1
                                inv1 = (1.0 / float(fw1), 1.0 / float(fh1))
                                scale1 = float(bm.scale2)
                                eff_tex1 = bm.base2
                        if bm.seamless_scale is not None:
                            seamless = float(bm.seamless_scale)
                    except AppearanceError:
                        pass

                if rgba0 is None:
                    used_fallback = True
                    fallback_mats += 1
                    eff_tex0, eff_tex1, fb_seamless, fb_tint = _semantic_fallback_textures(mname, is_disp)
                    tint = fb_tint
                    seamless = fb_seamless
                    t0 = _load_vtf_rgba_and_size(reader, eff_tex0, vtf_cache, max_size=max_texture_px)
                    if t0 is not None:
                        rgba0, fw0, fh0 = t0
                        inv0 = (1.0 / float(fw0), 1.0 / float(fh0))
                    if eff_tex1:
                        t1 = _load_vtf_rgba_and_size(reader, eff_tex1, vtf_cache, max_size=max_texture_px)
                        if t1 is not None:
                            rgba1, fw1, fh1 = t1
                            inv1 = (1.0 / float(fw1), 1.0 / float(fh1))

                # If a dual-blend rock/grass displacement has uniform unpainted vertex alpha (e.g.
                # blend_rock_grass_dmz_sscale with all-zero alpha), synthesize smooth slope-driven
                # grass/rock transitions so valleys and cliff faces read naturally.
                if (
                    is_disp
                    and rgba0 is not None
                    and rgba1 is not None
                    and al.size > 0
                    and float(al.max() - al.min()) < 0.02
                ):
                    rock_tokens = ("cliff", "rock")
                    t0_is_rock = any(tok in eff_tex0.lower() for tok in rock_tokens)
                    t1_is_rock = eff_tex1 is not None and any(tok in eff_tex1.lower() for tok in rock_tokens)
                    if t0_is_rock != t1_is_rock:
                        nz = np.clip(np.abs(vn[:, 2]), 0.0, 1.0)
                        # Smooth ramp from steep cliff (nz <= 0.62 -> 0) to gentle valley floor (nz >= 0.84 -> 1)
                        flat_t = np.clip((nz - 0.62) / (0.84 - 0.62), 0.0, 1.0)
                        flat_t = flat_t * flat_t * (3.0 - 2.0 * flat_t)
                        al = (flat_t if t0_is_rock else (1.0 - flat_t)).astype(np.float32)

                packed = np.empty((flat_i.size, 9), dtype=np.float32)
                packed[:, 0:3] = v_pos
                packed[:, 3:6] = vn
                packed[:, 6:8] = uv
                packed[:, 8] = al

                batches.append(
                    VmfMaterialBatch(
                        material_name=mname or "(default)",
                        vertices=np.ascontiguousarray(packed),
                        vertex_count=int(packed.shape[0]),
                        rgba0=rgba0,
                        rgba1=rgba1,
                        tex0_inv_size=inv0,
                        tex1_inv_size=inv1,
                        scale0=scale0,
                        scale1=scale1,
                        seamless_scale=seamless,
                        tint_rgb=tint,
                        is_displacement=is_disp,
                        source_vertex_indices=np.ascontiguousarray(flat_i, dtype=np.int32) if is_disp else None,
                        source_side_ids=(
                            np.ascontiguousarray(tmesh.source_ids[tri_ids], dtype=np.int32)
                            if tmesh.source_ids.size > 0
                            else None
                        ),
                    )
                )

        # 3) Real StudioMDL 3D props / buildings / commanders / crates via 3-tier ScopedModelLibrary
        scoped_lib = reuse_model_library if reuse_model_library is not None else build_vmf_model_library(backend, game_dir=gd)
        prop_groups, fallback_objs, resolved_props = build_vmf_prop_overlay(
            backend, game_dir=gd, model_library=scoped_lib
        )
        return VmfPreviewPackage(
            skybox=skybox,
            atmosphere=atmosphere,
            material_batches=tuple(batches),
            water=water_geom,
            prop_groups=prop_groups,
            fallback_objects=fallback_objs,
            resolved_material_count=resolved_mats,
            fallback_material_count=fallback_mats,
            resolved_prop_count=resolved_props,
            model_library=scoped_lib,
        )
    finally:
        reader.close()


class _MapExtraAssetReader:
    """Read-only Tier 1/2 asset reader (unpacked map folders + companion .bsp pakfile)."""

    def __init__(self, vmf_path: Path | None, bsp_path: Path | None, game_dir: Path | None) -> None:
        self._dirs: tuple[Path, ...] = tuple(_discover_map_asset_dirs(vmf_path)) if vmf_path else ()
        resolved_bsp = bsp_path if (bsp_path and bsp_path.is_file()) else _discover_companion_bsp(vmf_path, game_dir)
        self._bsp_path: Path | None = resolved_bsp if (resolved_bsp is not None and resolved_bsp.is_file()) else None
        self._bsp_loaded = False
        self._bsp_pak: zipfile.ZipFile | None = None
        self._bsp_map: dict[str, str] = {}

    @property
    def has_sources(self) -> bool:
        return bool(self._dirs) or self._bsp_path is not None

    def _ensure_bsp(self) -> None:
        if self._bsp_loaded:
            return
        self._bsp_loaded = True
        if self._bsp_path is None:
            return
        try:
            pak = BSP(self._bsp_path).pakfile
            if pak is not None:
                self._bsp_pak = pak
                self._bsp_map = {n.replace("\\", "/").lstrip("/").lower(): n for n in pak.namelist()}
        except (OSError, ValueError, zipfile.BadZipFile, KeyError):
            self._bsp_pak = None
            self._bsp_map = {}

    def read(self, rel_path: str) -> bytes | None:
        key = rel_path.replace("\\", "/").lstrip("/").lower()
        for base in self._dirs:
            cand = base / key
            if cand.is_file():
                try:
                    return cand.read_bytes()
                except OSError:
                    pass
        if self._bsp_path is not None:
            self._ensure_bsp()
            if self._bsp_pak is not None:
                actual = self._bsp_map.get(key)
                if actual is not None:
                    try:
                        return self._bsp_pak.read(actual)
                    except (OSError, KeyError, zipfile.BadZipFile):
                        pass
        return None


def build_vmf_model_library(
    backend: SceneBackend,
    *,
    game_dir: str | Path | None = None,
) -> ScopedModelLibrary | GameModelLibrary | None:
    """Build a 3-tier StudioMDL loader (map folder -> companion .bsp pakfile -> Empires + HL2 VPKs)."""
    gd = Path(game_dir) if game_dir is not None else find_empires_game_dir()
    base_lib: GameModelLibrary | None = (
        game_model_library(gd) if gd is not None and gd.is_dir() else None
    )
    if not isinstance(backend, VmfOverlaySceneBackend):
        return base_lib
    base = backend.base_data
    vmf_p = Path(base.source_vmf_path) if base.source_vmf_path else None
    bsp_p = Path(base.bsp_path) if base.bsp_path else None
    extra = _MapExtraAssetReader(vmf_p, bsp_p, gd)
    if not extra.has_sources:
        return base_lib
    scope_id = f"vmf:{base.source_vmf_path or base.scene_name}:{base.bsp_path or ''}"
    return ScopedModelLibrary(base_lib, extra.read, scope_id=scope_id)


_MODEL_AVAIL_CACHE: dict[tuple[str, str, int], bool] = {}
_PROP_RENDER_KINDS = frozenset(
    {"prop", "commander", "resource", "resource_prop", "cap_point", "building", "crate", "spawn"}
)


def _extract_object_scale_and_skin(obj: SceneObject) -> tuple[float, int]:
    obj_scale = float(getattr(obj, "scale", 1.0))
    scale = obj_scale if (math.isfinite(obj_scale) and obj_scale > 0.0 and abs(obj_scale - 1.0) >= 1e-6) else 1.0
    skin = 0
    for k, v in obj.kv:
        kl = k.lower()
        if kl in ("modelscale", "uniformscale") and abs(scale - 1.0) < 1e-6:
            try:
                parsed_s = float(v)
                if math.isfinite(parsed_s) and parsed_s > 0.0:
                    scale = max(0.05, min(20.0, parsed_s))
            except ValueError:
                pass
        elif kl == "skin":
            try:
                parsed_sk = int(float(v))
                if parsed_sk >= 0:
                    skin = parsed_sk
            except ValueError:
                pass
    return scale, skin


def build_vmf_prop_overlay(
    backend: SceneBackend,
    *,
    game_dir: str | Path | None = None,
    model_library: ScopedModelLibrary | GameModelLibrary | None = None,
) -> tuple[dict[str, tuple[PropInstance, ...]], tuple[SceneObject, ...], int]:
    """Fast O(active_objects) prop-instance rebuild for Wave-2 overlay edits (zero VTF/VBO work)."""
    lib = model_library if model_library is not None else build_vmf_model_library(backend, game_dir=game_dir)
    gd_key = getattr(lib, "scope_id", "") or (str(getattr(lib, "game_dir", "")) if lib is not None else "")
    prop_groups_list: dict[str, list[PropInstance]] = {}
    fallback_objs: list[SceneObject] = []
    resolved_props = 0

    hidden_vg_oids = (
        backend.visgroup_hidden_object_ids()
        if hasattr(backend, "visgroup_hidden_object_ids")
        else frozenset()
    )
    for obj in backend.objects.active_objects():
        if obj.object_id in hidden_vg_oids:
            continue
        mdl = obj.model
        has_mdl = bool(mdl and not mdl.startswith("*") and mdl.lower().endswith(".mdl"))
        if obj.kind not in _PROP_RENDER_KINDS and not has_mdl:
            continue
        loaded_ok = False
        if lib is not None and mdl and not mdl.startswith("*"):
            norm_mdl = mdl.replace("\\", "/").lstrip("/").lower()
            scale, skin = _extract_object_scale_and_skin(obj)
            ckey = (gd_key, norm_mdl, skin)
            avail = _MODEL_AVAIL_CACHE.get(ckey)
            if avail is None:
                avail = lib.load_model(norm_mdl, skin=skin) is not None
                _MODEL_AVAIL_CACHE[ckey] = avail
            if avail:
                loaded_ok = True
                prop_groups_list.setdefault(norm_mdl, []).append(
                    PropInstance(
                        model_path=norm_mdl,
                        x=float(obj.origin[0]),
                        y=float(obj.origin[1]),
                        z=float(obj.origin[2]),
                        yaw_degrees=float(obj.angles[1]),
                        scale=scale,
                        kind_id=obj.kind,
                        footprint_radius_hu=obj.footprint_radius_hu,
                        pitch_degrees=float(obj.angles[0]),
                        roll_degrees=float(obj.angles[2]),
                        skin=skin,
                    )
                )
                resolved_props += 1
        if not loaded_ok:
            # Invisible brush triggers (emp_cap_point), spawn markers (emp_info_player_*),
            # and model-less logical markers (emp_resource_point) should not render as
            # opaque solid cubes obstructing the 3D scene unless user-added.
            if obj.kind in ("cap_point", "resource", "spawn") and obj.origin_layer == "base" and (not mdl or mdl.startswith("*")):
                continue
            fallback_objs.append(obj)

    prop_groups = {k: tuple(v) for k, v in prop_groups_list.items()}
    return prop_groups, tuple(fallback_objs), resolved_props


def load_vmf_skybox_cubemap(
    backend: SceneBackend,
    skyname: str | None,
    *,
    game_dir: str | Path | None = None,
    max_face_px: int = 512,
) -> SkyboxCubemap | None:
    """Decode only the 6 faces of ``skyname`` via the 3-tier VMF asset reader (for live sky switches)."""

    gd = Path(game_dir) if game_dir is not None else find_empires_game_dir()
    vmf_p = Path(backend.base_data.source_vmf_path) if isinstance(backend, VmfOverlaySceneBackend) and backend.base_data.source_vmf_path else None
    bsp_p = Path(backend.base_data.bsp_path) if isinstance(backend, VmfOverlaySceneBackend) and backend.base_data.bsp_path else None
    reader = _TieredAssetReader(vmf_p, bsp_p, gd)
    try:
        return _load_vmf_skybox(reader, skyname, max_face_px=max_face_px)
    finally:
        reader.close()


def refresh_vmf_preview_materials(
    backend: SceneBackend,
    existing_package: VmfPreviewPackage | None,
    *,
    game_dir: str | Path | None = None,
    max_texture_px: int = 512,
) -> VmfPreviewPackage | None:
    """Rebuild material batches after ``face_material_overrides`` while reusing skybox & model library."""
    return build_vmf_preview_package(
        backend,
        game_dir=game_dir,
        max_texture_px=max_texture_px,
        reuse_skybox=existing_package.skybox if existing_package is not None else None,
        reuse_model_library=existing_package.model_library if existing_package is not None else None,
    )


__all__ = [
    "VmfAtmosphere",
    "VmfMaterialBatch",
    "VmfPreviewPackage",
    "VmfWaterGeometry",
    "build_vmf_model_library",
    "build_vmf_preview_package",
    "build_vmf_prop_overlay",
    "load_vmf_skybox_cubemap",
    "refresh_vmf_preview_materials",
]
