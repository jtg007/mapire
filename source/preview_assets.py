"""Qt-free GPU preview asset builders from exact Empires VPK & Export truth (D-158).

Supplies everything the OpenGL 3.3 Core viewport needs to look like the compiled game:
- 6-face Source 2D skybox cubemap (custom skybox cache or Empires/HL2 VPKs) oriented
  for OpenGL ``samplerCube`` with ``cubeDir = vec3(dir.x, dir.z, dir.y)``;
- high-resolution tiled terrain textures (``$basetexture``, ``$basetexture2``, path material,
  3D-skybox horizon material, optional ``$bumpmap`` normal maps) with exact Source world UV
  scale (``0.25 HU/texel`` + ``$basetexturetransform`` or ``$seamless_scale``);
- GPU splat, terrain shadow/AO + prop-shadow lightmap, and road-track decal textures;
- exact per-instance StudioMDL prop transforms matching :func:`source.prop_catalog.build_prop_entities`
  and :mod:`source.skybox_3d`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from pathlib import Path
from threading import Lock

import numpy as np

from core import HeightField, ManualProp, ProjectState, TerrainResult, landscape_profile
from core.layout import decode_prop_model_ref
from core.props import PROP_KINDS, PropPlacement, PropSettings, all_prop_placements
from core.terrain.skybox_ring import generate_skybox_ring
from core.texture_paint import TexturePaintStroke
from core.track_geometry import meander_polyline, track_polylines

from .displacement.alpha import apply_texture_paint_to_fields
from .displacement.builder import BASE_TEXTURE_SCALE
from .empires_starter import EmpiresStarterProfile, StarterSurface, effective_track_options, starter_surface
from .material_catalog import MaterialCatalog, read_vpk_directory
from .path_overlays import (
    TRACK_MATERIAL,
    TRACK_OVERLAY_MEANDER_HU,
    TRACK_REPEAT_U,
    TRACK_V_RANGE,
    TRACK_VISIBLE_WIDTH_FRACTION,
    track_v_range_for_material,
)
from .prop_catalog import (
    compute_prop_grounding_transform,
    effective_allowed_spawn_models,
    maybe_promote_tree_cluster,
    prop_models_for_ecology,
    resolve_prop_model,
    resolve_prop_model_or_none,
)
from .skybox_3d import SKYBOX_CARD_MODELS, SKYBOX_SCALE, SKYBOX_TREE_MODELS, skybox_material_for
from .skybox_assets import cache_dir_for
from .terrain_appearance import (
    AppearanceError,
    BlendMaterial,
    TextureSource,
    _bilinear_separable,
    _grid_coords,
    _tiled,
    game_texture_source,
    lighting_components,
    sun_vector,
)
from .vtf_read import VTFError, read_vtf_mip

_PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}
_PROP_SHADOW_HEIGHT = {
    "tree": 2.4,
    "tree_small": 1.8,
    "rock_large": 0.9,
    "rock_medium": 0.7,
    "bush": 0.55,
    "cliff_rock": 1.1,
}


@dataclass(frozen=True)
class SkyboxCubemap:
    """Six uint8 RGB faces oriented for OpenGL ``samplerCube`` via ``vec3(wx, wz, wy)``."""

    skyname: str
    pos_x: np.ndarray  # rt (+X East)
    neg_x: np.ndarray  # lf (-X West)
    pos_y: np.ndarray  # rot90(up, +1) (+Z Up)
    neg_y: np.ndarray  # rot90(dn, -1) (-Z Down)
    pos_z: np.ndarray  # bk (+Y North)
    neg_z: np.ndarray  # ft (-Y South)


@dataclass(frozen=True)
class TerrainTextureSlot:
    """One tiled terrain texture layer with its exact world-space repeat rate (repeats / HU)."""

    rgb: np.ndarray  # uint8 (h, w, 3)
    uv_per_hu: float
    seamless: bool
    normal_rgb: np.ndarray | None = None  # optional uint8 (h, w, 3) tangent-space normal map
    blend_mod_channel: np.ndarray | None = None  # optional uint8 (h, w) packed $blendmodulatetexture channel

    @property
    def has_blend_modulate(self) -> bool:
        return self.blend_mod_channel is not None

    @property
    def gpu_array(self) -> np.ndarray:
        """Return uint8 RGB (no modulate) or RGBA (RGB + packed ``$blendmodulatetexture`` channel)."""

        if self.blend_mod_channel is None:
            return self.rgb
        rgba = np.empty((*self.rgb.shape[:2], 4), dtype=np.uint8)
        rgba[..., :3] = self.rgb
        rgba[..., 3] = self.blend_mod_channel
        return np.ascontiguousarray(rgba)


@dataclass(frozen=True)
class TerrainGPUAssets:
    """All GPU textures and calibrated lighting parameters for real-time 3D rendering."""

    main_slot0: TerrainTextureSlot
    main_slot1: TerrainTextureSlot
    path_slot0: TerrainTextureSlot | None
    path_slot1: TerrainTextureSlot | None
    skybox_slot0: TerrainTextureSlot | None
    skybox_slot1: TerrainTextureSlot | None
    splat_rgba: np.ndarray   # uint8 (H, W, 4): alpha_main, path_mask, alpha_path, water_depth_norm
    light_rgba: np.ndarray   # uint8 (H, W, 4): sun_visibility, ao_encoded, prop_shadow, 255
    track_rgba: np.ndarray   # uint8 (H, W, 4): track decal RGB + alpha
    sun_rgb: tuple[float, float, float]
    sun_gain: float
    ambient_rgb: tuple[float, float, float]
    ambient_gain: float
    water_level_hu: float | None
    water_tropical: bool


@dataclass(frozen=True)
class PropInstance:
    """Exact world-space placement of one StudioMDL prop or building (Preview = Export)."""

    model_path: str
    x: float
    y: float
    z: float
    yaw_degrees: float
    scale: float
    kind_id: str
    footprint_radius_hu: float
    pitch_degrees: float = 0.0
    roll_degrees: float = 0.0
    skin: int = 0


def _read_skybox_face_bytes(
    skyname: str,
    suffix: str,
    *,
    custom_dir: Path | None,
    catalog: MaterialCatalog | None,
    hl2_vpk,
) -> bytes | None:
    fname = f"{skyname}{suffix}.vtf"
    if custom_dir is not None:
        p = custom_dir / fname
        if p.is_file():
            return p.read_bytes()
    if skyname.lower().startswith("mapire_alpine_moon"):
        from .alpine_env_pack import read_alpine_moon_vtf_bytes

        raw_alpine = read_alpine_moon_vtf_bytes(f"skybox/{skyname}{suffix}")
        if raw_alpine is not None:
            return raw_alpine
    rel = f"materials/skybox/{fname}".lower()
    if catalog is not None:
        raw = catalog.read_file(rel)
        if raw is not None:
            return raw
    if hl2_vpk is not None and rel in hl2_vpk.entries:
        return hl2_vpk.read(rel)
    return None


def load_skybox_cubemap(
    state: ProjectState,
    profile: EmpiresStarterProfile,
    game_dir: str | Path | None,
    *,
    max_face_px: int = 512,
) -> SkyboxCubemap | None:
    """Load the 6 VTF faces for ``profile.skyname`` and orient them for OpenGL ``samplerCube``."""

    skyname = profile.skyname.strip()
    if not skyname:
        return None
    custom_dir: Path | None = None
    if state.skybox is not None and state.skybox.skyname == skyname:
        candidate = cache_dir_for(state.skybox)
        if candidate.is_dir():
            custom_dir = candidate

    catalog: MaterialCatalog | None = None
    hl2_vpk = None
    if game_dir is not None:
        gpath = Path(game_dir)
        try:
            catalog = MaterialCatalog(gpath)
        except Exception:
            catalog = None
        hl2_path = gpath.parent / "hl2" / "hl2_textures_dir.vpk"
        if hl2_path.is_file():
            try:
                hl2_vpk = read_vpk_directory(hl2_path)
            except Exception:
                hl2_vpk = None

    decoded: dict[str, np.ndarray] = {}
    for suffix in ("rt", "lf", "up", "dn", "bk", "ft"):
        raw = _read_skybox_face_bytes(
            skyname, suffix, custom_dir=custom_dir, catalog=catalog, hl2_vpk=hl2_vpk
        )
        if raw is None:
            return None
        try:
            rgba = read_vtf_mip(raw, max_size=max_face_px)
        except VTFError:
            return None
        decoded[suffix] = np.ascontiguousarray(rgba[..., :3])

    # Verified against source/skybox_2d.py:face_directions() for OpenGL cubeDir = (wx, wz, wy).
    return SkyboxCubemap(
        skyname=skyname,
        pos_x=decoded["rt"],
        neg_x=decoded["lf"],
        pos_y=np.ascontiguousarray(np.rot90(decoded["up"], k=1)),
        neg_y=np.ascontiguousarray(np.rot90(decoded["dn"], k=-1)),
        pos_z=decoded["bk"],
        neg_z=decoded["ft"],
    )


def _ssbump_to_tangent_normal_rgb(ssbump_f32: np.ndarray) -> np.ndarray:
    """Decode Source Engine HL2 3-basis ``$ssbump`` RGB ``[0..1]`` into tangent-space normal uint8 RGB."""

    r = np.sqrt(np.clip(ssbump_f32[..., :3], np.float32(0.0), np.float32(1.0)))
    r0, r1, r2 = r[..., 0], r[..., 1], r[..., 2]
    nx = np.float32(math.sqrt(2.0 / 3.0)) * r0 - np.float32(math.sqrt(1.0 / 6.0)) * (r1 + r2)
    ny = np.float32(math.sqrt(0.5)) * (r1 - r2)
    nz = np.maximum(np.float32(0.05), np.float32(math.sqrt(1.0 / 3.0)) * (r0 + r1 + r2))
    inv_len = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz + np.float32(1e-8))
    out = np.empty((*ssbump_f32.shape[:2], 3), dtype=np.uint8)
    out[..., 0] = np.clip((nx * inv_len * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip((ny * inv_len * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip((nz * inv_len * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out)


def _load_texture_slot(
    textures: TextureSource,
    tex_name: str,
    *,
    transform_scale: float,
    seamless_scale: float | None,
    bumpmap_name: str | None,
    ssbump: bool = False,
    max_size: int = 1024,
) -> TerrainTextureSlot | None:
    tex = textures.texture(tex_name, max_size)
    if tex is None:
        return None
    rgb = np.ascontiguousarray(
        np.clip(tex.rgba[..., :3] * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    )
    if seamless_scale is not None and seamless_scale > 0.0:
        uv_per_hu = float(seamless_scale)
        seamless = True
    else:
        uv_per_hu = float(transform_scale) / max(1.0, float(tex.full_width) * BASE_TEXTURE_SCALE)
        seamless = False

    normal_rgb: np.ndarray | None = None
    if bumpmap_name:
        bump = textures.texture(bumpmap_name, min(max_size, 512))
        if bump is not None:
            if ssbump:
                normal_rgb = _ssbump_to_tangent_normal_rgb(bump.rgba)
            else:
                normal_rgb = np.ascontiguousarray(
                    np.clip(bump.rgba[..., :3] * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
                )
    return TerrainTextureSlot(rgb=rgb, uv_per_hu=uv_per_hu, seamless=seamless, normal_rgb=normal_rgb)


_BLEND_SLOTS_CACHE_LOCK = Lock()
_BLEND_SLOTS_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[TextureSource, tuple[TerrainTextureSlot, TerrainTextureSlot] | None],
] = OrderedDict()
_BLEND_SLOTS_CACHE_MAX = 32

_TRACK_OVERLAY_CACHE_LOCK = Lock()
_TRACK_OVERLAY_CACHE: OrderedDict[tuple[object, ...], tuple[TextureSource, np.ndarray]] = OrderedDict()
_TRACK_OVERLAY_CACHE_MAX = 4


def _resample_mod_channel_u8(
    channel_f32: np.ndarray,
    target_h: int,
    target_w: int,
    *,
    lo: float,
    hi: float,
) -> np.ndarray:
    src_h, src_w = channel_f32.shape[:2]
    if src_h == target_h and src_w == target_w:
        sampled = channel_f32
    else:
        ys = np.linspace(0.0, float(src_h), target_h, endpoint=False, dtype=np.float32)
        xs = np.linspace(0.0, float(src_w), target_w, endpoint=False, dtype=np.float32)
        y0 = np.floor(ys).astype(np.intp) % src_h
        x0 = np.floor(xs).astype(np.intp) % src_w
        y1 = (y0 + 1) % src_h
        x1 = (x0 + 1) % src_w
        ty = (ys - np.floor(ys))[:, None]
        tx = (xs - np.floor(xs))[None, :]
        top = channel_f32[y0][:, x0] * (np.float32(1.0) - tx) + channel_f32[y0][:, x1] * tx
        bot = channel_f32[y1][:, x0] * (np.float32(1.0) - tx) + channel_f32[y1][:, x1] * tx
        sampled = top * (np.float32(1.0) - ty) + bot * ty
    return np.ascontiguousarray(
        np.round(np.clip(sampled * np.float32(255.0), np.float32(lo), np.float32(hi))).astype(np.uint8)
    )


def _attach_blend_modulate(
    textures: TextureSource,
    mat: BlendMaterial,
    slot0: TerrainTextureSlot,
    slot1: TerrainTextureSlot,
    *,
    max_size: int,
) -> tuple[TerrainTextureSlot, TerrainTextureSlot]:
    if not mat.blend_modulate:
        return slot0, slot1
    mod_tex = textures.texture(mat.blend_modulate, min(max_size, 512))
    if mod_tex is None:
        return slot0, slot1
    h0, w0 = slot0.rgb.shape[:2]
    h1, w1 = slot1.rgb.shape[:2]
    # Pack Source WorldVertexTransition $blendmodulatetexture: G -> slot0.a, R (< 244 => < 0.96) -> slot1.a.
    mod_g = _resample_mod_channel_u8(mod_tex.rgba[..., 1], h0, w0, lo=4.0, hi=250.0)
    mod_r = _resample_mod_channel_u8(mod_tex.rgba[..., 0], h1, w1, lo=8.0, hi=240.0)
    return (
        TerrainTextureSlot(
            rgb=slot0.rgb,
            uv_per_hu=slot0.uv_per_hu,
            seamless=slot0.seamless,
            normal_rgb=slot0.normal_rgb,
            blend_mod_channel=mod_g,
        ),
        TerrainTextureSlot(
            rgb=slot1.rgb,
            uv_per_hu=slot1.uv_per_hu,
            seamless=slot1.seamless,
            normal_rgb=slot1.normal_rgb,
            blend_mod_channel=mod_r,
        ),
    )


def _load_blend_slots(
    textures: TextureSource,
    material_name: str,
    *,
    max_size: int = 1024,
) -> tuple[TerrainTextureSlot, TerrainTextureSlot] | None:
    mat: BlendMaterial | None = textures.material(material_name)
    if mat is None:
        return None
    cache_key = (id(textures), mat, int(max_size))
    with _BLEND_SLOTS_CACHE_LOCK:
        hit = _BLEND_SLOTS_CACHE.get(cache_key)
        if hit is not None and hit[0] is textures:
            _BLEND_SLOTS_CACHE.move_to_end(cache_key)
            return hit[1]
    slot0 = _load_texture_slot(
        textures,
        mat.base,
        transform_scale=mat.scale,
        seamless_scale=mat.seamless_scale,
        bumpmap_name=mat.bumpmap,
        ssbump=mat.ssbump,
        max_size=max_size,
    )
    if slot0 is None:
        result = None
    else:
        if mat.base2:
            slot1 = _load_texture_slot(
                textures,
                mat.base2,
                transform_scale=mat.scale2,
                seamless_scale=mat.seamless_scale,
                bumpmap_name=mat.bumpmap2,
                ssbump=mat.ssbump,
                max_size=max_size,
            )
        else:
            slot1 = slot0
        pair_slot1 = slot1 if slot1 is not None else slot0
        result = _attach_blend_modulate(textures, mat, slot0, pair_slot1, max_size=max_size)
    with _BLEND_SLOTS_CACHE_LOCK:
        _BLEND_SLOTS_CACHE[cache_key] = (textures, result)
        _BLEND_SLOTS_CACHE.move_to_end(cache_key)
        while len(_BLEND_SLOTS_CACHE) > _BLEND_SLOTS_CACHE_MAX:
            _BLEND_SLOTS_CACHE.popitem(last=False)
    return result


def _render_track_overlay_rgba(
    state: ProjectState,
    field: HeightField,
    textures: TextureSource,
    *,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Render road track decals into a transparent north-up RGBA uint8 texture."""

    track_key = (
        id(textures),
        int(rows),
        int(cols),
        float(field.world_width_hu),
        float(field.world_height_hu),
        state.seed,
        state.be_base,
        state.nf_base,
        state.resources,
        state.junctions,
        state.routes,
        state.terrain_settings.style,
        state.terrain_settings.route_track_width_hu,
        state.textures,
    )
    with _TRACK_OVERLAY_CACHE_LOCK:
        hit = _TRACK_OVERLAY_CACHE.get(track_key)
        if hit is not None and hit[0] is textures:
            _TRACK_OVERLAY_CACHE.move_to_end(track_key)
            return hit[1]
    out = _compute_track_overlay_rgba(state, field, textures, rows=rows, cols=cols)
    with _TRACK_OVERLAY_CACHE_LOCK:
        _TRACK_OVERLAY_CACHE[track_key] = (textures, out)
        _TRACK_OVERLAY_CACHE.move_to_end(track_key)
        while len(_TRACK_OVERLAY_CACHE) > _TRACK_OVERLAY_CACHE_MAX:
            _TRACK_OVERLAY_CACHE.popitem(last=False)
    return out


def _compute_track_overlay_rgba(
    state: ProjectState,
    field: HeightField,
    textures: TextureSource,
    *,
    rows: int,
    cols: int,
) -> np.ndarray:
    out = np.zeros((rows, cols, 4), dtype=np.uint8)
    track_width, track_main_only = effective_track_options(state)
    if track_width <= 0.0:
        return out

    from core import implicit_biome_preset

    implicit_preset = implicit_biome_preset(state.terrain_settings.style, state.textures)
    implicit_track = implicit_preset.slots.track_overlay_material if implicit_preset is not None else None
    track_material = (
        state.textures.slots.track_overlay_material
        if state.textures is not None and state.textures.slots.track_overlay_material
        else (implicit_track or TRACK_MATERIAL)
    )
    texture = textures.texture(track_material, 512)
    if texture is None:
        return out
    decal_width = track_width / TRACK_VISIBLE_WIDTH_FRACTION
    half = decal_width / 2.0
    raw_lines = track_polylines(state, clearance_hu=track_width * 0.4, main_only=track_main_only)
    if not raw_lines:
        return out
    lines = tuple(
        meander_polyline(line, amplitude_hu=min(TRACK_OVERLAY_MEANDER_HU, half * 0.65), seed=int(state.seed))
        for line in raw_lines
    )

    width_hu, height_hu = field.world_width_hu, field.world_height_hu
    px_hu_x = width_hu / float(cols)
    px_hu_y = height_hu / float(rows)
    xs = (-width_hu / 2.0 + (np.arange(cols, dtype=np.float64) + 0.5) * px_hu_x).astype(np.float32)
    ys = (height_hu / 2.0 - (np.arange(rows, dtype=np.float64) + 0.5) * px_hu_y).astype(np.float32)
    half_f32 = np.float32(half)
    x0, y0 = float(xs[0]), float(ys[0])
    best_rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    best_a = np.zeros((rows, cols), dtype=np.float32)
    full_w_f32 = np.float32(texture.full_width)
    full_h_f32 = np.float32(texture.full_height)
    v_range = track_v_range_for_material(track_material)
    v0_f32 = np.float32(v_range[0])
    v_span_f32 = np.float32(v_range[1] - v_range[0])

    for line in lines:
        lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(line, line[1:])]
        bounds = [0.0]
        for length in lengths:
            count = max(1, math.ceil(length / decal_width))
            bounds.extend(bounds[-1] + length * step / count for step in range(1, count + 1))
        bounds_array = np.array(bounds, dtype=np.float32)
        pieces = len(bounds) - 1
        us = np.array([0.0] + [TRACK_REPEAT_U[i % 2] for i in range(1, pieces)] + [1.0], dtype=np.float32)
        travelled = 0.0
        for (ax, ay), (bx, by), length in zip(line, line[1:], lengths):
            if length <= 0:
                continue
            ux, uy = np.float32((bx - ax) / length), np.float32((by - ay) / length)
            c0 = max(0, int((min(ax, bx) - half - x0) / px_hu_x))
            c1 = min(cols, int((max(ax, bx) + half - x0) / px_hu_x) + 2)
            r0 = max(0, int((y0 - max(ay, by) - half) / px_hu_y))
            r1 = min(rows, int((y0 - min(ay, by) + half) / px_hu_y) + 2)
            if c0 < c1 and r0 < r1:
                px = xs[None, c0:c1] - np.float32(ax)
                py = ys[r0:r1, None] - np.float32(ay)
                along = px * ux + py * uy
                across = -px * uy + py * ux
                inside = (
                    (along >= np.float32(-half * 0.5))
                    & (along <= np.float32(length + half * 0.5))
                    & (np.abs(across) <= half_f32)
                )
                if inside.any():
                    s = np.clip(
                        np.float32(travelled) + along[inside],
                        np.float32(0.0),
                        np.float32(bounds_array[-1] - 1e-4),
                    )
                    k = np.clip(np.searchsorted(bounds_array, s, side="right") - 1, 0, pieces - 1)
                    f = (s - bounds_array[k]) / np.maximum(bounds_array[k + 1] - bounds_array[k], np.float32(1e-6))
                    u = us[k] + (us[k + 1] - us[k]) * f
                    v = v0_f32 + v_span_f32 * (across[inside] / half_f32 + np.float32(1.0)) * np.float32(0.5)
                    sample = _tiled(texture, u * full_w_f32, v * full_h_f32)
                    ri, ci = np.nonzero(inside)
                    ri, ci = ri + r0, ci + c0
                    better = sample[:, 3] > best_a[ri, ci]
                    best_a[ri[better], ci[better]] = sample[better, 3]
                    best_rgb[ri[better], ci[better]] = sample[better, :3]
            travelled += length

    out[..., :3] = np.clip(best_rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    out[..., 3] = np.clip(best_a * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out)


def _render_prop_shadow_map(
    field: HeightField,
    profile: EmpiresStarterProfile,
    placements: tuple[ManualProp | PropPlacement, ...],
    *,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Render soft ground-contact & sun-cast prop shadows in ``[0..1]`` (1 = sunlit, 0 = dark shadow)."""

    vis = np.ones((rows, cols), dtype=np.float32)
    if not placements:
        return vis
    to_sun = sun_vector(profile)
    sx, sy, sz = float(to_sun[0]), float(to_sun[1]), max(float(to_sun[2]), 0.12)
    horiz = math.hypot(sx, sy)
    cot = min(2.4, horiz / sz)
    sdx, sdy = (-sx / horiz, -sy / horiz) if horiz > 1e-6 else (0.0, 0.0)
    left, top = -field.world_width_hu / 2.0, field.world_height_hu / 2.0
    px_x = field.world_width_hu / float(cols)
    px_y = field.world_height_hu / float(rows)

    for prop in placements:
        radius = float(_PROP_RADIUS.get(prop.kind_id, 100.0))
        h_fac = float(_PROP_SHADOW_HEIGHT.get(prop.kind_id, 1.0))
        cast_len = min(radius * 1.25, radius * h_fac * min(cot, 1.5) * 0.34)
        # Two soft shadow lobes: ambient contact shadow at base + grounded sun-projected canopy shadow.
        for ox, oy, rad_scale, strength in (
            (0.0, 0.0, 0.72, 0.28),
            (sdx * cast_len, sdy * cast_len, 0.95, 0.42),
        ):
            r_hu = radius * rad_scale
            rx = max(1.2, r_hu / px_x)
            ry = max(1.2, r_hu / px_y)
            cx = (prop.x + ox - left) / px_x
            cy = (top - (prop.y + oy)) / px_y
            c0, c1 = max(0, int(cx - rx - 1)), min(cols, int(cx + rx + 2))
            r0, r1 = max(0, int(cy - ry - 1)), min(rows, int(cy + ry + 2))
            if c0 >= c1 or r0 >= r1:
                continue
            dx = (np.arange(c0, c1, dtype=np.float32)[None, :] + np.float32(0.5 - cx)) / np.float32(rx)
            dy = (np.arange(r0, r1, dtype=np.float32)[:, None] + np.float32(0.5 - cy)) / np.float32(ry)
            d2 = dx * dx + dy * dy
            falloff = np.clip(np.float32(1.0) - d2, np.float32(0.0), np.float32(1.0))
            vis[r0:r1, c0:c1] *= np.float32(1.0) - np.float32(strength) * (falloff * falloff)
    return vis


def build_splat_rgba_from_surface(
    field: HeightField,
    surface: StarterSurface,
    *,
    has_path_slots: bool = True,
    control_size_px: int = 1024,
    extra_paint_strokes: tuple[TexturePaintStroke, ...] = (),
    base_procedural_surface: StarterSurface | None = None,
) -> np.ndarray:
    """Pack ``StarterSurface`` alpha channels into a contiguous north-up uint8 RGBA GPU splat map.

    When ``extra_paint_strokes`` is provided (live 3D paint drag preview), overlays those strokes
    directly onto the surface masks in milliseconds without rebuilding terrain or reloading textures.
    """

    alpha_hf = surface.alpha_mask
    path_hf = surface.path_mask
    path_alpha_hf = surface.path_alpha_mask
    if extra_paint_strokes:
        if base_procedural_surface is not None:
            # Erase strokes restore back toward the true procedural baseline cleanly.
            from core.texture_paint import apply_texture_paint_strokes

            rows_f, cols_f = field.grid_height, field.grid_width
            b_alpha = (
                np.asarray(base_procedural_surface.alpha_mask.values, dtype=np.float64)
                if base_procedural_surface.alpha_mask is not None
                else np.zeros((rows_f, cols_f), dtype=np.float64)
            )
            b_path = (
                np.asarray(base_procedural_surface.path_mask.values, dtype=np.float64)
                if base_procedural_surface.path_mask is not None
                else None
            )
            b_palpha = (
                np.asarray(base_procedural_surface.path_alpha_mask.values, dtype=np.float64)
                if base_procedural_surface.path_alpha_mask is not None
                else b_path
            )
            out_a, out_p, out_pa, _has_path = apply_texture_paint_strokes(
                b_alpha, b_path, b_palpha, field.world_width_hu, field.world_height_hu, extra_paint_strokes
            )
            alpha_hf = HeightField(out_a, field.world_width_hu, field.world_height_hu)
            path_hf = HeightField(out_p, field.world_width_hu, field.world_height_hu) if out_p is not None else None
            path_alpha_hf = (
                HeightField(out_pa, field.world_width_hu, field.world_height_hu) if out_pa is not None else None
            )
        else:
            alpha_hf, path_hf, path_alpha_hf = apply_texture_paint_to_fields(
                field, alpha_hf, path_hf, path_alpha_hf, extra_paint_strokes
            )

    width_hu, height_hu = field.world_width_hu, field.world_height_hu
    px_hu = max(width_hu, height_hu) / float(control_size_px)
    cols = max(16, int(round(width_hu / px_hu)))
    rows = max(16, int(round(height_hu / px_hu)))
    xs = (-width_hu / 2.0 + (np.arange(cols, dtype=np.float64) + 0.5) * px_hu).astype(np.float32)
    ys = (height_hu / 2.0 - (np.arange(rows, dtype=np.float64) + 0.5) * px_hu).astype(np.float32)
    gx_1d, gy_1d = _grid_coords(field, xs, ys)

    alpha_main = (
        _bilinear_separable(np.asarray(alpha_hf.values, dtype=np.float32), gx_1d, gy_1d)
        if alpha_hf is not None
        else np.zeros((rows, cols), dtype=np.float32)
    )
    if path_hf is not None and has_path_slots:
        path_mask = _bilinear_separable(np.asarray(path_hf.values, dtype=np.float32), gx_1d, gy_1d)
        path_mask = np.clip(path_mask, np.float32(0.0), np.float32(1.0))
        alpha_path = (
            _bilinear_separable(np.asarray(path_alpha_hf.values, dtype=np.float32), gx_1d, gy_1d)
            if path_alpha_hf is not None
            else alpha_main
        )
    else:
        path_mask = np.zeros((rows, cols), dtype=np.float32)
        alpha_path = alpha_main

    water_depth_norm = np.zeros((rows, cols), dtype=np.float32)
    if surface.water_level_hu is not None:
        z_px = _bilinear_separable(np.asarray(field.values, dtype=np.float32), gx_1d, gy_1d)
        depth = np.maximum(np.float32(surface.water_level_hu) - z_px, np.float32(0.0))
        water_depth_norm = np.clip(depth / np.float32(512.0), np.float32(0.0), np.float32(1.0))

    splat = np.empty((rows, cols, 4), dtype=np.uint8)
    splat[..., 0] = np.clip(alpha_main * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    splat[..., 1] = np.clip(path_mask * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    splat[..., 2] = np.clip(alpha_path * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    splat[..., 3] = np.clip(water_depth_norm * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(splat)


def build_splat_rgba(
    state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
    *,
    control_size_px: int = 1024,
    extra_paint_strokes: tuple[TexturePaintStroke, ...] = (),
) -> np.ndarray:
    """Fast GPU splat-only rebuild from ``starter_surface()`` for live 3D texture painting."""

    surface = starter_surface(state, field, profile)
    if extra_paint_strokes:
        from dataclasses import replace as _dc_replace

        if state.textures is not None and state.textures.paint_strokes:
            stripped = _dc_replace(state.textures, paint_strokes=())
            base_state = _dc_replace(state, textures=None if stripped.is_empty() else stripped)
        else:
            base_state = state
        base_surface = starter_surface(base_state, field, profile)
        combined = (state.textures.paint_strokes if state.textures is not None else ()) + tuple(extra_paint_strokes)
        return build_splat_rgba_from_surface(
            field,
            surface,
            has_path_slots=True,
            control_size_px=control_size_px,
            extra_paint_strokes=combined,
            base_procedural_surface=base_surface,
        )
    return build_splat_rgba_from_surface(field, surface, has_path_slots=True, control_size_px=control_size_px)


def build_terrain_gpu_assets(
    state: ProjectState,
    terrain: TerrainResult,
    profile: EmpiresStarterProfile,
    game_dir: str | Path | None,
    *,
    placements: tuple[ManualProp | PropPlacement, ...] | None = None,
    control_size_px: int = 1024,
    max_texture_px: int = 1024,
) -> TerrainGPUAssets | None:
    """Build full GPU terrain texture slots and control maps from the exact export surface."""

    if game_dir is None:
        return None
    try:
        textures = game_texture_source(str(Path(game_dir).resolve()))
    except AppearanceError:
        return None

    field = terrain.heightfield
    catalog = getattr(textures, "_catalog", None)
    surface = starter_surface(state, field, profile, catalog=catalog)

    main_pair = _load_blend_slots(textures, surface.material, max_size=max_texture_px)
    if main_pair is None:
        return None
    main_slot0, main_slot1 = main_pair

    path_slot0: TerrainTextureSlot | None = None
    path_slot1: TerrainTextureSlot | None = None
    fallback_path_material = surface.path_material
    if fallback_path_material is None:
        from core import implicit_biome_preset

        implicit_preset = implicit_biome_preset(state.terrain_settings.style, state.textures)
        if state.textures is not None and state.textures.slots.path_material is not None:
            fallback_path_material = state.textures.slots.path_material
        elif implicit_preset is not None and implicit_preset.slots.path_material is not None:
            fallback_path_material = implicit_preset.slots.path_material
        elif surface.water_level_hu is not None:
            from .terrain_materials import SEAMLESS_COAST_SAND_GRASS_MATERIAL

            fallback_path_material = SEAMLESS_COAST_SAND_GRASS_MATERIAL
        else:
            fallback_path_material = profile.ground_dirt_material
    if fallback_path_material is not None:
        path_pair = _load_blend_slots(textures, fallback_path_material, max_size=max_texture_px)
        if path_pair is not None:
            path_slot0, path_slot1 = path_pair

    sky_mat = skybox_material_for(surface.material, catalog=catalog)
    sky_pair = _load_blend_slots(textures, sky_mat, max_size=min(max_texture_px, 512))
    if sky_pair is not None:
        raw_sky0, raw_sky1 = sky_pair
        # Source 3D-skybox VMTs multiply $seamless_scale by 16 (SKYBOX_3D_SCALE) because skybox
        # geometry is authored at 1:16 scale; the 3D editor renders the horizon ring at full 1:1
        # world scale, so convert 1:16 skybox UV rates back to 1:1 world units for exact seam parity.
        from .terrain_materials import SKYBOX_3D_SCALE

        is_sky_twin = sky_mat != surface.material and (
            raw_sky0.uv_per_hu > main_slot0.uv_per_hu * 4.0 or sky_mat.lower().endswith("_skybox3d")
        )
        if is_sky_twin and raw_sky0.seamless:
            raw_sky0 = TerrainTextureSlot(
                rgb=raw_sky0.rgb,
                uv_per_hu=raw_sky0.uv_per_hu / SKYBOX_3D_SCALE,
                seamless=raw_sky0.seamless,
                normal_rgb=raw_sky0.normal_rgb,
                blend_mod_channel=raw_sky0.blend_mod_channel,
            )
        if is_sky_twin and raw_sky1.seamless:
            raw_sky1 = TerrainTextureSlot(
                rgb=raw_sky1.rgb,
                uv_per_hu=raw_sky1.uv_per_hu / SKYBOX_3D_SCALE,
                seamless=raw_sky1.seamless,
                normal_rgb=raw_sky1.normal_rgb,
                blend_mod_channel=raw_sky1.blend_mod_channel,
            )
        skybox_slot0, skybox_slot1 = raw_sky0, raw_sky1
    else:
        skybox_slot0, skybox_slot1 = main_slot0, main_slot1

    width_hu, height_hu = field.world_width_hu, field.world_height_hu
    px_hu = max(width_hu, height_hu) / float(control_size_px)
    cols = max(16, int(round(width_hu / px_hu)))
    rows = max(16, int(round(height_hu / px_hu)))
    xs = (-width_hu / 2.0 + (np.arange(cols, dtype=np.float64) + 0.5) * px_hu).astype(np.float32)
    ys = (height_hu / 2.0 - (np.arange(rows, dtype=np.float64) + 0.5) * px_hu).astype(np.float32)
    gx_1d, gy_1d = _grid_coords(field, xs, ys)

    splat = build_splat_rgba_from_surface(
        field,
        surface,
        has_path_slots=(path_slot0 is not None),
        control_size_px=control_size_px,
    )

    _light_rgb, visible_grid, ao_grid, sun_rgb, sun_gain, ambient_rgb, ambient_gain = lighting_components(
        field, profile
    )
    vis_px = _bilinear_separable(visible_grid, gx_1d, gy_1d)
    ao_px = _bilinear_separable(ao_grid, gx_1d, gy_1d)

    if placements is None:
        placements = all_prop_placements(
            state,
            field,
            PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset)),
        )
    prop_shadow_px = _render_prop_shadow_map(field, profile, placements, rows=rows, cols=cols)

    light_tex = np.empty((rows, cols, 4), dtype=np.uint8)
    light_tex[..., 0] = np.clip(vis_px * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    light_tex[..., 1] = np.clip((ao_px - 0.5) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    light_tex[..., 2] = np.clip(prop_shadow_px * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    light_tex[..., 3] = 255

    track_rgba = _render_track_overlay_rgba(state, field, textures, rows=rows, cols=cols)

    return TerrainGPUAssets(
        main_slot0=main_slot0,
        main_slot1=main_slot1,
        path_slot0=path_slot0,
        path_slot1=path_slot1,
        skybox_slot0=skybox_slot0,
        skybox_slot1=skybox_slot1,
        splat_rgba=np.ascontiguousarray(splat),
        light_rgba=np.ascontiguousarray(light_tex),
        track_rgba=track_rgba,
        sun_rgb=sun_rgb,
        sun_gain=sun_gain,
        ambient_rgb=ambient_rgb,
        ambient_gain=ambient_gain,
        water_level_hu=surface.water_level_hu,
        water_tropical=(state.terrain_settings.style.value in ("ISLANDS", "COAST")),
    )


def resolve_ecology_key(state: ProjectState, profile: EmpiresStarterProfile | None = None) -> str:
    """Resolve the active prop ecology key matching the exporter."""

    if profile is not None:
        eco = getattr(profile, "prop_ecology", None) or getattr(profile, "ecology", None)
        if eco:
            return str(eco)
    lprof = landscape_profile(state.terrain_settings.style)
    return str(lprof.ecology)


def resolve_prop_instances(
    state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
    placements: tuple[ManualProp | PropPlacement, ...],
    *,
    include_auto_alpine_cliffs: bool = True,
) -> tuple[PropInstance, ...]:
    """Resolve exact StudioMDL paths, grounded Z and yaw for every prop (matches VMF export)."""

    if not placements:
        return ()
    ecology = resolve_ecology_key(state, profile)
    catalog = prop_models_for_ecology(ecology)
    category_models = state.prop_category_models
    allowed_models = state.allowed_spawn_models
    step = 96.0
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    instances: list[PropInstance] = []
    for prop in placements:
        raw_model_path = getattr(prop, "model_path", None)
        decoded_path, decoded_id = decode_prop_model_ref(raw_model_path)
        explicit_id = getattr(prop, "model_id", None) or decoded_id
        explicit_model = decoded_path or explicit_id
        is_manual = isinstance(prop, ManualProp) or getattr(prop, "zone", None) == "manual"
        eff_allowed = effective_allowed_spawn_models(
            allowed_models,
            kind_id=prop.kind_id,
            is_manual=is_manual,
        )
        if (
            not explicit_model
            and prop.kind_id not in catalog
            and not category_models.models_for_kind(prop.kind_id)
            and not (eff_allowed is not None and eff_allowed.models_for_kind(prop.kind_id))
        ):
            continue
        if is_manual:
            entry = resolve_prop_model(
                prop.kind_id,
                prop.variant,
                ecology=ecology,
                model_path=decoded_path,
                model_id=explicit_id,
                category_models=category_models,
                allowed_spawn_models=eff_allowed,
                catalog_version=state.prop_catalog_version,
            )
        else:
            entry = resolve_prop_model_or_none(
                prop.kind_id,
                prop.variant,
                ecology=ecology,
                model_path=decoded_path,
                model_id=explicit_id,
                category_models=category_models,
                allowed_spawn_models=eff_allowed,
                catalog_version=state.prop_catalog_version,
                zone=getattr(prop, "zone", None),
            )
        if entry is None:
            continue
        px_clamped = max(-half_w, min(half_w, float(prop.x)))
        py_clamped = max(-half_h, min(half_h, float(prop.y)))
        ground = field.sample_world(px_clamped, py_clamped)
        x0, x1 = max(-half_w, px_clamped - step), min(half_w, px_clamped + step)
        y0, y1 = max(-half_h, py_clamped - step), min(half_h, py_clamped + step)
        gx = (field.sample_world(x1, py_clamped) - field.sample_world(x0, py_clamped)) / max(x1 - x0, 1.0)
        gy = (field.sample_world(px_clamped, y1) - field.sample_world(px_clamped, y0)) / max(y1 - y0, 1.0)
        slope = math.hypot(gx, gy)
        entry = maybe_promote_tree_cluster(
            entry,
            kind_id=prop.kind_id,
            zone=getattr(prop, "zone", None),
            variant=prop.variant,
            slope=slope,
            px_clamped=px_clamped,
            py_clamped=py_clamped,
            half_w=half_w,
            half_h=half_h,
            ecology=ecology,
            explicit_model=explicit_model,
            category_models=category_models,
            allowed_spawn_models=eff_allowed,
            catalog_version=state.prop_catalog_version,
        )
        prop_scale = float(getattr(prop, "scale", 1.0))
        footprint = float(_PROP_RADIUS.get(prop.kind_id, 100.0)) * prop_scale
        z, yaw, pitch, roll, _sink = compute_prop_grounding_transform(
            prop.kind_id,
            prop.variant,
            prop.yaw_degrees,
            prop.z_offset_hu,
            float(entry.z_offset_hu) * prop_scale,
            ground,
            gx,
            gy,
            is_manual=is_manual,
            footprint_hu=footprint,
        )
        instances.append(
            PropInstance(
                model_path=entry.model,
                x=float(prop.x),
                y=float(prop.y),
                z=float(z),
                yaw_degrees=yaw,
                scale=prop_scale,
                kind_id=prop.kind_id,
                footprint_radius_hu=footprint,
                pitch_degrees=pitch,
                roll_degrees=roll,
                skin=int(entry.skin),
            )
        )
    if include_auto_alpine_cliffs:
        from .alpine_env_pack import resolve_auto_alpine_cliff_overhangs

        for ov in resolve_auto_alpine_cliff_overhangs(state, field):
            instances.append(
                PropInstance(
                    model_path=ov.model_path,
                    x=float(ov.x),
                    y=float(ov.y),
                    z=float(ov.z),
                    yaw_degrees=float(ov.yaw_degrees),
                    scale=float(ov.scale),
                    kind_id="cliff_rock",
                    footprint_radius_hu=340.0,
                    pitch_degrees=0.0,
                    roll_degrees=0.0,
                    skin=int(ov.skin),
                )
            )
    return tuple(instances)


def reground_prop_instances_in_aabb(
    state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
    placements: tuple[ManualProp | PropPlacement, ...],
    existing_by_model: dict[str, list[PropInstance]],
    affected_aabb: tuple[float, float, float, float] | None = None,
) -> tuple[dict[str, list[PropInstance]], frozenset[str]]:
    """Re-ground only props inside ``affected_aabb`` (padded by 128 HU), leaving all others untouched."""

    if affected_aabb is None:
        grouped: dict[str, list[PropInstance]] = {}
        for inst in resolve_prop_instances(state, field, profile, placements):
            grouped.setdefault(inst.model_path, []).append(inst)
        return grouped, frozenset(grouped.keys()) | frozenset(existing_by_model.keys())

    min_x, min_y, max_x, max_y = affected_aabb
    pad = 128.0
    x0 = float(min_x) - pad
    y0 = float(min_y) - pad
    x1 = float(max_x) + pad
    y1 = float(max_y) + pad

    affected_placements = tuple(
        p for p in placements if x0 <= float(p.x) <= x1 and y0 <= float(p.y) <= y1
    )
    models_with_existing_in_aabb = [
        mpath
        for mpath, inst_list in existing_by_model.items()
        if any(x0 <= float(inst.x) <= x1 and y0 <= float(inst.y) <= y1 for inst in inst_list)
    ]
    if not affected_placements and not models_with_existing_in_aabb:
        return existing_by_model, frozenset()

    updated: dict[str, list[PropInstance]] = dict(existing_by_model)
    changed_models: set[str] = set()
    for mpath in models_with_existing_in_aabb:
        updated[mpath] = [
            inst
            for inst in existing_by_model[mpath]
            if not (x0 <= float(inst.x) <= x1 and y0 <= float(inst.y) <= y1)
        ]
        changed_models.add(mpath)

    new_local = resolve_prop_instances(
        state, field, profile, affected_placements, include_auto_alpine_cliffs=False
    )
    for inst in new_local:
        mpath = inst.model_path
        if mpath not in changed_models:
            updated[mpath] = list(updated.get(mpath, ()))
            changed_models.add(mpath)
        updated[mpath].append(inst)

    for mpath in list(updated.keys()):
        if not updated[mpath]:
            del updated[mpath]

    return updated, frozenset(changed_models)


def resolve_skybox_tree_instances(
    state: ProjectState,
    field: HeightField,
    *,
    profile: EmpiresStarterProfile | None = None,
    precomputed_ring=None,
) -> tuple[PropInstance, ...]:
    """Resolve world-scale 3D-skybox horizon tree instances matching :mod:`source.skybox_3d`."""

    from core.layout import Point2D
    from core.terrain.canyon import canyon_vista_openings
    from core.terrain.skybox_ring import DEFAULT_RIDGE_HEIGHT_HU, SkyboxRingSettings
    from core.terrain_settings import TerrainStyle

    if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS:
        if not bool(getattr(state, "skybox_3d_enabled", True)):
            return ()
        from .alpine_env_pack import resolve_cloud_abyss_preview_instances

        fog_end = float(profile.fog_end_hu) if profile is not None else 24000.0
        abyss_items = resolve_cloud_abyss_preview_instances(
            state, field, fog_end_hu=fog_end, scale=float(SKYBOX_SCALE)
        )
        return tuple(
            PropInstance(
                model_path=item.model_path,
                x=float(item.x),
                y=float(item.y),
                z=float(item.z),
                yaw_degrees=float(item.yaw_degrees),
                scale=float(item.scale),
                kind_id=item.zone,
                footprint_radius_hu=6400.0,
                skin=int(item.skin),
            )
            for item in abyss_items
        )

    if (profile is not None and float(profile.prop_density) <= 0.0) or resolve_ecology_key(state, profile) == "arid_mesa":
        return ()

    if precomputed_ring is not None:
        ring = precomputed_ring
    else:
        terrain_res = state.terrain_result
        water_level = terrain_res.water_level_hu if terrain_res is not None else None
        open_edges = terrain_res.open_water_edges if terrain_res is not None else ()
        openings = ()
        if state.terrain_settings.style in (TerrainStyle.CANYON, TerrainStyle.HIGHLANDS, TerrainStyle.MESA, TerrainStyle.MOUNTAIN_FORTRESS):
            base_pts = tuple(Point2D(b.x, b.y) for b in (state.be_base, state.nf_base) if b is not None)
            openings = canyon_vista_openings(field.world_width_hu, field.world_height_hu, state.seed, base_points=base_pts)
        ring_cfg = SkyboxRingSettings(
            ridge_height_hu=DEFAULT_RIDGE_HEIGHT_HU * float(getattr(state, "skybox_3d_ridge_scale", 1.0)),
            inner_ring_power=int(getattr(state, "skybox_3d_inner_power", 3)),
        )
        ring = generate_skybox_ring(
            field,
            seed=state.seed,
            settings=ring_cfg,
            openings=openings,
            water_level_hu=water_level,
            open_water_edges=open_edges,
        )
    if not ring.props:
        return ()
    instances: list[PropInstance] = []
    for prop in ring.props:
        models = SKYBOX_TREE_MODELS if prop.kind == "skybox_tree" else SKYBOX_CARD_MODELS
        model = models[prop.variant % len(models)]
        instances.append(
            PropInstance(
                model_path=model,
                x=float(prop.x_hu),
                y=float(prop.y_hu),
                z=float(prop.z_hu - 2.0 * SKYBOX_SCALE),
                yaw_degrees=float(prop.yaw_degrees),
                scale=float(SKYBOX_SCALE),
                kind_id="skybox_tree",
                footprint_radius_hu=160.0,
            )
        )
    return tuple(instances)


_BE_COMMANDER_MODEL = "models/imperial/vehicles/ground/command/imp_command.mdl"
_NF_COMMANDER_MODEL = "models/nf/vehicles/ground/command/nf_command.mdl"
_BE_BARRACKS_MODEL = "models/imperial/buildings/barracks/imp_barracks.mdl"
_NF_BARRACKS_MODEL = "models/nf/buildings/barracks/nf_barracks.mdl"
_BE_REFINERY_MODEL = "models/imperial/buildings/refinery/imp_refinery.mdl"
_NF_REFINERY_MODEL = "models/nf/buildings/refinery/nf_refinery.mdl"
_BE_VF_MODEL = "models/imperial/buildings/vehiclefactory/imp_vehiclefactory.mdl"
_NF_VF_MODEL = "models/nf/buildings/vehiclefactory/nf_vehiclefactory.mdl"


def resolve_starter_building_previews(
    state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
):
    """Return resolved starter buildings / Command Vehicles (Preview = Export, honoring overrides)."""

    from .empires_starter import resolve_starter_buildings

    return resolve_starter_buildings(state, field, profile)


def resolve_gameplay_model_instances(
    state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
) -> tuple[PropInstance, ...]:
    """Resolve real Empires StudioMDL instances for bases, starter buildings, and resource nodes.

    Consumes :func:`source.empires_starter.resolve_starter_buildings` so normal 3D
    preview and VMF export share exact override-aware coordinates, yaws, and deletions.
    """

    from core import StarterBuildingKind

    instances: list[PropInstance] = []
    for item in resolve_starter_building_previews(state, field, profile):
        instances.append(
            PropInstance(
                model_path=item.model_path,
                x=float(item.x),
                y=float(item.y),
                z=float(item.z),
                yaw_degrees=float(item.yaw_degrees),
                scale=1.0,
                kind_id="commander" if item.kind is StarterBuildingKind.COMMANDER else "building",
                footprint_radius_hu=float(item.footprint_radius_hu),
            )
        )

    res_mdl = (profile.resource_prop_model or "models/props_wasteland/rockcliff01b.mdl").replace("\\", "/").lstrip("/").lower()
    for resource in state.resources:
        gz = float(field.sample_world(resource.x, resource.y))
        instances.append(
            PropInstance(
                model_path=res_mdl,
                x=float(resource.x),
                y=float(resource.y),
                z=gz,
                yaw_degrees=0.0,
                scale=1.0,
                kind_id="resource_prop",
                footprint_radius_hu=110.0,
            )
        )

    return tuple(instances)


__all__ = [
    "PropInstance",
    "SkyboxCubemap",
    "TerrainGPUAssets",
    "TerrainTextureSlot",
    "build_splat_rgba",
    "build_splat_rgba_from_surface",
    "build_terrain_gpu_assets",
    "load_skybox_cubemap",
    "reground_prop_instances_in_aabb",
    "resolve_ecology_key",
    "resolve_gameplay_model_instances",
    "resolve_prop_instances",
    "resolve_skybox_tree_instances",
    "resolve_starter_building_previews",
]
