"""Deterministic ``Cloud Abyss`` 3D-skybox horizon ring, 1:16 Matterhorn peaks & volumetric cloud sea.

Used as the default 3D-skybox horizon mode for ``Mountain Fortress``: instead of pulling the
outer terrain rim upward into a bright snow plate, the perimeter plunges steeply below
``Z_cloud ≈ -280 HU`` into a dark nocturnal alpine gorge ringed by 8–12 piercing 1:16
``alpine_vista_peak_01`` silhouettes and staggered, broken groups of 1:16 ``alpine_cloud_bank_01``
clouds with wide viewing rifts straight down into the abyss.

Pure Core + NumPy module — zero Qt, OpenGL, Source, VMF, or UI imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from .heightfield import HeightField
from .noise import _rng, smooth_value_noise_at

if TYPE_CHECKING:
    from .skybox_ring import SkyboxPreviewPatch, SkyboxRingResult, SkyboxRingSettings, SkyboxRingTile

HORIZON_MODE_MOUNTAIN_RING: str = "mountain_ring"
HORIZON_MODE_CLOUD_ABYSS: str = "cloud_abyss"

CLOUD_ABYSS_Z_CLOUD_HU: float = -280.0
CLOUD_ABYSS_FLOOR_Z_HU: float = -2480.0
CLOUD_ABYSS_HURT_TOP_Z_HU: float = -820.0
CLOUD_ABYSS_RING_WIDTHS_HU: tuple[float, ...] = (1024.0, 2560.0, 4608.0)
CLOUD_ABYSS_SEA_TEX_SIZE_PX: int = 256
ALPINE_VISTA_PEAK_ASSET_ID: str = "alpine_vista_peak_01"
ALPINE_CLOUD_BANK_ASSET_ID: str = "alpine_cloud_bank_01"

# World-scale (16x of 1:16 studio model) bounding envelopes from asset manifests:
# alpine_vista_peak_01: 870x669x413 HU (z in [-48, +365]) -> 13,920x10,700x6,603 HU world-scale.
# alpine_cloud_bank_01: 891x654x80 HU (z in [-16, +64]) -> 14,260x10,463x1,277 HU world-scale.
VISTA_PEAK_HALF_XY_WORLD_HU: float = 7000.0
VISTA_PEAK_MIN_Z_REL_WORLD_HU: float = -768.0
VISTA_PEAK_MAX_Z_REL_WORLD_HU: float = 5840.0
CLOUD_BANK_HALF_XY_WORLD_HU: float = 7200.0
CLOUD_BANK_MIN_Z_REL_WORLD_HU: float = -256.0
CLOUD_BANK_MAX_Z_REL_WORLD_HU: float = 1024.0


@dataclass(frozen=True)
class CloudAbyssFogLayer:
    """One horizontal faux-volumetric height-fog / cloud-sea stratum (shared by VMF & 3D preview)."""

    layer_index: int
    z_hu: float
    alpha: float
    variant: str  # "deep" (dense base cloud deck) or "wisp" (upper moonlit mist veil)
    rotate_90: bool


# Four strictly Z-separated layers from deep abyss (-840 HU) up to rim mist (-260 HU):
# - All playable Mountain Fortress terrain sits >= +520 HU (Bases +680, Viaduct +920, Citadel +960),
#   leaving > 780 HU clearance above the highest mist layer.
# - Combined vertical opacity (~97%+) completely veils the deep abyss floor, outer cloud_abyss_ring
#   edges, and submerged alpine_vista_peak_01 base aprons while letting cliffs fade smoothly into mist.
CLOUD_ABYSS_FOG_LAYERS: tuple[CloudAbyssFogLayer, ...] = (
    CloudAbyssFogLayer(layer_index=0, z_hu=-840.0, alpha=0.92, variant="deep", rotate_90=False),
    CloudAbyssFogLayer(layer_index=1, z_hu=-640.0, alpha=0.56, variant="deep", rotate_90=True),
    CloudAbyssFogLayer(layer_index=2, z_hu=-440.0, alpha=0.38, variant="wisp", rotate_90=False),
    CloudAbyssFogLayer(layer_index=3, z_hu=-260.0, alpha=0.24, variant="wisp", rotate_90=True),
)


@dataclass(frozen=True)
class CloudAbyssVistaPeakPlacement:
    """One deterministic world-scale placement of a distant 1:16 Matterhorn vista peak."""

    asset_id: str
    x_hu: float
    y_hu: float
    z_hu: float
    yaw_degrees: float
    distance_hu: float
    azimuth_deg: float


@dataclass(frozen=True)
class CloudAbyssCloudBankPlacement:
    """One deterministic world-scale placement of a staggered 1:16 translucent cloud bank."""

    asset_id: str
    x_hu: float
    y_hu: float
    z_hu: float
    yaw_degrees: float
    tier_index: int
    distance_hu: float
    azimuth_deg: float


@dataclass(frozen=True)
class CloudAbyssScenePlan:
    """Complete deterministic plan of distant Matterhorn peaks, 360° clouds & height-fog sea."""

    z_cloud_hu: float
    hurt_top_z_hu: float
    abyss_floor_z_hu: float
    vista_peaks: tuple[CloudAbyssVistaPeakPlacement, ...]
    cloud_banks: tuple[CloudAbyssCloudBankPlacement, ...]
    max_extent_hu: float
    min_z_hu: float
    max_z_hu: float
    fog_layers: tuple[CloudAbyssFogLayer, ...] = CLOUD_ABYSS_FOG_LAYERS
    cloud_sea_half_extent_hu: float = 40960.0


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - float(edge0)) / max(float(edge1 - edge0), 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sample_field_clamped(field: HeightField, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    values = np.asarray(field.values, dtype=np.float64)
    rows, cols = values.shape
    hx = field.world_width_hu * 0.5
    hy = field.world_height_hu * 0.5
    gx = np.clip((wx + hx) / max(field.world_width_hu, 1.0) * (cols - 1), 0.0, float(cols - 1))
    gy = np.clip((wy + hy) / max(field.world_height_hu, 1.0) * (rows - 1), 0.0, float(rows - 1))
    x0 = np.minimum(np.floor(gx).astype(np.int64), max(cols - 2, 0))
    y0 = np.minimum(np.floor(gy).astype(np.int64), max(rows - 2, 0))
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    tx = gx - x0
    ty = gy - y0
    south = values[y0, x0] * (1.0 - tx) + values[y0, x1] * tx
    north = values[y1, x0] * (1.0 - tx) + values[y1, x1] * tx
    return south * (1.0 - ty) + north * ty


def _eval_cloud_abyss_surface(
    field: HeightField,
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    seed: int,
    inner_offset_hu: float,
    outer_half_x: float,
    outer_half_y: float,
    border_alpha_field: HeightField | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Cloud Abyss elevation (HU) and rock-blend alpha (0..1) at world ``(wx, wy)``."""

    hx = field.world_width_hu * 0.5
    hy = field.world_height_hu * 0.5
    dx_out = np.maximum(np.abs(wx) - hx, 0.0)
    dy_out = np.maximum(np.abs(wy) - hy, 0.0)
    dist_out = np.hypot(dx_out, dy_out)
    inside_depth = np.maximum(np.minimum(hx - np.abs(wx), hy - np.abs(wy)), 0.0)

    border_z = _sample_field_clamped(field, np.clip(wx, -hx, hx), np.clip(wy, -hy, hy))

    span_x = outer_half_x * 2.0
    span_y = outer_half_y * 2.0
    n_broad = smooth_value_noise_at(
        wx,
        wy,
        seed=seed,
        stream=611,
        wavelength_hu=4200.0,
        origin_x=-outer_half_x,
        origin_y=-outer_half_y,
        span_x=span_x,
        span_y=span_y,
    )
    n_ridge = smooth_value_noise_at(
        wx,
        wy,
        seed=seed,
        stream=617,
        wavelength_hu=1650.0,
        origin_x=-outer_half_x,
        origin_y=-outer_half_y,
        span_x=span_x,
        span_y=span_y,
    )
    # Steep craggy abyss plunge cleanly below the multi-layer cloud sea (L0 = -840 HU) into a deep
    # nocturnal gorge, docking seamlessly at dist_out == 0 with zero flat shelf or visible outer edge.
    abyss_floor = (
        CLOUD_ABYSS_FLOOR_Z_HU
        + (n_broad - 0.5) * 360.0
        - np.abs(n_ridge - 0.5) * 240.0
    )
    plunge_near = _smoothstep(0.0, 1024.0, dist_out) ** 0.85
    plunge_far = _smoothstep(896.0, 3600.0, dist_out)
    near_target_z = np.minimum(border_z - 1280.0, CLOUD_ABYSS_Z_CLOUD_HU - 920.0) + (n_ridge - 0.5) * 200.0
    z_out = border_z * (1.0 - plunge_near) + near_target_z * plunge_near
    z_out = z_out * (1.0 - plunge_far) + abyss_floor * plunge_far

    # Guarantee everything past 512 HU outside the border plunges rapidly below the cloud sea
    # so the outer ring NEVER rises as a snow rim or sits exposed above the lower cloud deck.
    below_cloud_cap = (
        CLOUD_ABYSS_Z_CLOUD_HU
        - 220.0
        - 720.0 * _smoothstep(480.0, 1280.0, dist_out)
        - 1180.0 * _smoothstep(1280.0, 3840.0, dist_out)
    )
    cap_weight = _smoothstep(224.0, 768.0, dist_out)
    z_out = z_out * (1.0 - cap_weight) + np.minimum(z_out, below_cloud_cap) * cap_weight

    # Tuck the interior overlap band smoothly underneath the playable edge (exact match at dist_out == 0).
    tuck_t = _smoothstep(0.0, 192.0, inside_depth)
    z = np.where(dist_out > 0.0, z_out, border_z + float(inner_offset_hu) * tuck_t)

    # Alpha: dock seamlessly to playable border alpha, then pure dark slate rock (1.0) in the abyss.
    if border_alpha_field is not None:
        base_alpha = np.clip(
            _sample_field_clamped(border_alpha_field, np.clip(wx, -hx, hx), np.clip(wy, -hy, hy)),
            0.0,
            1.0,
        )
    else:
        base_alpha = np.full_like(z, 0.92)
    abyss_rock_t = _smoothstep(0.0, 320.0, dist_out)
    alpha = np.clip(base_alpha * (1.0 - abyss_rock_t) + 1.0 * abyss_rock_t, 0.0, 1.0)
    return z, alpha


def _ring_edges(inner_half: float, inner_segments: int, ring_widths: tuple[float, ...]) -> np.ndarray:
    offsets = np.cumsum(ring_widths)
    neg_outer = -(inner_half + offsets[::-1])
    inner = np.linspace(-inner_half, inner_half, inner_segments + 1)
    pos_outer = inner_half + offsets
    return np.concatenate((neg_outer, inner, pos_outer))


def _eval_normals(
    field: HeightField,
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    seed: int,
    inner_offset_hu: float,
    outer_half_x: float,
    outer_half_y: float,
    eps_hu: float = 128.0,
) -> np.ndarray:
    zx_p = _eval_cloud_abyss_surface(
        field, wx + eps_hu, wy, seed=seed, inner_offset_hu=inner_offset_hu, outer_half_x=outer_half_x, outer_half_y=outer_half_y
    )[0]
    zx_m = _eval_cloud_abyss_surface(
        field, wx - eps_hu, wy, seed=seed, inner_offset_hu=inner_offset_hu, outer_half_x=outer_half_x, outer_half_y=outer_half_y
    )[0]
    zy_p = _eval_cloud_abyss_surface(
        field, wx, wy + eps_hu, seed=seed, inner_offset_hu=inner_offset_hu, outer_half_x=outer_half_x, outer_half_y=outer_half_y
    )[0]
    zy_m = _eval_cloud_abyss_surface(
        field, wx, wy - eps_hu, seed=seed, inner_offset_hu=inner_offset_hu, outer_half_x=outer_half_x, outer_half_y=outer_half_y
    )[0]
    gx = (zx_p - zx_m) / (2.0 * eps_hu)
    gy = (zy_p - zy_m) / (2.0 * eps_hu)
    nx = -gx
    ny = -gy
    nz = np.ones_like(gx)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    return np.stack((nx * inv_len, ny * inv_len, nz * inv_len), axis=-1).astype(np.float32)


def _assemble_cloud_abyss_tiles(
    field: HeightField,
    *,
    seed: int,
    settings: SkyboxRingSettings,
    border_alpha_field: HeightField | None = None,
    build_preview_patches: bool = False,
) -> tuple[SkyboxRingResult, tuple[SkyboxPreviewPatch, ...]]:
    from .skybox_ring import (
        SKYBOX_OUTER_POWER,
        SkyboxPreviewPatch,
        SkyboxRingResult,
        SkyboxRingTile,
    )

    hx = field.world_width_hu * 0.5
    hy = field.world_height_hu * 0.5
    overlap = min(float(settings.inner_overlap_hu), hx * 0.25, hy * 0.25)
    in_x = hx - overlap
    in_y = hy - overlap
    eff_widths = CLOUD_ABYSS_RING_WIDTHS_HU if len(settings.ring_widths_hu) >= 3 else settings.ring_widths_hu
    n_rings = len(eff_widths)
    x_edges = _ring_edges(in_x, settings.inner_segments_x, eff_widths)
    y_edges = _ring_edges(in_y, settings.inner_segments_y, eff_widths)
    outer_half_x = float(x_edges[-1])
    outer_half_y = float(y_edges[-1])

    nx_tiles = len(x_edges) - 1
    ny_tiles = len(y_edges) - 1
    tiles: list[SkyboxRingTile] = []
    patches: list[SkyboxPreviewPatch] = []
    min_z = math.inf
    max_z = -math.inf

    for row in range(ny_tiles):
        ry = max(n_rings - row, row - (ny_tiles - 1 - n_rings), 0)
        y0 = float(y_edges[row])
        y1 = float(y_edges[row + 1])
        for col in range(nx_tiles):
            rx = max(n_rings - col, col - (nx_tiles - 1 - n_rings), 0)
            ring_index = max(rx, ry)
            if ring_index <= 0:
                continue
            x0 = float(x_edges[col])
            x1 = float(x_edges[col + 1])
            power = int(settings.inner_ring_power) if ring_index == 1 else (3 if ring_index == 2 else SKYBOX_OUTER_POWER)
            dim = (1 << power) + 1
            xs = np.linspace(x0, x1, dim, dtype=np.float64)
            ys = np.linspace(y0, y1, dim, dtype=np.float64)
            xx, yy = np.meshgrid(xs, ys)
            zz, alpha_f = _eval_cloud_abyss_surface(
                field,
                xx,
                yy,
                seed=seed,
                inner_offset_hu=float(settings.inner_offset_hu),
                outer_half_x=outer_half_x,
                outer_half_y=outer_half_y,
                border_alpha_field=border_alpha_field,
            )
            nrm = _eval_normals(
                field,
                xx,
                yy,
                seed=seed,
                inner_offset_hu=float(settings.inner_offset_hu),
                outer_half_x=outer_half_x,
                outer_half_y=outer_half_y,
            )
            alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0.0, 255.0).astype(np.uint8)
            min_z = min(min_z, float(zz.min()))
            max_z = max(max_z, float(zz.max()))
            tiles.append(
                SkyboxRingTile(
                    col=col,
                    row=row,
                    ring_index=ring_index,
                    min_x_hu=x0,
                    max_x_hu=x1,
                    min_y_hu=y0,
                    max_y_hu=y1,
                    heights_hu=zz,
                    alpha_0_255=alpha_u8,
                    normals=nrm,
                    power=power,
                )
            )
            if build_preview_patches:
                step_target = 256.0 if ring_index == 1 else (768.0 if ring_index == 2 else 1792.0)
                px_n = max(dim, min(33, int(round((x1 - x0) / step_target)) + 1))
                py_n = max(dim, min(33, int(round((y1 - y0) / step_target)) + 1))
                pxs = np.linspace(x0, x1, px_n, dtype=np.float64)
                pys = np.linspace(y0, y1, py_n, dtype=np.float64)
                pxx, pyy = np.meshgrid(pxs, pys)
                pzz, palpha = _eval_cloud_abyss_surface(
                    field,
                    pxx,
                    pyy,
                    seed=seed,
                    inner_offset_hu=float(settings.inner_offset_hu),
                    outer_half_x=outer_half_x,
                    outer_half_y=outer_half_y,
                    border_alpha_field=border_alpha_field,
                )
                pnrm = _eval_normals(
                    field,
                    pxx,
                    pyy,
                    seed=seed,
                    inner_offset_hu=float(settings.inner_offset_hu),
                    outer_half_x=outer_half_x,
                    outer_half_y=outer_half_y,
                )
                patches.append(
                    SkyboxPreviewPatch(
                        col=col,
                        row=row,
                        ring_index=ring_index,
                        xs_hu=pxs,
                        ys_hu=pys,
                        heights_hu=pzz,
                        alpha_0_1=palpha.astype(np.float32),
                        normals=pnrm,
                    )
                )

    # Enforce exact T-junction collinearity along power-3 <-> power-2 seams (VBSP sewing guarantee).
    by_coord = {(t.col, t.row): t for t in tiles}
    sewn_tiles: list[SkyboxRingTile] = []
    for tile in tiles:
        if tile.power <= SKYBOX_OUTER_POWER:
            sewn_tiles.append(tile)
            continue
        west = by_coord.get((tile.col - 1, tile.row))
        east = by_coord.get((tile.col + 1, tile.row))
        south = by_coord.get((tile.col, tile.row - 1))
        north = by_coord.get((tile.col, tile.row + 1))
        need_w = west is not None and west.power < tile.power
        need_e = east is not None and east.power < tile.power
        need_s = south is not None and south.power < tile.power
        need_n = north is not None and north.power < tile.power
        if not (need_w or need_e or need_s or need_n):
            sewn_tiles.append(tile)
            continue
        h = tile.heights_hu.copy()
        a = tile.alpha_0_255.copy()
        n = tile.normals.copy() if tile.normals is not None else None

        def _interp_1d(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            out[1::2] = 0.5 * (out[:-2:2] + out[2::2])
            return out

        def _interp_alpha(arr: np.ndarray) -> np.ndarray:
            out = arr.astype(np.float64)
            out[1::2] = 0.5 * (out[:-2:2] + out[2::2])
            return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)

        def _interp_norm(arr: np.ndarray) -> np.ndarray:
            out = arr.astype(np.float64)
            mid = 0.5 * (out[:-2:2] + out[2::2])
            lengths = np.maximum(np.linalg.norm(mid, axis=-1, keepdims=True), 1e-6)
            out[1::2] = mid / lengths
            return out.astype(np.float32)

        if need_w:
            h[:, 0] = _interp_1d(h[:, 0])
            a[:, 0] = _interp_alpha(a[:, 0])
            if n is not None:
                n[:, 0, :] = _interp_norm(n[:, 0, :])
        if need_e:
            h[:, -1] = _interp_1d(h[:, -1])
            a[:, -1] = _interp_alpha(a[:, -1])
            if n is not None:
                n[:, -1, :] = _interp_norm(n[:, -1, :])
        if need_s:
            h[0, :] = _interp_1d(h[0, :])
            a[0, :] = _interp_alpha(a[0, :])
            if n is not None:
                n[0, :, :] = _interp_norm(n[0, :, :])
        if need_n:
            h[-1, :] = _interp_1d(h[-1, :])
            a[-1, :] = _interp_alpha(a[-1, :])
            if n is not None:
                n[-1, :, :] = _interp_norm(n[-1, :, :])
        sewn_tiles.append(
            SkyboxRingTile(
                col=tile.col,
                row=tile.row,
                ring_index=tile.ring_index,
                min_x_hu=tile.min_x_hu,
                max_x_hu=tile.max_x_hu,
                min_y_hu=tile.min_y_hu,
                max_y_hu=tile.max_y_hu,
                heights_hu=h,
                alpha_0_255=a,
                normals=n,
                power=tile.power,
            )
        )

    result = SkyboxRingResult(
        tiles=tuple(sewn_tiles),
        inner_half_x_hu=in_x,
        inner_half_y_hu=in_y,
        outer_half_x_hu=outer_half_x,
        outer_half_y_hu=outer_half_y,
        min_z_hu=min_z if math.isfinite(min_z) else CLOUD_ABYSS_FLOOR_Z_HU,
        max_z_hu=max_z if math.isfinite(max_z) else 0.0,
        props=(),
    )
    return result, tuple(patches)


def generate_cloud_abyss_ring(
    field: HeightField,
    *,
    seed: int,
    settings: SkyboxRingSettings,
    border_alpha_field: HeightField | None = None,
) -> SkyboxRingResult:
    """Generate the plunging nocturnal ``Cloud Abyss`` 3D-skybox displacement ring."""

    result, _patches = _assemble_cloud_abyss_tiles(
        field,
        seed=seed,
        settings=settings,
        border_alpha_field=border_alpha_field,
        build_preview_patches=False,
    )
    return result


def build_cloud_abyss_preview_patches(
    field: HeightField,
    *,
    seed: int,
    settings: SkyboxRingSettings,
    border_alpha_field: HeightField | None = None,
) -> tuple[SkyboxRingResult, tuple[SkyboxPreviewPatch, ...]]:
    """Build both the export ``SkyboxRingResult`` and isotropic 3D preview patches for ``Cloud Abyss``."""

    return _assemble_cloud_abyss_tiles(
        field,
        seed=seed,
        settings=settings,
        border_alpha_field=border_alpha_field,
        build_preview_patches=True,
    )


def compute_cloud_abyss_sea_extent_hu(
    world_width_hu: float,
    world_height_hu: float,
    *,
    peak_outer_extent_hu: float = 0.0,
) -> float:
    """Return canonical half-extent (world HU) for the horizontal cloud-sea height-fog layers.

    Extends comfortably beyond all distant vista-peak aprons so the radial horizon alpha feather
    (0.74 -> 0.97) stays full-strength underneath every mountain base and dissolves smoothly into
    the 2D skybox well inside Source's 1:16 skybox chamber coordinate limits.
    """

    half_r = max(float(world_width_hu), float(world_height_hu)) * 0.5
    raw = max(half_r + 26624.0, float(peak_outer_extent_hu) + 10240.0, 38912.0)
    # Snap up to 512 HU grid so world & 1:16 skybox UVs divide cleanly, capped well within 1:16 bounds.
    snapped = math.ceil(raw / 512.0) * 512.0
    return float(min(snapped, 65536.0))


def synthesize_cloud_abyss_sea_rgba(
    r: int,
    g: int,
    b: int,
    *,
    variant: str = "deep",
    size: int = CLOUD_ABYSS_SEA_TEX_SIZE_PX,
) -> np.ndarray:
    """Synthesize a deterministic, radially feathered BGRA/RGBA cloud-sea texture (pure NumPy).

    Shared identically by the VMF VTF exporter (``source/cloud_abyss_fog.py``) and the OpenGL 3.3
    viewport (``ui/cloud_sea_3d.py``) so ``Preview = Export``.
    """

    n = max(32, int(size))
    is_wisp = str(variant).strip().lower() == "wisp"
    coords = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)

    # Multi-octave swirling fBM billows tuned so 4,000-8,000 HU viaduct gorges & rim bays show
    # rich puffy alpine cloud relief rather than flat uniform fog sheets.
    base_seed = 7411 if is_wisp else 7307
    warp_x = smooth_value_noise_at(
        xx, yy, seed=base_seed, stream=11, wavelength_hu=0.34,
        origin_x=-1.0, origin_y=-1.0, span_x=2.0, span_y=2.0,
    )
    warp_y = smooth_value_noise_at(
        xx, yy, seed=base_seed, stream=13, wavelength_hu=0.34,
        origin_x=-1.0, origin_y=-1.0, span_x=2.0, span_y=2.0,
    )
    wx = xx + (warp_x - 0.5) * 0.16
    wy = yy + (warp_y - 0.5) * 0.16

    n0 = smooth_value_noise_at(
        wx, wy, seed=base_seed, stream=21, wavelength_hu=0.26 if is_wisp else 0.30,
        origin_x=-1.2, origin_y=-1.2, span_x=2.4, span_y=2.4,
    )
    n1 = smooth_value_noise_at(
        wx, wy, seed=base_seed, stream=29, wavelength_hu=0.13 if is_wisp else 0.15,
        origin_x=-1.2, origin_y=-1.2, span_x=2.4, span_y=2.4,
    )
    n2 = smooth_value_noise_at(
        wx, wy, seed=base_seed, stream=37, wavelength_hu=0.068 if is_wisp else 0.080,
        origin_x=-1.2, origin_y=-1.2, span_x=2.4, span_y=2.4,
    )
    n3 = smooth_value_noise_at(
        wx, wy, seed=base_seed, stream=43, wavelength_hu=0.036 if is_wisp else 0.044,
        origin_x=-1.2, origin_y=-1.2, span_x=2.4, span_y=2.4,
    )
    fbm = np.clip(0.42 * n0 + 0.30 * n1 + 0.18 * n2 + 0.10 * n3, 0.0, 1.0)
    billow = fbm * fbm * (3.0 - 2.0 * fbm)
    puff = np.clip((billow - 0.18) / 0.72, 0.0, 1.0)
    puff = puff * puff * (3.0 - 2.0 * puff)

    # Radial + Chebyshev outer horizon feather: stays full-strength across the playable map and all
    # vista-peak bases (r <= 0.66), then dissolves smoothly via C2 quintic falloff to 0 before the
    # outer edge without introducing any dark outer halo ring against the 2D skybox clouds.
    r_euclid = np.hypot(xx, yy)
    r_cheb = np.maximum(np.abs(xx), np.abs(yy))
    dist = 0.72 * r_euclid + 0.28 * r_cheb
    fade_t = np.clip((dist - 0.66) / (0.96 - 0.66), 0.0, 1.0)
    quintic = fade_t * fade_t * fade_t * (fade_t * (fade_t * 6.0 - 15.0) + 10.0)
    radial_mask = 1.0 - quintic

    # Color harmonization derived from active fog RGB: matches alpine_cloud_bank_01 (~111 134 166)
    # on moonlit cloud crests while keeping cool deep troughs and adapting to any custom skybox.
    fr = float(max(0, min(255, int(r))))
    fg = float(max(0, min(255, int(g))))
    fb = float(max(0, min(255, int(b))))
    crest_r = min(255.0, fr * 0.55 + 96.0)
    crest_g = min(255.0, fg * 0.55 + 106.0)
    crest_b = min(255.0, fb * 0.55 + 126.0)
    if is_wisp:
        trough_mix = 0.52
        crest_mix = 1.06
        alpha_mod = 0.28 + 0.72 * puff
    else:
        trough_mix = 0.26
        crest_mix = 0.92
        alpha_mod = 0.80 + 0.20 * billow

    eff_shade = np.clip(trough_mix + (crest_mix - trough_mix) * puff, 0.0, 1.08)

    red = np.clip(fr + (crest_r - fr) * eff_shade, 0.0, 255.0)
    green = np.clip(fg + (crest_g - fg) * eff_shade, 0.0, 255.0)
    blue = np.clip(fb + (crest_b - fb) * eff_shade, 0.0, 255.0)
    alpha = np.clip(alpha_mod * radial_mask * 255.0, 0.0, 255.0)

    rgba = np.empty((n, n, 4), dtype=np.uint8)
    rgba[..., 0] = np.round(red).astype(np.uint8)
    rgba[..., 1] = np.round(green).astype(np.uint8)
    rgba[..., 2] = np.round(blue).astype(np.uint8)
    rgba[..., 3] = np.round(alpha).astype(np.uint8)
    # Guarantee zero alpha on outermost 2-px perimeter so CLAMPS|CLAMPT never leaks an edge line.
    rgba[:2, :, 3] = 0
    rgba[-2:, :, 3] = 0
    rgba[:, :2, 3] = 0
    rgba[:, -2:, 3] = 0
    return rgba


def plan_cloud_abyss_scene(
    field: HeightField,
    *,
    seed: int,
    fog_end_hu: float = 24000.0,
    moon_azimuth_deg: float = 72.0,
) -> CloudAbyssScenePlan:
    """Plan 10 piercing 1:16 Matterhorn peaks, 360° volumetric cloud banks & multi-layer cloud sea.

    Guarantees:
    - 10 dramatically composed ``alpine_vista_peak_01`` peaks (within 8–12) framing a clear
      moon-corridor around ``moon_azimuth_deg`` (~72 deg NNE), pushed cleanly past the playable
      border and sunk so their flat polygonal snow aprons remain completely submerged beneath the
      multi-layer cloud sea (``L0 = -840 HU``) while only the rugged peaks pierce above the mist.
    - Full 360-degree staggered rings of ``alpine_cloud_bank_01`` across 4 strictly separated Z
      tiers hugging the cliff perimeter and peak bases (zero naked azimuth gaps behind BE/NF bases)
      with strict per-tier horizontal separation (>= 6400 HU, zero DX9 alpha-sorting clashes).
    - Four strictly Z-separated horizontal height-fog / cloud-sea layers (``CLOUD_ABYSS_FOG_LAYERS``)
      spanning both the main world abyss chasms and the 1:16 3D skybox out to a feathered horizon.
    """

    rng = _rng(int(seed), 641)
    hx = float(field.world_width_hu) * 0.5
    hy = float(field.world_height_hu) * 0.5
    half_r = max(hx, hy)
    eff_fog = max(float(fog_end_hu), half_r + 12500.0)

    # --- 1) 10 dramatic Matterhorn vista peaks piercing the cloud sea (with clear moon corridor) ---
    # Base Z lowered into [-1340, -1620] HU so the flat circular snow apron at z_rel in [-768, -200]
    # stays strictly submerged beneath L0 (-840 HU) while the summits still tower +4200..+4500 HU!
    peak_specs: tuple[tuple[float, float, float], ...] = (
        # (delta_az_deg, radial_frac_in_band, base_z_hu)
        (-24.0, 0.16, -1420.0),   # Hero moon sentinel (East-NE)
        (+26.0, 0.14, -1340.0),   # Hero moon sentinel (North-NW)
        (+60.0, 0.54, -1520.0),   # NW towering massif
        (+94.0, 0.30, -1400.0),   # West-NW flanking spire
        (+132.0, 0.72, -1600.0),  # West deep chain
        (+168.0, 0.24, -1380.0),  # South-West sentinel
        (+204.0, 0.62, -1540.0),  # South massif
        (+242.0, 0.28, -1360.0),  # South-East dramatic peak
        (+278.0, 0.68, -1580.0),  # East deep chain
        (+308.0, 0.40, -1440.0),  # East-SE shoulder peak
    )
    # Keep even the closest peak center > half_r + VISTA_PEAK_HALF_XY_WORLD_HU so no peak skirt
    # ever encroaches on the playable map border.
    peak_r_min = max(half_r + VISTA_PEAK_HALF_XY_WORLD_HU + 400.0, 19600.0)
    peak_r_max = min(max(half_r + 11400.0, 23600.0), eff_fog * 0.96)
    if peak_r_max <= peak_r_min + 800.0:
        peak_r_max = peak_r_min + 2600.0

    vista_peaks: list[CloudAbyssVistaPeakPlacement] = []
    for idx, (d_az, r_frac, base_z) in enumerate(peak_specs):
        az_deg = (float(moon_azimuth_deg) + d_az + float(rng.uniform(-4.5, 4.5))) % 360.0
        az_rad = math.radians(az_deg)
        dist = peak_r_min + (peak_r_max - peak_r_min) * float(np.clip(r_frac + float(rng.uniform(-0.08, 0.08)), 0.0, 1.0))
        px = math.cos(az_rad) * dist
        py = math.sin(az_rad) * dist
        pz = float(base_z + float(rng.uniform(-110.0, 110.0)))
        yaw = (az_deg + 115.0 + float(idx) * 37.0 + float(rng.uniform(-18.0, 18.0))) % 360.0
        vista_peaks.append(
            CloudAbyssVistaPeakPlacement(
                asset_id=ALPINE_VISTA_PEAK_ASSET_ID,
                x_hu=round(px, 2),
                y_hu=round(py, 2),
                z_hu=round(pz, 2),
                yaw_degrees=round(yaw, 2),
                distance_hu=round(dist, 2),
                azimuth_deg=round(az_deg, 2),
            )
        )

    # --- 2) Full 360-degree staggered 3D cloud banks across 4 Z tiers (zero naked azimuth gaps) ---
    # alpine_cloud_bank_01 extends [-256, +1021] HU around its origin at 16x world scale:
    #   Tier 0 (inner cliff-foot mist): origin z ~ -840 -> billowing core -620..-180, top <= +181 HU
    #   Tier 1 (mid billowing belt):    origin z ~ -700 -> bridges every Tier-0 interval (+22.5 deg phase)
    #   Tier 2 (peak-apron shroud):     origin z ~ -580 -> wraps all 10 Matterhorn bases in 3D volume
    #   Tier 3 (outer horizon veil):    origin z ~ -470 -> merges 3D cloud sea seamlessly into 2D skybox
    tier_defs: tuple[tuple[int, int, float, float, float], ...] = (
        # (tier_index, count, phase_deg, radial_offset_from_border_hu, z_orig_hu)
        (0, 8, 12.0, 1450.0, -840.0),
        (1, 8, 34.5, 3400.0, -700.0),
        (2, 10, 21.0, 6200.0, -580.0),
        (3, 10, 39.0, 9200.0, -470.0),
    )
    max_cloud_r = min(eff_fog * 0.94, half_r + 10200.0)
    min_same_tier_sep = 6400.0

    cloud_banks: list[CloudAbyssCloudBankPlacement] = []
    tier_positions: dict[int, list[tuple[float, float]]] = {0: [], 1: [], 2: [], 3: []}
    for tier, count, phase_deg, r_off, z_orig in tier_defs:
        step_deg = 360.0 / float(count)
        for slot_idx in range(count):
            d_az = phase_deg + slot_idx * step_deg
            az_deg = (float(moon_azimuth_deg) + d_az + float(rng.uniform(-3.0, 3.0))) % 360.0
            az_rad = math.radians(az_deg)
            dist = min(max_cloud_r, max(half_r + 1250.0, half_r + r_off + float(rng.uniform(-240.0, 240.0))))
            cx = math.cos(az_rad) * dist
            cy = math.sin(az_rad) * dist
            if any(math.hypot(cx - ox, cy - oy) < min_same_tier_sep for ox, oy in tier_positions[tier]):
                continue
            cz = float(z_orig + float(rng.uniform(-32.0, 32.0)))
            yaw = (az_deg + 90.0 + float(rng.uniform(-20.0, 20.0))) % 360.0
            tier_positions[tier].append((cx, cy))
            cloud_banks.append(
                CloudAbyssCloudBankPlacement(
                    asset_id=ALPINE_CLOUD_BANK_ASSET_ID,
                    x_hu=round(cx, 2),
                    y_hu=round(cy, 2),
                    z_hu=round(cz, 2),
                    yaw_degrees=round(yaw, 2),
                    tier_index=int(tier),
                    distance_hu=round(dist, 2),
                    azimuth_deg=round(az_deg, 2),
                )
            )

    peak_outer = max(hx, hy) + 8192.0
    min_z = CLOUD_ABYSS_FLOOR_Z_HU - 400.0
    max_z = 2048.0
    for pk in vista_peaks:
        peak_outer = max(peak_outer, abs(pk.x_hu) + VISTA_PEAK_HALF_XY_WORLD_HU, abs(pk.y_hu) + VISTA_PEAK_HALF_XY_WORLD_HU)
        min_z = min(min_z, pk.z_hu + VISTA_PEAK_MIN_Z_REL_WORLD_HU)
        max_z = max(max_z, pk.z_hu + VISTA_PEAK_MAX_Z_REL_WORLD_HU)
    for cb in cloud_banks:
        peak_outer = max(peak_outer, abs(cb.x_hu) + CLOUD_BANK_HALF_XY_WORLD_HU, abs(cb.y_hu) + CLOUD_BANK_HALF_XY_WORLD_HU)
        min_z = min(min_z, cb.z_hu + CLOUD_BANK_MIN_Z_REL_WORLD_HU)
        max_z = max(max_z, cb.z_hu + CLOUD_BANK_MAX_Z_REL_WORLD_HU)

    sea_half_extent = compute_cloud_abyss_sea_extent_hu(
        field.world_width_hu,
        field.world_height_hu,
        peak_outer_extent_hu=peak_outer,
    )
    max_extent = max(peak_outer, sea_half_extent)

    return CloudAbyssScenePlan(
        z_cloud_hu=CLOUD_ABYSS_Z_CLOUD_HU,
        hurt_top_z_hu=CLOUD_ABYSS_HURT_TOP_Z_HU,
        abyss_floor_z_hu=CLOUD_ABYSS_FLOOR_Z_HU,
        vista_peaks=tuple(vista_peaks),
        cloud_banks=tuple(cloud_banks),
        max_extent_hu=round(max_extent, 2),
        min_z_hu=round(min_z, 2),
        max_z_hu=round(max_z, 2),
        fog_layers=CLOUD_ABYSS_FOG_LAYERS,
        cloud_sea_half_extent_hu=round(sea_half_extent, 2),
    )


__all__ = [
    "ALPINE_CLOUD_BANK_ASSET_ID",
    "ALPINE_VISTA_PEAK_ASSET_ID",
    "CLOUD_ABYSS_FLOOR_Z_HU",
    "CLOUD_ABYSS_FOG_LAYERS",
    "CLOUD_ABYSS_HURT_TOP_Z_HU",
    "CLOUD_ABYSS_SEA_TEX_SIZE_PX",
    "CLOUD_ABYSS_Z_CLOUD_HU",
    "CloudAbyssCloudBankPlacement",
    "CloudAbyssFogLayer",
    "CloudAbyssScenePlan",
    "CloudAbyssVistaPeakPlacement",
    "HORIZON_MODE_CLOUD_ABYSS",
    "HORIZON_MODE_MOUNTAIN_RING",
    "build_cloud_abyss_preview_patches",
    "compute_cloud_abyss_sea_extent_hu",
    "generate_cloud_abyss_ring",
    "plan_cloud_abyss_scene",
    "synthesize_cloud_abyss_sea_rgba",
]
