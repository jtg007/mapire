"""Combined 1024x1024 meadow-grass + 3D-skybox pine-forest detail sprite atlas.

Empires' stock ``materials/detail/detailsprites.vtf`` (1024x1024) leaves its entire bottom half
(``y = 512..1023 px``, i.e. ``y = 256..512`` in 512-ref VBSP coordinates) completely empty.
By preserving the stock meadow tufts verbatim in the top half and placing four organically shaded
conifer/pine silhouettes in the bottom half, one single ``worldspawn`` ``detailmaterial`` powers
BOTH lush close-up meadow grass on the playable floor AND thousands of 1:16 pine-forest sprites
across distant 3D-skybox mountains (``gm_fork``'s ``fork_skybox_trees`` technique) at zero
static-prop budget cost.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from .procedural_textures import _fbm_periodic, encode_vtf_bgra8888_mipmapped
from .vtf_read import read_vtf_mip

COMBINED_DETAIL_MATERIAL = "terrain_generator/detailsprites_v2"
SKYBOX_TREES_DETAIL_TYPE = "tg_skybox_trees"

# TRILINEAR (0x0002) | CLAMPS (0x0004) | CLAMPT (0x0008) | EIGHTBITALPHA (0x2000)
_VTF_DETAIL_FLAGS = 0x0002 | 0x0004 | 0x0008 | 0x2000

# 4 conifer sprite cards in the empty bottom half (512-ref coords: x, y, w, h, sheet=512).
# Sized to true 1:16 conifer proportions (9..13 x 18..24 skybox HU = 144..208 x 288..384 world HU)
# so distant Ring 2/3 mountain forests match foreground rappe_fir scale seamlessly.
SKYBOX_TREE_SPRITE_SLOTS: tuple[tuple[int, int, int, int, int, int, float, float], ...] = (
    # (x, y, sw, sh, world_sky_w, world_sky_h, rand_scale, amount)
    (8, 260, 112, 248, 10, 23, 0.22, 0.30),    # tall alpine spruce
    (136, 260, 112, 248, 12, 21, 0.22, 0.28),  # broad mountain pine
    (264, 260, 112, 248, 13, 20, 0.20, 0.24),  # twin-crown conifer cluster
    (392, 260, 112, 248, 9, 20, 0.24, 0.18),   # slender rugged fir
)


def combined_detail_vmt_text() -> str:
    """Return the Source-2013 ``UnlitGeneric`` detail sprite sheet VMT."""

    return (
        '"UnlitGeneric"\n'
        "{\n"
        f'\t"$basetexture" "{COMBINED_DETAIL_MATERIAL}"\n'
        '\t"$translucent" "1"\n'
        '\t"$nocull" "1"\n'
        '\t"$vertexcolor" "1"\n'
        '\t"$vertexalpha" "1"\n'
        "}\n"
    )


def _render_conifer_card(
    width: int,
    height: int,
    *,
    seed: int,
    crown_width: float,
    tiers: int,
    twin_offset: float = 0.0,
    top_rgb: tuple[float, float, float] = (66.0, 84.0, 48.0),
    shadow_rgb: tuple[float, float, float] = (26.0, 39.0, 24.0),
) -> np.ndarray:
    """Render one organically layered, needle-edged pine/fir RGBA card for 3D-skybox forests."""

    h, w = int(height), int(width)
    # Normalized coordinates: u in [-1, 1], v=0 at top tip, v=1 at trunk base.
    u = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    n_coarse = _fbm_periodic(h, w, ((6, 4, 0.55), (12, 8, 0.30), (24, 16, 0.15)), seed)
    n_needle = _fbm_periodic(h, w, ((28, 20, 0.50), (56, 40, 0.32), (96, 64, 0.18)), seed + 31)

    def _single_tree(center_u: float, top_v: float, base_v: float, max_half_w: float, phase: float) -> tuple[np.ndarray, np.ndarray]:
        t = (v - top_v) / max(base_v - top_v, 1e-4)
        in_v = (t >= 0.0) & (t <= 1.0)
        tc = np.clip(t, 0.0, 1.0)
        # Conical fir envelope with crisp jagged layered bough tiers.
        tier_wave = 0.64 + 0.36 * np.abs(np.sin(tc * tiers * np.pi + phase)) ** 0.65
        # Slight upward curve at base + tapered apex.
        taper = (tc ** 0.80) * (1.0 - 0.18 * np.maximum(0.0, (tc - 0.85) / 0.15))
        half_w = max_half_w * taper * tier_wave
        du = np.abs(u - center_u)
        edge_jitter = (n_coarse - 0.5) * 0.20 + (n_needle - 0.5) * 0.16
        dist = half_w + edge_jitter - du
        cov = np.where(in_v, np.clip(dist / 0.028, 0.0, 1.0), 0.0)
        # Crisp needle perforations near branch tips.
        tip_mask = np.clip(1.0 - dist / np.maximum(half_w * 0.50, 0.06), 0.0, 1.0)
        cov *= np.clip(1.18 - tip_mask * (1.0 - n_needle) * 0.78, 0.0, 1.0)
        # Height + sun-left shading inside the canopy (brighter sunlit upper-left, deep cool lower-right).
        sun_bias = np.clip(0.55 - 0.35 * (u - center_u) / max(max_half_w, 0.1), 0.15, 0.95)
        shade = np.clip((1.0 - 0.58 * tc) * 0.65 + sun_bias * 0.35 + (n_needle - 0.5) * 0.26, 0.0, 1.0)
        return cov, shade

    if twin_offset > 0.0:
        cov1, sh1 = _single_tree(-twin_offset, 0.06, 0.88, crown_width * 0.76, 0.0)
        cov2, sh2 = _single_tree(twin_offset, 0.14, 0.90, crown_width * 0.72, 1.3)
        foliage_cov = np.maximum(cov1, cov2)
        foliage_shade = np.where(cov1 >= cov2, sh1, sh2)
    else:
        foliage_cov, foliage_shade = _single_tree(0.0, 0.04, 0.88, crown_width, 0.25)

    # Dark trunk anchored at bottom (v = 0.78..0.98) so sprites root cleanly into mountain slopes.
    trunk_w = 0.075 * (0.7 + 0.5 * np.clip((v - 0.78) / 0.20, 0.0, 1.0))
    trunk_cov = np.where((v >= 0.76) & (v <= 0.98), np.clip((trunk_w - np.abs(u)) / 0.03, 0.0, 1.0), 0.0)
    if twin_offset > 0.0:
        t1 = np.where((v >= 0.76) & (v <= 0.98), np.clip((0.06 - np.abs(u + twin_offset)) / 0.03, 0.0, 1.0), 0.0)
        t2 = np.where((v >= 0.78) & (v <= 0.98), np.clip((0.055 - np.abs(u - twin_offset)) / 0.03, 0.0, 1.0), 0.0)
        trunk_cov = np.maximum(t1, t2)

    alpha = np.clip(np.maximum(foliage_cov, trunk_cov), 0.0, 1.0)
    # Keep a clean 4px transparent margin on all sides so mipmaps never bleed into neighbor slots.
    margin = 4
    alpha[:margin, :] = 0.0
    alpha[-margin:, :] = 0.0
    alpha[:, :margin] = 0.0
    alpha[:, -margin:] = 0.0

    top_c = np.array(top_rgb, dtype=np.float32)
    bot_c = np.array(shadow_rgb, dtype=np.float32)
    bark_c = np.array([38.0, 32.0, 26.0], dtype=np.float32)

    foliage_rgb = bot_c + (top_c - bot_c) * foliage_shade[..., None]
    # Subtle natural dark-pine color variation across boughs.
    foliage_rgb *= (0.90 + 0.20 * n_coarse)[..., None]
    is_trunk = (trunk_cov > foliage_cov)[..., None]
    rgb = np.where(is_trunk, bark_c * (0.85 + 0.30 * n_needle)[..., None], foliage_rgb)

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = np.round(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)
    rgba[..., 3] = np.round(np.clip(alpha * 255.0, 0.0, 255.0)).astype(np.uint8)
    return rgba


def build_combined_detail_sprites_rgba(
    stock_detailsprites_vtf: bytes | None = None,
) -> np.ndarray:
    """Build the 1024x1024 RGBA combined meadow-grass (top) + skybox-conifer (bottom) sprite atlas."""

    atlas = np.zeros((1024, 1024, 4), dtype=np.uint8)
    # Fill RGB of empty pixels with dark pine green so bilinear filtering never creates white halos.
    atlas[..., 0] = 38
    atlas[..., 1] = 52
    atlas[..., 2] = 30
    atlas[..., 3] = 0

    if stock_detailsprites_vtf:
        stock_rgba = read_vtf_mip(stock_detailsprites_vtf, max_size=1024)
        sh, sw = stock_rgba.shape[:2]
        if sh == 1024 and sw == 1024:
            atlas[:512, :, :] = stock_rgba[:512, :, :]
        else:
            # Nearest-safe upscale for compact test fixtures (< 1024 px).
            ys = np.linspace(0, sh - 1, 1024).astype(np.int64)
            xs = np.linspace(0, sw - 1, 1024).astype(np.int64)
            resized = stock_rgba[ys[:, None], xs[None, :]]
            atlas[:512, :, :] = resized[:512, :, :]

    # Populate 4 distinct conifer cards across the empty bottom half (y = 512..1024, x = 0..1024).
    specs = (
        (0, 7101, 0.62, 8, 0.0, (54.0, 70.0, 42.0), (20.0, 32.0, 20.0)),
        (256, 7207, 0.74, 7, 0.0, (50.0, 66.0, 40.0), (18.0, 30.0, 19.0)),
        (512, 7309, 0.66, 7, 0.26, (58.0, 72.0, 44.0), (22.0, 34.0, 21.0)),
        (768, 7411, 0.54, 9, 0.0, (46.0, 62.0, 38.0), (17.0, 28.0, 18.0)),
    )
    for x0, seed, cw, tiers, twin, top_c, bot_c in specs:
        card = _render_conifer_card(
            256,
            512,
            seed=seed,
            crown_width=cw,
            tiers=tiers,
            twin_offset=twin,
            top_rgb=top_c,
            shadow_rgb=bot_c,
        )
        atlas[512:1024, x0 : x0 + 256, :] = card
    return atlas


def build_combined_detail_sprites_vtf_bytes(
    stock_detailsprites_vtf: bytes | None = None,
) -> bytes:
    """Encode the combined detail sprite atlas as a mipmapped BGRA8888 VTF v7.2."""

    rgba = build_combined_detail_sprites_rgba(stock_detailsprites_vtf)
    return encode_vtf_bgra8888_mipmapped(rgba, flags=_VTF_DETAIL_FLAGS)


@lru_cache(maxsize=4)
def cached_combined_detail_sprites_vtf_bytes(stock_key: str, stock_bytes: bytes | None) -> bytes:
    """Deterministic in-memory cache keyed by stock sprite sheet bytes."""

    del stock_key
    return build_combined_detail_sprites_vtf_bytes(stock_bytes)


__all__ = [
    "COMBINED_DETAIL_MATERIAL",
    "SKYBOX_TREES_DETAIL_TYPE",
    "SKYBOX_TREE_SPRITE_SLOTS",
    "build_combined_detail_sprites_rgba",
    "build_combined_detail_sprites_vtf_bytes",
    "cached_combined_detail_sprites_vtf_bytes",
    "combined_detail_vmt_text",
]
