"""Procedural 3D-skybox radial horizon fade vignette (``gm_fork`` ``skyboxfade`` technique).

Projects an ``UnlitGeneric`` translucent ``$nofog 1`` ``info_overlay`` across the outermost
3D-skybox displacement ring and ocean horizon strips so the outer silhouette of the 1:16
skybox dissolves smoothly into the exact resolved 2D-skybox horizon color without hard edges
or rectangular ocean cutoffs.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Sequence

import numpy as np

from core.skybox_settings import parse_rgb

from .procedural_textures import encode_vtf_bgra8888_mipmapped
from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

# TRILINEAR (0x0002) | CLAMPS (0x0004) | CLAMPT (0x0008) | EIGHTBITALPHA (0x2000)
_VTF_FADE_FLAGS = 0x0002 | 0x0004 | 0x0008 | 0x2000
MAX_OVERLAY_FACES = 56  # safely below Source's 64-face-per-overlay hard cap


def skybox_fade_material_name(fog_color: str) -> str:
    """Return deterministic material name ``terrain_generator/skyboxfade_<rrggbb>``."""

    r, g, b = parse_rgb(fog_color)
    return f"terrain_generator/skyboxfade_{r:02x}{g:02x}{b:02x}"


def skybox_fade_vmt_text(fog_color: str) -> str:
    """Return ``UnlitGeneric`` ``$nofog 1`` translucent decal VMT matching ``gm_fork/skyboxfade``."""

    mat = skybox_fade_material_name(fog_color)
    return (
        '"UnlitGeneric"\n'
        "{\n"
        f'\t"$basetexture" "{mat}"\n'
        '\t"$translucent" "1"\n'
        '\t"$decal" "1"\n'
        '\t"$nofog" "1"\n'
        "}\n"
    )


@lru_cache(maxsize=32)
def generate_skybox_fade_vtf_bytes(r: int, g: int, b: int, size: int = 256) -> bytes:
    """Generate a radial + perimeter horizon-fade BGRA8888 VTF tinted to ``(r, g, b)``.

    The inner ~62% stays fully transparent (alpha 0) so foreground/mid 3D-skybox mountains
    keep crisp sunlight and silhouette detail; between 62% and 96% radius it feathers via a
    C2 quintic curve to opaque horizon color at the outer skybox perimeter.
    """

    n = int(size)
    coords = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    # Blend Euclidean radius (70%) and Chebyshev square distance (30%) so both cardinal edges
    # and corners of the rectangular 3D-skybox reach full opacity cleanly before the sky cutoff.
    r_euclid = np.hypot(xx, yy)
    r_cheb = np.maximum(np.abs(xx), np.abs(yy))
    dist = 0.65 * r_euclid + 0.35 * r_cheb

    t = np.clip((dist - 0.62) / (0.96 - 0.62), 0.0, 1.0)
    alpha = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    alpha_u8 = np.round(np.clip(alpha * 255.0, 0.0, 255.0)).astype(np.uint8)

    rgba = np.empty((n, n, 4), dtype=np.uint8)
    rgba[..., 0] = max(0, min(255, int(r)))
    rgba[..., 1] = max(0, min(255, int(g)))
    rgba[..., 2] = max(0, min(255, int(b)))
    rgba[..., 3] = alpha_u8
    return encode_vtf_bgra8888_mipmapped(rgba, flags=_VTF_FADE_FLAGS)


def build_skybox_fade_overlays(
    target_solids: Sequence[Solid],
    *,
    outer_half_x_sky: float,
    outer_half_y_sky: float,
    sky_z: float,
    fog_color: str,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
) -> tuple[str, tuple[VMFEntity, ...]]:
    """Create chunked ``info_overlay`` entities projecting ``skyboxfade`` over ``target_solids``.

    Returns ``(material_name, overlay_entities)``.  Splits face lists into chunks of at most
    ``MAX_OVERLAY_FACES`` (<= 56) while sharing identical world-space UV bounds so all tiles
    receive a single seamless horizon fade.
    """

    mat_name = skybox_fade_material_name(fog_color)
    face_ids: list[int] = []
    for solid in target_solids:
        for side in solid.sides:
            if side.displacement is not None or (
                not side.material.lower().startswith("tools/")
            ):
                face_ids.append(side.vmf_id)
    if not face_ids:
        return mat_name, ()

    hx = max(float(outer_half_x_sky), 16.0)
    hy = max(float(outer_half_y_sky), 16.0)
    origin_z = float(sky_z) + 32.0
    origin_str = f"0 0 {format_float(origin_z)}"

    overlays: list[VMFEntity] = []
    for start in range(0, len(face_ids), MAX_OVERLAY_FACES):
        chunk = face_ids[start : start + MAX_OVERLAY_FACES]
        properties = (
            ("material", mat_name),
            ("sides", " ".join(str(fid) for fid in chunk)),
            ("RenderOrder", "1"),
            ("StartU", "0"),
            ("EndU", "1"),
            ("StartV", "0"),
            ("EndV", "1"),
            ("BasisOrigin", origin_str),
            ("BasisU", "1 0 0"),
            ("BasisV", "0 1 0"),
            ("BasisNormal", "0 0 1"),
            ("uv0", f"{format_float(-hx)} {format_float(-hy)} 0"),
            ("uv1", f"{format_float(-hx)} {format_float(hy)} 0"),
            ("uv2", f"{format_float(hx)} {format_float(hy)} 0"),
            ("uv3", f"{format_float(hx)} {format_float(-hy)} 0"),
            ("fademindist", "-1"),
            ("origin", origin_str),
        )
        overlays.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname="info_overlay",
                properties=properties,
                visgroup_id=visgroup_id,
            )
        )
    return mat_name, tuple(overlays)


__all__ = [
    "MAX_OVERLAY_FACES",
    "build_skybox_fade_overlays",
    "generate_skybox_fade_vtf_bytes",
    "skybox_fade_material_name",
    "skybox_fade_vmt_text",
]
