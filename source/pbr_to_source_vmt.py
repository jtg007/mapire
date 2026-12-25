"""Deterministic glTF 2.0 PBR -> Source SDK 2013 DX9 (``VertexLitGeneric``) VTF/VMT pipeline.

Strictly Qt-/UI-/tools-free (``source/`` layer, < 1,000 lines). Delegates texture resizing,
normalmap green-channel inversion (OpenGL ``+Y`` -> DirectX ``-Y``), tangent renormalization,
metallic albedo lift, and DXT1/DXT5 VTF v7.2 mipmap encoding to :mod:`source.pbr_textures`
and :mod:`source.texture_synthesis` (GIL-free ``mapire_native.textures`` with exact Python
fallback under ``MAPIRE_BACKEND=python``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.mprefab import MPREFAB_MODEL_NAMESPACE

from .glb_read import GlbMaterialData
from .pbr_textures import (
    VTF_DXT5_FLAGS,
    VTF_FLAG_NORMAL,
    encode_vtf_dxt5_mipmapped,
    nearest_pot_capped,
    prepare_pbr_texture,
)
from .texture_synthesis import encode_vtf_dxt1_mipmapped

DEFAULT_MAX_TEXTURE_PX: int = 1024
_DEFAULT_SOLID_PX: int = 16


@dataclass(frozen=True)
class CompiledSourceMaterial:
    """Compiled DX9 ``VertexLitGeneric`` ``.vmt`` and companion ``.vtf`` payloads for one material."""

    slug: str
    vmt_relpath: str  # materials/models/mapire_custom/<asset_id>/<slug>.vmt
    vmt_text: str
    files: dict[str, bytes]  # lowercase POSIX relpath -> payload bytes
    is_opaque: bool
    has_normal_map: bool
    has_phong_exponent_map: bool
    mean_metallic: float
    mean_roughness: float


def _resize_gray_plane_u8(plane: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a 2D uint8 channel deterministically using :func:`prepare_pbr_texture`."""

    arr = np.ascontiguousarray(plane, dtype=np.uint8)
    if arr.shape == (target_h, target_w):
        return arr
    rgb = np.repeat(arr[..., None], 3, axis=2)
    # Build a synthetic target-sized canvas by using prepare_pbr_texture's alpha_source resampler.
    dummy = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    out = prepare_pbr_texture(
        dummy,
        max_dim=max(target_h, target_w),
        alpha_source=rgb,
        alpha_channel_index=0,
    )
    return np.ascontiguousarray(out[..., 3], dtype=np.uint8)


def _apply_normal_scale_rgb(normal_rgb: np.ndarray, scale: float) -> np.ndarray:
    s = float(scale)
    if abs(s - 1.0) <= 1e-4:
        return np.ascontiguousarray(normal_rgb, dtype=np.uint8)
    n = normal_rgb.astype(np.float32) * np.float32(2.0 / 255.0) - np.float32(1.0)
    n[..., 0] *= np.float32(s)
    n[..., 1] *= np.float32(s)
    out = np.round(np.clip((n * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0), 0.0, 255.0))
    return np.ascontiguousarray(out, dtype=np.uint8)


def _build_albedo_rgba(mat: GlbMaterialData, *, max_texture_px: int) -> np.ndarray:
    """Assemble baseColor * baseColorFactor * AO (occlusion R-channel) at power-of-two resolution."""

    r_f, g_f, b_f, a_f = mat.base_color_factor
    if mat.base_color_rgba is not None:
        base = mat.base_color_rgba.astype(np.float32)
        if abs(r_f - 1.0) > 1e-4 or abs(g_f - 1.0) > 1e-4 or abs(b_f - 1.0) > 1e-4 or abs(a_f - 1.0) > 1e-4:
            factors = np.array([r_f, g_f, b_f, a_f], dtype=np.float32)
            base = np.clip(base * factors[None, None, :], 0.0, 255.0)
        rgba_u8 = np.ascontiguousarray(np.round(base), dtype=np.uint8)
    else:
        pix = np.array(
            [
                int(round(max(0.0, min(1.0, r_f)) * 255.0)),
                int(round(max(0.0, min(1.0, g_f)) * 255.0)),
                int(round(max(0.0, min(1.0, b_f)) * 255.0)),
                int(round(max(0.0, min(1.0, a_f)) * 255.0)),
            ],
            dtype=np.uint8,
        )
        rgba_u8 = np.broadcast_to(pix[None, None, :], (_DEFAULT_SOLID_PX, _DEFAULT_SOLID_PX, 4)).copy()

    # Determine PoT target size first so AO resampling lands on exact PoT grid.
    target_h = nearest_pot_capped(int(rgba_u8.shape[0]), max_texture_px)
    target_w = nearest_pot_capped(int(rgba_u8.shape[1]), max_texture_px)
    if mat.base_color_rgba is None and mat.occlusion_r is not None:
        target_h = nearest_pot_capped(int(mat.occlusion_r.shape[0]), max_texture_px)
        target_w = nearest_pot_capped(int(mat.occlusion_r.shape[1]), max_texture_px)
        rgba_u8 = np.broadcast_to(rgba_u8[0:1, 0:1, :], (target_h, target_w, 4)).copy()

    prepped = prepare_pbr_texture(rgba_u8, max_dim=max_texture_px)
    if mat.occlusion_r is not None and mat.occlusion_strength > 1e-4:
        occ = _resize_gray_plane_u8(mat.occlusion_r, int(prepped.shape[0]), int(prepped.shape[1]))
        occ_f = occ.astype(np.float32) * np.float32(1.0 / 255.0)
        ao = np.float32(1.0) - np.float32(mat.occlusion_strength) * (np.float32(1.0) - occ_f)
        rgb_ao = prepped[..., :3].astype(np.float32) * ao[..., None]
        prepped = prepped.copy()
        prepped[..., :3] = np.round(np.clip(rgb_ao, 0.0, 255.0)).astype(np.uint8)

    return np.ascontiguousarray(prepped, dtype=np.uint8)


def _compute_effective_metallic_roughness(mat: GlbMaterialData) -> tuple[float, float, np.ndarray | None]:
    """Return ``(mean_metallic, mean_roughness, prepared_mr_rgb_or_None)``.

    Per glTF 2.0 spec: ``metallicRoughnessTexture`` G channel = roughness, B channel = metallic,
    multiplied by ``roughnessFactor`` and ``metallicFactor`` respectively.
    """

    m_f = max(0.0, min(1.0, float(mat.metallic_factor)))
    r_f = max(0.0, min(1.0, float(mat.roughness_factor)))
    if mat.metallic_roughness_rgb is None:
        return m_f, r_f, None

    mr = mat.metallic_roughness_rgb.astype(np.float32)
    rough_plane = np.clip((mr[..., 1] * np.float32(r_f)), 0.0, 255.0)
    metal_plane = np.clip((mr[..., 2] * np.float32(m_f)), 0.0, 255.0)
    mean_rough = float(rough_plane.mean() / 255.0)
    mean_metal = float(metal_plane.mean() / 255.0)
    scaled_mr = np.zeros_like(mat.metallic_roughness_rgb, dtype=np.uint8)
    scaled_mr[..., 1] = np.round(rough_plane).astype(np.uint8)
    scaled_mr[..., 2] = np.round(metal_plane).astype(np.uint8)
    return max(0.0, min(1.0, mean_metal)), max(0.0, min(1.0, mean_rough)), scaled_mr


def _build_vmt_text(
    *,
    basetexture_vmt: str,
    bumpmap_vmt: str | None,
    phong_exp_vmt: str | None,
    surfaceprop: str,
    alpha_mode: str,
    alpha_cutoff: float,
    double_sided: bool,
    mean_metallic: float,
    mean_roughness: float,
) -> str:
    gloss = max(0.05, min(0.98, 1.0 - mean_roughness))
    phong_exp = round(4.0 + (gloss**2.2) * 124.0, 2)
    phong_boost = round(0.15 + 0.65 * gloss + 1.85 * mean_metallic, 3)
    fresnel = "[0.5 0.75 1.0]" if mean_metallic >= 0.5 else "[0.05 0.35 1.0]"

    lines: list[str] = [
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture" "{basetexture_vmt}"',
    ]
    if bumpmap_vmt:
        lines.append(f'\t"$bumpmap" "{bumpmap_vmt}"')
    lines.append('\t"$phong" "1"')
    if phong_exp_vmt:
        lines.append(f'\t"$phongexponenttexture" "{phong_exp_vmt}"')
        lines.append('\t"$phongalbedotint" "1"')
    else:
        lines.append(f'\t"$phongexponent" "{phong_exp:g}"')
        if mean_metallic >= 0.35:
            lines.append('\t"$phongalbedotint" "1"')
    lines.append(f'\t"$phongboost" "{phong_boost:g}"')
    lines.append(f'\t"$phongfresnelranges" "{fresnel}"')

    if alpha_mode == "MASK":
        lines.append('\t"$alphatest" "1"')
        lines.append(f'\t"$alphatestreference" "{max(0.01, min(0.99, float(alpha_cutoff))):g}"')
    elif alpha_mode == "BLEND":
        lines.append('\t"$translucent" "1"')
    if double_sided:
        lines.append('\t"$nocull" "1"')

    lines.append(f'\t"$surfaceprop" "{surfaceprop}"')
    lines.append('\t"$model" "1"')
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def convert_glb_material_to_source(
    mat: GlbMaterialData,
    *,
    asset_id: str,
    surfaceprop: str = "concrete",
    max_texture_px: int = DEFAULT_MAX_TEXTURE_PX,
) -> CompiledSourceMaterial:
    """Convert one :class:`GlbMaterialData` deterministically into DX9 ``.vtf`` + ``.vmt`` bytes."""

    cap = max(16, int(max_texture_px))
    mat_dir_vmt = f"models/{MPREFAB_MODEL_NAMESPACE}/{asset_id}"
    mat_dir_pak = f"materials/{mat_dir_vmt}"
    slug = mat.slug
    files: dict[str, bytes] = {}

    mean_metallic, mean_roughness, scaled_mr = _compute_effective_metallic_roughness(mat)

    # 1) Albedo VTF (baseColor * factor * AO + DX9 metallic albedo lift)
    albedo_raw = _build_albedo_rgba(mat, max_texture_px=cap)
    metallic_lift = min(0.24, 0.22 * mean_metallic) if mean_metallic > 0.15 else 0.0
    albedo_prepped = prepare_pbr_texture(
        albedo_raw,
        max_dim=cap,
        metallic_lift=metallic_lift,
    )
    base_vtf_rel = f"{mat_dir_pak}/{slug}.vtf"
    is_opaque = mat.alpha_mode == "OPAQUE"
    if is_opaque:
        files[base_vtf_rel] = encode_vtf_dxt1_mipmapped(albedo_prepped[..., :3])
    elif mat.alpha_mode == "MASK":
        files[base_vtf_rel] = encode_vtf_dxt5_mipmapped(albedo_prepped, premul_alpha=False)
    else:
        files[base_vtf_rel] = encode_vtf_dxt5_mipmapped(albedo_prepped, premul_alpha=True)

    # 2) Normal map VTF (OpenGL +Y -> Source DirectX -Y green invert + roughness->gloss in alpha)
    bumpmap_vmt: str | None = None
    if mat.normal_rgb is not None:
        scaled_norm = _apply_normal_scale_rgb(mat.normal_rgb, mat.normal_scale)
        if scaled_mr is not None:
            alpha_src = scaled_mr
            alpha_idx = 1  # G channel = roughness -> invert_alpha=True produces gloss
        else:
            rough_u8 = int(round(mean_roughness * 255.0))
            alpha_src = np.full((4, 4), rough_u8, dtype=np.uint8)
            alpha_idx = 0
        norm_prepped = prepare_pbr_texture(
            scaled_norm,
            max_dim=cap,
            invert_green=True,
            renormalize_normal=True,
            alpha_source=alpha_src,
            alpha_channel_index=alpha_idx,
            invert_alpha=True,
        )
        norm_vtf_rel = f"{mat_dir_pak}/{slug}_normal.vtf"
        files[norm_vtf_rel] = encode_vtf_dxt5_mipmapped(
            norm_prepped,
            flags=VTF_DXT5_FLAGS | VTF_FLAG_NORMAL,
            premul_alpha=False,
            normal_map=True,
        )
        bumpmap_vmt = f"{mat_dir_vmt}/{slug}_normal"

    # 3) Optional Phong exponent map VTF when metallicRoughnessTexture provides spatial variation
    phong_exp_vmt: str | None = None
    if scaled_mr is not None:
        phong_rgb = np.zeros_like(scaled_mr, dtype=np.uint8)
        phong_rgb[..., 0] = np.uint8(255) - scaled_mr[..., 1]  # R = gloss/exponent
        phong_rgb[..., 1] = scaled_mr[..., 2]  # G = metallic albedo tint
        phong_prepped = prepare_pbr_texture(phong_rgb, max_dim=cap)
        phong_vtf_rel = f"{mat_dir_pak}/{slug}_phong.vtf"
        files[phong_vtf_rel] = encode_vtf_dxt1_mipmapped(phong_prepped[..., :3])
        phong_exp_vmt = f"{mat_dir_vmt}/{slug}_phong"

    # 4) DX9 VertexLitGeneric VMT
    vmt_text = _build_vmt_text(
        basetexture_vmt=f"{mat_dir_vmt}/{slug}",
        bumpmap_vmt=bumpmap_vmt,
        phong_exp_vmt=phong_exp_vmt,
        surfaceprop=(surfaceprop or "concrete").strip().lower() or "concrete",
        alpha_mode=mat.alpha_mode,
        alpha_cutoff=mat.alpha_cutoff,
        double_sided=mat.double_sided,
        mean_metallic=mean_metallic,
        mean_roughness=mean_roughness,
    )
    vmt_relpath = f"{mat_dir_pak}/{slug}.vmt"
    files[vmt_relpath] = vmt_text.encode("utf-8")

    return CompiledSourceMaterial(
        slug=slug,
        vmt_relpath=vmt_relpath,
        vmt_text=vmt_text,
        files=files,
        is_opaque=is_opaque,
        has_normal_map=bumpmap_vmt is not None,
        has_phong_exponent_map=phong_exp_vmt is not None,
        mean_metallic=mean_metallic,
        mean_roughness=mean_roughness,
    )


__all__ = [
    "CompiledSourceMaterial",
    "DEFAULT_MAX_TEXTURE_PX",
    "convert_glb_material_to_source",
]
