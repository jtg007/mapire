"""PBR-to-Source DX9 texture preparation and DXT5 VTF v7.2 encoding with dual-backend dispatch.

Provides the pure-Python/NumPy reference implementations AND delegates to
``mapire_native.textures`` whenever the compiled Rust backend is active via
:func:`core.native_backend.get_native_submodule`.
"""

from __future__ import annotations

import struct

import numpy as np

from core.native_backend import get_native_submodule

from .skybox_2d import _encode_dxt1_python

_VTF_FMT_DXT1 = 13
_VTF_FMT_DXT5 = 15
_VTF_FMT_NONE = -1

# Source SDK 2013 texture flags
VTF_FLAG_NORMAL = 0x0080
# TRILINEAR (0x0002) | ANISOTROPIC (0x0010) | EIGHTBITALPHA (0x2000)
VTF_DXT5_FLAGS = 0x0002 | 0x0010 | 0x2000


def nearest_pot_capped(dim: int, max_dim: int) -> int:
    """Snap *dim* to the nearest power of two (>= 1), capped at the largest power of two <= *max_dim*."""

    cap_in = max(1, int(max_dim))
    max_pot = 1 << (cap_in.bit_length() - 1)
    d = max(1, int(dim))
    lo = 1 << (d.bit_length() - 1)
    if d == lo:
        chosen = lo
    else:
        hi = lo * 2
        chosen = hi if (d - lo) * 2 >= (hi - lo) else lo
    return max(1, min(chosen, max_pot))


def _renormalize_normal_rgb_f32(rgb: np.ndarray) -> np.ndarray:
    n = rgb * np.float32(2.0 / 255.0) - np.float32(1.0)
    len_sq = np.sum(n * n, axis=-1, keepdims=True)
    valid = len_sq >= np.float32(1e-10)
    safe_len = np.sqrt(np.where(valid, len_sq, np.float32(1.0)))
    unit = n / safe_len
    fallback = np.zeros_like(unit)
    fallback[..., 2] = np.float32(1.0)
    unit = np.where(valid, unit, fallback)
    return (unit * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)


def _encode_dxt5_alpha_blocks_python(alpha_blocks: np.ndarray) -> np.ndarray:
    """Encode ``(N, 16)`` uint8 alpha blocks into ``(N, 8)`` uint8 DXT5 alpha payloads."""

    a = alpha_blocks.astype(np.int32)  # (N, 16)
    n_blocks = a.shape[0]
    min_a = a.min(axis=1)
    max_a = a.max(axis=1)

    # Mode 1: 8-level interpolated palette (a0 > a1)
    a0_8 = max_a
    a1_8 = min_a
    pal8 = np.stack(
        [
            a0_8,
            a1_8,
            (6 * a0_8 + a1_8) // 7,
            (5 * a0_8 + 2 * a1_8) // 7,
            (4 * a0_8 + 3 * a1_8) // 7,
            (3 * a0_8 + 4 * a1_8) // 7,
            (2 * a0_8 + 5 * a1_8) // 7,
            (a0_8 + 6 * a1_8) // 7,
        ],
        axis=1,
    )  # (N, 8)
    diff8 = a[:, :, None] - pal8[:, None, :]
    err8_mat = diff8 * diff8
    idx8 = np.argmin(err8_mat, axis=2).astype(np.uint64)
    err8 = np.take_along_axis(err8_mat, idx8[..., None].astype(np.int64), axis=2).sum(axis=(1, 2))

    # Mode 2: 6-level interpolated + exact {0, 255} when extremes coexist with interior alphas
    has_extreme = np.any((a == 0) | (a == 255), axis=1)
    inner_mask = (a > 0) & (a < 255)
    has_inner = np.any(inner_mask, axis=1)
    try_mode6 = has_extreme & has_inner & (min_a != max_a)

    best_a0 = a0_8.astype(np.uint8)
    best_a1 = a1_8.astype(np.uint8)
    best_idx = idx8.copy()

    if np.any(try_mode6):
        sub_idx = np.nonzero(try_mode6)[0]
        a_sub = a[sub_idx]
        m_sub = inner_mask[sub_idx]
        a0_6 = np.where(m_sub, a_sub, 255).min(axis=1)
        a1_6 = np.where(m_sub, a_sub, 0).max(axis=1)
        zeros = np.zeros_like(a0_6)
        full = np.full_like(a0_6, 255)
        pal6 = np.stack(
            [
                a0_6,
                a1_6,
                (4 * a0_6 + a1_6) // 5,
                (3 * a0_6 + 2 * a1_6) // 5,
                (2 * a0_6 + 3 * a1_6) // 5,
                (a0_6 + 4 * a1_6) // 5,
                zeros,
                full,
            ],
            axis=1,
        )
        diff6 = a_sub[:, :, None] - pal6[:, None, :]
        err6_mat = diff6 * diff6
        idx6 = np.argmin(err6_mat, axis=2).astype(np.uint64)
        err6 = np.take_along_axis(err6_mat, idx6[..., None].astype(np.int64), axis=2).sum(axis=(1, 2))
        better = err6 < err8[sub_idx]
        if np.any(better):
            chosen = sub_idx[better]
            best_a0[chosen] = a0_6[better].astype(np.uint8)
            best_a1[chosen] = a1_6[better].astype(np.uint8)
            best_idx[chosen] = idx6[better]

    solid = min_a == max_a
    if np.any(solid):
        best_idx[solid] = 0

    shifts = (np.arange(16, dtype=np.uint64) * 3)[None, :]
    bits = np.bitwise_or.reduce(best_idx << shifts, axis=1)

    out = np.empty((n_blocks, 8), dtype=np.uint8)
    out[:, 0] = best_a0
    out[:, 1] = best_a1
    for byte_i in range(6):
        out[:, 2 + byte_i] = ((bits >> (8 * byte_i)) & 0xFF).astype(np.uint8)
    return out


def _encode_dxt5_python(rgba_uint8: np.ndarray) -> bytes:
    """Pure-NumPy DXT5 block encoder (16 bytes per 4x4 block: 8B alpha + 8B RGB)."""

    arr = np.ascontiguousarray(rgba_uint8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"DXT5 input must be (H, W, 4) uint8, got {arr.shape}")
    h, w, _ = arr.shape
    pad_h = (4 - (h % 4)) % 4
    pad_w = (4 - (w % 4)) % 4
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    ph, pw, _ = arr.shape
    bh, bw = ph // 4, pw // 4
    alpha_blocks = arr[..., 3].reshape(bh, 4, bw, 4).transpose(0, 2, 1, 3).reshape(bh * bw, 16)
    alpha_bytes = _encode_dxt5_alpha_blocks_python(alpha_blocks)
    color_raw = np.frombuffer(_encode_dxt1_python(arr[..., :3]), dtype=np.uint8).reshape(bh * bw, 8)
    combined = np.concatenate((alpha_bytes, color_raw), axis=1)
    return combined.tobytes()


def encode_dxt5(rgba_uint8: np.ndarray) -> bytes:
    """Encode an ``(H, W, 4)`` uint8 RGBA image into raw DXT5 (BC3) block bytes."""

    arr = np.ascontiguousarray(rgba_uint8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"DXT5 input must be (H, W, 4) uint8, got {arr.shape}")
    native_textures = get_native_submodule("textures")
    if native_textures is not None:
        return bytes(native_textures.encode_dxt5(arr))
    return _encode_dxt5_python(arr)


def _downsample_rgba_mip_python(cur: np.ndarray, *, premul_alpha: bool, normal_map: bool) -> np.ndarray:
    h, w, _ = cur.shape
    if h > 1 and w > 1:
        if premul_alpha and not normal_map:
            a = cur[..., 3:4] * np.float32(1.0 / 255.0)
            rgb_pm = cur[..., :3] * a
            a_ds = 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])
            rgb_ds = 0.25 * (rgb_pm[0::2, 0::2] + rgb_pm[1::2, 0::2] + rgb_pm[0::2, 1::2] + rgb_pm[1::2, 1::2])
            safe_a = np.maximum(a_ds, np.float32(1e-4))
            rgb_plain = 0.25 * (cur[0::2, 0::2, :3] + cur[1::2, 0::2, :3] + cur[0::2, 1::2, :3] + cur[1::2, 1::2, :3])
            rgb_out = np.where(a_ds > np.float32(0.01), rgb_ds / safe_a, rgb_plain)
            return np.concatenate(
                [np.clip(rgb_out, 0.0, 255.0), np.clip(a_ds * np.float32(255.0), 0.0, 255.0)],
                axis=-1,
            )
        nxt = 0.25 * (cur[0::2, 0::2] + cur[1::2, 0::2] + cur[0::2, 1::2] + cur[1::2, 1::2])
        if normal_map:
            nxt = nxt.copy()
            nxt[..., :3] = _renormalize_normal_rgb_f32(nxt[..., :3])
        return np.clip(nxt, 0.0, 255.0)
    if h > 1:
        nxt = 0.5 * (cur[0::2, :] + cur[1::2, :])
    else:
        nxt = 0.5 * (cur[:, 0::2] + cur[:, 1::2])
    if normal_map:
        nxt = nxt.copy()
        nxt[..., :3] = _renormalize_normal_rgb_f32(nxt[..., :3])
    return np.clip(nxt, 0.0, 255.0)


def _encode_vtf_dxt5_mipmapped_python(
    rgba: np.ndarray,
    *,
    flags: int = VTF_DXT5_FLAGS,
    premul_alpha: bool = True,
    lowres_max: int = 16,
    normal_map: bool = False,
) -> bytes:
    """Pure-NumPy VTF 7.2 DXT5 mipmapped reference encoder."""

    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"VTF DXT5 requires power-of-two RGBA image, got {arr.shape}")
    h, w, _ = arr.shape
    if h < 1 or w < 1 or (h & (h - 1)) != 0 or (w & (w - 1)) != 0:
        raise ValueError(f"VTF DXT5 requires power-of-two RGBA image, got {arr.shape}")

    reflectivity = arr[..., :3].reshape(-1, 3).mean(axis=0, dtype=np.float64) / 255.0
    low_fmt = _VTF_FMT_NONE
    low_w = 0
    low_h = 0
    low_res_bytes = b""

    cur = arr.astype(np.float32)
    mips: list[bytes] = []
    first = True
    while True:
        ch, cw = cur.shape[0], cur.shape[1]
        mip_u8 = arr if first else np.round(np.clip(cur, 0.0, 255.0)).astype(np.uint8)
        first = False
        mips.append(_encode_dxt5_python(mip_u8))
        if lowres_max > 0 and low_fmt == _VTF_FMT_NONE and cw <= lowres_max and ch <= lowres_max:
            low_fmt = _VTF_FMT_DXT1
            low_w, low_h = cw, ch
            low_res_bytes = _encode_dxt1_python(mip_u8[..., :3])
        if ch == 1 and cw == 1:
            break
        cur = _downsample_rgba_mip_python(cur, premul_alpha=premul_alpha, normal_map=normal_map)

    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\x00", 7, 2, 80, w, h, int(flags), 1, 0)
    struct.pack_into("<3f", header, 32, *(float(v) for v in reflectivity))
    struct.pack_into("<fiB", header, 48, 1.0, _VTF_FMT_DXT5, len(mips))
    struct.pack_into("<iBBH", header, 57, low_fmt, low_w, low_h, 1)
    return bytes(header) + low_res_bytes + b"".join(reversed(mips))


def encode_vtf_dxt5_mipmapped(
    rgba: np.ndarray,
    *,
    flags: int = VTF_DXT5_FLAGS,
    premul_alpha: bool = True,
    lowres_max: int = 16,
    normal_map: bool = False,
) -> bytes:
    """Encode a power-of-two ``(H, W, 4)`` uint8 RGBA image as VTF 7.2 DXT5 with full mip chain."""

    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"VTF DXT5 requires power-of-two RGBA image, got {arr.shape}")
    h, w, _ = arr.shape
    if h < 1 or w < 1 or (h & (h - 1)) != 0 or (w & (w - 1)) != 0:
        raise ValueError(f"VTF DXT5 requires power-of-two RGBA image, got {arr.shape}")

    native_textures = get_native_submodule("textures")
    if native_textures is not None:
        return bytes(
            native_textures.encode_vtf_dxt5_mipmapped(
                arr,
                int(flags),
                bool(premul_alpha),
                int(lowres_max),
                bool(normal_map),
            )
        )
    return _encode_vtf_dxt5_mipmapped_python(
        arr,
        flags=flags,
        premul_alpha=premul_alpha,
        lowres_max=lowres_max,
        normal_map=normal_map,
    )


def _resample_axis_f32(arr: np.ndarray, out_n: int, axis: int) -> np.ndarray:
    in_n = arr.shape[axis]
    if out_n == in_n:
        return arr
    # Move target axis to axis 0 for clean vectorized resampling.
    moved = np.moveaxis(arr, axis, 0)
    tail_shape = moved.shape[1:]
    flat = moved.reshape(in_n, -1).astype(np.float64, copy=False)
    out = np.empty((out_n, flat.shape[1]), dtype=np.float32)
    scale = float(in_n) / float(out_n)

    if out_n < in_n:
        for idx in range(out_n):
            start = idx * scale
            end = (idx + 1) * scale
            i_start = int(np.floor(start))
            i_end = min(in_n, int(np.ceil(end)))
            ii = np.arange(i_start, i_end, dtype=np.float64)
            w = np.maximum(np.minimum(end, ii + 1.0) - np.maximum(start, ii), 0.0)
            wsum = float(w.sum())
            if wsum > 0.0:
                out[idx] = ((w[:, None] * flat[i_start:i_end]).sum(axis=0) / wsum).astype(np.float32)
            else:
                out[idx] = 0.0
    else:
        pos = (np.arange(out_n, dtype=np.float64) + 0.5) * scale - 0.5
        i0_raw = np.floor(pos).astype(np.int64)
        frac = (pos - i0_raw).astype(np.float32)
        i0 = np.clip(i0_raw, 0, in_n - 1)
        i1 = np.clip(i0_raw + 1, 0, in_n - 1)
        f32_flat = moved.reshape(in_n, -1).astype(np.float32, copy=False)
        out = f32_flat[i0] * (1.0 - frac[:, None]) + f32_flat[i1] * frac[:, None]

    return np.moveaxis(out.reshape((out_n, *tail_shape)), 0, axis)


def _prepare_pbr_texture_python(
    image: np.ndarray,
    *,
    max_dim: int = 1024,
    invert_green: bool = False,
    renormalize_normal: bool = False,
    alpha_source: np.ndarray | None = None,
    alpha_channel_index: int = 0,
    invert_alpha: bool = False,
    metallic_lift: float = 0.0,
) -> np.ndarray:
    """Pure-NumPy deterministic PBR texture preparation (PoT resize, normal G-invert, alpha pack)."""

    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"image must be (H, W, 3|4) uint8, got {arr.shape}")
    in_h, in_w, in_c = arr.shape
    out_h = nearest_pot_capped(in_h, max_dim)
    out_w = nearest_pot_capped(in_w, max_dim)

    if in_c == 4:
        rgba_u8 = arr
    else:
        rgba_u8 = np.empty((in_h, in_w, 4), dtype=np.uint8)
        rgba_u8[..., :3] = arr
        rgba_u8[..., 3] = 255

    if out_h != in_h or out_w != in_w:
        tmp = _resample_axis_f32(rgba_u8.astype(np.float32), out_w, axis=1)
        tmp = _resample_axis_f32(tmp, out_h, axis=0)
        out = np.round(np.clip(tmp, 0.0, 255.0)).astype(np.uint8)
    else:
        out = rgba_u8.copy()

    if alpha_source is not None:
        a_arr = np.ascontiguousarray(alpha_source, dtype=np.uint8)
        if a_arr.ndim == 2:
            if alpha_channel_index != 0:
                raise ValueError(f"alpha_channel_index {alpha_channel_index} out of bounds for 2D alpha_source")
            plane = a_arr
        elif a_arr.ndim == 3:
            if not (0 <= alpha_channel_index < a_arr.shape[2]):
                raise ValueError(
                    f"alpha_channel_index {alpha_channel_index} out of bounds for shape {a_arr.shape}"
                )
            plane = a_arr[..., alpha_channel_index]
        else:
            raise ValueError(f"alpha_source must be 2D or 3D uint8, got {a_arr.shape}")
        if plane.shape != (out_h, out_w):
            p_f32 = _resample_axis_f32(plane.astype(np.float32), out_w, axis=1)
            p_f32 = _resample_axis_f32(p_f32, out_h, axis=0)
            plane = np.round(np.clip(p_f32, 0.0, 255.0)).astype(np.uint8)
        out[..., 3] = plane

    if invert_green:
        out[..., 1] = np.uint8(255) - out[..., 1]
    if invert_alpha:
        out[..., 3] = np.uint8(255) - out[..., 3]

    lift = float(np.clip(metallic_lift, 0.0, 1.0))
    if renormalize_normal:
        rgb_renorm = _renormalize_normal_rgb_f32(out[..., :3].astype(np.float32))
        out[..., :3] = np.round(np.clip(rgb_renorm, 0.0, 255.0)).astype(np.uint8)
    elif lift > 0.0:
        rgb_f = out[..., :3].astype(np.float32)
        rgb_lifted = rgb_f + np.float32(lift) * (np.float32(255.0) - rgb_f)
        out[..., :3] = np.round(np.clip(rgb_lifted, 0.0, 255.0)).astype(np.uint8)

    return np.ascontiguousarray(out, dtype=np.uint8)


def prepare_pbr_texture(
    image: np.ndarray,
    *,
    max_dim: int = 1024,
    invert_green: bool = False,
    renormalize_normal: bool = False,
    alpha_source: np.ndarray | None = None,
    alpha_channel_index: int = 0,
    invert_alpha: bool = False,
    metallic_lift: float = 0.0,
) -> np.ndarray:
    """Prepare an RGB/RGBA PBR image for Source Engine DX9 VTF encoding.

    Performs deterministic power-of-two resizing (capped at ``max_dim``), optional
    OpenGL->DirectX normalmap green-channel inversion (``G = 255 - G``), optional
    tangent normal renormalization, optional alpha-channel packing/inversion
    (``$phong`` / Roughness invert), and optional DX9 metallic albedo lift.
    """

    arr = np.ascontiguousarray(image, dtype=np.uint8)
    alpha_arr = None if alpha_source is None else np.ascontiguousarray(alpha_source, dtype=np.uint8)
    native_textures = get_native_submodule("textures")
    if native_textures is not None:
        return np.asarray(
            native_textures.prepare_pbr_texture(
                arr,
                int(max_dim),
                bool(invert_green),
                bool(renormalize_normal),
                alpha_arr,
                int(alpha_channel_index),
                bool(invert_alpha),
                float(metallic_lift),
            ),
            dtype=np.uint8,
        )
    return _prepare_pbr_texture_python(
        arr,
        max_dim=max_dim,
        invert_green=invert_green,
        renormalize_normal=renormalize_normal,
        alpha_source=alpha_arr,
        alpha_channel_index=alpha_channel_index,
        invert_alpha=invert_alpha,
        metallic_lift=metallic_lift,
    )


__all__ = [
    "VTF_DXT5_FLAGS",
    "VTF_FLAG_NORMAL",
    "encode_dxt5",
    "encode_vtf_dxt5_mipmapped",
    "nearest_pot_capped",
    "prepare_pbr_texture",
]
