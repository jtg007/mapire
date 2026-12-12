"""Dual-backend parity gate (MAPIRE_BACKEND=python vs MAPIRE_BACKEND=native) for mapire_native.

Verifies:
1. ``textures``: bit-determinism across repeated runs & thread counts, byte-exact VTF 7.2
   headers, full mip readback via ``source/vtf_read.py``, PBR/SSBump parity, GIL release,
   and 2048²/4096² peak-RAM ceilings.
2. ``vmf_scan``: 100% structural AST & span parity for ``parse_vmf_text`` / ``tokenize_vmf``
   (Hammer, Hammer++, BSPSource, UTF-8 BOM, non-ASCII UTF-8, comments, escapes, CRLF/LF/CR,
   malformed diagnostics), 100% byte-identical SHA-256 parity for
   ``ensure_world_solid_visgroups``, GIL release, and speed/RAM bounds on complex VMFs.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import tracemalloc

import numpy as np
import pytest

from core import native_backend as nb
from core.mesh_geometry import (
    DEFAULT_MAX_CONVEX_HULLS,
    audit_convex_collision_hulls,
    transform_mesh_scale_normals,
)
from source.pbr_textures import (
    VTF_DXT5_FLAGS,
    VTF_FLAG_NORMAL,
    encode_dxt5,
    encode_vtf_dxt5_mipmapped,
    nearest_pot_capped,
    prepare_pbr_texture,
)
from source.procedural_textures import encode_vtf_bgra8888_mipmapped
from source.skybox_2d import SkyboxAtmosphere, encode_dxt1
from source.texture_synthesis import (
    VTF_SSBUMP_FLAGS,
    compute_ssbump_from_albedo,
    encode_vtf_dxt1_mipmapped,
)
from source.vmf.raw_parser import (
    RawVMFBlock,
    RawVMFDocument,
    RawVMFProperty,
    VMFParseError,
    parse_vmf_text,
    tokenize_vmf,
)
from source.vmf_scene.srctools_adapter import ensure_world_solid_visgroups
from source.vmf_skybox_patch import patch_vmf_skybox_text
from source.vtf_read import (
    FORMAT_BGRA8888,
    FORMAT_DXT1,
    FORMAT_DXT5,
    decode_dxt,
    image_bytes,
    read_header,
    read_vtf_mip,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _require_compiled_native(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(nb.BACKEND_ENV_VAR, raising=False)
    monkeypatch.delenv(nb.REQUIRE_NATIVE_ENV_VAR, raising=False)
    nb.reset_native_backend_cache()
    nb.require_native_backend(capability="textures")
    nb.require_native_backend(capability="vmf_scan")
    nb.require_native_backend(capability="geometry")
    nb.require_native_backend(capability="spatial")
    yield
    nb.reset_native_backend_cache()


def _make_rich_rgba(height: int, width: int, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 2.0 * np.pi, height, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0 * np.pi, width, endpoint=False, dtype=np.float32)[None, :]
    r = 128.0 + 70.0 * np.sin(xx * 3.0 + yy * 2.0) + rng.normal(0.0, 18.0, size=(height, width))
    g = 120.0 + 65.0 * np.cos(xx * 5.0 - yy * 3.0) + rng.normal(0.0, 18.0, size=(height, width))
    b = 110.0 + 60.0 * np.sin(xx * 2.0 - yy * 4.0) + rng.normal(0.0, 18.0, size=(height, width))
    # Mix exact 0 cutouts, smooth alpha ramp, and exact 255 solid regions to stress both DXT5 alpha modes.
    a = 128.0 + 115.0 * np.sin(xx * 2.0 + yy * 3.0) + rng.normal(0.0, 10.0, size=(height, width))
    a = np.where(a < 28.0, 0.0, np.where(a > 228.0, 255.0, a))
    rgba = np.stack((r, g, b, a), axis=-1)
    return np.ascontiguousarray(np.clip(np.round(rgba), 0.0, 255.0), dtype=np.uint8)


def _make_tangent_normal_rgb(height: int, width: int, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 2.0 * np.pi, height, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0 * np.pi, width, endpoint=False, dtype=np.float32)[None, :]
    nx = 0.55 * np.sin(xx * 4.0) + rng.normal(0.0, 0.12, size=(height, width))
    ny = 0.55 * np.cos(yy * 4.0) + rng.normal(0.0, 0.12, size=(height, width))
    nz = np.sqrt(np.maximum(0.15, 1.0 - np.clip(nx * nx + ny * ny, 0.0, 0.85)))
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack(((nx * inv * 0.5 + 0.5) * 255.0, (ny * inv * 0.5 + 0.5) * 255.0, (nz * inv * 0.5 + 0.5) * 255.0), axis=-1)
    return np.ascontiguousarray(np.clip(np.round(rgb), 0.0, 255.0), dtype=np.uint8)


def _psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def _decode_all_vtf_mips(vtf_bytes: bytes) -> list[tuple[int, int, np.ndarray]]:
    """Read back EVERY mip level from 1x1 up to full resolution using Mapire's own VTF reader."""

    hdr = read_header(vtf_bytes)
    levels: list[tuple[int, int, np.ndarray]] = []
    for mip in range(hdr.mip_count - 1, -1, -1):
        w = max(1, hdr.width >> mip)
        h = max(1, hdr.height >> mip)
        decoded = read_vtf_mip(vtf_bytes, min_size=min(w, h), max_size=max(w, h))
        assert decoded.shape == (h, w, 4), f"mip {mip} shape mismatch: got {decoded.shape}, expected {(h, w, 4)}"
        levels.append((w, h, decoded))
    return levels


def _run_both_backends(monkeypatch: pytest.MonkeyPatch, fn):
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    assert nb.active_native_backend(capability="textures") == "python"
    py_out = fn()

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    assert nb.active_native_backend(capability="textures") == "native"
    nat_out = fn()
    nat_out_repeat = fn()
    return py_out, nat_out, nat_out_repeat


@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (4, 4), (8, 8), (64, 64), (128, 64), (32, 128), (16, 2)])
def test_vtf_dxt1_mipmapped_parity_all_mips_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int],
) -> None:
    h, w = shape
    rgb = _make_rich_rgba(h, w, seed=101 + h * 7 + w)[..., :3].copy()

    py_vtf, nat_vtf, nat_repeat = _run_both_backends(
        monkeypatch,
        lambda: encode_vtf_dxt1_mipmapped(rgb, flags=VTF_SSBUMP_FLAGS),
    )

    # 1) 100% bit-determinism across repeated native calls.
    assert nat_vtf == nat_repeat

    # 2) Exact VTF 7.2 80-byte header, flags, dimensions, mip count, low-res thumbnail metadata, and total byte size.
    assert len(nat_vtf) == len(py_vtf)
    assert nat_vtf[:80] == py_vtf[:80]
    py_hdr = read_header(py_vtf)
    nat_hdr = read_header(nat_vtf)
    assert nat_hdr == py_hdr
    assert nat_hdr.version == (7, 2)
    assert nat_hdr.width == w and nat_hdr.height == h
    assert nat_hdr.image_format == FORMAT_DXT1
    assert nat_hdr.flags == VTF_SSBUMP_FLAGS
    assert nat_hdr.low_format == FORMAT_DXT1
    assert nat_hdr.low_width <= 16 and nat_hdr.low_height <= 16

    # 3) Low-res thumbnail decodes cleanly and matches Python closely.
    low_bytes = image_bytes(nat_hdr.low_format, nat_hdr.low_width, nat_hdr.low_height)
    py_low = decode_dxt(py_vtf[80 : 80 + low_bytes], FORMAT_DXT1, nat_hdr.low_width, nat_hdr.low_height)
    nat_low = decode_dxt(nat_vtf[80 : 80 + low_bytes], FORMAT_DXT1, nat_hdr.low_width, nat_hdr.low_height)
    assert _psnr_u8(py_low[..., :3], nat_low[..., :3]) >= 45.0

    # 4) Read back EVERY mip level through Mapire's own VTF reader and enforce tight parity.
    py_mips = _decode_all_vtf_mips(py_vtf)
    nat_mips = _decode_all_vtf_mips(nat_vtf)
    assert len(py_mips) == len(nat_mips) == nat_hdr.mip_count
    for (pw, ph, py_img), (nw, nh, nat_img) in zip(py_mips, nat_mips):
        assert (pw, ph) == (nw, nh)
        psnr = _psnr_u8(py_img[..., :3], nat_img[..., :3])
        assert psnr >= 45.0, f"DXT1 mip {nw}x{nh} PSNR too low vs Python: {psnr:.2f} dB"

    # Full-res mip matches Python's reconstruction quality tightly on the high-noise stress input.
    if h >= 4 and w >= 4:
        py_mae = float(np.mean(np.abs(py_mips[-1][2][..., :3].astype(np.float32) - rgb.astype(np.float32))))
        nat_mae = float(np.mean(np.abs(nat_mips[-1][2][..., :3].astype(np.float32) - rgb.astype(np.float32))))
        assert nat_mae <= py_mae + 0.25

    # On realistic smooth gradients, DXT1 reconstructs source RGB with low error (< 5.0 MAE).
    if h == 64 and w == 64:
        yy = np.linspace(40.0, 210.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(30.0, 200.0, w, dtype=np.float32)[None, :]
        smooth = (
            np.stack((xx * 0.8 + yy * 0.2, yy * 0.9 + 0.0 * xx, 255.0 - xx * 0.6 + 0.0 * yy), axis=-1)
            .clip(0, 255)
            .astype(np.uint8)
        )
        smooth_vtf = encode_vtf_dxt1_mipmapped(smooth)
        smooth_dec = read_vtf_mip(smooth_vtf, max_size=64)[..., :3]
        assert float(np.mean(np.abs(smooth_dec.astype(np.float32) - smooth.astype(np.float32)))) < 5.0


@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (4, 4), (64, 64), (128, 64), (32, 128)])
@pytest.mark.parametrize("premul_alpha", [True, False])
def test_vtf_dxt5_mipmapped_parity_all_mips_and_alpha_modes(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int],
    premul_alpha: bool,
) -> None:
    h, w = shape
    rgba = _make_rich_rgba(h, w, seed=202 + h * 11 + w)

    py_vtf, nat_vtf, nat_repeat = _run_both_backends(
        monkeypatch,
        lambda: encode_vtf_dxt5_mipmapped(rgba, flags=VTF_DXT5_FLAGS, premul_alpha=premul_alpha),
    )

    assert nat_vtf == nat_repeat
    assert len(nat_vtf) == len(py_vtf)
    assert nat_vtf[:80] == py_vtf[:80]
    nat_hdr = read_header(nat_vtf)
    assert nat_hdr == read_header(py_vtf)
    assert nat_hdr.image_format == FORMAT_DXT5
    assert nat_hdr.low_format == FORMAT_DXT1

    py_mips = _decode_all_vtf_mips(py_vtf)
    nat_mips = _decode_all_vtf_mips(nat_vtf)
    assert len(py_mips) == len(nat_mips) == nat_hdr.mip_count
    for (pw, ph, py_img), (nw, nh, nat_img) in zip(py_mips, nat_mips):
        assert (pw, ph) == (nw, nh)
        rgb_psnr = _psnr_u8(py_img[..., :3], nat_img[..., :3])
        alpha_psnr = _psnr_u8(py_img[..., 3], nat_img[..., 3])
        assert rgb_psnr >= 45.0, f"DXT5 RGB mip {nw}x{nh} PSNR too low: {rgb_psnr:.2f} dB"
        assert alpha_psnr >= 48.0, f"DXT5 Alpha mip {nw}x{nh} PSNR too low: {alpha_psnr:.2f} dB"

    # Full-res mip matches Python's alpha reconstruction quality and preserves high alpha fidelity.
    if h >= 4 and w >= 4:
        full = nat_mips[-1][2]
        py_full = py_mips[-1][2]
        py_alpha_psnr = _psnr_u8(py_full[..., 3], rgba[..., 3])
        nat_alpha_psnr = _psnr_u8(full[..., 3], rgba[..., 3])
        assert nat_alpha_psnr >= min(32.0, py_alpha_psnr - 0.1)
        assert float(np.mean(np.abs(full[..., 3].astype(np.float32) - rgba[..., 3].astype(np.float32)))) < 4.0


@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (4, 4), (64, 64), (128, 64), (32, 128), (1, 8)])
def test_vtf_bgra8888_mipmapped_lossless_exact_parity_all_mips(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int],
) -> None:
    h, w = shape
    rgba = _make_rich_rgba(h, w, seed=303 + h * 13 + w)

    py_vtf, nat_vtf, nat_repeat = _run_both_backends(
        monkeypatch,
        lambda: encode_vtf_bgra8888_mipmapped(rgba),
    )

    assert nat_vtf == nat_repeat
    assert len(nat_vtf) == len(py_vtf)
    # Exact 80-byte VTF 7.2 header match.
    assert nat_vtf[:80] == py_vtf[:80]
    nat_hdr = read_header(nat_vtf)
    assert nat_hdr.image_format == FORMAT_BGRA8888
    assert nat_hdr == read_header(py_vtf)

    # Lossless BGRA8888: exact match on every mip level read back via source/vtf_read.py!
    py_mips = _decode_all_vtf_mips(py_vtf)
    nat_mips = _decode_all_vtf_mips(nat_vtf)
    assert len(py_mips) == len(nat_mips) == nat_hdr.mip_count
    # Mip 0 (full resolution) MUST be 100% bit-exact to source RGBA.
    assert np.array_equal(nat_mips[-1][2], rgba)
    for (pw, ph, py_img), (nw, nh, nat_img) in zip(py_mips, nat_mips):
        assert (pw, ph) == (nw, nh)
        max_diff = int(np.max(np.abs(py_img.astype(np.int16) - nat_img.astype(np.int16))))
        assert max_diff <= 1, f"BGRA8888 mip {nw}x{nh} drifted by {max_diff}"
    # Mip 0 and Mip 1 bytes are 100% identical to Python.
    assert np.array_equal(nat_mips[-1][2], py_mips[-1][2])
    if len(nat_mips) >= 2:
        assert np.array_equal(nat_mips[-2][2], py_mips[-2][2])


def test_raw_dxt1_and_dxt5_block_encoders_and_non_contiguous_views(monkeypatch: pytest.MonkeyPatch) -> None:
    rgba = _make_rich_rgba(64, 64, seed=404)
    # Non-contiguous strided slice (32x32)
    strided_rgb = rgba[::2, ::2, :3]
    strided_rgba = rgba[::2, ::2, :]
    assert not strided_rgb.flags["C_CONTIGUOUS"]

    py_d1, nat_d1, nat_d1_rep = _run_both_backends(monkeypatch, lambda: encode_dxt1(strided_rgb))
    assert nat_d1 == nat_d1_rep
    assert len(nat_d1) == len(py_d1) == (32 // 4) * (32 // 4) * 8
    dec_py_d1 = decode_dxt(py_d1, FORMAT_DXT1, 32, 32)
    dec_nat_d1 = decode_dxt(nat_d1, FORMAT_DXT1, 32, 32)
    assert _psnr_u8(dec_py_d1[..., :3], dec_nat_d1[..., :3]) >= 50.0

    py_d5, nat_d5, nat_d5_rep = _run_both_backends(monkeypatch, lambda: encode_dxt5(strided_rgba))
    assert nat_d5 == nat_d5_rep
    assert len(nat_d5) == len(py_d5) == (32 // 4) * (32 // 4) * 16
    dec_py_d5 = decode_dxt(py_d5, FORMAT_DXT5, 32, 32)
    dec_nat_d5 = decode_dxt(nat_d5, FORMAT_DXT5, 32, 32)
    assert _psnr_u8(dec_py_d5, dec_nat_d5) >= 50.0


def test_pbr_prepare_normal_invert_alpha_pack_odd_pot_resize_and_normal_mips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Exact lossless OpenGL->DirectX normal green-channel invert + roughness-to-phong alpha pack on PoT input.
    normal_rgb = _make_tangent_normal_rgb(64, 64, seed=505)
    roughness_tex = _make_rich_rgba(64, 64, seed=506)  # green channel (index 1) = glTF roughness

    py_norm, nat_norm, nat_norm_rep = _run_both_backends(
        monkeypatch,
        lambda: prepare_pbr_texture(
            normal_rgb,
            max_dim=1024,
            invert_green=True,
            alpha_source=roughness_tex,
            alpha_channel_index=1,
            invert_alpha=True,
        ),
    )
    assert np.array_equal(nat_norm, nat_norm_rep)
    assert np.array_equal(nat_norm, py_norm)
    assert np.array_equal(nat_norm[..., 0], normal_rgb[..., 0])
    assert np.array_equal(nat_norm[..., 1], np.uint8(255) - normal_rgb[..., 1])
    assert np.array_equal(nat_norm[..., 2], normal_rgb[..., 2])
    assert np.array_equal(nat_norm[..., 3], np.uint8(255) - roughness_tex[..., 1])

    # 2) Normal-map VTF DXT5 mip generation preserves unit-length normals across mips and carries VTF_FLAG_NORMAL.
    py_nvtf, nat_nvtf, nat_nvtf_rep = _run_both_backends(
        monkeypatch,
        lambda: encode_vtf_dxt5_mipmapped(
            nat_norm,
            flags=VTF_DXT5_FLAGS | VTF_FLAG_NORMAL,
            premul_alpha=False,
            normal_map=True,
        ),
    )
    assert nat_nvtf == nat_nvtf_rep
    assert nat_nvtf[:80] == py_nvtf[:80]
    nhdr = read_header(nat_nvtf)
    assert (nhdr.flags & VTF_FLAG_NORMAL) == VTF_FLAG_NORMAL
    nmips = _decode_all_vtf_mips(nat_nvtf)
    for mw, mh, img in nmips:
        if mw >= 4 and mh >= 4:
            vec = img[..., :3].astype(np.float32) * (2.0 / 255.0) - 1.0
            lens = np.sqrt(np.sum(vec * vec, axis=-1))
            assert 0.85 <= float(lens.mean()) <= 1.08, f"Normal mip {mw}x{mh} lost unit length: mean={lens.mean()}"

    # 3) Odd non-PoT dimensions resize deterministically to nearest PoT capped by max_dim.
    assert nearest_pot_capped(300, 1024) == 256
    assert nearest_pot_capped(400, 1024) == 512
    assert nearest_pot_capped(1500, 1024) == 1024
    assert nearest_pot_capped(3, 1024) == 4
    assert nearest_pot_capped(1, 1024) == 1

    odd_img = _make_rich_rgba(333, 517, seed=507)
    odd_rough = _make_rich_rgba(191, 257, seed=508)[..., 1]
    py_odd, nat_odd, nat_odd_rep = _run_both_backends(
        monkeypatch,
        lambda: prepare_pbr_texture(
            odd_img,
            max_dim=256,
            invert_green=False,
            alpha_source=odd_rough,
            invert_alpha=True,
            metallic_lift=0.25,
        ),
    )
    assert np.array_equal(nat_odd, nat_odd_rep)
    assert nat_odd.shape == py_odd.shape == (256, 256, 4)
    max_diff = int(np.max(np.abs(py_odd.astype(np.int16) - nat_odd.astype(np.int16))))
    assert max_diff <= 1, f"Odd PoT resize parity drifted by {max_diff}"

    # 4) Upscale odd dimensions (e.g. 5x3 -> 4x4 or 6x10 -> 8x8)
    tiny_odd = _make_rich_rgba(6, 10, seed=509)[..., :3].copy()
    py_up, nat_up, _ = _run_both_backends(
        monkeypatch,
        lambda: prepare_pbr_texture(tiny_odd, max_dim=16, invert_green=True, renormalize_normal=True),
    )
    assert nat_up.shape == py_up.shape == (8, 8, 4)
    assert int(np.max(np.abs(py_up.astype(np.int16) - nat_up.astype(np.int16)))) <= 1


def test_ssbump_from_albedo_parity_and_energy_conservation(monkeypatch: pytest.MonkeyPatch) -> None:
    albedo = _make_rich_rgba(256, 256, seed=606)[..., :3].copy()
    py_ss, nat_ss, nat_ss_rep = _run_both_backends(
        monkeypatch,
        lambda: compute_ssbump_from_albedo(albedo, strength=2.4, ao_strength=0.22, out_size=128),
    )
    assert np.array_equal(nat_ss, nat_ss_rep)
    assert nat_ss.shape == py_ss.shape == (128, 128, 3)
    assert nat_ss.dtype == np.uint8
    max_diff = int(np.max(np.abs(py_ss.astype(np.int16) - nat_ss.astype(np.int16))))
    mean_diff = float(np.mean(np.abs(py_ss.astype(np.float32) - nat_ss.astype(np.float32))))
    assert max_diff <= 1, f"SSBump max pixel diff vs Python: {max_diff}"
    assert mean_diff < 0.05, f"SSBump mean pixel diff vs Python: {mean_diff:.4f}"


def test_invalid_non_pot_vtf_dimensions_raise_value_error_in_both_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    bad_rgba = np.zeros((12, 8, 4), dtype=np.uint8)
    for backend in ("python", "native"):
        monkeypatch.setenv(nb.BACKEND_ENV_VAR, backend)
        with pytest.raises(ValueError):
            encode_vtf_dxt1_mipmapped(bad_rgb)
        with pytest.raises(ValueError):
            encode_vtf_dxt5_mipmapped(bad_rgba)
        with pytest.raises(ValueError):
            encode_vtf_bgra8888_mipmapped(bad_rgba)


def test_native_thread_count_invariance_bit_identical() -> None:
    """Verify 100% bit-identical output between RAYON_NUM_THREADS=1 and default multi-threading."""

    script = (
        "import hashlib, numpy as np\n"
        "from source.texture_synthesis import encode_vtf_dxt1_mipmapped, encode_vtf_dxt5_mipmapped, compute_ssbump_from_albedo, prepare_pbr_texture\n"
        "from source.procedural_textures import encode_vtf_bgra8888_mipmapped\n"
        "rng = np.random.default_rng(777)\n"
        "rgba = rng.integers(0, 256, size=(256, 256, 4), dtype=np.uint8)\n"
        "rgb = np.ascontiguousarray(rgba[..., :3])\n"
        "digests = [\n"
        "  hashlib.sha256(encode_vtf_dxt1_mipmapped(rgb)).hexdigest(),\n"
        "  hashlib.sha256(encode_vtf_dxt5_mipmapped(rgba)).hexdigest(),\n"
        "  hashlib.sha256(encode_vtf_bgra8888_mipmapped(rgba)).hexdigest(),\n"
        "  hashlib.sha256(compute_ssbump_from_albedo(rgb, out_size=128).tobytes()).hexdigest(),\n"
        "  hashlib.sha256(prepare_pbr_texture(rgba[:180, :210], max_dim=128, invert_green=True, invert_alpha=True).tobytes()).hexdigest(),\n"
        "]\n"
        "print('|'.join(digests))\n"
    )
    env_1t = dict(os.environ, MAPIRE_BACKEND="native", RAYON_NUM_THREADS="1")
    env_mt = dict(os.environ, MAPIRE_BACKEND="native", RAYON_NUM_THREADS="4")
    out_1t = subprocess.check_output([sys.executable, "-c", script], cwd=REPO_ROOT, env=env_1t, text=True, encoding="utf-8").strip()
    out_mt = subprocess.check_output([sys.executable, "-c", script], cwd=REPO_ROOT, env=env_mt, text=True, encoding="utf-8").strip()
    assert out_1t == out_mt


def test_native_releases_python_gil_during_heavy_vtf_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    rgba = np.ascontiguousarray(np.random.default_rng(88).integers(0, 256, size=(2048, 2048, 4), dtype=np.uint8))
    rgb = np.ascontiguousarray(rgba[..., :3])

    ticks = 0
    stop = threading.Event()

    def _counter() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.0005)

    worker = threading.Thread(target=_counter, daemon=True)
    worker.start()
    try:
        # Encode multiple passes so even fast CPUs overlap cleanly with the sibling Python thread.
        for _ in range(4):
            out = encode_vtf_dxt1_mipmapped(rgb)
            assert len(out) > 2_000_000
    finally:
        stop.set()
        worker.join(timeout=2.0)

    assert ticks >= 5, f"Sibling Python thread barely ran during native encoding (ticks={ticks}) — GIL may be held"


def test_native_memory_bounds_2048_and_4096() -> None:
    """Enforce strict streaming RAM ceilings at 2048² (<25 MB) and 4096² (<40 MB) vs Python's 546 MB / >2.1 GB."""

    probe = (
        "import gc, json, tracemalloc, numpy as np\n"
        "from source.texture_synthesis import encode_vtf_dxt1_mipmapped, encode_vtf_dxt5_mipmapped\n"
        "from source.vtf_read import read_header\n"
        "try:\n"
        "    import resource\n"
        "    def rss_mb():\n"
        "        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0\n"
        "except ImportError:\n"
        "    def rss_mb():\n"
        "        return None\n"
        "results = {}\n"
        "for edge in (2048, 4096):\n"
        "    rgb = np.empty((edge, edge, 3), dtype=np.uint8)\n"
        "    rgb[..., 0] = (np.arange(edge, dtype=np.uint8)[None, :] * 3) & 0xFF\n"
        "    rgb[..., 1] = (np.arange(edge, dtype=np.uint8)[:, None] * 5) & 0xFF\n"
        "    rgb[..., 2] = 96\n"
        "    gc.collect()\n"
        "    rss_before = rss_mb()\n"
        "    tracemalloc.start()\n"
        "    tracemalloc.reset_peak()\n"
        "    vtf = encode_vtf_dxt1_mipmapped(rgb)\n"
        "    _cur, peak = tracemalloc.get_traced_memory()\n"
        "    tracemalloc.stop()\n"
        "    rss_after = rss_mb()\n"
        "    hdr = read_header(vtf)\n"
        "    assert hdr.width == edge and hdr.height == edge\n"
        "    results[str(edge)] = {\n"
        "        'out_mb': len(vtf) / (1024.0 * 1024.0),\n"
        "        'tracemalloc_peak_mb': peak / (1024.0 * 1024.0),\n"
        "        'rss_delta_mb': None if (rss_before is None or rss_after is None) else max(0.0, rss_after - rss_before),\n"
        "    }\n"
        "    del vtf, rgb\n"
        "print(json.dumps(results))\n"
    )
    env = dict(os.environ, MAPIRE_BACKEND="native")
    raw = subprocess.check_output([sys.executable, "-c", probe], cwd=REPO_ROOT, env=env, text=True, encoding="utf-8")
    import json

    metrics = json.loads(raw)
    # 2048² DXT1 output is ~2.67 MB; peak RAM MUST stay strictly below 25 MB (Python used 546 MB!).
    assert metrics["2048"]["tracemalloc_peak_mb"] < 25.0, metrics["2048"]
    if metrics["2048"]["rss_delta_mb"] is not None:
        assert metrics["2048"]["rss_delta_mb"] < 25.0, metrics["2048"]
    # 4096² DXT1 output is ~10.67 MB; peak RAM MUST stay strictly below 40 MB (Python used > 2,180 MB!).
    assert metrics["4096"]["tracemalloc_peak_mb"] < 40.0, metrics["4096"]
    if metrics["4096"]["rss_delta_mb"] is not None:
        assert metrics["4096"]["rss_delta_mb"] < 40.0, metrics["4096"]


# ---------------------------------------------------------------------------
# Checkpoint 3b.1: mapire_native.vmf_scan parity gate
# ---------------------------------------------------------------------------


def _run_both_vmf_scan(monkeypatch: pytest.MonkeyPatch, fn):
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    assert nb.active_native_backend(capability="vmf_scan") == "python"
    py_out = fn()

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    assert nb.active_native_backend(capability="vmf_scan") == "native"
    nat_out = fn()
    nat_repeat = fn()
    return py_out, nat_out, nat_repeat


def _bspsource_stress_vmf() -> str:
    """Realistic Hammer++ / BSPSource VMF exercising BOM, non-ASCII, comments, escapes, CRLF/LF mix, and hidden."""

    return (
        "\ufeff// Decompiled by BSPSource v1.4.0 — ÄÖÜß café 日本語 🗺️\r\n"
        "versioninfo\r\n"
        "{\r\n"
        '\t"editorversion" "400"\r\n'
        '\t"editorbuild" "8864" // Hammer++ trailing comment äöü\n'
        "}\n"
        "visgroups\r\n"
        "{\r\n"
        "\tvisgroup\r\n"
        "\t{\r\n"
        '\t\t"name" "Mapire // Östliche Festung"\r\n'
        '\t\t"visgroupid" "9"\r\n'
        '\t\t"color" "220 75 110"\r\n'
        "\t}\r\n"
        "}\r\n"
        "world\r\n"
        "{\r\n"
        '\t"id" "1"\r\n'
        '\t"classname" "worldspawn"\r\n'
        '\t"skyname" "sky_emp_canyon"\r\n'
        '\t"comment" "say \\"hi\\" // not a comment \\\\ C:\\maps\\test\\n äöü€"\n'
        "\tsolid\r\n"
        "\t{\r\n"
        '\t\t"id" "10"\r\n'
        "\t\tside\r\n"
        "\t\t{\r\n"
        '\t\t\t"id" "100"\r\n'
        '\t\t\t"plane" "(0 64 64) (64 64 64) (64 0 64)"\r\n'
        '\t\t\t"material" "TOOLS/TOOLSCLIP"\r\n'
        '\t\t\t"uaxis" "[1 0 0 0] 0.25"\r\n'
        '\t\t\t"vaxis" "[0 -1 0 0] 0.25"\r\n'
        "\t\t}\r\n"
        "\t\teditor\r\n"
        "\t\t{\r\n"
        '\t\t\t"color" "0 180 255"\r\n'
        '\t\t\t"groupid" "4"\r\n'
        '\t\t\t"visgroupshown" "1"\r\n'
        "\t\t}\r\n"
        "\t}\r\n"
        "\tsolid\n"
        "\t{\n"
        '\t\t"id" "11"\n'
        "\t\tside\n"
        "\t\t{\n"
        '\t\t\t"id" "101"\n'
        '\t\t\t"plane" "(0 64 64) (64 64 64) (64 0 64)"\n'
        '\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"\n'
        "\t\t}\n"
        "\t\teditor\n"
        "\t\t{\n"
        '\t\t\t"visgroupshown" "1"\n'
        '\t\t\t"visgroupid" "9"\n'
        "\t\t}\n"
        "\t}\n"
        "\tsolid\r\n"
        "\t{\r\n"
        '\t\t"id" "12"\r\n'
        "\t\tside\r\n"
        "\t\t{\r\n"
        '\t\t\t"id" "102"\r\n'
        '\t\t\t"plane" "(0 64 64) (64 64 64) (64 0 64)"\r\n'
        '\t\t\t"material" "TOOLS/TOOLSCLIP"\r\n'
        "\t\t}\r\n"
        "\t}\r\n"
        "\thidden\r\n"
        "\t{\r\n"
        "\t\thidden\r\n"
        "\t\t{\r\n"
        "\t\t\tsolid\r\n"
        "\t\t\t{\r\n"
        '\t\t\t\t"id" "13"\r\n'
        "\t\t\t\teditor\r\n"
        "\t\t\t\t{\r\n"
        "\t\t\t\t}\r\n"
        "\t\t\t}\r\n"
        "\t\t}\r\n"
        "\t}\r\n"
        "}\r\n"
        "entity\r\n"
        "{\r\n"
        '\t"id" "50"\r\n'
        '\t"classname" "info_player_start"\r\n'
        '\t"origin" "0 0 64"\r\n'
        '\t"targetname" "spawn // äöü {not a brace}"\r\n'
        "\tsolid\r\n"
        "\t{\r\n"
        '\t\t"id" "10"\r\n'  # Entity solid sharing ID 10 must NOT be patched as world solid!
        "\t}\r\n"
        "}\r\n"
        "// EOF comment without trailing newline äöü"
    )


def test_vmf_scan_parse_and_tokenize_parity_on_bspsource_and_fixtures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixtures_dir = REPO_ROOT / "tests" / "fixtures" / "vmf"
    samples: list[tuple[str, str]] = [
        ("bspsource_stress", _bspsource_stress_vmf()),
        ("empty", ""),
        ("bom_only", "\ufeff"),
        ("comments_only_eof", "// trailing comment without newline äöü"),
        ("bare_cr", 'world\r{\r\t"id" "1"\r\t"k" "v"\r}'),
        ("quoted_block_name", '"world" { "k" "a\\"b\\\\c\\d" }'),
        ("inline_solids", 'world { solid { "id" "1" } solid { "id" "2" } }'),
    ]
    for name in ("minimal_valid.vmf", "nested_blocks.vmf", "duplicate_keys.vmf", "comments.vmf"):
        samples.append((name, (fixtures_dir / name).read_text(encoding="utf-8")))

    for label, text in samples:
        py_toks, nat_toks, nat_toks_rep = _run_both_vmf_scan(monkeypatch, lambda t=text: tokenize_vmf(t))
        assert nat_toks == nat_toks_rep, f"tokenize_vmf non-deterministic on {label}"
        assert nat_toks == py_toks, f"tokenize_vmf parity mismatch on {label}"

        py_doc, nat_doc, nat_doc_rep = _run_both_vmf_scan(monkeypatch, lambda t=text: parse_vmf_text(t))
        assert isinstance(nat_doc, RawVMFDocument)
        assert nat_doc == nat_doc_rep, f"parse_vmf_text non-deterministic on {label}"
        assert nat_doc == py_doc, f"parse_vmf_text nat==py mismatch on {label}"
        assert py_doc == nat_doc, f"parse_vmf_text py==nat mismatch on {label}"
        assert hash(nat_doc) == hash(py_doc), f"parse_vmf_text hash mismatch on {label}"

        # Verify lazy child views preserve exact isinstance contracts and immutability.
        for blk in nat_doc.blocks:
            assert isinstance(blk, RawVMFBlock)
            with pytest.raises(AttributeError):
                blk.name = "mutated"  # type: ignore[misc]
            for prop in blk.properties:
                assert isinstance(prop, RawVMFProperty)
                with pytest.raises(AttributeError):
                    prop.value = "mutated"  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_text",
    [
        "}",
        'world {\n  "k" "unterminated\n}',
        'world {\n  "k" "eof_unterminated',
        'world {\n  "k" "trailing_bs\\',
        'world {\n  "k" "trailing_bs_nl\\\n',
        'world\n{\n\t"id" "1"\n',
        'world { "orphan_key" }',
        'world { "orphan_key"',
        "world { { } }",
        '}\nworld { "k" "unterminated\n}',  # Combined syntax + lex error precedence!
        "\ufeffworld { \"äöü\" \"unterminated\n}",
    ],
)
def test_vmf_scan_malformed_diagnostics_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
    bad_text: str,
) -> None:
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    with pytest.raises(VMFParseError) as py_exc:
        parse_vmf_text(bad_text)

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    with pytest.raises(VMFParseError) as nat_exc:
        parse_vmf_text(bad_text)

    assert nat_exc.value.diagnostic == py_exc.value.diagnostic


def test_vmf_scan_visgroup_patch_byte_identical_parity_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = {
        10: (9, 14, 9),
        11: (9, 21),
        12: (9, 22),
        13: (9,),
        999: (5,),
    }
    cases = [
        ("bspsource_mixed_crlf_lf_bom", _bspsource_stress_vmf(), targets),
        ("lf_only", _bspsource_stress_vmf().replace("\r\n", "\n"), targets),
        ("crlf_only", _bspsource_stress_vmf().replace("\r\n", "\n").replace("\n", "\r\n"), targets),
        ("single_line_shared_pos", 'world { solid { "id" "1" } solid { "id" "2" } }', {1: (7,), 2: (8,)}),
        ("no_op_empty_targets", _bspsource_stress_vmf(), {}),
        ("no_op_missing_ids", _bspsource_stress_vmf(), {77777: (9,)}),
        (
            "escaped_and_comment_edge",
            'world\n{\n\t// solid { "id" "10" }\n\t"note" "solid { \\"id\\" \\"10\\" }"\n\tsolid\n\t{\n\t\t"id" "10"\n\t\teditor\n\t\t{\n\t\t\t"color" "1 2 3" // trailing\n\t\t}\n\t}\n}\n',
            {10: (9,)},
        ),
    ]

    for label, raw_text, tmap in cases:
        py_out, nat_out, nat_rep = _run_both_vmf_scan(
            monkeypatch,
            lambda txt=raw_text, tm=tmap: ensure_world_solid_visgroups(txt, tm),
        )
        assert nat_out == nat_rep, f"visgroup patch non-deterministic on {label}"
        py_bytes = py_out.encode("utf-8")
        nat_bytes = nat_out.encode("utf-8")
        assert hashlib.sha256(nat_bytes).hexdigest() == hashlib.sha256(py_bytes).hexdigest(), (
            f"visgroup patch byte mismatch on {label}"
        )
        assert nat_bytes == py_bytes
        # Idempotency check under native backend (all multi-line VMFs where close braces are on their own line).
        if label != "single_line_shared_pos":
            monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
            assert ensure_world_solid_visgroups(nat_out, tmap) == nat_out


def test_vmf_scan_skybox_patch_and_real_generated_vmf_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tests.test_offline_invariants import _write_combined_synthetic_vmf

    vmf_path = _write_combined_synthetic_vmf(tmp_path / "parity_real.vmf")
    vmf_text = vmf_path.read_text(encoding="utf-8")

    # 1) Full structural parse parity on a real combined VMF (world + displacements + brush & point entities).
    py_doc, nat_doc, _ = _run_both_vmf_scan(monkeypatch, lambda: parse_vmf_text(vmf_text))
    assert nat_doc == py_doc
    assert py_doc == nat_doc

    # 2) Byte-identical ensure_world_solid_visgroups on real VMF solids.
    world_solid_ids = [
        int(next(p.value for p in solid.properties if p.key.lower() == "id"))
        for blk in nat_doc.blocks
        if blk.name.lower() == "world"
        for solid in blk.blocks
        if solid.name.lower() == "solid"
    ]
    assert world_solid_ids
    vg_targets = {sid: (17, 23) for sid in world_solid_ids}
    py_patched, nat_patched, _ = _run_both_vmf_scan(
        monkeypatch,
        lambda: ensure_world_solid_visgroups(vmf_text, vg_targets),
    )
    assert nat_patched.encode("utf-8") == py_patched.encode("utf-8")

    # 3) Skybox patcher end-to-end byte-identical parity with UTF-8 BOM + CRLF + comments.
    bom_crlf = "\ufeff// Hammer++ header äöü\r\n" + vmf_text.replace("\r\n", "\n").replace("\n", "\r\n")
    atmo = SkyboxAtmosphere(
        sun_pitch_degrees=-35.0,
        sun_yaw_degrees=135.0,
        sun_light="255 244 214 550",
        ambient_light="140 165 205 180",
        fog_color="180 198 216",
        env_sun_color="255 248 220",
    )
    py_sky, nat_sky, _ = _run_both_vmf_scan(
        monkeypatch,
        lambda: patch_vmf_skybox_text(bom_crlf, "sky_parity_01", atmo),
    )
    assert nat_sky.text == py_sky.text
    assert nat_sky.text.startswith("\ufeff// Hammer++ header äöü\r\n")
    assert nat_sky.changes == py_sky.changes


def test_vmf_scan_releases_gil_and_stays_fast_on_large_vmf(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a synthetic ~5 MB VMF to stress GIL release and verify < 100 ms parse target.
    solid_chunk = (
        '\tsolid\n\t{\n\t\t"id" "{sid}"\n'
        + "".join(
            f'\t\tside\n\t\t{{\n\t\t\t"id" "{i}"\n\t\t\t"plane" "(0 64 64) (64 64 64) (64 0 64)"\n'
            '\t\t\t"material" "TOOLS/TOOLSCLIP"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}\n'
            for i in range(6)
        )
        + '\t\teditor\n\t\t{\n\t\t\t"color" "0 180 255"\n\t\t\t"visgroupshown" "1"\n\t\t}\n\t}\n'
    )
    big_vmf = (
        'versioninfo\n{\n\t"editorversion" "400"\n}\nworld\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n'
        + "".join(solid_chunk.replace("{sid}", str(10 + idx)) for idx in range(4800))
        + "}\n"
    )
    assert len(big_vmf) > 5_000_000

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    ticks = 0
    stop = threading.Event()

    def _counter() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.0005)

    worker = threading.Thread(target=_counter, daemon=True)
    worker.start()
    try:
        t0 = time.perf_counter()
        for _ in range(4):
            doc = parse_vmf_text(big_vmf)
            assert len(doc.blocks) == 2
        elapsed_per_call_ms = (time.perf_counter() - t0) * 1000.0 / 4.0
        patched = ensure_world_solid_visgroups(big_vmf, {10: (9,), 2500: (9,), 4209: (9,)})
        assert '"visgroupid" "9"' in patched
    finally:
        stop.set()
        worker.join(timeout=2.0)

    assert ticks >= 5, f"Sibling Python thread barely ran during native vmf_scan (ticks={ticks}) — GIL may be held"
    assert elapsed_per_call_ms < 100.0, f"Native parse_vmf_text too slow on 5 MB VMF: {elapsed_per_call_ms:.1f} ms"


# ---------------------------------------------------------------------------
# Checkpoint 3b.2: mapire_native.geometry parity gate
# ---------------------------------------------------------------------------


def _run_both_geometry(monkeypatch: pytest.MonkeyPatch, fn):
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    assert nb.active_native_backend(capability="geometry") == "python"
    py_out = fn()

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    assert nb.active_native_backend(capability="geometry") == "native"
    nat_out = fn()
    nat_repeat = fn()
    return py_out, nat_out, nat_repeat


def _make_closed_box_mesh(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    half_extents: tuple[float, float, float] = (64.0, 48.0, 32.0),
    *,
    invert_winding: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half_extents
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float64,
    )
    # Outward-facing CCW triangles (verified by positive signed volume).
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int32,
    )
    if invert_winding:
        tris = tris[:, [0, 2, 1]].copy()
    return verts, tris


def _make_concave_notched_box_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Closed manifold L-shaped / notched prism (strictly concave with positive volume)."""

    # 2D L-polygon in XY (6 vertices, CCW), extruded Z in [0, 64]:
    # (0,0) -> (128,0) -> (128,64) -> (64,64) -> (64,128) -> (0,128)
    ring = [(0.0, 0.0), (128.0, 0.0), (128.0, 64.0), (64.0, 64.0), (64.0, 128.0), (0.0, 128.0)]
    verts = np.array(
        [[x, y, 0.0] for x, y in ring] + [[x, y, 64.0] for x, y in ring],
        dtype=np.float64,
    )
    tris: list[list[int]] = [
        # Bottom (-Z, CW from above -> outward -Z)
        [0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 5, 4],
        # Top (+Z, CCW from above -> outward +Z)
        [6, 7, 8], [6, 8, 9], [6, 9, 10], [6, 10, 11],
    ]
    n = len(ring)
    for i in range(n):
        j = (i + 1) % n
        tris.append([i, j, j + n])
        tris.append([i, j + n, i + n])
    return verts, np.array(tris, dtype=np.int32)


def test_geometry_reconstruct_solids_batch_f64_precision_and_steep_bevels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify f64 precision at +/-32,768 HU and steep bevel planes (zero lost or cracked faces)."""

    from srctools import VMF, Vec
    from srctools.vmf import Side, Solid
    from source.vmf_scene.loader import _reconstruct_solids_batch

    def _plane_side(vmf: VMF, n_out: tuple[float, float, float], point_on_plane: tuple[float, float, float]) -> Side:
        nx, ny, nz = n_out
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / ln, ny / ln, nz / ln
        # srctools Side.normal() = cross(p1 - p0, p2 - p1) points INWARD (-n_out).
        ref = (0.0, 0.0, 1.0) if abs(nz) < 0.9 else (1.0, 0.0, 0.0)
        ux = ref[1] * nz - ref[2] * ny
        uy = ref[2] * nx - ref[0] * nz
        uz = ref[0] * ny - ref[1] * nx
        ul = math.sqrt(ux * ux + uy * uy + uz * uz)
        ux, uy, uz = ux / ul, uy / ul, uz / ul
        vx = ny * uz - nz * uy
        vy = nz * ux - nx * uz
        vz = nx * uy - ny * ux
        # cross(u, v) = +n_out, so cross(v, u) = -n_out = inward!
        # Let p1 - p0 = v*10, p2 - p1 = u*10 -> cross(p1-p0, p2-p1) = 100 * cross(v, u) = -100 * n_out (inward).
        px, py, pz = point_on_plane
        p0 = Vec(px, py, pz)
        p1 = Vec(px + vx * 10.0, py + vy * 10.0, pz + vz * 10.0)
        p2 = Vec(px + vx * 10.0 + ux * 10.0, py + vy * 10.0 + uy * 10.0, pz + vz * 10.0 + uz * 10.0)
        return Side(vmf, planes=(p0, p1, p2), mat="DEV/DEV_MEASUREGENERIC01")

    vmf = VMF()
    solid_specs: list[tuple[Solid, str, int | None]] = []

    # 1) Steep beveled octagonal prism placed near extreme Source coordinates (+/-32,000 HU).
    for cx, cy, cz in ((0.0, 0.0, 0.0), (31500.0, -31200.0, 14800.0), (-29800.0, 30400.0, -12000.0)):
        sides: list[Side] = [
            _plane_side(vmf, (0.0, 0.0, 1.0), (cx, cy, cz + 128.0)),
            _plane_side(vmf, (0.0, 0.0, -1.0), (cx, cy, cz - 128.0)),
        ]
        # 8 perimeter sides + 4 steep 82-degree bevel planes.
        for k in range(8):
            ang = k * (math.pi / 4.0)
            sides.append(_plane_side(vmf, (math.cos(ang), math.sin(ang), 0.0), (cx + math.cos(ang) * 96.0, cy + math.sin(ang) * 96.0, cz)))
        for k in range(4):
            ang = k * (math.pi / 2.0) + math.pi / 4.0
            nx, ny, nz = math.cos(ang) * 0.99, math.sin(ang) * 0.99, 0.141067
            sides.append(_plane_side(vmf, (nx, ny, nz), (cx + math.cos(ang) * 86.0, cy + math.sin(ang) * 86.0, cz + 80.0)))
        solid_specs.append((Solid(vmf, id=len(solid_specs) + 1, sides=sides), "worldspawn", None))

    # 2) Micro-brush (< 1 HU) at high coordinates.
    mcx, mcy, mcz = 16384.0, -16384.0, 4096.0
    micro_sides = [
        _plane_side(vmf, (1, 0, 0), (mcx + 0.25, mcy, mcz)),
        _plane_side(vmf, (-1, 0, 0), (mcx - 0.25, mcy, mcz)),
        _plane_side(vmf, (0, 1, 0), (mcx, mcy + 0.25, mcz)),
        _plane_side(vmf, (0, -1, 0), (mcx, mcy - 0.25, mcz)),
        _plane_side(vmf, (0, 0, 1), (mcx, mcy, mcz + 0.25)),
        _plane_side(vmf, (0, 0, -1), (mcx, mcy, mcz - 0.25)),
    ]
    solid_specs.append((Solid(vmf, id=90, sides=micro_sides), "worldspawn", None))

    # 3) Degenerate solid (< 4 valid planes).
    degen_solid = Solid(vmf, id=91, sides=[Side(vmf, planes=(Vec(0, 0, 0), Vec(0, 0, 0), Vec(1, 0, 0)), mat="DEV/DEV")])
    solid_specs.append((degen_solid, "func_detail", 500))

    # Repeat valid solids to exceed Rayon parallel threshold (>= 32 solids).
    for rep in range(36):
        solid_specs.append((solid_specs[rep % 3][0], "func_detail", 1000 + rep))

    py_recs, nat_recs, nat_recs_rep = _run_both_geometry(
        monkeypatch,
        lambda: _reconstruct_solids_batch(solid_specs),
    )

    assert len(py_recs) == len(nat_recs) == len(nat_recs_rep) == len(solid_specs)
    for idx, (pr, nr, nr2) in enumerate(zip(py_recs, nat_recs, nat_recs_rep)):
        assert (pr is None) == (nr is None) == (nr2 is None), f"solid {idx} validity mismatch"
        if pr is None or nr is None or nr2 is None:
            continue
        assert nr.is_micro == pr.is_micro == nr2.is_micro
        assert nr.has_disp == pr.has_disp
        assert nr.degenerate_faces == pr.degenerate_faces
        assert np.allclose(nr.bmin, pr.bmin, atol=1e-6)
        assert np.allclose(nr.bmax, pr.bmax, atol=1e-6)
        assert len(nr.face_polys) == len(pr.face_polys) == len(nr2.face_polys)
        for (ps, ppoly), (ns, npoly), (_ns2, npoly2) in zip(pr.face_polys, nr.face_polys, nr2.face_polys):
            assert ps is ns
            assert np.array_equal(npoly, npoly2), f"non-deterministic polygon on solid {idx}"
            assert npoly.shape == ppoly.shape
            assert np.allclose(npoly, ppoly, atol=1e-6), f"f64 polygon drift on solid {idx}"


def test_geometry_load_vmf_scene_full_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from source.vmf_scene.loader import load_vmf_scene
    from tests.test_offline_invariants import _write_combined_synthetic_vmf

    vmf_path = _write_combined_synthetic_vmf(tmp_path / "geom_parity.vmf")
    py_be, nat_be, _ = _run_both_geometry(
        monkeypatch,
        lambda: load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False),
    )
    pm = py_be.base_data.mesh
    nm = nat_be.base_data.mesh
    assert nm.triangle_count == pm.triangle_count > 0
    assert nm.vertices.shape == pm.vertices.shape
    assert np.allclose(nm.vertices, pm.vertices, atol=1e-4)
    assert np.array_equal(nm.indices, pm.indices)
    assert np.array_equal(nm.surface_kinds, pm.surface_kinds)
    assert np.array_equal(nm.source_ids, pm.source_ids)
    assert np.allclose(nm.vertex_normals, pm.vertex_normals, atol=1e-4)
    assert np.allclose(nm.vertex_uvs, pm.vertex_uvs, atol=1e-4)
    assert nat_be.base_data.stats.world_brushes == py_be.base_data.stats.world_brushes
    assert nat_be.base_data.stats.detail_brushes == py_be.base_data.stats.detail_brushes
    assert nat_be.base_data.stats.displacements == py_be.base_data.stats.displacements
    assert nat_be.base_data.stats.degenerate_faces_skipped == py_be.base_data.stats.degenerate_faces_skipped
    assert nat_be.base_data.stats.micro_brushes_skipped == py_be.base_data.stats.micro_brushes_skipped


@pytest.mark.parametrize(
    ("scale_xyz", "gltf_hu", "expect_flip"),
    [
        ((2.0, 2.0, 2.0), 0.0, False),
        ((0.35, 3.5, 0.75), 0.0, False),
        ((-1.0, 1.5, 2.0), 0.0, True),
        ((-1.0, -1.0, -1.0), 0.0, True),
        ((-1.25, -0.8, 1.5), 0.0, False),
        ((0.75, 1.4, 2.25), 52.49, False),
        ((-1.0, 1.0, 1.0), 48.0, True),
    ],
)
def test_geometry_transform_mesh_scale_normals_parity_and_invariants(
    monkeypatch: pytest.MonkeyPatch,
    scale_xyz: tuple[float, float, float],
    gltf_hu: float,
    expect_flip: bool,
) -> None:
    # Slanted tetrahedron + one zero normal + one NaN normal + one orphan vertex normal.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.4, 0.5, 4.0],
            [10.0, 10.0, 10.0],  # orphan vertex not referenced by any triangle
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int32,
    )
    # Build smooth outward vertex normals, then corrupt v0 (zero) and v4 (NaN) to test fallback.
    v64 = verts.astype(np.float64)
    norms = np.zeros_like(v64)
    for i0, i1, i2 in tris:
        c = np.cross(v64[i1] - v64[i0], v64[i2] - v64[i0])
        norms[i0] += c
        norms[i1] += c
        norms[i2] += c
    norms[:4] /= np.linalg.norm(norms[:4], axis=1, keepdims=True)
    norms_f32 = norms.astype(np.float32)
    norms_f32[0] = (0.0, 0.0, 0.0)
    norms_f32[4] = (np.nan, 0.0, 0.0)

    py_res, nat_res, nat_rep = _run_both_geometry(
        monkeypatch,
        lambda: transform_mesh_scale_normals(
            verts,
            scale_xyz,
            normals=norms_f32,
            indices=tris,
            gltf_to_source_hu=gltf_hu,
        ),
    )

    assert nat_res.winding_flipped is py_res.winding_flipped is expect_flip
    assert nat_res.degenerate_normals_repaired == py_res.degenerate_normals_repaired == 2
    assert np.array_equal(nat_res.vertices, nat_rep.vertices)
    assert np.array_equal(nat_res.normals, nat_rep.normals)
    assert np.array_equal(nat_res.indices, nat_rep.indices)
    assert np.allclose(nat_res.vertices, py_res.vertices, atol=1e-5)
    assert nat_res.normals is not None and py_res.normals is not None
    assert np.allclose(nat_res.normals, py_res.normals, atol=1e-5)
    assert nat_res.indices is not None and py_res.indices is not None
    assert np.array_equal(nat_res.indices, py_res.indices)

    # Every output normal MUST be finite and unit-length 1.0 +/- 1e-6; orphan vertex falls back to +Z.
    lens = np.linalg.norm(nat_res.normals.astype(np.float64), axis=1)
    assert np.all(np.isfinite(nat_res.normals))
    assert np.allclose(lens, 1.0, atol=1e-6)
    assert np.allclose(nat_res.normals[4], (0.0, 0.0, 1.0), atol=1e-6)

    # Verify exact Inverse-Transpose orthogonality on an explicit slanted single-triangle face.
    tri_v = np.array([[0.0, 0.0, 0.0], [3.0, 1.0, 0.0], [0.5, 2.0, 4.0]], dtype=np.float32)
    e1 = tri_v[1].astype(np.float64) - tri_v[0].astype(np.float64)
    e2 = tri_v[2].astype(np.float64) - tri_v[0].astype(np.float64)
    fn = np.cross(e1, e2)
    fn /= np.linalg.norm(fn)
    tri_n = np.tile(fn.astype(np.float32), (3, 1))
    tri_i = np.array([[0, 1, 2]], dtype=np.int32)
    res_f = transform_mesh_scale_normals(tri_v, scale_xyz, normals=tri_n, indices=tri_i, gltf_to_source_hu=gltf_hu)
    assert res_f.normals is not None and res_f.indices is not None
    i0, i1, i2 = res_f.indices[0]
    tv = res_f.vertices.astype(np.float64)
    geom_n = np.cross(tv[i1] - tv[i0], tv[i2] - tv[i0])
    geom_n /= np.linalg.norm(geom_n)
    # Transformed Inverse-Transpose normal MUST match transformed geometric outward normal!
    assert float(np.dot(geom_n, res_f.normals[0].astype(np.float64))) > 0.99999


def test_geometry_transform_mesh_rejects_invalid_scale_in_both_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    verts = np.zeros((3, 3), dtype=np.float32)
    for backend in ("python", "native"):
        monkeypatch.setenv(nb.BACKEND_ENV_VAR, backend)
        with pytest.raises(ValueError):
            transform_mesh_scale_normals(verts, (1.0, 0.0, 1.0))
        with pytest.raises(ValueError):
            transform_mesh_scale_normals(verts, (float("nan"), 1.0, 1.0))
        with pytest.raises(ValueError):
            transform_mesh_scale_normals(verts, (1.0, 1.0, 1.0), gltf_to_source_hu=-1.0)


def test_geometry_audit_convex_collision_hulls_parity_all_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    # Assemble 6 distinct test hulls in one flat batch:
    # 0: Valid closed box at high coordinates (+28000, -24000, +8000) HU
    # 1: Inverted-winding closed box (valid convex after winding repair)
    # 2: Concave notched L-prism (true concavity!)
    # 3: Mixed-winding box (1 face flipped inward)
    # 4: Open shell (box missing +Z cap -> 4 open boundary edges)
    # 5: Zero-volume flat quad + degenerate zero-area triangle
    v0, t0 = _make_closed_box_mesh(center=(28000.0, -24000.0, 8000.0), half_extents=(64.0, 48.0, 32.0))
    v1, t1 = _make_closed_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(32.0, 32.0, 32.0), invert_winding=True)
    v2, t2 = _make_concave_notched_box_mesh()
    v3, t3 = _make_closed_box_mesh(center=(256.0, 0.0, 0.0), half_extents=(40.0, 40.0, 40.0))
    t3[0] = t3[0, [0, 2, 1]]  # Flip one face inward -> mixed winding!
    v4, t4 = _make_closed_box_mesh(center=(512.0, 0.0, 0.0), half_extents=(40.0, 40.0, 40.0))
    t4 = t4[:-2].copy()  # Drop +X cap -> open shell!
    v5 = np.array([[0, 0, 0], [64, 0, 0], [64, 64, 0], [0, 64, 0]], dtype=np.float64)
    t5 = np.array([[0, 1, 2], [0, 2, 3], [0, 0, 1]], dtype=np.int32)  # Flat + degenerate!

    all_v_list = [v0, v1, v2, v3, v4, v5]
    all_t_list = [t0, t1, t2, t3, t4, t5]
    v_offset = 0
    shifted_tris: list[np.ndarray] = []
    offsets = [0]
    for vv, tt in zip(all_v_list, all_t_list):
        shifted_tris.append(tt + v_offset)
        v_offset += vv.shape[0]
        offsets.append(offsets[-1] + tt.shape[0])

    verts_all = np.vstack(all_v_list)
    tris_all = np.vstack(shifted_tris)

    py_rep, nat_rep, nat_rep2 = _run_both_geometry(
        monkeypatch,
        lambda: audit_convex_collision_hulls(verts_all, tris_all, offsets, max_hulls=DEFAULT_MAX_CONVEX_HULLS),
    )

    assert nat_rep.hull_count == py_rep.hull_count == 6
    assert nat_rep.exceeds_hull_limit is py_rep.exceeds_hull_limit is False
    assert nat_rep.all_convex is py_rep.all_convex is False
    assert nat_rep.valid_for_vphysics is py_rep.valid_for_vphysics is False
    assert nat_rep.non_convex_indices == py_rep.non_convex_indices == (2, 3, 4, 5)
    assert nat_rep.zero_volume_indices == py_rep.zero_volume_indices == (5,)
    assert nat_rep.inverted_winding_indices == py_rep.inverted_winding_indices == (1,)
    assert np.array_equal(nat_rep.repaired_indices, py_rep.repaired_indices)
    assert np.array_equal(nat_rep.repaired_indices, nat_rep2.repaired_indices)

    for ph, nh, nh2 in zip(py_rep.hulls, nat_rep.hulls, nat_rep2.hulls):
        assert nh == nh2
        assert nh.hull_index == ph.hull_index
        assert nh.vertex_count == ph.vertex_count
        assert nh.triangle_count == ph.triangle_count
        assert nh.valid_triangle_count == ph.valid_triangle_count
        assert nh.degenerate_triangle_count == ph.degenerate_triangle_count
        assert nh.is_zero_volume == ph.is_zero_volume
        assert nh.winding_inverted == ph.winding_inverted
        assert nh.has_mixed_winding == ph.has_mixed_winding
        assert nh.open_boundary_edges == ph.open_boundary_edges
        assert nh.is_closed == ph.is_closed
        assert nh.is_convex == ph.is_convex
        assert math.isclose(nh.signed_volume, ph.signed_volume, rel_tol=1e-9, abs_tol=1e-6)
        assert math.isclose(nh.max_concavity_hu, ph.max_concavity_hu, rel_tol=1e-9, abs_tol=1e-6)
        assert np.allclose(nh.bounds_min, ph.bounds_min, atol=1e-9)
        assert np.allclose(nh.bounds_max, ph.bounds_max, atol=1e-9)

    # Check specific analytical expectations:
    assert math.isclose(nat_rep.hulls[0].signed_volume, 128.0 * 96.0 * 64.0, rel_tol=1e-9)
    assert nat_rep.hulls[0].is_convex is True
    assert nat_rep.hulls[1].winding_inverted is True and nat_rep.hulls[1].is_convex is True
    assert nat_rep.hulls[2].max_concavity_hu > 60.0 and nat_rep.hulls[2].is_convex is False
    assert nat_rep.hulls[3].has_mixed_winding is True and nat_rep.hulls[3].is_convex is False
    assert nat_rep.hulls[4].open_boundary_edges == 4 and nat_rep.hulls[4].is_closed is False
    assert nat_rep.hulls[5].is_zero_volume is True and nat_rep.hulls[5].degenerate_triangle_count == 1

    # Re-auditing repaired indices for hull 1 fixes its inverted winding to positive volume.
    rep_h1 = audit_convex_collision_hulls(
        verts_all, nat_rep.repaired_indices[offsets[1] : offsets[2]]
    )
    assert rep_h1.valid_for_vphysics is True
    assert rep_h1.hulls[0].winding_inverted is False
    assert rep_h1.hulls[0].signed_volume > 0.0

    # Parts-limit check: 32 hulls pass, 33 hulls exceed limit!
    box_v, box_t = _make_closed_box_mesh(half_extents=(16.0, 16.0, 16.0))
    many_v = np.vstack([box_v + np.array([i * 40.0, 0.0, 0.0]) for i in range(33)])
    many_t = np.vstack([box_t + i * 8 for i in range(33)])
    offs_32 = [i * 12 for i in range(33)]
    offs_33 = [i * 12 for i in range(34)]

    py32, nat32, _ = _run_both_geometry(
        monkeypatch, lambda: audit_convex_collision_hulls(many_v[: 32 * 8], many_t[: 32 * 12], offs_32, max_hulls=32)
    )
    assert nat32.valid_for_vphysics is py32.valid_for_vphysics is True
    assert nat32.exceeds_hull_limit is False

    py33, nat33, _ = _run_both_geometry(
        monkeypatch, lambda: audit_convex_collision_hulls(many_v, many_t, offs_33, max_hulls=32)
    )
    assert nat33.all_convex is py33.all_convex is True
    assert nat33.exceeds_hull_limit is py33.exceeds_hull_limit is True
    assert nat33.valid_for_vphysics is py33.valid_for_vphysics is False

    # Coplanarity tolerance sensitivity test on a tiny 0.02 HU inward dent on +Z face.
    dent_v = np.vstack((box_v, np.array([[0.0, 0.0, 16.0 - 0.02]], dtype=np.float64)))
    # Replace +Z quad [4,5,6],[4,6,7] with 4 triangles meeting at dented center vertex 8.
    dent_t = np.vstack(
        (
            box_t[[0, 1, 4, 5, 6, 7, 8, 9, 10, 11]],
            np.array([[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]], dtype=np.int32),
        )
    )
    py_strict, nat_strict, _ = _run_both_geometry(
        monkeypatch, lambda: audit_convex_collision_hulls(dent_v, dent_t, coplanar_tol=1e-3)
    )
    assert nat_strict.hulls[0].is_convex is py_strict.hulls[0].is_convex is False
    py_loose, nat_loose, _ = _run_both_geometry(
        monkeypatch, lambda: audit_convex_collision_hulls(dent_v, dent_t, coplanar_tol=0.1)
    )
    assert nat_loose.hulls[0].is_convex is py_loose.hulls[0].is_convex is True


def test_geometry_thread_count_invariance_and_gil_release(monkeypatch: pytest.MonkeyPatch) -> None:
    script = (
        "import hashlib, numpy as np\n"
        "from core.native_backend import require_native_backend\n"
        "from core.mesh_geometry import transform_mesh_scale_normals, audit_convex_collision_hulls\n"
        "geom = require_native_backend(capability='geometry').geometry\n"
        "rng = np.random.default_rng(1234)\n"
        "# 64 random-position axis-aligned solids\n"
        "n_s = 64\n"
        "planes = np.zeros((n_s * 6, 9), dtype=np.float64)\n"
        "offs = np.arange(0, (n_s + 1) * 6, 6, dtype=np.uint32)\n"
        "for s in range(n_s):\n"
        "    cx, cy, cz = rng.uniform(-16000.0, 16000.0, size=3)\n"
        "    hx, hy, hz = rng.uniform(32.0, 256.0, size=3)\n"
        "    b = s * 6\n"
        "    planes[b+0] = [cx+hx,cy,cz, cx+hx,cy,cz+10, cx+hx,cy+10,cz+10]\n"
        "    planes[b+1] = [cx-hx,cy,cz, cx-hx,cy+10,cz, cx-hx,cy+10,cz+10]\n"
        "    planes[b+2] = [cx,cy+hy,cz, cx+10,cy+hy,cz, cx+10,cy+hy,cz+10]\n"
        "    planes[b+3] = [cx,cy-hy,cz, cx,cy-hy,cz+10, cx+10,cy-hy,cz+10]\n"
        "    planes[b+4] = [cx,cy,cz+hz, cx,cy+10,cz+hz, cx+10,cy+10,cz+hz]\n"
        "    planes[b+5] = [cx,cy,cz-hz, cx+10,cy,cz-hz, cx+10,cy+10,cz-hz]\n"
        "res = geom.reconstruct_solids_batch(planes, offs)\n"
        "h = hashlib.sha256(res[0].tobytes() + res[5].tobytes() + res[6].tobytes()).hexdigest()\n"
        "print(h)\n"
    )
    env_1t = dict(os.environ, MAPIRE_BACKEND="native", RAYON_NUM_THREADS="1")
    env_mt = dict(os.environ, MAPIRE_BACKEND="native", RAYON_NUM_THREADS="4")
    out_1t = subprocess.check_output([sys.executable, "-c", script], cwd=REPO_ROOT, env=env_1t, text=True, encoding="utf-8").strip()
    out_mt = subprocess.check_output([sys.executable, "-c", script], cwd=REPO_ROOT, env=env_mt, text=True, encoding="utf-8").strip()
    assert out_1t == out_mt

    # Verify GIL release during heavy batch solid reconstruction.
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    geom = nb.require_native_backend(capability="geometry").geometry
    n_s = 12000
    planes = np.zeros((n_s * 6, 9), dtype=np.float64)
    offs = np.arange(0, (n_s + 1) * 6, 6, dtype=np.uint32)
    planes[0::6] = [64, 0, 0, 64, 0, 10, 64, 10, 10]
    planes[1::6] = [-64, 0, 0, -64, 10, 0, -64, 10, 10]
    planes[2::6] = [0, 64, 0, 10, 64, 0, 10, 64, 10]
    planes[3::6] = [0, -64, 0, 0, -64, 10, 10, -64, 10]
    planes[4::6] = [0, 0, 64, 0, 10, 64, 10, 10, 64]
    planes[5::6] = [0, 0, -64, 10, 0, -64, 10, 10, -64]

    ticks = 0
    stop = threading.Event()

    def _counter() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.0005)

    worker = threading.Thread(target=_counter, daemon=True)
    worker.start()
    try:
        for _ in range(4):
            out = geom.reconstruct_solids_batch(planes, offs)
            assert int(out[8].sum()) == n_s
    finally:
        stop.set()
        worker.join(timeout=2.0)

    assert ticks >= 5, f"Sibling Python thread barely ran during native geometry batch (ticks={ticks}) — GIL may be held"


# ---------------------------------------------------------------------------
# Checkpoint 3b.3: mapire_native.spatial (NativeTriangleBVH & Queries) parity
# ---------------------------------------------------------------------------


def _run_both_spatial(monkeypatch: pytest.MonkeyPatch, fn):
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    assert nb.active_native_backend(capability="spatial") == "python"
    py_out = fn()

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    assert nb.active_native_backend(capability="spatial") == "native"
    nat_out = fn()
    nat_repeat = fn()
    return py_out, nat_out, nat_repeat


def test_spatial_watertight_edges_and_deterministic_tie_breaking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify watertight shared-edge/vertex rays and deterministic smaller-tri-index tie-breaking."""
    from core.scene import TriangleBVH, TriangleMeshData

    # 1) Subdivided 8x8 terrain grid: aim rays straight at every shared interior edge & vertex!
    gw, gh = 9, 9
    xs = np.linspace(-512.0, 512.0, gw, dtype=np.float32)
    ys = np.linspace(-512.0, 512.0, gh, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    zz = (32.0 * np.sin(xx * 0.01) + 24.0 * np.cos(yy * 0.01)).astype(np.float32)
    verts = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=1)
    tris: list[list[int]] = []
    for r in range(gh - 1):
        for c in range(gw - 1):
            tl = r * gw + c
            tr = tl + 1
            bl = tl + gw
            br = bl + 1
            tris.append([tl, tr, br])
            tris.append([tl, br, bl])
    idx = np.asarray(tris, dtype=np.int32)
    n_tris = idx.shape[0]
    mesh = TriangleMeshData(
        vertices=verts,
        indices=idx,
        surface_kinds=np.full((n_tris,), TriangleMeshData.KIND_DISPLACEMENT, dtype=np.uint8),
        source_ids=np.arange(100, 100 + n_tris, dtype=np.int32),
        face_colors=np.zeros((n_tris, 3), dtype=np.float32),
    )

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    py_bvh = TriangleBVH(mesh)
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    nat_bvh = TriangleBVH(mesh)
    assert nat_bvh._native is not None

    # Test frozen immutability on NativeTriangleBVH
    with pytest.raises(AttributeError):
        nat_bvh._native.extra_attr = 1  # type: ignore[attr-defined]

    # Fire rays directly onto every interior vertex, horizontal edge midpoint, vertical edge midpoint, and diagonal midpoint.
    probe_xy: list[tuple[float, float]] = []
    for r in range(1, gh - 1):
        for c in range(1, gw - 1):
            probe_xy.append((float(xs[c]), float(ys[r])))
            probe_xy.append((0.5 * float(xs[c] + xs[c + 1]), float(ys[r])))
            probe_xy.append((float(xs[c]), 0.5 * float(ys[r] + ys[r + 1])))
            probe_xy.append((0.5 * float(xs[c] + xs[c + 1]), 0.5 * float(ys[r] + ys[r + 1])))

    for px, py in probe_xy:
        h_py = py_bvh.raycast((px, py, 500.0), (0.0, 0.0, -1.0), 2000.0)
        h_nat = nat_bvh.raycast((px, py, 500.0), (0.0, 0.0, -1.0), 2000.0)
        assert h_py is not None and h_nat is not None, f"Ray slipped through shared edge/vertex at ({px}, {py})"
        assert abs(h_nat.distance_hu - h_py.distance_hu) <= 1e-4
        assert abs(h_nat.z - h_py.z) <= 1e-4
        assert nat_bvh.any_hit((px, py, 500.0), (0.0, 0.0, -1.0), 2000.0) is True

    # 2) Deterministic tie-breaking on coplanar overlapping triangles at identical distance t:
    #    Triangle 0 (source_id=701) and Triangle 1 (source_id=702) lie in the exact same Z=64 plane.
    coplanar_v = np.array(
        [[0, 0, 64], [128, 0, 64], [0, 128, 64], [0, 0, 64], [128, 0, 64], [0, 128, 64]],
        dtype=np.float32,
    )
    coplanar_i = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    coplanar_mesh = TriangleMeshData(
        vertices=coplanar_v,
        indices=coplanar_i,
        surface_kinds=np.array([TriangleMeshData.KIND_WORLD_BRUSH, TriangleMeshData.KIND_DETAIL_BRUSH], dtype=np.uint8),
        source_ids=np.array([701, 702], dtype=np.int32),
        face_colors=np.zeros((2, 3), dtype=np.float32),
    )
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    tie_bvh = TriangleBVH(coplanar_mesh)
    hit_tie = tie_bvh.raycast((32.0, 32.0, 200.0), (0.0, 0.0, -1.0), 500.0)
    assert hit_tie is not None
    assert hit_tie.source_id == 701  # Smaller original triangle index (0 < 1) always wins!
    assert abs(hit_tie.distance_hu - 136.0) <= 1e-4


def test_spatial_bvh_single_batch_reground_and_obb_parity_on_real_scene(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Hard <= 1e-4 HU dual-backend parity on a real combined VMF + multi-level bridge + sculpt/reground."""
    from core.scene import CompositeBVH, TriangleBVH
    from core.scene.bvh_native import (
        any_hit_bvh_batch,
        query_aabb_obstructions_batch,
        query_slanted_obb_obstructions_batch,
        raycast_bvh_batch,
        sample_ground_batch,
    )
    from core.scene.vmf_collision_ghost import _query_slanted_obb_solid_and_water
    from core.scene.vmf_non_entity_pick_index import build_non_entity_pick_index_3d
    from core.scene.vmf_reground import commit_displacement_preview_with_reground
    from core.scene.vmf_structures import VmfBrushStructure, upsert_vmf_structure
    from core.mprefab import VmfMprefabInstance, upsert_vmf_mprefab
    from source.vmf_scene.loader import load_vmf_scene
    from tests.test_engine_perf_invalidation_and_split_bvh import _build_mixed_static_and_disp_mesh
    from tests.test_offline_invariants import _write_combined_synthetic_vmf

    # Part A: Real combined VMF scene (world + displacements + entities) -> sculpt + reground parity!
    vmf_path = _write_combined_synthetic_vmf(tmp_path / "spatial_parity.vmf")

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    py_be = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    nat_be = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    py_bvh = py_be.surface.bvh
    nat_bvh = nat_be.surface.bvh
    assert isinstance(py_bvh, CompositeBVH) and isinstance(nat_bvh, CompositeBVH)
    assert py_bvh.triangle_count == nat_bvh.triangle_count > 0
    assert nat_bvh.displacement_bvh._native is not None

    # Bounds & primary HeightField parity (<= 1e-4 HU)
    for attr in ("min_x", "max_x", "min_y", "max_y", "min_z", "max_z"):
        assert abs(getattr(nat_bvh.bounds, attr) - getattr(py_bvh.bounds, attr)) <= 1e-4
    assert float(np.max(np.abs(nat_be.surface.primary_heightfield.heights - py_be.surface.primary_heightfield.heights))) <= 1e-4

    # Sculpt displacement & commit with regrounding under BOTH backends -> exact reground Z parity!
    bounds = nat_bvh.bounds
    cx, cy = 0.5 * (bounds.min_x + bounds.max_x), 0.5 * (bounds.min_y + bounds.max_y)
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    py_be.preview_displacement_brush("raise", cx, cy, radius_hu=512.0, strength=96.0, falloff="soft")
    py_ok, py_reg = commit_displacement_preview_with_reground(py_be, reground_objects=True)

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    nat_be.preview_displacement_brush("raise", cx, cy, radius_hu=512.0, strength=96.0, falloff="soft")
    nat_ok, nat_reg = commit_displacement_preview_with_reground(nat_be, reground_objects=True)

    assert py_ok is True and nat_ok is True
    assert nat_reg.regrounded_count == py_reg.regrounded_count
    py_objs = {o.object_id: o for o in py_be.objects.active_objects()}
    nat_objs = {o.object_id: o for o in nat_be.objects.active_objects()}
    assert set(py_objs.keys()) == set(nat_objs.keys())
    for oid in py_objs:
        assert abs(nat_objs[oid].origin[2] - py_objs[oid].origin[2]) <= 1e-4, f"Reground Z drift on {oid}"
    assert float(np.max(np.abs(nat_be.surface.primary_heightfield.heights - py_be.surface.primary_heightfield.heights))) <= 1e-4

    # Part B: Mixed static + bridge + water + displacement mesh -> 500 rays, AABB, slanted OBB, ground, batch!
    mesh, _patches = _build_mixed_static_and_disp_mesh()
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    py_mono = TriangleBVH(mesh)
    py_comp = CompositeBVH.from_mesh(mesh)
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    nat_mono = TriangleBVH(mesh)
    nat_comp = CompositeBVH.from_mesh(mesh)
    assert nat_mono._native is not None

    rng = np.random.default_rng(2026)
    mb = py_mono.bounds
    n_q = 400
    origins = np.column_stack(
        (
            rng.uniform(mb.min_x - 64.0, mb.max_x + 64.0, size=n_q),
            rng.uniform(mb.min_y - 64.0, mb.max_y + 64.0, size=n_q),
            rng.uniform(mb.min_z - 32.0, mb.max_z + 400.0, size=n_q),
        )
    ).astype(np.float32)
    dirs = rng.normal(size=(n_q, 3)).astype(np.float64)
    dirs[::3] = (0.0, 0.0, -1.0)
    dirs /= np.maximum(1e-6, np.linalg.norm(dirs, axis=1, keepdims=True))
    dirs_f32 = dirs.astype(np.float32)

    # 1) Single & batch raycast + any_hit parity (<= 1e-4 HU)
    py_bt, py_bpos, py_bn, _py_bsl, py_bk, py_bsid = raycast_bvh_batch(py_comp, origins, dirs_f32, 8000.0)
    nat_bt, nat_bpos, nat_bn, _nat_bsl, nat_bk, nat_bsid = raycast_bvh_batch(nat_comp, origins, dirs_f32, 8000.0)
    py_any = any_hit_bvh_batch(py_comp, origins, dirs_f32, np.full((n_q,), 8000.0, dtype=np.float32))
    nat_any = any_hit_bvh_batch(nat_comp, origins, dirs_f32, np.full((n_q,), 8000.0, dtype=np.float32))

    assert np.array_equal(nat_any, py_any)
    hits_checked = 0
    for i in range(n_q):
        ro = (float(origins[i, 0]), float(origins[i, 1]), float(origins[i, 2]))
        rd = (float(dirs_f32[i, 0]), float(dirs_f32[i, 1]), float(dirs_f32[i, 2]))
        cut_z = 120.0 if (i % 7 == 0) else None
        ign_w = i % 5 != 0
        skip_s = frozenset({11, 12}) if (i % 9 == 0) else None
        h_py = py_comp.raycast(ro, rd, 8000.0, ignore_water=ign_w, max_z=cut_z, skip_source_ids=skip_s)
        h_nat = nat_comp.raycast(ro, rd, 8000.0, ignore_water=ign_w, max_z=cut_z, skip_source_ids=skip_s)
        assert (h_nat is None) == (h_py is None)
        assert nat_comp.any_hit(ro, rd, 8000.0, ignore_water=ign_w, max_z=cut_z, skip_source_ids=skip_s) == (h_py is not None)
        if h_py is not None and h_nat is not None:
            hits_checked += 1
            assert abs(h_nat.distance_hu - h_py.distance_hu) <= 1e-4
            assert abs(h_nat.x - h_py.x) <= 1e-4 and abs(h_nat.y - h_py.y) <= 1e-4 and abs(h_nat.z - h_py.z) <= 1e-4
            assert np.allclose(h_nat.normal, h_py.normal, atol=1e-4)
            assert h_nat.surface_kind == h_py.surface_kind
            assert h_nat.source_id == h_py.source_id
        # Compare default-filter batch vs Python batch
        assert np.isfinite(nat_bt[i]) == np.isfinite(py_bt[i]) == bool(nat_any[i])
        if np.isfinite(py_bt[i]):
            assert abs(float(nat_bt[i]) - float(py_bt[i])) <= 1e-4
            assert np.allclose(nat_bpos[i], py_bpos[i], atol=1e-4)
            assert np.allclose(nat_bn[i], py_bn[i], atol=1e-4)
            assert int(nat_bk[i]) == int(py_bk[i]) and int(nat_bsid[i]) == int(py_bsid[i])
    assert hits_checked >= 100

    # 2) Single & batch AABB + Slanted OBB obstruction parity
    xy_samples = np.column_stack(
        (
            rng.uniform(mb.min_x + 32.0, mb.max_x - 32.0, size=120),
            rng.uniform(mb.min_y + 32.0, mb.max_y - 32.0, size=120),
        )
    ).astype(np.float32)
    boxes = np.empty((120, 6), dtype=np.float32)
    gplanes = np.empty((120, 5), dtype=np.float32)
    slanted_obbs = np.empty((120, 10), dtype=np.float32)
    for i in range(120):
        px, py = float(xy_samples[i, 0]), float(xy_samples[i, 1])
        gz = float(rng.uniform(-40.0, 140.0))
        boxes[i] = [px - 64.0, py - 64.0, gz + 4.0, px + 64.0, py + 64.0, gz + 96.0]
        gplanes[i] = [gz, 0.0, 0.0, px, py]
        slanted_obbs[i] = [px, py, gz, 96.0, 48.0, 96.0, float((i * 19) % 360), gz, 0.02, -0.01]

    py_aabb_b = query_aabb_obstructions_batch(py_comp, boxes, gplanes)
    nat_aabb_b = query_aabb_obstructions_batch(nat_comp, boxes, gplanes)
    assert np.array_equal(nat_aabb_b, py_aabb_b)

    py_obb_b = query_slanted_obb_obstructions_batch(py_comp, slanted_obbs)
    nat_obb_b = query_slanted_obb_obstructions_batch(nat_comp, slanted_obbs)
    assert np.array_equal(nat_obb_b, py_obb_b)
    for i in range(25):
        o = slanted_obbs[i]
        py_s = _query_slanted_obb_solid_and_water(
            py_comp, ox=float(o[0]), oy=float(o[1]), oz=float(o[2]), hx=float(o[3]), hy=float(o[4]),
            height_hu=float(o[5]), yaw_degrees=float(o[6]), ground_z=float(o[7]), ground_gx=float(o[8]),
            ground_gy=float(o[9]), ground_epsilon_hu=2.0, ground_lift_hu=10.0, min_floor_normal_z=0.70,
        )
        nat_s = _query_slanted_obb_solid_and_water(
            nat_comp, ox=float(o[0]), oy=float(o[1]), oz=float(o[2]), hx=float(o[3]), hy=float(o[4]),
            height_hu=float(o[5]), yaw_degrees=float(o[6]), ground_z=float(o[7]), ground_gx=float(o[8]),
            ground_gy=float(o[9]), ground_epsilon_hu=2.0, ground_lift_hu=10.0, min_floor_normal_z=0.70,
        )
        assert nat_s == py_s

    # 3) Single & batch ground / multi-level Z-drop parity (<= 1e-4 HU)
    ref_z_arr = rng.uniform(-20.0, 320.0, size=120).astype(np.float32)
    py_gm, py_gz, py_gn, _py_gsl, py_gk, py_gsid = sample_ground_batch(py_mono, xy_samples, ref_z=ref_z_arr)
    nat_gm, nat_gz, nat_gn, _nat_gsl, nat_gk, nat_gsid = sample_ground_batch(nat_mono, xy_samples, ref_z=ref_z_arr)
    assert np.array_equal(nat_gm, py_gm)
    hit_g = py_gm
    assert int(hit_g.sum()) >= 40
    assert np.allclose(nat_gz[hit_g], py_gz[hit_g], atol=1e-4)
    assert np.allclose(nat_gn[hit_g], py_gn[hit_g], atol=1e-4)
    assert np.array_equal(nat_gk[hit_g], py_gk[hit_g])
    assert np.array_equal(nat_gsid[hit_g], py_gsid[hit_g])

    # 4) NonEntityPickIndex3D OBB ray-pick parity (structures + mprefabs + cutaway max_z)
    ov = nat_be.overlay
    for i in range(12):
        ov = upsert_vmf_structure(
            ov,
            VmfBrushStructure(
                structure_id=f"s_{i}", kind="bunker", origin=(-400.0 + i * 80.0, -200.0 + (i % 3) * 180.0, 0.0),
                yaw_degrees=float(i * 25), length_hu=192.0, width_hu=128.0, height_hu=140.0,
            ),
        )
        ov = upsert_vmf_mprefab(
            ov,
            VmfMprefabInstance(
                instance_id=f"mp_{i}", asset_id="piece", bundle_path="p.mprefab", model_path="m.mdl",
                origin=(-350.0 + i * 75.0, 220.0, 16.0), angles=(0.0, float(i * 30), 0.0),
                bounds_min_hu=(-64.0, -48.0, 0.0), bounds_max_hu=(64.0, 48.0, 128.0),
            ),
        )
    pick_idx = build_non_entity_pick_index_3d(ov)
    for i in range(80):
        ro = (float(origins[i, 0]), float(origins[i, 1]), float(origins[i, 2]))
        rd = (float(dirs_f32[i, 0]), float(dirs_f32[i, 1]), float(dirs_f32[i, 2]))
        cut_z = 96.0 if (i % 4 == 0) else None
        monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
        r_py = pick_idx.pick_ray(ro, rd, max_z=cut_z)
        monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
        r_nat = pick_idx.pick_ray(ro, rd, max_z=cut_z)
        assert r_nat == r_py


def test_spatial_thread_safety_invariance_and_gil_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bit-determinism across Rayon thread counts, concurrent multi-thread safety, and GIL release."""
    from core.scene import TriangleBVH, TriangleMeshData
    from core.scene.bvh_native import raycast_bvh_batch

    script = (
        "import hashlib, numpy as np\n"
        "from core.scene import TriangleBVH, TriangleMeshData\n"
        "from core.scene.bvh_native import raycast_bvh_batch, sample_ground_batch\n"
        "gw, gh = 65, 65\n"
        "xs = np.linspace(-4096.0, 4096.0, gw, dtype=np.float32)\n"
        "ys = np.linspace(-4096.0, 4096.0, gh, dtype=np.float32)\n"
        "yy, xx = np.meshgrid(ys, xs, indexing='ij')\n"
        "zz = (180.0 * np.sin(xx * 0.001) + 120.0 * np.cos(yy * 0.0015)).astype(np.float32)\n"
        "verts = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=1)\n"
        "r = np.arange(gh - 1, dtype=np.int32)[:, None]\n"
        "c = np.arange(gw - 1, dtype=np.int32)[None, :]\n"
        "tl = (r * gw + c).ravel()\n"
        "tris = np.vstack((np.stack((tl, tl + 1, tl + gw + 1), 1), np.stack((tl, tl + gw + 1, tl + gw), 1)))\n"
        "nt = tris.shape[0]\n"
        "mesh = TriangleMeshData(verts, tris, np.full(nt, 2, np.uint8), np.arange(nt, dtype=np.int32), np.zeros((nt, 3), np.float32))\n"
        "bvh = TriangleBVH(mesh)\n"
        "rng = np.random.default_rng(77)\n"
        "ro = np.column_stack((rng.uniform(-3500, 3500, 500), rng.uniform(-3500, 3500, 500), np.full(500, 1200.0))).astype(np.float32)\n"
        "rd = np.tile(np.array([[0.1, -0.1, -0.9899495]], np.float32), (500, 1))\n"
        "bt, bpos, bn, bsl, bk, bsid = raycast_bvh_batch(bvh, ro, rd, 8000.0)\n"
        "gm, gz, gn, gsl, gk, gsid = sample_ground_batch(bvh, ro[:, :2])\n"
        "h = hashlib.sha256(bt.tobytes() + bsid.tobytes() + gz.tobytes() + gsid.tobytes()).hexdigest()\n"
        "print(h)\n"
    )
    env_1t = dict(os.environ, MAPIRE_BACKEND="native", RAYON_NUM_THREADS="1")
    env_mt = dict(os.environ, MAPIRE_BACKEND="native", RAYON_NUM_THREADS="4")
    out_1t = subprocess.check_output([sys.executable, "-c", script], cwd=REPO_ROOT, env=env_1t, text=True, encoding="utf-8").strip()
    out_mt = subprocess.check_output([sys.executable, "-c", script], cwd=REPO_ROOT, env=env_mt, text=True, encoding="utf-8").strip()
    assert out_1t == out_mt

    # Build a 50k-triangle mesh and test concurrent multi-threaded reads + GIL release.
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    gw, gh = 160, 160
    xs = np.linspace(-8192.0, 8192.0, gw, dtype=np.float32)
    ys = np.linspace(-8192.0, 8192.0, gh, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    zz = (200.0 * np.sin(xx * 0.0007)).astype(np.float32)
    verts = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=1)
    r = np.arange(gh - 1, dtype=np.int32)[:, None]
    c = np.arange(gw - 1, dtype=np.int32)[None, :]
    tl = (r * gw + c).ravel()
    tris = np.vstack((np.stack((tl, tl + 1, tl + gw + 1), 1), np.stack((tl, tl + gw + 1, tl + gw), 1)))
    nt = tris.shape[0]
    mesh = TriangleMeshData(
        verts, tris, np.full(nt, 2, np.uint8), np.arange(nt, dtype=np.int32), np.zeros((nt, 3), np.float32)
    )
    bvh = TriangleBVH(mesh)

    rng = np.random.default_rng(42)
    n_rays = 20000
    ro = np.column_stack(
        (rng.uniform(-7500, 7500, n_rays), rng.uniform(-7500, 7500, n_rays), np.full(n_rays, 1500.0))
    ).astype(np.float32)
    rd = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (n_rays, 1))

    ticks = 0
    stop = threading.Event()

    def _counter() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.0005)

    worker = threading.Thread(target=_counter, daemon=True)
    worker.start()
    try:
        for _ in range(6):
            bt, *_ = raycast_bvh_batch(bvh, ro, rd, 8000.0)
            assert int(np.isfinite(bt).sum()) == n_rays
    finally:
        stop.set()
        worker.join(timeout=2.0)
    assert ticks >= 5, f"Sibling Python thread barely ran during native spatial batch (ticks={ticks}) — GIL may be held"
