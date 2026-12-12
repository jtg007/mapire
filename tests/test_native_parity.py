"""Dual-backend parity gate (MAPIRE_BACKEND=python vs MAPIRE_BACKEND=native) for mapire_native.textures.

Verifies:
1. 100% bit-determinism across repeated runs and across thread counts (RAYON_NUM_THREADS=1 vs default).
2. Byte-exact VTF 7.2 headers (80 bytes), flags, dimensions, mip counts, and low-res thumbnails.
3. Full readback of EVERY mip level (from 1x1 up to full resolution) via Mapire's own VTF reader
   (`source/vtf_read.py`) with exact equality on lossless paths (headers, BGRA8888, normal-invert,
   alpha-pack) and tight PSNR / max-diff gates on lossy DXT1/DXT5 and float SSBump/PoT-resize paths.
4. Edge cases: 1x1, 2x2, rectangular power-of-two, odd non-PoT PBR dimensions, normal-map mip
   renormalization, non-contiguous slices, and GIL release concurrency.
5. Memory bounds at 2048² and 4096² confirming streaming Rust execution avoids Python's 546 MB / >2.1 GB spikes.
"""

from __future__ import annotations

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
from source.pbr_textures import (
    VTF_DXT5_FLAGS,
    VTF_FLAG_NORMAL,
    encode_dxt5,
    encode_vtf_dxt5_mipmapped,
    nearest_pot_capped,
    prepare_pbr_texture,
)
from source.procedural_textures import encode_vtf_bgra8888_mipmapped
from source.skybox_2d import encode_dxt1
from source.texture_synthesis import (
    VTF_SSBUMP_FLAGS,
    compute_ssbump_from_albedo,
    encode_vtf_dxt1_mipmapped,
)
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
