"""Tests for the 360-degree equirectangular -> Source 2D skybox pipeline and auto-atmosphere (D-140)."""

from __future__ import annotations

import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest

from core import ReplaceTerrain, generate_terrain, load_project
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.skybox_2d import (
    SKYBOX_FACE_SUFFIXES,
    SKYBOX_VTF_FLAGS,
    VTF_FORMAT_BGR888,
    VTF_FORMAT_DXT1,
    convert_skybox_panorama,
    extract_atmosphere,
    face_directions,
    read_radiance_hdr,
    render_skybox_faces,
    skybox_vmt_text,
    tonemap_to_srgb,
    write_vtf_72_bgr888,
    write_vtf_72_dxt1,
)


def _direction_colored_panorama(height: int = 128, width: int = 256) -> np.ndarray:
    """Linear equirectangular panorama encoding unit world direction (wx, wy, wz) into RGB."""

    ys = (np.arange(height, dtype=np.float64) + 0.5) / height
    xs = (np.arange(width, dtype=np.float64) + 0.5) / width
    theta = (0.5 - ys) * math.pi
    phi = (0.5 - xs) * 2.0 * math.pi
    cos_t = np.cos(theta)[:, None]
    sin_t = np.sin(theta)[:, None]
    wx = cos_t * np.cos(phi)[None, :]
    wy = cos_t * np.sin(phi)[None, :]
    wz = np.broadcast_to(sin_t, (height, width))
    return np.stack([wx * 0.5 + 0.5, wy * 0.5 + 0.5, wz * 0.5 + 0.5], axis=-1).astype(np.float32)


def test_cubemap_12_edge_seams_match_empirically_verified_source_layout() -> None:
    pano = _direction_colored_panorama(height=256, width=512)
    faces = render_skybox_faces(pano, is_hdr=False, face_size=64, dither_strength=0.0)

    def mae(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())

    # Horizontal ring seams: rt -> ft -> lf -> bk -> rt (verified on sky_stormy04).
    assert mae(faces["rt"][:, -1], faces["ft"][:, 0]) < 3.0
    assert mae(faces["ft"][:, -1], faces["lf"][:, 0]) < 3.0
    assert mae(faces["lf"][:, -1], faces["bk"][:, 0]) < 3.0
    assert mae(faces["bk"][:, -1], faces["rt"][:, 0]) < 3.0

    # UP seams (verified on sky_stormy04: rt->bot, ft->right_rev, lf->top_rev, bk->left).
    up = faces["up"]
    assert mae(faces["rt"][0, :], up[-1, :]) < 3.0
    assert mae(faces["ft"][0, :], up[::-1, -1]) < 3.0
    assert mae(faces["lf"][0, :], up[0, ::-1]) < 3.0
    assert mae(faces["bk"][0, :], up[:, 0]) < 3.0

    # DN seams (rt->top, ft->right, lf->bot_rev, bk->left_rev).
    dn = faces["dn"]
    assert mae(faces["rt"][-1, :], dn[0, :]) < 3.0
    assert mae(faces["ft"][-1, :], dn[:, -1]) < 3.0
    assert mae(faces["lf"][-1, :], dn[-1, ::-1]) < 3.0
    assert mae(faces["bk"][-1, :], dn[::-1, 0]) < 3.0


def test_extract_atmosphere_recovers_known_sun_angles_and_horizon_fog() -> None:
    h, w = 180, 360
    ys = (np.arange(h, dtype=np.float64) + 0.5) / h
    xs = (np.arange(w, dtype=np.float64) + 0.5) / w
    theta = (0.5 - ys) * math.pi
    phi = (0.5 - xs) * 2.0 * math.pi
    cos_t = np.cos(theta)[:, None]
    sin_t = np.sin(theta)[:, None]
    wx = cos_t * np.cos(phi)[None, :]
    wy = cos_t * np.sin(phi)[None, :]
    wz = np.broadcast_to(sin_t, (h, w))

    # Base sky: cool blue zenith, distinct warm haze at the horizon.
    pano = np.zeros((h, w, 3), dtype=np.float32)
    pano[..., 0] = 0.25
    pano[..., 1] = 0.45
    pano[..., 2] = 0.85
    horizon = (theta >= math.radians(-5.0)) & (theta <= math.radians(11.0))
    # Linear values corresponding to ~sRGB (200, 185, 165)
    pano[horizon, :, 0] = 0.58
    pano[horizon, :, 1] = 0.49
    pano[horizon, :, 2] = 0.38

    # Inject a bright HDR sun at elevation = 35 deg, azimuth = 315 deg (+X, -Y, SE).
    elev = math.radians(35.0)
    az = math.radians(315.0)
    sx, sy, sz = math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az), math.sin(elev)
    dot = wx * sx + wy * sy + wz * sz
    sun_spot = np.exp(-((1.0 - np.clip(dot, -1.0, 1.0)) / 0.0008))
    pano += (sun_spot[..., None] * np.array([40.0, 35.0, 25.0])).astype(np.float32)

    atmo = extract_atmosphere(pano, is_hdr=True)
    # Light travels opposite the sun: pitch = -35 deg, yaw = (315 + 180) % 360 = 135 deg.
    assert atmo.sun_pitch_degrees == pytest.approx(-35.0, abs=1.5)
    assert atmo.sun_yaw_degrees == pytest.approx(135.0, abs=1.5)

    # Horizon fog should be warmer (R > B) than the blue zenith.
    fr, fg, fb = (int(v) for v in atmo.fog_color.split())
    assert fr > fb + 15
    assert 120 <= fr <= 245

    # Verify the rendered cubemap puts the sun right on the rt/ft seam (u near +1 on rt, -1 on ft).
    faces = render_skybox_faces(pano, is_hdr=True, face_size=64, dither_strength=0.0)
    ft_luma = faces["ft"].mean(axis=2)
    cy, cx = np.unravel_index(np.argmax(ft_luma), ft_luma.shape)
    assert cx < 8  # left edge of ft meets rt.right at azimuth 315 deg


def test_vtf_72_dxt1_header_flags_size_and_vmt(tmp_path: Path) -> None:
    img = np.full((64, 64, 3), (120, 160, 210), dtype=np.uint8)
    vtf_path = write_vtf_72_dxt1(img, tmp_path / "test_skyft.vtf")
    raw = vtf_path.read_bytes()
    assert len(raw) == 80 + (64 // 4) * (64 // 4) * 8
    sig, v1, v2, hsz, w, h, flags, frames, _, _, _, _, _, _, _, fmt, mips, lfmt, _, _, depth = struct.unpack_from(
        "<4s 2I I 2H I 2H 4s 3f 4s f I B i 2B H", raw, 0
    )
    assert sig == b"VTF\0"
    assert (v1, v2, hsz) == (7, 2, 80)
    assert (w, h) == (64, 64)
    assert flags == SKYBOX_VTF_FLAGS
    assert fmt == VTF_FORMAT_DXT1
    assert (mips, lfmt, depth) == (1, -1, 1)

    bgr_path = write_vtf_72_bgr888(img, tmp_path / "test_sky_bgrft.vtf")
    bgr_raw = bgr_path.read_bytes()
    assert len(bgr_raw) == 80 + 64 * 64 * 3
    bgr_fmt = struct.unpack_from("<I", bgr_raw, 52)[0]
    assert bgr_fmt == VTF_FORMAT_BGR888
    # First pixel stored in BGR order: (210, 160, 120)
    assert tuple(bgr_raw[80:83]) == (210, 160, 120)

    vmt = skybox_vmt_text("test_sky", "ft")
    assert '"UnlitGeneric"' in vmt
    assert '"$basetexture" "skybox/test_skyft"' in vmt
    assert '"$nofog" "1"' in vmt
    assert '"$ignorez" "1"' in vmt


def test_radiance_hdr_uncompressed_and_aces_tonemap_prevent_blowout(tmp_path: Path) -> None:
    # Minimal valid uncompressed Radiance HDR (8x4) with bright HDR values > 10.0.
    hdr_path = tmp_path / "tiny.hdr"
    header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n"
    # RGBE (200, 180, 160, 134) -> ~50.0 radiance (far above 1.0)
    bright = bytes([200, 180, 160, 134])
    mid = bytes([160, 180, 210, 128])
    body = mid * 24 + bright * 8
    hdr_path.write_bytes(header + body)

    linear = read_radiance_hdr(hdr_path)
    assert linear.shape == (4, 8, 3)
    assert float(linear.max()) > 20.0
    srgb = tonemap_to_srgb(linear, is_hdr=True)
    assert float(srgb.min()) >= 0.0
    assert float(srgb.max()) <= 1.0
    # Mid sky should remain well below 1.0 (not blown out white).
    assert float(srgb[0, 0].mean()) < 0.85


def test_convert_skybox_panorama_and_starter_env_sun_integration(tmp_path: Path) -> None:
    pano_path = tmp_path / "canyon_test.png"
    pano_rgb = (np.clip(_direction_colored_panorama(64, 128), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(pano_rgb, mode="RGB").save(pano_path)

    result = convert_skybox_panorama(pano_path, "tg_unit_sky", tmp_path / "out", face_size=32)
    assert len(result.vtf_paths) == 6
    assert len(result.vmt_paths) == 6
    assert all(p.is_file() for p in (*result.vtf_paths, *result.vmt_paths))
    assert {p.stem for p in result.vtf_paths} == {f"tg_unit_sky{s}" for s in SKYBOX_FACE_SUFFIXES}

    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state)
    state = ReplaceTerrain(terrain).apply(state)
    profile = EmpiresStarterProfile(prop_density=0.0).with_skybox_atmosphere(result.skyname, result.atmosphere)
    doc = build_empires_starter_document(state, terrain, profile).require_document()

    world_props = dict(doc.world.properties)
    assert world_props["skyname"] == "tg_unit_sky"
    lights = [e for e in doc.entities if e.classname == "light_environment"]
    suns = [e for e in doc.entities if e.classname == "env_sun"]
    fogs = [e for e in doc.entities if e.classname == "env_fog_controller"]
    cams = [e for e in doc.entities if e.classname == "sky_camera"]
    assert len(lights) == 1 and len(suns) == 1 and len(fogs) == 1 and len(cams) == 1
    light_props = dict(lights[0].properties)
    sun_props = dict(suns[0].properties)
    assert sun_props["use_angles"] == "1"
    assert sun_props["pitch"] == light_props["pitch"]
    assert sun_props["angles"] == light_props["angles"]
    assert dict(fogs[0].properties)["fogcolor"] == result.atmosphere.fog_color
    assert dict(cams[0].properties)["fogcolor"] == result.atmosphere.fog_color
    names = {g.id: g.name for g in doc.visgroups}
    assert names[suns[0].visgroup_id] == "Environment"
    # Sanity check face_directions returns unit vectors.
    wx, wy, wz = face_directions("up", 16)
    assert np.allclose(wx * wx + wy * wy + wz * wz, 1.0, atol=1e-6)


def test_horizon_color_extraction_from_faces_vtf_and_warm_cool_lighting_balance(tmp_path: Path) -> None:
    from source.skybox_2d import (
        decode_dxt1,
        extract_horizon_color_from_faces,
        extract_horizon_color_from_vtf_dir,
        read_vtf_72_rgb,
        resolve_skybox_horizon_color,
    )

    # 1. Cubemap faces with blue zenith, dark ground, and distinct misty-gold horizon band (196, 184, 162).
    faces: dict[str, np.ndarray] = {}
    for suffix in ("ft", "bk", "lf", "rt"):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:22, :, :] = (70, 120, 210)
        img[22:36, :, :] = (196, 184, 162)
        img[36:, :, :] = (50, 55, 45)
        faces[suffix] = img
        write_vtf_72_dxt1(img, tmp_path / f"haze_dxt{suffix}.vtf")
        write_vtf_72_bgr888(img, tmp_path / f"haze_bgr{suffix}.vtf")

    assert extract_horizon_color_from_faces(faces) == "196 184 162"
    assert extract_horizon_color_from_vtf_dir("haze_bgr", tmp_path) == "196 184 162"
    dxt_color = extract_horizon_color_from_vtf_dir("haze_dxt", tmp_path)
    assert dxt_color is not None
    dr, dg, db = (int(v) for v in dxt_color.split())
    assert abs(dr - 196) <= 10 and abs(dg - 184) <= 10 and abs(db - 162) <= 10

    # Round-trip check for DXT1 decode + read_vtf_72_rgb.
    decoded_vtf = read_vtf_72_rgb(tmp_path / "haze_dxtft.vtf")
    assert decoded_vtf is not None and decoded_vtf.shape == (64, 64, 3)
    raw_vtf = (tmp_path / "haze_dxtft.vtf").read_bytes()
    assert np.array_equal(decode_dxt1(raw_vtf[80:], 64, 64), decoded_vtf)

    # Known skybox fallback when no faces/VTFs are provided.
    known_fog = resolve_skybox_horizon_color("empsky_day3_")
    assert len(known_fog.split()) == 3
    assert resolve_skybox_horizon_color("haze_bgr", skybox_dirs=(tmp_path,)) == "196 184 162"

    # 2. Even when an HDR sun clips to sterile neutral white (1, 1, 1), extract_atmosphere
    #    balances warm direct sunlight (R > B) against cooler sky ambient (B > R).
    pano = np.full((64, 128, 3), (0.35, 0.40, 0.42), dtype=np.float32)
    pano[10:14, 30:34, :] = 60.0  # clipped neutral white sun core
    atmo = extract_atmosphere(pano, is_hdr=True)
    sr, sg, sb, _ = (int(v) for v in atmo.sun_light.split())
    ar, ag, ab, _ = (int(v) for v in atmo.ambient_light.split())
    assert sr > sb
    assert ab > ar
