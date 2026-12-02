"""Tests for Source StudioMDL (.mdl/.vvd/.dx90.vtx) & VTF 7.4 reading (D-158)."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from source.game_paths import find_empires_game_dir
from source.mdl_read import (
    GameModelLibrary,
    MDLError,
    _parse_mdl_metadata,
    _parse_model_vmt,
    _parse_vtx_lod0_indices,
    _parse_vvd_lod0,
)
from source.vtf_read import FORMAT_RGB888, read_header, read_vtf_mip


def _synthetic_vvd(verts: np.ndarray) -> bytes:
    """Build a valid VVD v4 binary buffer from float32 ``(N, 8)`` vertices."""

    n = int(verts.shape[0])
    header_size = 64
    header = struct.pack(
        "<4siii8i4i",
        b"IDSV",
        4,
        0,
        1,
        n,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        header_size,
        header_size,
        header_size + n * 48,
    )
    body = bytearray()
    for row in verts.astype(np.float32):
        body.extend(b"\x00" * 16)  # bone weights/indices
        body.extend(struct.pack("<8f", *[float(v) for v in row]))
    return header + bytes(body)


def _synthetic_mdl(tex_name: str, cd_dir: str, num_verts: int) -> bytes:
    """Build a minimal valid MDL v48 header with 1 bodypart, 1 model, 1 mesh, 1 texture."""

    buf = bytearray(512)
    struct.pack_into("<4si", buf, 0, b"IDST", 48)
    tex_off = 256
    cd_table_off = 320
    cd_str_off = 328
    tex_str_off = 360
    skin_off = 392
    bp_off = 400
    model_off = 416
    mesh_off = 564
    buf.extend(b"\x00" * 200)

    struct.pack_into(
        "<9i",
        buf,
        204,
        1,
        tex_off,
        1,
        cd_table_off,
        1,
        1,
        skin_off,
        1,
        bp_off,
    )
    # mstudiotexture_t: sznameindex relative to tex_off
    struct.pack_into("<i", buf, tex_off, tex_str_off - tex_off)
    buf[tex_str_off : tex_str_off + len(tex_name)] = tex_name.encode("latin-1")
    struct.pack_into("<i", buf, cd_table_off, cd_str_off)
    buf[cd_str_off : cd_str_off + len(cd_dir)] = cd_dir.encode("latin-1")
    struct.pack_into("<h", buf, skin_off, 0)
    # bodypart -> model -> mesh
    struct.pack_into("<4i", buf, bp_off, 0, 1, 1, model_off - bp_off)
    struct.pack_into("<4i", buf, model_off + 72, 1, mesh_off - model_off, num_verts, 0)
    struct.pack_into("<4i", buf, mesh_off, 0, 0, num_verts, 0)
    return bytes(buf)


def _synthetic_vtx_trilist(indices: list[int], num_verts: int) -> bytes:
    """Build a minimal valid VTX v7 buffer with one triangle-list strip."""

    out = bytearray(256)
    bp_off = 36
    model_off = bp_off + 8
    lod_off = model_off + 8
    mesh_off = lod_off + 12
    sg_off = mesh_off + 9
    vert_off = sg_off + 25
    idx_off = vert_off + num_verts * 9
    strip_off = idx_off + len(indices) * 2
    needed = strip_off + 27
    if len(out) < needed:
        out.extend(b"\x00" * (needed - len(out)))

    struct.pack_into("<iiHHiiiiii", out, 0, 7, 0, 0, 0, 0, 0, 1, 0, 1, bp_off)
    struct.pack_into("<2i", out, bp_off, 1, model_off - bp_off)
    struct.pack_into("<2i", out, model_off, 1, lod_off - model_off)
    struct.pack_into("<iif", out, lod_off, 1, mesh_off - lod_off, 0.0)
    struct.pack_into("<iiB", out, mesh_off, 1, sg_off - mesh_off, 0)
    struct.pack_into(
        "<6iB",
        out,
        sg_off,
        num_verts,
        vert_off - sg_off,
        len(indices),
        idx_off - sg_off,
        1,
        strip_off - sg_off,
        0,
    )
    for i in range(num_verts):
        struct.pack_into("<BBBBHbbb", out, vert_off + i * 9, 0, 0, 0, 1, i, 0, 0, 0)
    for i, val in enumerate(indices):
        struct.pack_into("<H", out, idx_off + i * 2, val)
    struct.pack_into("<4ihBii", out, strip_off, len(indices), 0, num_verts, 0, 1, 0x01, 0, 0)
    return bytes(out)


def test_synthetic_mdl_vvd_vtx_roundtrip():
    verts = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [0.0, 10.0, 20.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    vvd_bytes = _synthetic_vvd(verts)
    parsed_verts = _parse_vvd_lod0(vvd_bytes)
    assert np.allclose(parsed_verts, verts)

    mdl_bytes = _synthetic_mdl("bark", "models/trees/", 3)
    tex_names, cd_dirs, skin0, bodyparts = _parse_mdl_metadata(mdl_bytes)
    assert tex_names == ["bark"]
    assert cd_dirs == ["models/trees"]
    assert skin0 == [0]
    assert len(bodyparts) == 1 and len(bodyparts[0]) == 1

    vtx_bytes = _synthetic_vtx_trilist([0, 1, 2], 3)
    meshes = _parse_vtx_lod0_indices(vtx_bytes, bodyparts, 3)
    assert len(meshes) == 1
    assert meshes[0][0] == 0
    assert meshes[0][1].tolist() == [0, 1, 2]


def test_parse_model_vmt_extracts_alpha_cull_and_tint():
    vmt = """
    VertexLitGeneric
    {
        // comment
        "$basetexture" "models/trees/Pine_Needles"
        "$alphatest" "1"
        "$nocull" "1"
        "$color2" "[0.8 0.9 0.7]"
    }
    """
    base, alpha_test, translucent, no_cull, tint = _parse_model_vmt(vmt)
    assert base == "models/trees/pine_needles"
    assert alpha_test is True
    assert translucent is False
    assert no_cull is True
    assert tint == pytest.approx((0.8, 0.9, 0.7))


def test_vtf_74_resource_table_decodes():
    # Minimal 2x2 RGB888 VTF 7.4 file with a high-res image resource entry at offset 96.
    header = bytearray(96)
    struct.pack_into("<4s3I", header, 0, b"VTF\0", 7, 4, 88)
    struct.pack_into("<2HIH", header, 16, 2, 2, 0, 1)
    struct.pack_into("<i", header, 52, FORMAT_RGB888)
    header[56] = 1  # mip_count
    struct.pack_into("<i", header, 57, -1)  # low_format = NONE
    struct.pack_into("<H", header, 63, 1)  # depth
    struct.pack_into("<I", header, 72, 1)  # numResources
    # Resource entry 0 at byte 80: tag 0x30 0x00 0x00, flags 0, offset 96
    header[80:84] = b"\x30\x00\x00\x00"
    struct.pack_into("<I", header, 84, 96)
    pixels = bytes([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
    raw = bytes(header) + pixels
    hdr = read_header(raw)
    assert hdr.version == (7, 4)
    img = read_vtf_mip(raw)
    assert img.shape == (2, 2, 4)
    assert img[0, 0].tolist() == [10, 20, 30, 255]
    assert img[1, 1].tolist() == [100, 110, 120, 255]


def test_bad_vvd_raises_mdl_error():
    with pytest.raises(MDLError):
        _parse_vvd_lod0(b"NOPE")


def test_real_empires_models_load_when_installed():
    game_dir = find_empires_game_dir()
    if game_dir is None:
        pytest.skip("Empires client installation not found")
    lib = GameModelLibrary(game_dir, max_texture_px=128)
    for model_path in (
        "models/custom/rappe/props_foliage/trees/rappe_fir01.mdl",
        "models/common/props_foliage/trees/palm01a.mdl",
        "models/canyonrocks/rockcliff_cluster02a.mdl",
        "models/common/props_foliage/lake/busha.mdl",
        "models/common/props_foliage/lake/rocklarge_a.mdl",
    ):
        pm = lib.load_model(model_path)
        assert pm is not None, f"Failed to load {model_path}"
        assert len(pm.submeshes) >= 1
        assert sum(s.indices.size for s in pm.submeshes) >= 9
        assert all(s.material.rgba is not None for s in pm.submeshes), f"Missing texture on {model_path}"
