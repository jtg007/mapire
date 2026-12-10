"""Unit, integration & Qt workflow tests for Source BSP → VMF non-destructive import."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import struct
from weakref import WeakKeyDictionary
import zipfile

import numpy as np
import pytest
from srctools import Angle, FrozenVec, Output, Vec
from srctools.bsp import (
    BSP,
    BSP_LUMPS,
    BModel,
    Brush,
    BrushSide,
    Cubemap,
    Edge,
    Face,
    GameLump,
    Lump,
    Overlay,
    Plane,
    StaticProp,
    StaticPropFlags,
    StaticPropVersion,
    TexData,
    TexInfo,
    VERSIONS,
    VisLeaf,
    VisLeafFlags,
    VisTree,
)
from srctools.const import BSPContents, SurfFlags
from srctools.vmf import VMF

from source.vmf_scene import (
    BspDecompileOptions,
    decompile_bsp_to_vmf,
    default_decompiled_vmf_path,
    extract_custom_bsp_pakfile_assets,
    parse_vmf_file,
)
from source.vmf_scene.asset_bounds import _discover_companion_bsp, _discover_map_asset_dirs
from source.vmf_scene.bsp_geometry import (
    ReconstructedBrush,
    group_touching_brushes,
    reconstruct_brush,
    texinfo_to_vmf_axes,
)
from source.vmf_scene_io_service import (
    BspSceneImportRequest,
    VmfSceneExportRequest,
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSidecarSaveRequest,
)


def _make_texinfo(
    mat: str,
    *,
    scale: float = 0.25,
    s_vec: Vec = Vec(1, 0, 0),
    t_vec: Vec = Vec(0, -1, 0),
    s_shift: float = 0.0,
    t_shift: float = 0.0,
    lightmap_scale: int = 16,
    flags: SurfFlags = SurfFlags.NONE,
) -> TexInfo:
    inv = 1.0 / scale
    lm_inv = 1.0 / float(lightmap_scale)
    td = TexData(mat, Vec(0.5, 0.5, 0.5), 256, 256)
    return TexInfo(
        s_vec * inv,
        s_shift,
        t_vec * inv,
        t_shift,
        s_vec * lm_inv,
        0.0,
        t_vec * lm_inv,
        0.0,
        flags,
        td,
    )


def _box_brush(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    texinfo: TexInfo,
    *,
    contents: BSPContents = BSPContents.SOLID,
    add_bevel: bool = False,
) -> Brush:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    sides = [
        BrushSide(Plane(Vec(-1, 0, 0), -x0), texinfo, 0, False),
        BrushSide(Plane(Vec(1, 0, 0), x1), texinfo, 0, False),
        BrushSide(Plane(Vec(0, -1, 0), -y0), texinfo, 0, False),
        BrushSide(Plane(Vec(0, 1, 0), y1), texinfo, 0, False),
        BrushSide(Plane(Vec(0, 0, -1), -z0), texinfo, 0, False),
        BrushSide(Plane(Vec(0, 0, 1), z1), texinfo, 0, False),
    ]
    if add_bevel:
        sides.append(BrushSide(Plane(Vec(1, 0, 0), x1 + 4.0), texinfo, 0, True))
    return Brush(contents, sides)


def _quad_face_cw(
    corners_cw: list[Vec],
    normal_out: Vec,
    texinfo: TexInfo,
    *,
    dispinfo_ind: int = -1,
    smoothing_groups: int = 0,
) -> Face:
    edges = [Edge(corners_cw[i], corners_cw[(i + 1) % len(corners_cw)]) for i in range(len(corners_cw))]
    plane = Plane(normal_out, float(Vec.dot(normal_out, corners_cw[0])))
    return Face(
        plane=plane,
        same_dir_as_plane=False,
        on_node=False,
        edges=edges,
        texinfo=texinfo,
        dispinfo_ind=dispinfo_ind,
        surf_fog_volume_id=-1,
        light_styles=b"\x00\xff\xff\xff",
        lightmap_off=-1,
        area=4096.0,
        lightmap_mins=(0, 0),
        lightmap_size=(4, 4),
        orig_face=None,
        primitives=[],
        dynamic_shadows=True,
        smoothing_groups=smoothing_groups,
        hammer_id=None,
        vitamin_flags=0,
    )


def _build_synthetic_bsp(path: Path) -> Path:
    """Create a valid, feature-rich binary Source v20 BSP on disk for offline roundtrip tests."""
    # Construct minimal valid v20 header + 4-byte empty GAME_LUMP (lump 35), then populate via srctools.bsp.BSP
    header_size = 8 + 64 * 16 + 4
    header = bytearray(header_size + 4)
    header[0:4] = b"VBSP"
    struct.pack_into("<i", header, 4, int(VERSIONS.VER_20.value))
    # Point GAME_LUMP (index 35) to 4 zero bytes (lump_count = 0)
    struct.pack_into("<iiii", header, 8 + 35 * 16, header_size, 4, 0, 0)
    struct.pack_into("<i", header, 8 + 64 * 16, 42)  # map_revision
    path.write_bytes(bytes(header))

    bsp = BSP(path, version=VERSIONS.VER_20)
    bsp.map_revision = 42

    ti_concrete = _make_texinfo("maps/test_synth/concrete/wall01_64_64_64", scale=0.25, lightmap_scale=32)
    ti_custom = _make_texinfo("custom/my_floor", scale=0.5, lightmap_scale=16)
    ti_nodraw = _make_texinfo("TOOLS/TOOLSNODRAW", flags=SurfFlags.NODRAW)
    ti_overlay = _make_texinfo("decals/road_stripe")
    ti_areaportal = _make_texinfo("TOOLS/TOOLSAREAPORTAL")
    ti_occluder = _make_texinfo("TOOLS/TOOLSOCCLUDER")

    # 1. Worldspawn brushes: floor + 2 touching func_detail pillars + 1 playerclip (stored as NODRAW!)
    floor_brush = _box_brush((-512, -512, -64), (512, 512, 0), ti_custom, contents=BSPContents.SOLID, add_bevel=True)
    detail_a = _box_brush((64, 64, 0), (128, 128, 128), ti_concrete, contents=BSPContents.SOLID | BSPContents.DETAIL)
    detail_b = _box_brush((128, 64, 0), (192, 128, 96), ti_concrete, contents=BSPContents.SOLID | BSPContents.DETAIL)
    pclip_brush = _box_brush(
        (-256, -256, 0),
        (-192, -192, 128),
        ti_nodraw,
        contents=BSPContents.PLAYER_CLIP | BSPContents.DETAIL,
    )
    # Unassigned areaportal & occluder brushes (not referenced by visleafs, matching real VBSP!)
    ap_brush = _box_brush((250, -64, 0), (262, 64, 128), ti_areaportal, contents=BSPContents.AREAPORTAL)
    occ_brush = _box_brush((-320, 128, 0), (-304, 256, 128), ti_occluder, contents=BSPContents.SOLID)

    # Trigger brush entity in bmodel-local space (origin = 200 200 64)
    trig_brush = _box_brush((-32, -32, -32), (32, 32, 32), ti_nodraw, contents=BSPContents.SOLID)

    bsp.brushes = [floor_brush, detail_a, detail_b, pclip_brush, trig_brush, ap_brush, occ_brush]

    # 2. Faces: 1 floor face (idx 0) + 1 displacement base face (idx 1)
    floor_face = _quad_face_cw(
        [Vec(-512, -512, 0), Vec(-512, 512, 0), Vec(512, 512, 0), Vec(512, -512, 0)],
        Vec(0, 0, 1),
        ti_custom,
        dispinfo_ind=-1,
        smoothing_groups=4,
    )
    disp_corners = [Vec(-512, 512, 0), Vec(-512, 1024, 0), Vec(0, 1024, 0), Vec(0, 512, 0)]
    disp_face = _quad_face_cw(disp_corners, Vec(0, 0, 1), ti_custom, dispinfo_ind=0)
    bsp.faces = [floor_face, disp_face]
    bsp.orig_faces = []

    # 3. VisTree / VisLeafs & BModels
    ws_leaf = VisLeaf(
        BSPContents.EMPTY, 0, 1, VisLeafFlags.NONE,
        Vec(-1024, -1024, -256), Vec(1024, 1024, 512),
        [floor_face, disp_face],
        [floor_brush, detail_a, detail_b, pclip_brush],
        -1,
    )
    ws_empty = VisLeaf(
        BSPContents.SOLID, -1, 0, VisLeafFlags.NONE,
        Vec(-1024, -1024, -256), Vec(1024, 1024, 512), [], [], -1,
    )
    ws_node = VisTree(Plane(Vec(0, 0, 1), 0.0), Vec(-1024, -1024, -256), Vec(1024, 1024, 512), [], 1, ws_empty, ws_leaf)

    trig_leaf = VisLeaf(
        BSPContents.EMPTY, -1, 0, VisLeafFlags.NONE,
        Vec(-32, -32, -32), Vec(32, 32, 32), [], [trig_brush], -1,
    )
    trig_node = VisTree(Plane(Vec(0, 0, 1), 0.0), Vec(-32, -32, -32), Vec(32, 32, 32), [], 0, ws_empty, trig_leaf)
    bsp.nodes = [ws_node, trig_node]
    bsp.visleafs = [ws_empty, ws_leaf, trig_leaf]

    # 4. Entities (worldspawn + trigger_multiple with Output + func_areaportal + func_occluder + light_environment)
    ents = VMF()
    ents.spawn["skyname"] = "empsky_day1"
    ents.spawn["world_mins"] = "-512 -512 -64"
    ents.spawn["world_maxs"] = "512 1024 512"

    sun_ent = ents.create_ent(
        classname="light_environment",
        origin="0 0 256",
        angles="-35 120 0",
        pitch="-35",
        _light="255 245 220 400",
        _ambient="120 140 175 180",
        hammerid="100",
    )
    trig_ent = ents.create_ent(
        classname="trigger_multiple",
        targetname="zone_trigger",
        origin="200 200 64",
        hammerid="101",
    )
    trig_ent.add_out(Output(out="OnStartTouch", targ="relay_main", inp="Trigger", param="", delay=0.5, times=-1))

    ents.create_ent(classname="func_areaportal", portalnumber="1", StartOpen="1", hammerid="102")
    ents.create_ent(classname="func_occluder", occludernumber="0", StartActive="1", model="", hammerid="103")
    ents.create_ent(classname="emp_info_player_imp", origin="-128 0 16", angles="0 90 0", hammerid="104")
    bsp.ents = ents
    bsp.bmodels = WeakKeyDictionary(
        {
            ents.spawn: BModel(
                Vec(-512, -512, -64), Vec(512, 1024, 512), Vec(0, 0, 0), ws_node, [floor_face, disp_face]
            ),
            trig_ent: BModel(Vec(-32, -32, -32), Vec(32, 32, 32), Vec(0, 0, 0), trig_node, []),
        }
    )

    # 5. Static prop (with flags + lighting origin)
    bsp.game_lumps[b"sprp"] = GameLump(b"sprp", flags=0, version=6, data=b"")
    bsp.static_prop_version = StaticPropVersion.V6
    bsp.props = [
        StaticProp(
            model="models/props_c17/oildrum001.mdl",
            origin=Vec(0, 0, 0),
            angles=Angle(0, 45, 0),
            scaling=Vec(1, 1, 1),
            visleafs={ws_leaf},
            solidity=6,
            flags=(
                StaticPropFlags.DOES_FADE
                | StaticPropFlags.NO_SELF_SHADOWING
                | StaticPropFlags.IGNORE_NORMALS
                | StaticPropFlags.HAS_LIGHTING_ORIGIN
            ),
            skin=2,
            min_fade=800.0,
            max_fade=1600.0,
            lighting=Vec(16, 16, 48),
            fade_scale=1.0,
            tint=Vec(255, 240, 220),
        )
    ]

    # 6. Overlay targeting both floor_face (0) and disp_face (1)
    bsp.overlays = [
        Overlay(
            id=0,
            origin=Vec(-256, 512, 0),
            normal=Vec(0, 0, 1),
            basis_u=FrozenVec(1, 0, 0),
            basis_v_flipped=False,
            texture=ti_overlay,
            faces=[0, 1],
            render_order=1,
            u_min=0.0,
            u_max=1.0,
            v_min=0.0,
            v_max=1.0,
            uv1=FrozenVec(-32, -32, 0),
            uv2=FrozenVec(-32, 32, 0),
            uv3=FrozenVec(32, 32, 0),
            uv4=FrozenVec(32, -32, 0),
        )
    ]

    # 7. Cubemap
    bsp.cubemaps = [Cubemap(Vec(0, 0, 64), size=5)]

    # 8. Pakfile with cubemap patch VMT + custom VMT + baked cubemap VTF
    pak_buf = io.BytesIO()
    with zipfile.ZipFile(pak_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(
            "materials/maps/test_synth/concrete/wall01_64_64_64.vmt",
            '"patch"\n{\n\t"include"\t"materials/CONCRETE/WALL01.vmt"\n\t"replace"\n\t{\n\t\t"$envmap"\t"maps/test_synth/c64_64_64"\n\t}\n}\n',
        )
        zf.writestr(
            "materials/custom/my_floor.vmt",
            '"LightmappedGeneric"\n{\n\t"$basetexture"\t"custom/my_floor"\n}\n',
        )
        zf.writestr("materials/maps/test_synth/c64_64_64.vtf", b"VTF\x00" + b"\x00" * 32)
    bsp.lumps[BSP_LUMPS.PAKFILE] = Lump(BSP_LUMPS.PAKFILE, version=0, data=pak_buf.getvalue())

    # 9. Raw binary lumps: DISPINFO (power 2 -> 5x5 verts, 4x4*2 tris), AREAPORTALS + CLIPPORTALVERTS, OCCLUSION
    disp_power = 2
    size = (1 << disp_power) + 1  # 5
    disp_verts_buf = bytearray()
    for y in range(size):
        for x in range(size):
            # Gentle hill peak at center
            h = 32.0 if (x == 2 and y == 2) else 0.0
            alpha = 200.0 if (x >= 2) else 0.0
            disp_verts_buf.extend(struct.pack("<5f", 0.0, 0.0, 1.0, h, alpha))
    n_quad = size - 1
    disp_tris_buf = bytearray()
    for _ in range(n_quad * n_quad * 2):
        disp_tris_buf.extend(struct.pack("<H", 6))  # WALKABLE | BUILDABLE

    disp_info_buf = bytearray(176)
    min_tess_with_flags = -2147483648 | 0x02  # NO_PHYSICS_COLLISION bit + 0x80000000
    struct.pack_into(
        "<3fiiiifiHxxii",
        disp_info_buf,
        0,
        float(disp_corners[0].x),
        float(disp_corners[0].y),
        float(disp_corners[0].z),
        0,  # disp_vert_start
        0,  # disp_tri_start
        disp_power,
        min_tess_with_flags,
        0.0,
        1,
        1,  # map_face = disp_face (index 1)
        0,
        0,
    )
    struct.pack_into("<10i", disp_info_buf, 136, *((-1,) * 10))
    bsp.lumps[BSP_LUMPS.DISPINFO] = Lump(BSP_LUMPS.DISPINFO, version=0, data=bytes(disp_info_buf))
    bsp.lumps[BSP_LUMPS.DISP_VERTS] = Lump(BSP_LUMPS.DISP_VERTS, version=0, data=bytes(disp_verts_buf))
    bsp.lumps[BSP_LUMPS.DISP_TRIS] = Lump(BSP_LUMPS.DISP_TRIS, version=0, data=bytes(disp_tris_buf))

    # Areaportal 1 polygon matching ap_brush at x=256, y=[-64..64], z=[0..128]
    ap_verts = [(256.0, -64.0, 0.0), (256.0, 64.0, 0.0), (256.0, 64.0, 128.0), (256.0, -64.0, 128.0)]
    cpv_buf = b"".join(struct.pack("<3f", *v) for v in ap_verts)
    ap_buf = struct.pack("<HHHHi", 0, 0, 0, 0, 0) + struct.pack("<HHHHi", 1, 1, 0, 4, 0)
    bsp.lumps[BSP_LUMPS.CLIPPORTALVERTS] = Lump(BSP_LUMPS.CLIPPORTALVERTS, version=0, data=cpv_buf)
    bsp.lumps[BSP_LUMPS.AREAPORTALS] = Lump(BSP_LUMPS.AREAPORTALS, version=0, data=ap_buf)

    # Save once so bsp.vertexes & bsp.planes get serialized, then inject OCCLUSION v2 referencing vertexes
    bsp.save()
    bsp2 = BSP(path)
    base_vi = len(bsp2.vertexes)
    bsp2.vertexes.extend([Vec(-312, 128, 0), Vec(-312, 256, 0), Vec(-312, 256, 128), Vec(-312, 128, 128)])
    occ_buf = bytearray()
    occ_buf.extend(struct.pack("<i", 1))
    occ_buf.extend(struct.pack("<iii6fi", 0, 0, 1, -320.0, 128.0, 0.0, -304.0, 256.0, 128.0, 1))
    occ_buf.extend(struct.pack("<i", 1))
    occ_buf.extend(struct.pack("<iii", 0, 4, 0))
    occ_buf.extend(struct.pack("<i", 4))
    occ_buf.extend(struct.pack("<4i", base_vi, base_vi + 1, base_vi + 2, base_vi + 3))
    bsp2.lumps[BSP_LUMPS.OCCLUSION] = Lump(BSP_LUMPS.OCCLUSION, version=2, data=bytes(occ_buf))
    bsp2.save()
    return path


# ---------------------------------------------------------------------------
# Geometry Unit Tests
# ---------------------------------------------------------------------------


def test_reconstruct_brush_skips_bevels_and_applies_origin_offset() -> None:
    ti = _make_texinfo("concrete/floor01", scale=0.25, s_shift=12.0, t_shift=-8.0, lightmap_scale=32)
    br = _box_brush((-32, -64, -16), (32, 64, 16), ti, add_bevel=True)
    rec = reconstruct_brush(br, origin_offset=(100.0, 200.0, 50.0))
    assert rec is not None
    assert len(rec.faces) == 6
    assert rec.bmin == pytest.approx((68.0, 136.0, 34.0), abs=1e-3)
    assert rec.bmax == pytest.approx((132.0, 264.0, 66.0), abs=1e-3)

    uax, vax, lm = texinfo_to_vmf_axes(ti, np.array([0.0, 0.0, 1.0]), origin_offset=(100.0, 200.0, 50.0))
    assert lm == 32
    assert uax.scale == pytest.approx(0.25, abs=1e-5)
    assert vax.scale == pytest.approx(0.25, abs=1e-5)
    # World point p_world = p_local + origin_offset must evaluate to identical texel UVs
    p_local = np.array([10.0, 20.0, 16.0])
    p_world = p_local + np.array([100.0, 200.0, 50.0])
    u_local = float(np.dot(p_local, [ti.s_off.x, ti.s_off.y, ti.s_off.z])) + ti.s_shift
    u_world = float(np.dot(p_world, [uax.x, uax.y, uax.z])) / uax.scale + uax.offset
    assert u_world == pytest.approx(u_local, abs=1e-4)


def test_group_touching_brushes_merges_adjacent_and_separates_disjoint() -> None:
    ti = _make_texinfo("stone/wall01")
    a = reconstruct_brush(_box_brush((0, 0, 0), (64, 64, 64), ti))
    b = reconstruct_brush(_box_brush((64, 0, 0), (128, 64, 64), ti))
    c = reconstruct_brush(_box_brush((500, 500, 0), (564, 564, 64), ti))
    assert a is not None and b is not None and c is not None
    groups = group_touching_brushes([a, b, c])
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 2]


# ---------------------------------------------------------------------------
# Full BSP → VMF Decompile + Non-Destructive Overlay Pipeline Tests
# ---------------------------------------------------------------------------


def test_decompile_bsp_to_vmf_accuracy_determinism_and_pakfile_extraction(tmp_path: Path) -> None:
    bsp_path = _build_synthetic_bsp(tmp_path / "test_synth.bsp")
    vmf_a = tmp_path / "out_a.vmf"
    vmf_b = tmp_path / "out_b.vmf"

    res_a = decompile_bsp_to_vmf(
        bsp_path,
        vmf_a,
        options=BspDecompileOptions(extract_pakfile_assets=True),
    )
    res_b = decompile_bsp_to_vmf(bsp_path, vmf_b)

    # Strict determinism: identical BSP + options -> identical VMF bytes
    assert vmf_a.read_bytes() == vmf_b.read_bytes()
    assert res_a.stats.bsp_version == 20
    assert res_a.stats.map_revision == 42
    assert res_a.stats.world_brushes == 2  # floor + playerclip
    assert res_a.stats.detail_brushes == 2
    assert res_a.stats.detail_entities == 1  # touching detail_a + detail_b merged
    assert res_a.stats.displacements == 1
    assert res_a.stats.static_props == 1
    assert res_a.stats.overlays == 1
    assert res_a.stats.cubemaps == 1
    assert res_a.stats.areaportals == 1
    assert res_a.stats.occluders == 1
    assert res_a.stats.cubemap_materials_fixed >= 1
    assert res_a.stats.tool_materials_restored >= 2  # playerclip + trigger_multiple

    # Custom pakfile asset extracted; cubemap patch VMT and baked cubemap VTF skipped
    assert res_a.extracted_assets_dir is not None
    assert (res_a.extracted_assets_dir / "materials" / "custom" / "my_floor.vmt").is_file()
    assert not (res_a.extracted_assets_dir / "materials" / "maps" / "test_synth" / "c64_64_64.vtf").exists()
    assert not (res_a.extracted_assets_dir / "materials" / "maps" / "test_synth" / "concrete" / "wall01_64_64_64.vmt").exists()

    # Inspect parsed VMF structure
    vmf = parse_vmf_file(vmf_a)
    assert vmf.spawn["skyname"] == "empsky_day1"
    assert "world_mins" not in vmf.spawn
    assert "world_maxs" not in vmf.spawn

    # Worldspawn: floor + playerclip + displacement solid = 3 solids
    assert len(vmf.brushes) == 3
    assert any(all(sd.mat == "TOOLS/TOOLSPLAYERCLIP" for sd in s.sides) for s in vmf.brushes)
    disp_sides = [sd for s in vmf.brushes for sd in s.sides if sd.is_disp]
    assert len(disp_sides) == 1
    assert disp_sides[0].disp_power == 2
    assert disp_sides[0][2, 2].distance == pytest.approx(32.0, abs=1e-3)
    assert disp_sides[0][2, 2].alpha == pytest.approx(200.0, abs=1e-3)

    # func_detail cubemap-unpatched material
    detail_ents = [e for e in vmf.entities if e["classname"] == "func_detail"]
    assert len(detail_ents) == 1
    assert len(detail_ents[0].solids) == 2
    assert all(sd.mat == "CONCRETE/WALL01" for s in detail_ents[0].solids for sd in s.sides)

    # trigger_multiple world translation, tool restoration & Output preservation
    trigs = [e for e in vmf.entities if e["classname"] == "trigger_multiple"]
    assert len(trigs) == 1
    assert len(trigs[0].solids) == 1
    assert all(sd.mat == "TOOLS/TOOLSTRIGGER" for sd in trigs[0].solids[0].sides)
    assert len(trigs[0].outputs) == 1
    assert trigs[0].outputs[0].target == "relay_main"
    assert trigs[0].outputs[0].input == "Trigger"

    # prop_static + synthesized info_lighting
    props = [e for e in vmf.entities if e["classname"] == "prop_static"]
    lights = [e for e in vmf.entities if e["classname"] == "info_lighting"]
    assert len(props) == 1 and len(lights) == 1
    assert props[0]["model"] == "models/props_c17/oildrum001.mdl"
    assert props[0]["skin"] == "2"
    assert props[0]["disableselfshadowing"] == "1"
    assert props[0]["ignorenormals"] == "1"
    assert props[0]["lightingorigin"] == lights[0]["targetname"]

    # info_overlay resolved both floor and displacement VMF side IDs
    overlays = [e for e in vmf.entities if e["classname"] == "info_overlay"]
    assert len(overlays) == 1
    side_ids = [int(tok) for tok in overlays[0]["sides"].split()]
    assert len(side_ids) == 2
    assert int(disp_sides[0].id) in side_ids

    # func_areaportal & func_occluder attached their solids and stripped compiler-internal keys
    aps = [e for e in vmf.entities if e["classname"] == "func_areaportal"]
    occs = [e for e in vmf.entities if e["classname"] == "func_occluder"]
    assert len(aps) == 1 and len(aps[0].solids) == 1 and "portalnumber" not in aps[0]
    assert len(occs) == 1 and len(occs[0].solids) == 1 and "occludernumber" not in occs[0]

    # env_cubemap reconstructed
    cms = [e for e in vmf.entities if e["classname"] == "env_cubemap"]
    assert len(cms) == 1 and cms[0]["cubemapsize"] == "5"


def test_bsp_import_runs_full_non_destructive_vmf_workflow(tmp_path: Path) -> None:
    bsp_path = _build_synthetic_bsp(tmp_path / "map_alpha.bsp")
    bsp_sha_before = hashlib.sha256(bsp_path.read_bytes()).hexdigest()
    out_vmf = default_decompiled_vmf_path(bsp_path)

    svc = VmfSceneIoService()
    loaded = svc.import_bsp_scene(
        BspSceneImportRequest(
            bsp_path=bsp_path,
            output_vmf_path=out_vmf,
            use_disk_cache=False,
            build_preview_package=False,
        )
    )
    be = loaded.backend
    assert Path(be.base_data.source_vmf_path) == out_vmf.resolve()
    assert be.base_data.bsp_path == str(bsp_path.resolve())
    assert be.capabilities.read_only_base is True
    assert be.base_data.stats.displacements == 1
    assert be.base_data.stats.props == 1
    assert be.base_data.stats.degenerate_faces_skipped == 0
    assert any(v.category == "playerclip" for v in be.base_data.inspection_volumes)
    assert any(v.category == "trigger" for v in be.base_data.inspection_volumes)
    assert any(v.category == "areaportal" for v in be.base_data.inspection_volumes)
    assert any(v.category == "occluder" for v in be.base_data.inspection_volumes)
    assert "Imported BSP" in loaded.status_message

    # Companion BSP & asset discovery work automatically for *_decompiled.vmf
    assert _discover_companion_bsp(out_vmf, None) == bsp_path
    assets_dir = tmp_path / f"{out_vmf.stem}_assets"
    (assets_dir / "materials").mkdir(parents=True, exist_ok=True)
    assert assets_dir in _discover_map_asset_dirs(out_vmf)

    # Perform non-destructive overlay edit, save sidecar, export *_mapire.vmf, verify base files untouched
    base_vmf_sha = hashlib.sha256(out_vmf.read_bytes()).hexdigest()
    prop_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
    be.move_object(prop_obj.object_id, origin=(120.0, 240.0, 10.0), record_history=True)

    sc_saved = svc.save_sidecar(VmfSidecarSaveRequest(overlay=be.overlay, source_vmf_path=out_vmf))
    assert sc_saved.saved_path.is_file()

    exported = svc.export_scene(VmfSceneExportRequest(source_vmf_path=out_vmf, overlay=be.overlay))
    assert exported.output_path.is_file()
    assert exported.report.moved_count == 1
    assert hashlib.sha256(bsp_path.read_bytes()).hexdigest() == bsp_sha_before
    assert hashlib.sha256(out_vmf.read_bytes()).hexdigest() == base_vmf_sha

    # Re-opening via load_scene(bsp_path) transparently routes through BSP import + auto-loads sidecar!
    reloaded = svc.load_scene(
        VmfSceneLoadRequest(
            vmf_path=bsp_path,
            use_disk_cache=False,
            load_sidecar=True,
            build_preview_package=False,
        )
    )
    assert reloaded.backend.reconciliation.sha256_matches is True
    assert reloaded.backend.reconciliation.applied_override_count == 1
    moved_prop = next(o for o in reloaded.backend.objects.active_objects() if o.classname == "prop_static")
    assert moved_prop.origin == pytest.approx((120.0, 240.0, 10.0), abs=1e-3)


# ---------------------------------------------------------------------------
# Headless Workflow Service & Qt UI Tests
# ---------------------------------------------------------------------------


def test_workflow_service_suggests_safe_vmf_path_for_game_dir_bsps(tmp_path: Path) -> None:
    from core.project_state import ProjectState
    from ui.editor_session import EditorSession
    from ui.project_controller import ProjectController
    from ui.scene_controller import SceneController
    from ui.vmf_workflow_service import VmfWorkflowService

    game_dir = tmp_path / "empires"
    (game_dir / "maps").mkdir(parents=True)
    game_bsp = game_dir / "maps" / "emp_test.bsp"
    game_bsp.write_bytes(b"")
    ext_bsp = tmp_path / "downloads" / "custom_map.bsp"
    ext_bsp.parent.mkdir(parents=True)
    ext_bsp.write_bytes(b"")

    pc = ProjectController(ProjectState(map_name="emp_test", map_width_hu=8192.0, map_height_hu=8192.0))
    sc = SceneController(pc)
    session = EditorSession(pc, sc)
    session.set_game_dir(game_dir)
    wf = VmfWorkflowService(session, VmfSceneIoService())

    # Game-dir BSP defaults outside Steam maps/ so it never pollutes game files
    suggested_game = wf.suggest_bsp_output_vmf_path(game_bsp)
    assert suggested_game.name == "emp_test_decompiled.vmf"
    assert game_dir not in suggested_game.parents

    # External BSP defaults beside the BSP
    suggested_ext = wf.suggest_bsp_output_vmf_path(ext_bsp)
    assert suggested_ext == ext_bsp.parent / "custom_map_decompiled.vmf"


def test_bsp_import_dialog_and_mainwindow_async_bsp_import(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from core.project_state import ProjectState
    from ui.bsp_import_dialog import BspImportDialog
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController

    app = QApplication.instance() or QApplication([])
    assert app is not None

    bsp_path = _build_synthetic_bsp(tmp_path / "ui_test.bsp")
    out_vmf = tmp_path / "ui_test_decompiled.vmf"

    dlg = BspImportDialog(
        suggest_output_vmf=lambda p: p.parent / f"{p.stem}_decompiled.vmf",
        initial_bsp_path=bsp_path,
    )
    assert Path(dlg.bsp_edit.text()) == bsp_path
    assert Path(dlg.vmf_edit.text()) == out_vmf
    dlg._on_accept()
    assert dlg.selection is not None
    assert dlg.selection.bsp_path == bsp_path
    assert dlg.selection.output_vmf_path == out_vmf
    assert dlg.selection.fix_cubemap_textures is True
    assert dlg.selection.extract_pakfile_assets is True
    dlg.close()
    dlg.deleteLater()
    app.processEvents()

    win = MainWindow(
        ProjectController(ProjectState(map_name="ui_bsp_test", map_width_hu=8192.0, map_height_hu=8192.0)),
        settings=None,
        game_dir=None,
    )
    try:
        assert "import_bsp_scene" in win._actions
        started = win.import_bsp_scene(bsp_path, output_vmf_path=out_vmf, use_disk_cache=False)
        assert started is True
        win._vmf_presenter.wait_for_io()

        assert win.workspace.session.is_vmf_overlay_mode is True
        assert win.workspace.session.vmf_source_path == out_vmf.resolve()
        be = win.workspace.scene_controller.vmf_backend
        assert be is not None
        assert be.base_data.bsp_path == str(bsp_path.resolve())
        assert win._actions["export_vmf_scene"].isEnabled() is True
        assert win._actions["close_vmf_scene"].isEnabled() is True

        win._close_vmf_scene()
        assert win.workspace.session.is_vmf_overlay_mode is False
    finally:
        win._vmf_presenter.shutdown()
        win.close()
        app.processEvents()


def test_pakfile_extraction_skips_windows_invalid_and_traversal_paths(tmp_path: Path) -> None:
    bsp_path = _build_synthetic_bsp(tmp_path / "win_safe.bsp")
    bsp = BSP(bsp_path)
    pak_buf = io.BytesIO()
    with zipfile.ZipFile(pak_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("materials/custom/good_mat.vmt", '"LightmappedGeneric" {}')
        zf.writestr("materials/custom/bad:name?.vmt", "bad")
        zf.writestr("materials/CON/reserved.vmt", "bad")
        zf.writestr("materials/custom/trailing_dot./x.vmt", "bad")
        zf.writestr("materials/../../escape.vmt", "bad")
    bsp.lumps[BSP_LUMPS.PAKFILE] = Lump(BSP_LUMPS.PAKFILE, version=0, data=pak_buf.getvalue())
    bsp.save()

    out_dir = tmp_path / "extracted"
    count = extract_custom_bsp_pakfile_assets(bsp_path, out_dir)
    assert count == 1
    assert (out_dir / "materials" / "custom" / "good_mat.vmt").is_file()
    assert not (tmp_path / "escape.vmt").exists()


def test_decompile_bsp_v20_emits_comma_outputs_and_preserves_original_hammerids(tmp_path: Path) -> None:
    from source.vmf_scene.bsp_lumps import HammerIdPool

    # Unit check: HammerIdPool keeps reserved IDs free from alloc() until claimed once by reserve()
    pool = HammerIdPool({2, 3, 50})
    assert pool.alloc() == 4
    assert pool.reserve(50) == 50
    assert pool.reserve(50) == 5  # duplicate candidate falls back to fresh unique ID
    assert pool.reserve(2) == 2

    bsp_path = _build_synthetic_bsp(tmp_path / "emp_io_ids.bsp")
    bsp = BSP(bsp_path)
    e_params = bsp.ents.create_ent(
        classname="emp_info_params",
        origin="0 0 128",
        NFReinf="200",
        ImpReinf="200",
        hammerid="888",
    )
    e_logic = bsp.ents.create_ent(
        classname="logic_auto",
        origin="0 0 160",
        spawnflags="1",
        hammerid="999",
    )
    e_logic.add_out(Output("OnMapSpawn", "spawner_1", "ForceSpawn", "", 0.0, times=-1, comma_sep=True))
    # Duplicate hammerid on another entity must still get a unique non-colliding ID
    bsp.ents.create_ent(classname="info_null", origin="64 0 128", hammerid="888")
    assert e_params is not None
    bsp.save()

    out_vmf = tmp_path / "emp_io_ids_decompiled.vmf"
    decompile_bsp_to_vmf(bsp_path, out_vmf)
    vmf_text = out_vmf.read_text(encoding="utf-8")

    # Source 2007 / SDK 2013 / Empires (BSP v<=20) MUST emit comma-separated outputs, never ESC (\x1b)
    assert "\x1b" not in vmf_text
    assert '"OnMapSpawn" "spawner_1,ForceSpawn,,0,-1"' in vmf_text
    assert '"OnStartTouch" "relay_main,Trigger,,0.5,-1"' in vmf_text

    vmf = parse_vmf_file(out_vmf)
    by_cls = {str(e["classname"]): e for e in vmf.entities}
    assert int(by_cls["emp_info_params"].id) == 888
    assert int(by_cls["logic_auto"].id) == 999
    all_ids = [int(vmf.spawn.id)]
    for s in vmf.brushes:
        all_ids.append(int(s.id))
        all_ids.extend(int(sd.id) for sd in s.sides)
    for e in vmf.entities:
        all_ids.append(int(e.id))
        for s in e.solids:
            all_ids.append(int(s.id))
            all_ids.extend(int(sd.id) for sd in s.sides)
    assert len(all_ids) == len(set(all_ids)), "Decompiled VMF must have strictly unique Hammer IDs"


def test_decompile_skips_viscluster_pruned_brushes_hollow_occluders_and_fixes_wvt_patch(tmp_path: Path) -> None:
    bsp_path = _build_synthetic_bsp(tmp_path / "emp_viscluster_wvt.bsp")
    bsp = BSP(bsp_path)

    # Inject: (1) unassigned func_viscluster TOOLS/TOOLSTRIGGER brush covering the whole map,
    # (2) unassigned CSG-pruned local-space metal brush at (0,0,0),
    # (3) a world brush carrying VBSP's *_wvt_patch material,
    # (4) a hollow func_occluder whose occludernumber has no LUMP_OCCLUSION geometry.
    ti_trig = _make_texinfo("TOOLS/TOOLSTRIGGER", flags=SurfFlags.TRIGGER | SurfFlags.NOLIGHT)
    ti_metal = _make_texinfo("METAL/CITADEL_METALWALL074A")
    ti_wvt = _make_texinfo("maps/emp_viscluster_wvt/kutm/world/kutm_blend_snowsnow01a_wvt_patch")

    viscluster_brush = _box_brush((-4096, -4096, 128), (4096, 4096, 2048), ti_trig, contents=BSPContents.SOLID)
    pruned_ghost_brush = _box_brush((-16, -16, -16), (16, 16, 16), ti_metal, contents=BSPContents.SOLID)
    wvt_world_brush = _box_brush((-256, -256, -128), (256, 256, -64), ti_wvt, contents=BSPContents.SOLID)

    bsp.brushes.extend([viscluster_brush, pruned_ghost_brush, wvt_world_brush])
    # Only wvt_world_brush belongs to Model 0's visleaf; viscluster & pruned_ghost are unassigned (real VBSP behavior).
    ws_bm = bsp.bmodels[bsp.ents.spawn]
    leaf_target = ws_bm.node
    while isinstance(leaf_target, VisTree):
        leaf_target = leaf_target.child_pos
    assert isinstance(leaf_target, VisLeaf)
    leaf_target.brushes.append(wvt_world_brush)

    # Hollow func_occluder referencing non-existent occludernumber=99
    bsp.ents.create_ent(classname="func_occluder", occludernumber="99", StartActive="1")

    # Add a VBSP-generated *_wvt_patch.vmt + genuine custom VMT to the BSP pakfile
    pak_buf = io.BytesIO()
    with zipfile.ZipFile(pak_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(
            "materials/maps/emp_viscluster_wvt/kutm/world/kutm_blend_snowsnow01a_wvt_patch.vmt",
            '"LightmappedGeneric" { "$basetexture" "kutm/world/snow" }',
        )
        zf.writestr("materials/kutm/custom_wall.vmt", '"LightmappedGeneric" { "$basetexture" "kutm/custom_wall" }')
    bsp.lumps[BSP_LUMPS.PAKFILE] = Lump(BSP_LUMPS.PAKFILE, version=0, data=pak_buf.getvalue())
    bsp.save()

    out_vmf = tmp_path / "emp_viscluster_wvt_decompiled.vmf"
    res = decompile_bsp_to_vmf(bsp_path, out_vmf)
    vmf = parse_vmf_file(out_vmf)

    # 1) No TOOLS/TOOLSTRIGGER and no pruned ghost brush in worldspawn or func_detail!
    world_mats = {sd.mat.upper() for s in vmf.brushes for sd in s.sides}
    detail_mats = {
        sd.mat.upper()
        for e in vmf.entities
        if str(e["classname"]).lower() == "func_detail"
        for s in e.solids
        for sd in s.sides
    }
    assert "TOOLS/TOOLSTRIGGER" not in world_mats
    assert "TOOLS/TOOLSTRIGGER" not in detail_mats
    assert "METAL/CITADEL_METALWALL074A" not in world_mats

    # 2) *_wvt_patch material was restored cleanly back to the original WorldVertexTransition material!
    assert "KUTM/WORLD/KUTM_BLEND_SNOWSNOW01A" in world_mats
    assert not any("_WVT_PATCH" in m for m in world_mats)

    # 3) Hollow func_occluder (occludernumber=99) was NOT emitted with 0 solids; valid occluder survived.
    occs = [e for e in vmf.entities if str(e["classname"]).lower() == "func_occluder"]
    assert len(occs) == 1 and len(occs[0].solids) == 1

    # 4) Default pakfile extraction extracted custom_wall.vmt while skipping *_wvt_patch.vmt!
    assert res.extracted_assets_dir is not None
    assert (res.extracted_assets_dir / "materials" / "kutm" / "custom_wall.vmt").is_file()
    assert not list(res.extracted_assets_dir.rglob("*_wvt_patch.vmt"))

    # 5) Disabling include_areaportals_and_occluders omits both cleanly without leaving hollow entities!
    out_no_ap = tmp_path / "no_ap_decompiled.vmf"
    decompile_bsp_to_vmf(
        bsp_path,
        out_no_ap,
        options=BspDecompileOptions(include_areaportals_and_occluders=False, extract_pakfile_assets=False),
    )
    vmf_no_ap = parse_vmf_file(out_no_ap)
    assert not any(
        str(e["classname"]).lower() in ("func_areaportal", "func_areaportalwindow", "func_occluder")
        for e in vmf_no_ap.entities
    )


def test_bsp_decompile_keeps_empires_restrict_volumes_nodraw_and_normalizes_legacy_tools(tmp_path: Path) -> None:
    """Empires restrict/cap volumes and trigger_proximity must never become visible TOOLS/TOOLSTRIGGER walls."""
    bsp_path = _build_synthetic_bsp(tmp_path / "emp_restrict_nodraw.bsp")
    bsp = BSP(bsp_path)

    ti_common_nodraw = _make_texinfo("COMMON/TOOLS/TOOLSNODRAW", flags=SurfFlags.NODRAW | SurfFlags.NOLIGHT)
    ti_common_invis = _make_texinfo("COMMON/TOOLS/TOOLSINVISIBLE", flags=SurfFlags.TRANSLUCENT | SurfFlags.NODRAW)
    ti_nodraw = _make_texinfo("TOOLS/TOOLSNODRAW", flags=SurfFlags.NODRAW | SurfFlags.NOLIGHT)

    for idx, (cls_name, ti) in enumerate(
        [
            ("emp_comm_restrict", ti_nodraw),
            ("emp_eng_restrict", ti_common_nodraw),
            ("emp_cap_point", ti_common_invis),
            ("trigger_proximity", ti_common_nodraw),
        ],
        start=1,
    ):
        br = _box_brush((-128, -128, 0), (128, 128, 128), ti, contents=BSPContents.SOLID)
        bsp.brushes.append(br)
        ent = bsp.ents.create_ent(classname=cls_name, origin=f"{idx * 512} 0 0")
        leaf = VisLeaf(
            BSPContents.EMPTY, -1, 0, VisLeafFlags.NONE,
            Vec(-128, -128, 0), Vec(128, 128, 128), [], [br], -1,
        )
        empty_leaf = VisLeaf(
            BSPContents.SOLID, -1, 0, VisLeafFlags.NONE,
            Vec(-128, -128, 0), Vec(128, 128, 128), [], [], -1,
        )
        node = VisTree(
            Plane(Vec(0, 0, 1), 0.0),
            Vec(-128, -128, 0),
            Vec(128, 128, 128),
            [],
            0,
            empty_leaf,
            leaf,
        )
        bsp.nodes.append(node)
        bsp.bmodels[ent] = BModel(
            mins=Vec(-128, -128, 0),
            maxes=Vec(128, 128, 128),
            origin=Vec(0, 0, 0),
            node=node,
            faces=[],
        )
    bsp.save()

    out_vmf = tmp_path / "emp_restrict_nodraw_decompiled.vmf"
    decompile_bsp_to_vmf(bsp_path, out_vmf, options=BspDecompileOptions(extract_pakfile_assets=False))
    vmf = parse_vmf_file(out_vmf)

    by_cls = {str(e["classname"]).lower(): e for e in vmf.entities if e.solids}
    for cls_name, expected_mat in (
        ("emp_comm_restrict", "TOOLS/TOOLSNODRAW"),
        ("emp_eng_restrict", "TOOLS/TOOLSNODRAW"),
        ("emp_cap_point", "TOOLS/TOOLSINVISIBLE"),
        ("trigger_proximity", "TOOLS/TOOLSNODRAW"),
    ):
        ent = by_cls[cls_name]
        mats = {sd.mat.upper() for s in ent.solids for sd in s.sides}
        assert mats == {expected_mat}, f"{cls_name} got {mats} instead of {expected_mat}"
        assert "TOOLS/TOOLSTRIGGER" not in mats

