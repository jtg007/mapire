"""End-to-end tests for Etappe 1: Core `.mprefab` contract, symmetry, build rules, bundle reader, VMF/Overlay export, isolated staging, BSP pakfile & telemetry."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from core import (
    AddMprefabInstance,
    Base,
    Faction,
    HeightField,
    MprefabDefinition,
    MprefabInstance,
    MprefabVisBlocker,
    MprefabZone,
    Point2D,
    ProjectState,
    RegisterMprefabDefinition,
    RemoveMprefabInstance,
    SymmetryMode,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    UpdateMprefabInstance,
    VmfMprefabInstance,
    deserialize_project,
    extract_vmf_mprefabs,
    inscribed_world_vis_aabb,
    remove_vmf_mprefab,
    serialize_project,
    transform_mprefab_zone_to_world,
    upsert_vmf_mprefab,
)
from core.empires_build_catalog import BuildRuleProfile, BuildingKind
from core.empires_build_rules import EmpiresBuildContext, evaluate_placement_grid, evaluate_placement_point
from core.scene.overlay import VmfOverlayDocument
from core.scene.vmf_structures import VmfPrefabInstance, extract_vmf_instances, upsert_vmf_instance
from core.symmetry import SymmetryFixOptions, SymmetryStrategy, fix_symmetry, measure_symmetry
from source.compiler.pakfile import (
    BSP_IDENT,
    HEADER_LUMPS,
    HEADER_SIZE,
    LUMP_ENTITIES,
    LUMP_PAKFILE,
    PakRequest,
    pack_custom_assets,
)
from source.compiler.telemetry import (
    analyze_bsp_mprefab_pak_telemetry,
    build_compile_performance_report,
    format_compile_performance_headline,
    format_compile_performance_report,
)
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, build_empires_starter_document
from source.export import plan_preview_vis_optimization
from source.export_and_compile_service import ExportAndCompileService, StarterCompilePrepRequest
from source.mprefab_bundle import (
    VISGROUP_MAPIRE_MPREFAB_VIS,
    MprefabBundleError,
    build_forge_cli_command,
    decode_mprefab_vtf,
    find_asset_forge_dist_dir,
    list_mprefab_game_files,
    load_mprefab_bundle,
    load_mprefab_parsed_model,
    stage_isolated_compile_game_dir,
)
from source.vmf.writer import VMFWriter
from source.vmf_scene.exporter import export_vmf_with_overlay
from source.vtf_read import FORMAT_BGR888, FORMAT_BGRA8888, FORMAT_DXT1, FORMAT_DXT5, read_vtf_mip
from tools import compile_blender_prefab
from ui.project_controller import ProjectController
from ui.tools import Selection

FORGE_DIST_DIR = find_asset_forge_dist_dir()


def _flat_state(
    *,
    defs: tuple[MprefabDefinition, ...] = (),
    insts: tuple[MprefabInstance, ...] = (),
) -> tuple[ProjectState, TerrainResult]:
    grid = np.full((33, 33), 64.0, dtype=np.float32)
    hf = HeightField(grid, world_width_hu=8192.0, world_height_hu=8192.0)
    terrain = TerrainResult(
        heightfield=hf,
        style=TerrainStyle.HIGHLANDS,
        metadata=TerrainMetadata(min_height_hu=64.0, max_height_hu=64.0),
    )
    state = ProjectState(
        map_name="emp_mprefab_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=42,
        be_base=Base(Faction.BE, -2400.0, 0.0, 64.0),
        nf_base=Base(Faction.NF, 2400.0, 0.0, 64.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.HIGHLANDS),
        terrain_result=terrain,
        mprefab_definitions=defs,
        mprefab_instances=insts,
    )
    return state, terrain


def _make_synthetic_vtf(fmt: int, width: int = 8, height: int = 8) -> bytes:
    """Create a minimal valid VTF v7.2 binary with 1 mip for BGR888 / BGRA8888 / DXT1 / DXT5."""
    header = bytearray(80)
    header[0:4] = b"VTF\0"
    struct.pack_into("<3I", header, 4, 7, 2, 80)
    struct.pack_into("<2HIH", header, 16, width, height, 0, 1)
    struct.pack_into("<i", header, 52, fmt)
    header[56] = 1  # mip_count
    struct.pack_into("<i", header, 57, -1)  # low_format = NONE
    header[61] = 0
    header[62] = 0
    struct.pack_into("<H", header, 63, 1)  # depth
    if fmt == FORMAT_BGR888:
        payload = bytes([40, 120, 220] * (width * height))
    elif fmt == FORMAT_BGRA8888:
        payload = bytes([10, 90, 200, 180] * (width * height))
    elif fmt == FORMAT_DXT1:
        payload = b"\x00\xf8\x1f\x00\x00\x00\x00\x00" * ((width // 4) * (height // 4))
    elif fmt == FORMAT_DXT5:
        payload = (b"\xff\x80\x00\x00\x00\x00\x00\x00" + b"\x00\xf8\x1f\x00\x00\x00\x00\x00") * (
            (width // 4) * (height // 4)
        )
    else:
        raise ValueError(fmt)
    return bytes(header) + payload


def _make_synthetic_mprefab(
    tmp_path: Path,
    asset_id: str = "demo_bunker_01",
    *,
    kind: str = "prefab",
    as_dir: bool = False,
) -> Path:
    model_rel = f"models/mapire_custom/{asset_id}/{asset_id}.mdl"
    vmt_rel = f"materials/models/mapire_custom/{asset_id}/{asset_id}.vmt"
    vtf_rel = f"materials/models/mapire_custom/{asset_id}/{asset_id}.vtf"
    nrm_rel = f"materials/models/mapire_custom/{asset_id}/{asset_id}_normal.vtf"
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "kind": kind,
        "scale": {"mode": "metric", "hu_per_blender_unit": 39.3700787},
        "bounds_hu": {"min": [-128.0, -64.0, -16.0], "max": [128.0, 64.0, 192.0], "size": [256.0, 128.0, 208.0]},
        "ground_origin_hu": [0.0, 0.0, 0.0],
        "model_path": model_rel,
        "surfaceprop": "concrete",
        "geometry": {"triangle_count": 64, "lod0_vertices": 128, "material_count": 1, "mdl_version": 48, "mdl_checksum": 777},
        "collision": {"mode": "concave", "solid_count": 3, "auto_generated": False, "phy_concave_flag": True, "surfaceprop": "concrete"},
        "materials": [vmt_rel],
        "pak_files": sorted([model_rel, vmt_rel, vtf_rel, nrm_rel]),
        "vis_blockers": [
            {
                "name": "vis_core",
                "material": "tools/toolsnodraw",
                "min_hu": [-120.0, -40.0, 0.0],
                "max_hu": [120.0, 40.0, 176.0],
                "size_hu": [240.0, 80.0, 176.0],
            }
        ],
        "zones": [
            {
                "name": "comm_restrict_core",
                "zone_type": "comm_restrict",
                "min_hu": [-128.0, -64.0, 0.0],
                "max_hu": [128.0, 64.0, 192.0],
                "size_hu": [256.0, 128.0, 192.0],
                "vertices_hu": [],
            },
            {
                "name": "player_clip_ledge",
                "zone_type": "player_clip",
                "min_hu": [-96.0, -48.0, 160.0],
                "max_hu": [96.0, 48.0, 192.0],
                "size_hu": [192.0, 96.0, 32.0],
                "vertices_hu": [],
            },
        ],
        "preview": "preview.png",
    }
    files: dict[str, bytes] = {
        "manifest.json": json.dumps(manifest, indent=2).encode("utf-8"),
        "preview.png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 24,
        f"game/{model_rel}": b"IDST" + b"\x00" * 240,
        f"game/{vmt_rel}": f'"VertexLitGeneric"\n{{\n\t"$basetexture" "models/mapire_custom/{asset_id}/{asset_id}"\n}}\n'.encode("utf-8"),
        f"game/{vtf_rel}": _make_synthetic_vtf(FORMAT_DXT5),
        f"game/{nrm_rel}": _make_synthetic_vtf(FORMAT_BGRA8888),
    }
    if as_dir:
        out = tmp_path / asset_id
        for rel, data in files.items():
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return out
    out = tmp_path / f"{asset_id}.mprefab"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in files.items():
            zf.writestr(rel, data)
    return out


def _make_minimal_bsp(path: Path, *, entities_text: str = '{\n"classname" "worldspawn"\n}\n') -> Path:
    ent_bytes = entities_text.encode("latin-1") + b"\x00"
    lumps = [(0, 0, 0, 0)] * HEADER_LUMPS
    lumps[LUMP_ENTITIES] = (HEADER_SIZE, len(ent_bytes), 0, 0)
    header = bytearray(HEADER_SIZE)
    header[0:4] = BSP_IDENT
    struct.pack_into("<i", header, 4, 20)
    for idx, (off, length, ver, fourcc) in enumerate(lumps):
        struct.pack_into("<iiii", header, 8 + idx * 16, off, length, ver, fourcc)
    path.write_bytes(bytes(header) + ent_bytes)
    return path


def _make_fake_game_dir(root: Path) -> Path:
    game_dir = root / "empires"
    game_dir.mkdir(parents=True, exist_ok=True)
    (game_dir / "gameinfo.txt").write_text(
        '"GameInfo"\n{\n\tFileSystem\n\t{\n\t\tSearchPaths\n\t\t{\n'
        '\t\t\tgame+mod\t|gameinfo_path|.\n'
        '\t\t\tgame\t|all_source_engine_paths|hl2\n'
        "\t\t}\n\t}\n}\n",
        encoding="utf-8",
    )
    return game_dir


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


# ------------------------------------------------------------------ 1. Real Reference Bundles from mapire-asset-forge/dist


@pytest.mark.skipif(FORGE_DIST_DIR is None, reason="sibling ../mapire-asset-forge/dist not present")
@pytest.mark.parametrize(
    "filename,expected_kind,min_solids",
    [
        ("nf_crate_large_01.mprefab", "prop", 1),
        ("be_crate_large_01.mprefab", "prop", 1),
        ("nf_wall_large_01.mprefab", "prefab", 7),
        ("arch_bunker_demo.mprefab", "prefab", 3),
        ("coast_house_01.mprefab", "prefab", 1),
    ],
)
def test_load_real_reference_mprefab_bundles_mdl_and_vtf(
    filename: str, expected_kind: str, min_solids: int, tmp_path: Path
) -> None:
    assert FORGE_DIST_DIR is not None
    bundle_path = FORGE_DIST_DIR / filename
    if not bundle_path.is_file():
        pytest.skip(f"reference bundle {filename} not present")

    loaded = load_mprefab_bundle(bundle_path)
    defn = loaded.definition
    assert defn.kind == expected_kind
    assert defn.collision_solid_count >= min_solids
    assert loaded.preview_png_bytes is not None and loaded.preview_png_bytes.startswith(b"\x89PNG")
    assert all(p == p.lower() and "\\" not in p for p in defn.pak_files)

    # Decode EVERY VTF inside the real bundle (DXT1, BGR888 fmt 3, BGRA8888 fmt 12)
    game_files = list_mprefab_game_files(bundle_path)
    vtf_paths = [rel for rel in game_files if rel.endswith(".vtf")]
    assert vtf_paths
    for vtf_rel in vtf_paths:
        hdr, rgba = decode_mprefab_vtf(bundle_path, vtf_rel, max_size=512)
        assert hdr.image_format in (FORMAT_DXT1, FORMAT_DXT5, FORMAT_BGR888, FORMAT_BGRA8888)
        assert rgba.ndim == 3 and rgba.shape[2] == 4 and rgba.dtype == np.uint8

    # Parse compiled .mdl/.vvd/.dx90.vtx + textures via source/mdl_read.py
    parsed = load_mprefab_parsed_model(bundle_path)
    assert parsed is not None
    assert len(parsed.submeshes) >= 1
    assert all(sm.material.rgba is not None for sm in parsed.submeshes)

    # Also verify unpacked directory loading produces identical definition (ignoring bundle_path)
    unpacked = tmp_path / defn.asset_id
    with zipfile.ZipFile(bundle_path, "r") as zf:
        zf.extractall(unpacked)
    loaded_dir = load_mprefab_bundle(unpacked)
    assert not loaded_dir.is_archive
    assert loaded_dir.definition.asset_id == defn.asset_id
    assert loaded_dir.definition.pak_files == defn.pak_files
    assert loaded_dir.definition.vis_blockers == defn.vis_blockers
    assert loaded_dir.definition.zones == defn.zones


def test_vtf_decoding_supports_dxt1_dxt5_bgr888_and_bgra8888(tmp_path: Path) -> None:
    for fmt in (FORMAT_DXT1, FORMAT_DXT5, FORMAT_BGR888, FORMAT_BGRA8888):
        raw = _make_synthetic_vtf(fmt, 8, 8)
        rgba = read_vtf_mip(raw)
        assert rgba.shape == (8, 8, 4)
        assert rgba.dtype == np.uint8
        if fmt == FORMAT_BGR888:
            assert tuple(int(c) for c in rgba[0, 0]) == (220, 120, 40, 255)
        elif fmt == FORMAT_BGRA8888:
            assert tuple(int(c) for c in rgba[0, 0]) == (200, 90, 10, 180)


# ------------------------------------------------------------------ 2. inscribed_world_vis_aabb Exact Geometry


def test_inscribed_world_vis_aabb_inward_snap_and_containment() -> None:
    # nf_wall_large_01 VIS core: [-120, -32, -32] .. [120, 32, 192]
    local_min = (-120.0, -32.0, -32.0)
    local_max = (120.0, 32.0, 192.0)
    origin = (1024.0, -512.0, 64.0)

    for yaw in (0.0, 90.0, 180.0, 270.0, 45.0, 27.5, 135.0):
        box = inscribed_world_vis_aabb(local_min, local_max, origin, yaw, grid_hu=16.0)
        assert box is not None, f"expected non-None VIS AABB at yaw={yaw}"
        # All 6 faces exact 16 HU multiples
        for coord in (*box.min_hu, *box.max_hu):
            assert abs(coord / 16.0 - round(coord / 16.0)) < 1e-6
        # All 8 corners strictly inside rotated local box
        rad = math.radians(yaw)
        cos_t, sin_t = math.cos(rad), math.sin(rad)
        for wx, wy, wz in box.corners():
            dx, dy = wx - origin[0], wy - origin[1]
            lx = dx * cos_t + dy * sin_t
            ly = -dx * sin_t + dy * cos_t
            lz = wz - origin[2]
            assert local_min[0] - 1e-3 <= lx <= local_max[0] + 1e-3
            assert local_min[1] - 1e-3 <= ly <= local_max[1] + 1e-3
            assert local_min[2] - 1e-3 <= lz <= local_max[2] + 1e-3

    # Thin wall that collapses < 16 HU after inward snapping returns None instead of protruding
    thin = inscribed_world_vis_aabb((-10.0, -5.0, 0.0), (10.0, 5.0, 64.0), (3.0, 3.0, 0.0), 45.0, grid_hu=16.0)
    assert thin is None


# ------------------------------------------------------------------ 3. Serialization Legacy Parity, Commands & Sidecar Coexistence


def test_project_serialization_legacy_parity_and_undo_commands(tmp_path: Path) -> None:
    base_state, terrain = _flat_state()
    raw_base = json.loads(serialize_project(base_state))
    assert "mprefab_definitions" not in raw_base
    assert "mprefab_instances" not in raw_base

    bundle = _make_synthetic_mprefab(tmp_path, "demo_bunker_01")
    loaded = load_mprefab_bundle(bundle)
    ctrl = ProjectController(base_state)
    ctrl.register_mprefab_definition(loaded.definition)
    placed = ctrl.add_mprefab_instance("demo_bunker_01", 512.0, -256.0, yaw_degrees=30.0, z_offset_hu=8.0)

    # Terrain must NEVER be invalidated by mprefab operations
    assert ctrl.state.terrain_result is terrain
    assert len(ctrl.state.mprefab_definitions) == 1
    assert len(ctrl.state.mprefab_instances) == 1

    # Roundtrip JSON serialization
    text = serialize_project(ctrl.state)
    restored = deserialize_project(text)
    assert restored.mprefab_definitions == ctrl.state.mprefab_definitions
    assert restored.mprefab_instances == ctrl.state.mprefab_instances

    # Undo/Redo preserves terrain
    ctrl.undo()
    assert len(ctrl.state.mprefab_instances) == 0
    assert ctrl.state.terrain_result is terrain
    ctrl.redo()
    assert len(ctrl.state.mprefab_instances) == 1
    assert ctrl.state.mprefab_instances[0].instance_id == placed.instance_id


def test_vmf_sidecar_prefab_instances_preserves_func_instance_and_foreign_dicts(tmp_path: Path) -> None:
    bundle = _make_synthetic_mprefab(tmp_path, "demo_bunker_01")
    loaded = load_mprefab_bundle(bundle)

    foreign = {"kind": "future_plugin_item", "id": "ext_99", "payload": {"k": 1}}
    ov = VmfOverlayDocument(
        source_vmf="test.vmf",
        source_vmf_sha256="abc",
        prefab_instances=(foreign,),
    )
    f_inst = VmfPrefabInstance(instance_id="inst_001", file="instances/tower.vmf", origin=(128.0, 256.0, 0.0))
    ov = upsert_vmf_instance(ov, f_inst)
    m_inst = VmfMprefabInstance.from_definition("mprefab_001", loaded.definition, (512.0, -128.0, 64.0), yaw_degrees=90.0)
    ov = upsert_vmf_mprefab(ov, m_inst)

    # Roundtrip sidecar dict
    rt = VmfOverlayDocument.from_dict(ov.to_dict())
    assert len(rt.prefab_instances) == 3
    assert extract_vmf_instances(rt) == (f_inst,)
    assert extract_vmf_mprefabs(rt) == (m_inst,)
    assert foreign in rt.prefab_instances

    # Removing mprefab keeps func_instance and foreign dict untouched
    ov2 = remove_vmf_mprefab(rt, "mprefab_001")
    assert extract_vmf_mprefabs(ov2) == ()
    assert extract_vmf_instances(ov2) == (f_inst,)
    assert foreign in ov2.prefab_instances


# ------------------------------------------------------------------ 4. Symmetry (Fix Sym, Live Mirror & BE<->NF Counterpart)


def test_mprefab_symmetry_fix_and_be_nf_counterpart_swap(tmp_path: Path) -> None:
    nf_bundle = _make_synthetic_mprefab(tmp_path, "nf_crate_large_01", kind="prop")
    be_bundle = _make_synthetic_mprefab(tmp_path, "be_crate_large_01", kind="prop")
    nf_def = load_mprefab_bundle(nf_bundle).definition
    be_def = load_mprefab_bundle(be_bundle).definition

    # Single NF crate on NF side -> Fix Sym (POINT_180) creates BE crate on BE side with rotated yaw and terrain intact
    inst = MprefabInstance("mprefab-1", "nf_crate_large_01", 1024.0, 512.0, yaw_degrees=35.0, z_offset_hu=4.0)
    state, terrain = _flat_state(defs=(be_def, nf_def), insts=(inst,))
    before = measure_symmetry(state, SymmetryMode.POINT_180)
    assert not before.is_symmetric
    assert before.unmatched_mprefabs == 1

    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180, strategy=SymmetryStrategy.BALANCE_BOTH))
    assert res.changed
    assert not res.terrain_invalidated
    assert res.state.terrain_result is terrain
    assert res.after.is_symmetric
    assert len(res.state.mprefab_instances) == 2
    by_asset = {m.asset_id: m for m in res.state.mprefab_instances}
    assert set(by_asset) == {"nf_crate_large_01", "be_crate_large_01"}
    assert math.isclose(by_asset["be_crate_large_01"].x, -1024.0, abs_tol=1e-2)
    assert math.isclose(by_asset["be_crate_large_01"].y, -512.0, abs_tol=1e-2)
    assert math.isclose(by_asset["be_crate_large_01"].yaw_degrees, 215.0, abs_tol=1e-2)

    # Also test QUAD_XY and ProjectController.mirror_selections()
    state_q, _ = _flat_state(defs=(be_def, nf_def), insts=(inst,))
    res_q = fix_symmetry(state_q, SymmetryFixOptions(mode=SymmetryMode.QUAD_XY, strategy=SymmetryStrategy.BALANCE_BOTH))
    assert res_q.after.is_symmetric
    assert not res_q.terrain_invalidated
    assert len(res_q.state.mprefab_instances) == 4
    assert sum(1 for m in res_q.state.mprefab_instances if m.asset_id == "nf_crate_large_01") == 2
    assert sum(1 for m in res_q.state.mprefab_instances if m.asset_id == "be_crate_large_01") == 2

    ctrl = ProjectController(state)
    mres = ctrl.mirror_selections([Selection.mprefab("mprefab-1")], symmetry_mode=SymmetryMode.MIRROR_X)
    assert mres.created == 1
    assert {m.asset_id for m in ctrl.state.mprefab_instances} == {"nf_crate_large_01", "be_crate_large_01"}
    partner = next(m for m in ctrl.state.mprefab_instances if m.asset_id == "be_crate_large_01")
    assert math.isclose(partner.x, -1024.0, abs_tol=1e-2)
    assert math.isclose(partner.y, 512.0, abs_tol=1e-2)
    assert math.isclose(partner.yaw_degrees, 145.0, abs_tol=1e-2)


# ------------------------------------------------------------------ 5. AP 12 Build-Rules Obstacle Integration


def test_empires_build_rules_recognize_mprefab_solids_and_comm_restrict(tmp_path: Path) -> None:
    bundle = _make_synthetic_mprefab(tmp_path, "demo_bunker_01")
    defn = load_mprefab_bundle(bundle).definition
    inst = MprefabInstance("mprefab-1", "demo_bunker_01", 0.0, 0.0, yaw_degrees=0.0)
    state, terrain = _flat_state(defs=(defn,), insts=(inst,))

    ctx = EmpiresBuildContext(state, terrain.heightfield)
    ev_blocked = evaluate_placement_point(ctx, Faction.BE, BuildingKind.MG_TURRET, 0.0, 0.0, profile=BuildRuleProfile.EMPIRES_INGAME)
    assert not ev_blocked.fits

    ev_clear = evaluate_placement_point(ctx, Faction.BE, BuildingKind.MG_TURRET, 640.0, 640.0, profile=BuildRuleProfile.EMPIRES_INGAME)
    assert ev_clear.fits

    # Vectorized grid parity
    grid_res = evaluate_placement_grid(ctx, Faction.BE, BuildingKind.MG_TURRET, profile=BuildRuleProfile.EMPIRES_INGAME)
    ci = int(np.argmin(np.abs(grid_res.xs - 0.0)))
    ri = int(np.argmin(np.abs(grid_res.ys - 0.0)))
    assert not bool(grid_res.fits_mask[ri, ci])


# ------------------------------------------------------------------ 6. Procedural & VMF-Overlay Export + Preview VIS Parity


def test_procedural_and_vmf_overlay_export_emit_prop_vis_and_zones(tmp_path: Path) -> None:
    bundle = _make_synthetic_mprefab(tmp_path, "demo_bunker_01")
    defn = load_mprefab_bundle(bundle).definition
    inst = MprefabInstance("mprefab-1", "demo_bunker_01", 0.0, 0.0, yaw_degrees=0.0)
    state, terrain = _flat_state(defs=(defn,), insts=(inst,))

    # Preview VIS plan includes the inscribed mprefab VIS blocker
    vis_plan = plan_preview_vis_optimization(state, terrain)
    assert any(
        abs(b.min_x_hu - (-112.0)) < 1e-3 and abs(b.max_x_hu - 112.0) < 1e-3
        for b in vis_plan.blockers
    )

    # Procedural starter VMF export emits prop_static, mapire_mprefab_vis nodraw solid, and Empires zones
    starter = build_empires_starter_document(state, terrain, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert starter.success and starter.document is not None
    doc = starter.document
    vmf_text = VMFWriter().to_text(doc)
    assert defn.model_path in vmf_text
    assert VISGROUP_MAPIRE_MPREFAB_VIS in vmf_text
    assert "emp_comm_restrict" in vmf_text
    assert "tools/toolsplayerclip" in vmf_text

    # VMF-overlay export under c_numeric_locale preserves func_instance + emits mprefab prop/VIS/zones
    base_vmf = tmp_path / "base.vmf"
    base_vmf.write_text(
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n}\n',
        encoding="utf-8",
    )
    ov = VmfOverlayDocument(source_vmf=str(base_vmf), source_vmf_sha256="abc")
    ov = upsert_vmf_instance(ov, VmfPrefabInstance("inst_001", "sub/a.vmf", (256.0, 0.0, 0.0)))
    ov = upsert_vmf_mprefab(ov, VmfMprefabInstance.from_definition("mprefab_001", defn, (0.0, 0.0, 64.0), yaw_degrees=0.0))

    out_vmf = tmp_path / "base_mapire.vmf"
    report = export_vmf_with_overlay(base_vmf, ov, output_vmf_path=out_vmf)
    assert report.instances_added_count == 1
    assert report.mprefabs_added_count == 1
    assert VISGROUP_MAPIRE_MPREFAB_VIS in report.visgroups_written
    exported_text = out_vmf.read_text(encoding="utf-8")
    assert '"classname" "func_instance"' in exported_text
    assert defn.model_path in exported_text
    assert '"classname" "emp_comm_restrict"' in exported_text
    assert "tools/toolsnodraw" in exported_text


# ------------------------------------------------------------------ 7. Isolated Temp Compile Staging (0 Writes to game_dir) + BSP Pakfile + Telemetry


def test_isolated_staging_zero_game_dir_writes_pakfile_and_telemetry(tmp_path: Path) -> None:
    game_dir = _make_fake_game_dir(tmp_path / "steam")
    before_snap = _snapshot_tree(game_dir)

    bundle_path = (
        FORGE_DIST_DIR / "nf_wall_large_01.mprefab"
        if (FORGE_DIST_DIR is not None and (FORGE_DIST_DIR / "nf_wall_large_01.mprefab").is_file())
        else _make_synthetic_mprefab(tmp_path, "nf_wall_large_01")
    )
    loaded = load_mprefab_bundle(bundle_path)

    # 1) Direct isolated staging test (also verify Wine path rewriting)
    stage = stage_isolated_compile_game_dir(
        real_game_dir=game_dir,
        staging_game_dir=tmp_path / "stage_temp" / "_mprefab_game",
        bundle_paths=(bundle_path,),
        uses_wine=True,
    )
    assert stage.gameinfo_path.is_file()
    gi_text = stage.gameinfo_path.read_text(encoding="utf-8")
    assert "|gameinfo_path|." in gi_text
    assert "Z:\\" in gi_text or "\\" in gi_text
    assert set(loaded.definition.pak_files).issubset(set(stage.staged_files))
    # STRICT ZERO WRITES TO REAL EMPIRES game_dir
    assert _snapshot_tree(game_dir) == before_snap

    # 2) ExportAndCompileService.prepare_starter_compile uses isolated staging & never writes to game_dir
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for exe in ("vbsp.exe", "vvis.exe", "vrad.exe"):
        (fake_bin / exe).write_bytes(b"MZ")
    inst = MprefabInstance("mprefab-1", loaded.asset_id, 0.0, 0.0, yaw_degrees=0.0)
    state, terrain = _flat_state(defs=(loaded.definition,), insts=(inst,))
    svc = ExportAndCompileService()
    prep = svc.prepare_starter_compile(
        StarterCompilePrepRequest(
            state=state,
            terrain=terrain,
            compiler_executable=fake_bin / "vbsp.exe",
            game_dir=game_dir,
            staging_base_dir=tmp_path / "compile_stage",
            configured_launcher=(),
            host_platform="Windows",
        )
    )
    assert prep.success and prep.job is not None
    assert prep.job.vbsp_request.game_path != game_dir
    assert prep.job.lighting_request is not None and prep.job.lighting_request.game_path == prep.job.vbsp_request.game_path
    assert prep.job.pak_request is not None and prep.job.pak_request.mprefab_bundles == (bundle_path.resolve(),)
    assert _snapshot_tree(game_dir) == before_snap

    # 3) BSP pakfile embedding (deduplicated, ZIP_STORED, lowercase POSIX) & telemetry reporting
    bsp_path = _make_minimal_bsp(tmp_path / "test_map.bsp")
    pak_res = pack_custom_assets(
        PakRequest(
            bsp_path=bsp_path,
            game_path=game_dir,
            search_roots=(stage.staging_game_dir,),
            mprefab_bundles=(bundle_path, bundle_path),  # duplicate bundle tests deduplication
        )
    )
    assert pak_res.success
    assert not pak_res.missing
    assert set(loaded.definition.pak_files).issubset(set(pak_res.packed))
    assert _snapshot_tree(game_dir) == before_snap

    # Verify telemetry reads embedded .mprefab assets and formats headline + report
    mp_tel = analyze_bsp_mprefab_pak_telemetry(bsp_path)
    assert mp_tel is not None
    assert mp_tel.asset_ids == (loaded.asset_id,)
    assert mp_tel.packed_files == len(loaded.definition.pak_files)
    assert mp_tel.packed_bytes > 0
    assert mp_tel.uncompressed_ok is True

    perf = build_compile_performance_report("100 portalclusters\nAverage clusters visible: 25.0 (25.0%)\n", bsp_path=bsp_path)
    assert perf.mprefab_pak is not None
    assert "Prefabs packed:" in format_compile_performance_headline(perf)
    assert loaded.asset_id in format_compile_performance_report(perf)
    assert "ZIP_STORED" in format_compile_performance_report(perf)


# ------------------------------------------------------------------ 8. Thin CLI Adapter (`tools/compile_blender_prefab.py`)


def test_compile_blender_prefab_cli_inspect_and_command_builder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle = _make_synthetic_mprefab(tmp_path, "cli_demo_01")
    rc = compile_blender_prefab.main(["inspect", str(bundle), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["asset_id"] == "cli_demo_01"

    fake_forge = tmp_path / "fake_forge"
    (fake_forge / "src" / "mapire_asset_forge").mkdir(parents=True)
    (fake_forge / "src" / "mapire_asset_forge" / "cli.py").write_text("", encoding="utf-8")
    blend = tmp_path / "bunker.blend"
    blend.write_bytes(b"BLENDER")
    out_mp = tmp_path / "out" / "cli_demo_01.mprefab"
    argv, env = build_forge_cli_command(
        blend, asset_id="cli_demo_01", output_path=out_mp, forge_root=fake_forge, scale="metric"
    )
    assert "build" in argv
    assert "--id" in argv and "cli_demo_01" in argv
    assert str((fake_forge / "src").resolve()) in env["PYTHONPATH"]
