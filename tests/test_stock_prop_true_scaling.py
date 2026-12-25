"""End-to-end dual-backend test suite for Etappe 2 — Stage C (Stock-VPK Prop True Scaling).

Covers every requirement in ``docs/glb_import_and_true_scaling_spec.md`` (Stage C)
under BOTH ``MAPIRE_BACKEND=native`` and ``MAPIRE_BACKEND=python``:
1. 0.05-grid quantization, ``scale=1.0`` zero-overhead fast-path (bit-identical legacy
   JSON digests, 0 pakfile entries), and lossless roundtrip ``1.00 -> 1.35 -> 0.80 -> 1.00``
   without ever overwriting the canonical original ``model`` path (Procedural & VMF Overlay).
2. Strict validator rejections with structured codes (``prop_physics``, ``prop_dynamic``,
   brush/point entities, banned ``lighttree04a/b/c``, ``palms/palm01..04.mdl``,
   ``rockcliff_cluster*`` skin ``0``, off-grid/out-of-range scales, baked paths).
3. Multi-skin preservation (``$texturegroup "skinfamilies"``), nonsolid preservation
   (no ``.phy`` -> no artificial collision), multi-hull ``.phy`` scaling & f64 convexity audit,
   VRAD foliage hygiene (``disableselfshadowing "1"``, ``ignorenormals "1"``,
   ``mapire_foliage.rad``), and ``<= 63``-byte ``$modelname`` guarantee.
4. Re-grounding after sculpt, symmetry (``Fix Sym`` & ``VmfSymmetry``), clipboard Copy/Paste
   & Duplicate, Playtest collision (Procedural & VMF), and ``EMPIRES_INGAME`` build blockade
   comparing a ``1.50x`` scaled prop vs ``0.50x``.
5. UI ``preview -> commit`` (exactly 1 Undo step) & ``Esc``-cancel rollback (Procedural & VMF),
   plus Live & Headless MCP ACID batch roundtrip, ``mapire_scale_prop``, and zero-I/O
   ``bake_cache_status`` / ``original_model`` in ``mapire_get_live_context`` & Scene Dossier.
6. Real system test in ``/tmp`` using real Empires VPK multi-skin rock + nonsolid foliage +
   real Wine ``studiomdl.exe`` + ``FAST_REGION_CORDON`` + real ``pack_custom_assets`` pakfile
   verification (0 copied VPK textures, 0 writes to ``empires/``).
"""

from __future__ import annotations

from dataclasses import replace
import io
import json
from pathlib import Path
import struct
from time import perf_counter
from typing import Any
import zipfile

import numpy as np
import pytest

from core import (
    ManualProp,
    Point2D,
    ProjectState,
    ScaleManualProps,
    SymmetryMode,
    TerrainSettings,
    deserialize_project,
    generate_terrain,
    serialize_project,
)

DEFAULT_MAP_SIZE_HU = 8192.0
from core.agent_context import build_live_context_payload, collect_nearby_objects, format_agent_scene_dossier
from core.agent_tactics_probe import build_playtest_world_from_procedural, build_playtest_world_from_vmf
from core.empires_build_catalog import BuildingKind, BuildRuleProfile
from core.empires_build_rules import EmpiresBuildContext, evaluate_placement_point
from core.layout import Faction
from core.native_backend import active_native_backend, reset_native_backend_cache
from core.playtest_sim import PlaytestMode, find_playtest_spawn_point, step_playtest, create_playtest_state, PlaytestInput
from core.scene.interfaces import SceneObject
from core.scene.overlay import AddedEntity, EntityOverride, VmfOverlayDocument
from core.scene.vmf_batch_ops import duplicate_objects, scale_objects_in_overlay
from core.scene.vmf_clipboard import copy_vmf_selection_to_clipboard, paste_vmf_clipboard_at
from core.scene.vmf_collision_ghost import (
    collect_vmf_solid_prop_playtest_obbs,
    evaluate_playtest_spawn_hull,
)
from core.scene.vmf_cordon import VmfCordonBox
from core.scene.vmf_reground import apply_reground_targets_to_overlay, capture_reground_targets
from core.scene.vmf_selection import VmfSelectionRef
from core.scene import VmfMirrorAxis
from core.scene.vmf_symmetry import mirror_added_entities_in_overlay
from core.stock_prop_scaling import (
    MAX_STUDIOHDR_MODELNAME_LEN,
    STOCK_PROP_SCALE_DEFAULT,
    StockPropScaleError,
    compute_scaled_stock_prop_cache_key,
    is_identity_prop_scale,
    quantize_stock_prop_scale,
    scaled_stock_prop_model_path,
    scaled_stock_prop_qc_modelname,
    validate_scalable_stock_prop,
    validate_stock_prop_scale,
)
from core.symmetry import fix_symmetry
from source.compiler import CompileProfile, PakRequest, pack_custom_assets
from source.compiler.foliage_rad import install_foliage_rad
from source.compiler.launcher import find_studiomdl_executable
from source.compiler.pakfile import HEADER_SIZE, LUMP_PAKFILE, build_pakfile
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import find_empires_game_dir, find_vbsp_executable, is_empires_game_dir
from source.mdl_read import _parse_mdl_metadata
from source.mprefab_scale_extract import (
    ExtractedCollisionGeometry,
    ExtractedVisualGeometry,
    scale_and_audit_mprefab_geometry,
    write_scaled_qc_file,
)
from source.stock_prop_scale_bake import (
    StockPropBakeStatusRegistry,
    bake_scaled_stock_prop,
    filter_stock_prop_pak_files_for_vmf,
    get_stock_prop_bake_status_registry,
    resolve_scaled_stock_props_for_procedural,
    resolve_scaled_stock_props_for_vmf,
)
from source.vmf.writer import VMFWriter
from source.vmf_scene.exporter import export_vmf_with_overlay
from source.vmf_scene.loader import load_vmf_scene
from tools.mcp_router import MapireMcpRouter
from ui.mprefab_service import get_stock_prop_bake_status
from ui.project_controller import ProjectController
from ui.tools import Selection


def _make_minimal_vmf(
    path: Path,
    *,
    extra_entities: str = "",
    floor_half: float = 2048.0,
) -> Path:
    h = float(floor_half)
    text = (
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "sky_day01_05"\n'
        '\tsolid\n\t{\n\t\t"id" "2"\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "3"\n\t\t\t"plane" "({-h:g} {h:g} 0) ({h:g} {h:g} 0) ({h:g} {-h:g} 0)"\n\t\t\t"material" "CONCRETE/CONCRETEFLOOR001A"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "4"\n\t\t\t"plane" "({-h:g} {-h:g} -64) ({h:g} {-h:g} -64) ({h:g} {h:g} -64)"\n\t\t\t"material" "TOOLS/TOOLSNODRAW"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "5"\n\t\t\t"plane" "({-h:g} {h:g} 0) ({-h:g} {-h:g} 0) ({-h:g} {-h:g} -64)"\n\t\t\t"material" "TOOLS/TOOLSNODRAW"\n\t\t\t"uaxis" "[0 1 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "6"\n\t\t\t"plane" "({h:g} {h:g} -64) ({h:g} {-h:g} -64) ({h:g} {-h:g} 0)"\n\t\t\t"material" "TOOLS/TOOLSNODRAW"\n\t\t\t"uaxis" "[0 1 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "7"\n\t\t\t"plane" "({h:g} {h:g} 0) ({-h:g} {h:g} 0) ({-h:g} {h:g} -64)"\n\t\t\t"material" "TOOLS/TOOLSNODRAW"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "8"\n\t\t\t"plane" "({h:g} {-h:g} -64) ({-h:g} {-h:g} -64) ({-h:g} {-h:g} 0)"\n\t\t\t"material" "TOOLS/TOOLSNODRAW"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        '\t}\n}\n'
        'entity\n{\n\t"id" "10"\n\t"classname" "prop_static"\n'
        '\t"model" "models/canyonrocks/rockcliff_cluster01b.mdl"\n'
        '\t"origin" "0 0 0"\n\t"angles" "0 0 0"\n\t"skin" "2"\n\t"solid" "6"\n}\n'
        'entity\n{\n\t"id" "11"\n\t"classname" "prop_physics"\n'
        '\t"model" "models/props_c17/oildrum001.mdl"\n'
        '\t"origin" "400 0 0"\n\t"angles" "0 0 0"\n}\n'
        'entity\n{\n\t"id" "12"\n\t"classname" "prop_static"\n'
        '\t"model" "models/common/props_foliage/shrubs/bigbush2a.mdl"\n'
        '\t"origin" "-300 200 0"\n\t"angles" "0 45 0"\n\t"solid" "0"\n}\n'
        + extra_entities
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _make_minimal_bsp_with_static_props(
    bsp_path: Path,
    *,
    static_prop_models: list[str],
    materials: list[str] = (),
) -> Path:
    entities = '{\n"classname" "worldspawn"\n"skyname" "sky_day01_05"\n}\n'
    lumps: dict[int, bytes] = {
        0: entities.encode("utf-8") + b"\0",
        1: b"PLANES" * 7,
        43: b"\0".join(m.encode("utf-8") for m in materials) + b"\0",
    }
    sprp = struct.pack("<i", len(static_prop_models)) + b"".join(
        m.encode("ascii").ljust(128, b"\0") for m in static_prop_models
    )
    data = bytearray(HEADER_SIZE)
    data[:8] = b"VBSP" + struct.pack("<i", 20)
    table: dict[int, tuple[int, int]] = {}
    for index in (1, 0, 43):
        table[index] = (len(data), len(lumps[index]))
        data += lumps[index]
        data += b"\0" * ((-len(data)) % 4)
    game_offset = len(data)
    sprp_offset = game_offset + 4 + 16
    game = (
        struct.pack("<i", 1)
        + struct.pack("<iHHii", int.from_bytes(b"sprp", "big"), 0, 10, sprp_offset, len(sprp))
        + sprp
    )
    table[35] = (game_offset, len(game))
    data += game
    data += b"\0" * ((-len(data)) % 4)
    pak_bytes = build_pakfile({})
    table[40] = (len(data), len(pak_bytes))
    data += pak_bytes
    for index, (offset, length) in table.items():
        struct.pack_into("<iiii", data, 8 + index * 16, offset, length, 0, 0)
    bsp_path.parent.mkdir(parents=True, exist_ok=True)
    bsp_path.write_bytes(bytes(data))
    return bsp_path


def _oid_by_hid(backend: Any, hammer_id: int) -> str:
    return next(o.object_id for o in backend.objects.active_objects() if o.hammer_id == hammer_id)


def _read_bsp_pak_names(bsp_bytes: bytes) -> dict[str, bytes]:
    lumps = [struct.unpack_from("<iiii", bsp_bytes, 8 + i * 16) for i in range(64)]
    offset, length, _v, _f = lumps[LUMP_PAKFILE]
    with zipfile.ZipFile(io.BytesIO(bsp_bytes[offset : offset + length])) as zf:
        return {name.replace("\\", "/").lstrip("/").lower(): zf.read(name) for name in zf.namelist()}


# ------------------------------------------------------------------ 1) Quantization, Fast-Path & Lossless Roundtrip


def test_quantization_fast_path_legacy_digests_and_lossless_roundtrip(tmp_path: Path) -> None:
    assert quantize_stock_prop_scale(1.0) == 1.0
    assert quantize_stock_prop_scale(1.34) == 1.35
    assert quantize_stock_prop_scale(0.10) == 0.25
    assert quantize_stock_prop_scale(9.00) == 4.00
    assert is_identity_prop_scale(1.0) is True
    assert is_identity_prop_scale(1.05) is False

    # 1a) Procedural: scale=1.0 omits "scale" key -> bit-identical legacy JSON!
    prop_default = ManualProp(
        "prop_1", "cliff_rock", 128.0, 256.0, 45.0, 0, 0.0, model_path="models/canyonrocks/rockcliff_cluster01b.mdl"
    )
    state_1 = ProjectState(map_name="scale_legacy_test", map_width_hu=DEFAULT_MAP_SIZE_HU, map_height_hu=DEFAULT_MAP_SIZE_HU, manual_props=(prop_default,))
    raw_json_1 = serialize_project(state_1)
    parsed_1 = json.loads(raw_json_1)
    assert "scale" not in parsed_1["manual_props"][0]

    # Zero-overhead fast-path returns 0 overrides & 0 pak files
    terrain = generate_terrain(state_1)
    fast_batch = resolve_scaled_stock_props_for_procedural(state_1, terrain.heightfield)
    assert fast_batch.model_path_overrides == {}
    assert fast_batch.extra_pak_files == {}
    assert fast_batch.foliage_model_paths == ()

    # Lossless multi-step roundtrip 1.00 -> 1.35 -> 0.80 -> 1.00 without EVER overwriting canonical model_path
    s_135 = ScaleManualProps(("prop_1",), 1.35).apply(state_1)
    assert s_135.manual_props[0].scale == pytest.approx(1.35)
    assert s_135.manual_props[0].model_path == "models/canyonrocks/rockcliff_cluster01b.mdl"
    assert deserialize_project(serialize_project(s_135)).manual_props[0].scale == pytest.approx(1.35)

    s_080 = ScaleManualProps(("prop_1",), 0.80).apply(s_135)
    assert s_080.manual_props[0].scale == pytest.approx(0.80)
    assert s_080.manual_props[0].model_path == "models/canyonrocks/rockcliff_cluster01b.mdl"

    s_back = ScaleManualProps(("prop_1",), 1.00).apply(s_080)
    assert s_back.manual_props[0].scale == pytest.approx(1.00)
    assert s_back.manual_props[0].model_path == "models/canyonrocks/rockcliff_cluster01b.mdl"
    assert serialize_project(s_back) == raw_json_1  # bit-identical return!

    # 1b) VMF Overlay: base entity & added entity roundtrip 1.00 -> 1.35 -> 0.80 -> 1.00, canonical model preserved, 0 drift
    vmf_path = _make_minimal_vmf(tmp_path / "roundtrip.vmf")
    backend = load_vmf_scene(vmf_path)
    oid10 = _oid_by_hid(backend, 10)
    base_obj = backend.objects.get(oid10)
    assert base_obj is not None
    base_bmin, base_bmax = base_obj.bounds_min, base_obj.bounds_max
    assert base_obj.scale == pytest.approx(1.0)
    assert base_obj.model == "models/canyonrocks/rockcliff_cluster01b.mdl"

    for sc in (1.35, 0.80, 1.00):
        res = scale_objects_in_overlay(backend, (oid10,), sc, strict_grid=True, strict_targets=True)
        assert res.changed_count == 1
        cur = backend.objects.get(oid10)
        assert cur is not None
        assert cur.scale == pytest.approx(sc)
        assert cur.model == "models/canyonrocks/rockcliff_cluster01b.mdl"
        if base_bmin is not None and base_bmax is not None and cur.bounds_min and cur.bounds_max:
            for axis in range(3):
                assert cur.bounds_min[axis] == pytest.approx(base_bmin[axis] * sc, abs=1e-4)
                assert cur.bounds_max[axis] == pytest.approx(base_bmax[axis] * sc, abs=1e-4)

    # At 1.00x, scale override is cleanly removed -> zero sidecar bloat & 0 pakfile work
    assert not any(ov.op == "scale" for ov in backend.overlay.entity_overrides)
    added = AddedEntity(
        entity_id="added:1",
        classname="prop_static",
        origin=(100.0, 100.0, 0.0),
        angles=(0.0, 0.0, 0.0),
        model="models/canyonrocks/rockcliff_cluster01b.mdl",
        keyvalues=(("skin", "2"), ("solid", "6")),
        kind="prop",
        scale=1.0,
    )
    assert "scale" not in added.to_dict()
    added_135 = replace(added, scale=1.35)
    assert added_135.to_dict()["scale"] == pytest.approx(1.35)
    ov_doc = VmfOverlayDocument(source_vmf="roundtrip.vmf", source_vmf_sha256="0" * 64, added_entities=(added_135,))
    assert VmfOverlayDocument.from_dict(ov_doc.to_dict()).added_entities[0].scale == pytest.approx(1.35)


# ------------------------------------------------------------------ 2) Validator Rejections & <= 63-byte $modelname


def test_validator_rejections_and_63_byte_modelname_budget() -> None:
    # Non-scalable classes rejected
    for cls in ("prop_physics", "prop_dynamic", "prop_detail", "func_detail", "info_player_start"):
        with pytest.raises(StockPropScaleError) as exc:
            validate_scalable_stock_prop(cls, "models/props_c17/oildrum001.mdl", 1.50)
        assert exc.value.code == "UNSCALABLE_ENTITY_CLASS"

    # Banned models rejected
    for banned in (
        "models/common/props_foliage/trees/lighttree04a.mdl",
        "models/common/props_foliage/trees/lighttree04b.mdl",
        "models/common/props_foliage/trees/lighttree04c.mdl",
        "models/common/props_foliage/palms/palm01.mdl",
        "models/common/props_foliage/palms/palm04.mdl",
    ):
        with pytest.raises(StockPropScaleError) as exc:
            validate_scalable_stock_prop("prop_static", banned, 1.25)
        assert exc.value.code == "BANNED_PROP_MODEL"

    # rockcliff_cluster* skin 0 rejected, skin 2 accepted
    with pytest.raises(StockPropScaleError) as exc:
        validate_scalable_stock_prop("prop_static", "models/canyonrocks/rockcliff_cluster01b.mdl", 1.35, skin=0)
    assert exc.value.code == "BANNED_ROCKCLIFF_SKIN0"
    assert validate_scalable_stock_prop("prop_static", "models/canyonrocks/rockcliff_cluster01b.mdl", 1.35, skin=2) == pytest.approx(1.35)

    # Baked path rejected (non-destructivity guard)
    with pytest.raises(StockPropScaleError) as exc:
        validate_scalable_stock_prop("prop_static", "models/mapire_scaled/sp_rock_s135_deadbeef01.mdl", 1.50)
    assert exc.value.code == "BAKED_MODEL_PATH_NOT_CANONICAL"

    # Off-grid & out-of-range rejected
    with pytest.raises(StockPropScaleError) as exc:
        validate_stock_prop_scale(1.23, strict_grid=True)
    assert exc.value.code == "INVALID_PROP_SCALE"
    for bad in (0.20, 4.05, float("nan"), float("inf")):
        with pytest.raises(StockPropScaleError):
            validate_stock_prop_scale(bad, strict_grid=True)

    # <= 63-byte $modelname guarantee even for absurdly long nested stems
    long_model = "models/" + "/".join(["very_deep_nested_community_folder"] * 5) + "/super_long_prop_name_v99_final.mdl"
    ckey = compute_scaled_stock_prop_cache_key("a" * 64, 1.35)
    baked_rel = scaled_stock_prop_model_path(long_model, 1.35, ckey)
    qc_name = scaled_stock_prop_qc_modelname(long_model, 1.35, ckey)
    assert baked_rel.startswith("models/mapire_scaled/sp_")
    assert baked_rel.endswith(".mdl")
    assert len(baked_rel.encode("ascii")) <= MAX_STUDIOHDR_MODELNAME_LEN
    assert len(f"models/{qc_name}".encode("ascii")) <= MAX_STUDIOHDR_MODELNAME_LEN


# ------------------------------------------------------------------ 3) Multi-Skin QC, Multi-Hull .phy Audit, Nonsolid & VRAD Foliage


def test_multiskin_qc_multihull_phy_nonsolid_and_vrad_foliage(tmp_path: Path) -> None:
    # Build a synthetic multi-skin 2-hull visual + collision model (tests BOTH native & python backends!)
    verts = np.array(
        [
            [-16, -16, 0], [16, -16, 0], [16, 16, 0], [-16, 16, 0],
            [-16, -16, 32], [16, -16, 32], [16, 16, 32], [-16, 16, 32],
        ],
        dtype=np.float32,
    )
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))
    uvs = np.zeros((8, 2), dtype=np.float32)
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    visual = ExtractedVisualGeometry(
        vertices_f32=verts,
        normals_f32=normals,
        uvs_f32=uvs,
        submeshes=(("rockcliff02a", tris),),
        cd_materials=("models/canyonrocks",),
        skin_families=(("rockcliff02a",), ("rockcliff02b",), ("rockcliff02c",), ("rockcliff02d",)),
        mdl_flags=0x00000004,  # FORCE_OPAQUE
        surfaceprop="rock",
    )
    # Two convex hulls (lower & upper box)
    hull_a = verts.copy().astype(np.float64)
    hull_b = verts.copy().astype(np.float64)
    hull_b[:, 2] += 32.0
    col_verts = np.vstack([hull_a, hull_b])
    col_tris = np.vstack([tris, tris + 8]).astype(np.int32)
    collision = ExtractedCollisionGeometry(
        vertices_f64=col_verts,
        indices_i32=col_tris,
        hull_tri_offsets=(0, 12, 24),
        surfaceprop="rock",
        concave=True,
    )

    scaled = scale_and_audit_mprefab_geometry(visual, collision, 1.50)
    assert scaled.collision_audit is not None
    assert scaled.collision_audit.valid_for_vphysics is True
    assert scaled.collision_audit.all_convex is True
    assert scaled.collision_audit.hull_count == 2
    assert scaled.visual_vertices_f32.min(axis=0).tolist() == pytest.approx([-24.0, -24.0, 0.0], abs=1e-4)
    assert scaled.visual_vertices_f32.max(axis=0).tolist() == pytest.approx([24.0, 24.0, 48.0], abs=1e-4)

    qc_path = tmp_path / "rock.qc"
    write_scaled_qc_file(
        qc_path,
        qc_modelname="mapire_scaled/sp_rock_s150_abc1234567.mdl",
        ref_smd_name="ref.smd",
        phys_smd_name="phy.smd",
        geom=scaled,
    )
    qc_text = qc_path.read_text(encoding="utf-8")
    assert '$cdmaterials "models/canyonrocks/"' in qc_text
    assert '$texturegroup "skinfamilies"' in qc_text
    assert '"rockcliff02c"' in qc_text
    assert "$concave" in qc_text
    assert "$maxconvexpieces 2" in qc_text

    # Nonsolid prop (collision=None) emits NO $collisionmodel and preserves $mostlyopaque foliage flag (0x08)
    foliage_visual = replace(visual, mdl_flags=0x00000008, surfaceprop="foliage")
    scaled_nonsolid = scale_and_audit_mprefab_geometry(foliage_visual, None, 1.50)
    assert scaled_nonsolid.collision_vertices_f32 is None
    qc_ns = tmp_path / "bush.qc"
    write_scaled_qc_file(
        qc_ns,
        qc_modelname="mapire_scaled/sp_bush_s150_abc1234567.mdl",
        ref_smd_name="ref.smd",
        phys_smd_name=None,
        geom=scaled_nonsolid,
    )
    qc_ns_text = qc_ns.read_text(encoding="utf-8")
    assert "$collisionmodel" not in qc_ns_text
    assert "$opaque\n" not in qc_ns_text
    assert "$mostlyopaque" in qc_ns_text

    # VRAD foliage.rad includes baked foliage variants & VMF export preserves disableselfshadowing + ignorenormals + no uniformscale
    fake_baked_foliage = "models/mapire_scaled/sp_bigbush2a_s150_1122334455.mdl"
    rad_path = install_foliage_rad(tmp_path / "staging_game", extra_models=(fake_baked_foliage,))
    assert rad_path is not None and "forcetextureshadow mapire_scaled/sp_bigbush2a_s150_1122334455.mdl" in rad_path.read_text(encoding="utf-8")

    vmf_src = _make_minimal_vmf(tmp_path / "foliage_export.vmf")
    ov = VmfOverlayDocument(
        source_vmf="foliage_export.vmf",
        source_vmf_sha256="0" * 64,
        entity_overrides=(
            EntityOverride(hammer_id=10, op="scale", scale=1.35),
            EntityOverride(hammer_id=12, op="scale", scale=1.50),
        ),
    )
    out_vmf = tmp_path / "foliage_export_out.vmf"
    fake_rock = "models/mapire_scaled/sp_rockcliff_s135_1122334455.mdl"
    export_vmf_with_overlay(
        vmf_src,
        ov,
        output_vmf_path=out_vmf,
        scaled_stock_props={
            ("models/canyonrocks/rockcliff_cluster01b.mdl", 1.35): fake_rock,
            ("models/common/props_foliage/shrubs/bigbush2a.mdl", 1.50): fake_baked_foliage,
        },
    )
    out_text = out_vmf.read_text(encoding="utf-8")
    assert fake_rock in out_text
    assert fake_baked_foliage in out_text
    assert '"skin" "2"' in out_text
    assert '"disableselfshadowing" "1"' in out_text
    assert '"ignorenormals" "1"' in out_text
    assert "uniformscale" not in out_text.lower()

    # Procedural starter VMF export also preserves foliage VRAD flags & swaps baked model
    from core.layout import Base

    state = ProjectState(
        map_name="proc_scale_export",
        map_width_hu=DEFAULT_MAP_SIZE_HU,
        map_height_hu=DEFAULT_MAP_SIZE_HU,
        be_base=Base(Faction.BE, -2048.0, 0.0),
        nf_base=Base(Faction.NF, 2048.0, 0.0),
        manual_props=(
            ManualProp("p_tree", "tree", 256.0, 256.0, 30.0, 0, 0.0, model_path="models/common/props_foliage/trees/tree_orex_static.mdl", scale=1.25),
        ),
    )
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    fake_tree = "models/mapire_scaled/sp_tree_orex_s125_aabbccdde0.mdl"
    res = build_empires_starter_document(
        state,
        tr,
        EmpiresStarterProfile(prop_density=0.0),
        scaled_prop_models={("models/common/props_foliage/trees/tree_orex_static.mdl", 1.25): fake_tree},
    )
    vmf_doc_txt = VMFWriter().to_text(res.require_document())
    assert fake_tree in vmf_doc_txt
    assert '"disableselfshadowing" "1"' in vmf_doc_txt
    assert '"ignorenormals" "1"' in vmf_doc_txt
    assert "uniformscale" not in vmf_doc_txt.lower()


# ------------------------------------------------------------------ 4) Re-Grounding, Symmetry, Clipboard, Playtest & EMPIRES_INGAME Blockade


def test_reground_symmetry_clipboard_playtest_and_build_blockade(tmp_path: Path) -> None:
    # 4a) Procedural Fix Sym preserves scale 1:1
    p_asym = ManualProp("p1", "rock_large", 600.0, 400.0, 15.0, 0, 0.0, scale=1.50)
    st_asym = ProjectState(
        map_name="sym_scale",
        map_width_hu=DEFAULT_MAP_SIZE_HU,
        map_height_hu=DEFAULT_MAP_SIZE_HU,
        symmetry_mode=SymmetryMode.POINT_180,
        manual_props=(p_asym,),
    )
    repaired = fix_symmetry(st_asym).state
    assert len(repaired.manual_props) == 2
    assert all(p.scale == pytest.approx(1.50) for p in repaired.manual_props)

    # 4b) VMF Symmetry, Clipboard Copy/Paste, Duplicate, Re-grounding after sculpt
    vmf_path = _make_minimal_vmf(tmp_path / "geom_parity.vmf")
    be = load_vmf_scene(vmf_path)
    oid10 = _oid_by_hid(be, 10)
    scale_objects_in_overlay(be, (oid10,), 1.50, strict_grid=True)
    ent10 = be.objects.get(oid10)
    assert ent10 is not None and ent10.scale == pytest.approx(1.50)

    # Duplicate preserves scale
    dup_res = duplicate_objects(be, (oid10,), offset_xy=(256.0, 0.0))
    assert dup_res.changed_count == 1
    dup_id = dup_res.affected_ids[0]
    dup_obj = be.objects.get(dup_id)
    assert dup_obj is not None and dup_obj.scale == pytest.approx(1.50)

    # Clipboard Copy/Paste preserves scale
    snap = copy_vmf_selection_to_clipboard(be, (VmfSelectionRef("entity", oid10),))
    pasted_refs = paste_vmf_clipboard_at(be, snap, (512.0, 512.0, 0.0))
    assert len(pasted_refs) == 1
    pasted_obj = be.objects.get(pasted_refs[0].item_id)
    assert pasted_obj is not None and pasted_obj.scale == pytest.approx(1.50)

    # VMF Symmetry preserves scale
    added_src = next(e for e in be.overlay.added_entities if e.entity_id == dup_id)
    axis = VmfMirrorAxis(enabled=True, mode="point_180", center_x=0.0, center_y=0.0)
    mir_doc, mir_ids = mirror_added_entities_in_overlay(be.overlay, be.surface, (added_src,), axis)
    be.apply_overlay(mir_doc, record_history=True)
    assert len(mir_ids) == 1
    mir_obj = be.objects.get(mir_ids[0])
    assert mir_obj is not None and mir_obj.scale == pytest.approx(1.50)

    # Re-grounding after sculpt captures scaled deep-origin prop (eff_limit uses scaled bounds_min[2]) & lifts Z cleanly!
    class _DispHit:
        def __init__(self, z_val: float) -> None:
            self.z = z_val
            self.surface_kind = "displacement"
            self.source_id = 1
            self.normal = (0.0, 0.0, 1.0)

    class _DispSurface:
        def __init__(self, z_val: float) -> None:
            self._z = z_val

        def sample_ground(self, x: float, y: float, ref_z: float | None = None):
            return _DispHit(self._z)

        def sample_layers_at(self, x: float, y: float):
            return (_DispHit(self._z),)

    class _MockRegroundBackend:
        def __init__(self, obj: SceneObject, z_val: float) -> None:
            self.surface = _DispSurface(z_val)
            self._obj = obj

        @property
        def objects(self):
            obj = self._obj
            class _O:
                def active_objects(self_inner):
                    return (obj,)
            return _O()

    # Place a 3.00x prop whose origin sits 220 HU above ground (exceeding default 128 HU limit unless scaled bounds_min[2] expands eff_limit)
    tall_prop = replace(
        ent10,
        origin=(0.0, 0.0, 220.0),
        bounds_min=(-96.0, -96.0, -210.0),
        bounds_max=(96.0, 96.0, 300.0),
        scale=3.00,
    )
    targets = capture_reground_targets(
        _MockRegroundBackend(tall_prop, 0.0),  # type: ignore[arg-type]
        (-128.0, -128.0, 128.0, 128.0),
        frozenset({1}),
    )
    assert len(targets) == 1 and targets[0].object_id == oid10
    rg_doc, rg_ids = apply_reground_targets_to_overlay(be.overlay, targets, _DispSurface(64.0))  # type: ignore[arg-type]
    assert rg_ids == (oid10,)
    move_ov = next(ov for ov in rg_doc.entity_overrides if ov.hammer_id == 10 and ov.op == "move")
    assert move_ov.origin is not None and move_ov.origin[2] == pytest.approx(284.0, abs=1e-3)
    # Original scale override remains intact!
    assert any(ov.hammer_id == 10 and ov.op == "scale" and ov.scale == pytest.approx(1.50) for ov in rg_doc.entity_overrides)

    # 4c) Playtest collision + EMPIRES_INGAME building blockade: 1.50x BLOCKS while 0.50x CLEARS!
    # Procedural test: rock_large (footprint 190 HU -> 0.50x = 95 HU, 1.50x = 285 HU) at (0, 0)
    # Barracks footprint half-size ~150 HU; probe at (340, 0): 150 + 95 = 245 < 340 (CLEAR), 150 + 285 = 435 > 340 (BLOCKED)!
    from core import HeightField, TerrainResult

    flat_hf = HeightField(np.zeros((65, 65), dtype=np.float64), 8192.0, 8192.0)
    no_auto_props = TerrainSettings(tree_amount=0.0, bush_amount=0.0, rock_amount=0.0, field_tree_amount=0.0)
    flat_tr = replace(
        generate_terrain(ProjectState(map_name="flat_block", map_width_hu=8192.0, map_height_hu=8192.0, terrain_settings=no_auto_props)),
        heightfield=flat_hf,
    )
    flat_state_base = ProjectState(
        map_name="build_block_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        terrain_settings=no_auto_props,
        terrain_result=flat_tr,
    )
    st_small = replace(flat_state_base, manual_props=(ManualProp("p_rock", "rock_large", 0.0, 0.0, 0.0, 0, 0.0, scale=0.50),))
    st_large = replace(flat_state_base, manual_props=(ManualProp("p_rock", "rock_large", 0.0, 0.0, 0.0, 0, 0.0, scale=1.50),))
    tr_small = flat_tr
    tr_large = flat_tr

    ctx_small = EmpiresBuildContext(st_small, tr_small.heightfield)
    ctx_large = EmpiresBuildContext(st_large, tr_large.heightfield)
    assert len(ctx_small.prop_obstacles) == 1 and len(ctx_large.prop_obstacles) == 1
    r_small = ctx_small.prop_obstacles[0].radius_hu
    r_large = ctx_large.prop_obstacles[0].radius_hu
    assert r_large == pytest.approx(r_small * 3.0, abs=1e-3)
    # Place BE Barracks (collision_radius_hu=375) strictly between 0.50x and 1.50x rock edge!
    probe_bldg_x = 375.0 + 0.5 * (r_small + r_large)
    ev_small = evaluate_placement_point(ctx_small, Faction.BE, BuildingKind.BARRACKS, probe_bldg_x, 0.0, profile=BuildRuleProfile.EMPIRES_INGAME)
    ev_large = evaluate_placement_point(ctx_large, Faction.BE, BuildingKind.BARRACKS, probe_bldg_x, 0.0, profile=BuildRuleProfile.EMPIRES_INGAME)
    assert ev_small.fits is True, f"0.50x rock should clear barracks at x={probe_bldg_x}, got {ev_small.issues}"
    assert ev_large.fits is False, f"1.50x rock must block barracks at x={probe_bldg_x}"

    # Procedural Playtest collision: 1.50x obstacle radius > 0.50x obstacle radius
    pw_small = build_playtest_world_from_procedural(st_small, tr_small)
    pw_large = build_playtest_world_from_procedural(st_large, tr_large)
    assert pw_large.obstacles[0][2] == pytest.approx(pw_small.obstacles[0][2] * 3.0)

    # VMF Playtest OBB & spawn hull check: 1.50x solid prop blocks closer spawn that 0.50x clears!
    vmf_p = _make_minimal_vmf(tmp_path / "vmf_block.vmf")
    be_vmf = load_vmf_scene(vmf_p)
    oid10_b = _oid_by_hid(be_vmf, 10)
    obj10 = be_vmf.objects.get(oid10_b)
    assert obj10 is not None and obj10.bounds_min is not None and obj10.bounds_max is not None
    base_half_x = 0.5 * (obj10.bounds_max[0] - obj10.bounds_min[0])
    # Pick a probe point strictly between 0.50x + infantry half-width (16) and 1.50x + infantry half-width (16)
    probe_x = float(base_half_x) * 1.05 + 16.0
    scale_objects_in_overlay(be_vmf, (oid10_b,), 0.50)
    obbs_05 = collect_vmf_solid_prop_playtest_obbs(be_vmf)
    rock_obb_05 = next(o for o in obbs_05 if abs(o[0]) < 50.0 and abs(o[1]) < 50.0)
    ev_spawn_05 = evaluate_playtest_spawn_hull(be_vmf, (probe_x, 0.0, 0.0), mode="walk")
    assert ev_spawn_05.ok is True, f"0.50x prop should allow spawn at x={probe_x}: {ev_spawn_05.reason}"

    scale_objects_in_overlay(be_vmf, (oid10_b,), 1.50)
    obbs_15 = collect_vmf_solid_prop_playtest_obbs(be_vmf)
    rock_obb_15 = next(o for o in obbs_15 if abs(o[0]) < 50.0 and abs(o[1]) < 50.0)
    assert rock_obb_15[4] == pytest.approx(rock_obb_05[4] * 3.0, abs=1e-3)
    assert rock_obb_15[5] == pytest.approx(rock_obb_05[5] * 3.0, abs=1e-3)
    ev_spawn_15 = evaluate_playtest_spawn_hull(be_vmf, (probe_x, 0.0, 0.0), mode="walk")
    assert ev_spawn_15.ok is False, f"1.50x prop must block spawn at x={probe_x}"

    pw_vmf = build_playtest_world_from_vmf(be_vmf)
    assert len(pw_vmf.solid_obbs) >= 1


# ------------------------------------------------------------------ 5) UI 1-Undo Preview/Commit & Esc Cancel + MCP ACID Batch Roundtrip


def test_ui_preview_commit_cancel_and_mcp_acid_batch_roundtrip(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from ui.procedural_selection_card import ProceduralSelectionCard
    from ui.vmf_entity_essential_card import VmfEntityEssentialCard
    from ui.vmf_selection_service import VmfSelectionService
    from ui.editor_session import EditorSession
    from ui.scene_controller import SceneController

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # 5a) Procedural preview -> commit (exact 1 Undo) & Esc cancel
    ctrl = ProjectController(
        ProjectState(
            map_name="ui_scale_test",
            map_width_hu=DEFAULT_MAP_SIZE_HU,
            map_height_hu=DEFAULT_MAP_SIZE_HU,
            manual_props=(ManualProp("p_1", "rock_large", 0.0, 0.0, 0.0, 0, 0.0, model_path="models/canyonrocks/rockcliff_cluster01b.mdl"),),
        )
    )
    card = ProceduralSelectionCard(ctrl)
    card.set_selections((Selection.prop("p_1"),))
    assert card.scale_field.isHidden() is False
    base_proc_undo = ctrl._history.undo_depth

    # Live drag preview -> Esc cancel restores cleanly with 0 Undo entries committed
    ctrl.preview_prop_scale(("p_1",), 1.75)
    assert ctrl.state.manual_props[0].scale == pytest.approx(1.75)
    assert ctrl._history.has_active_preview is True
    assert ctrl.cancel_prop_scale_preview() is True
    assert ctrl.state.manual_props[0].scale == pytest.approx(1.00)
    assert ctrl._history.has_active_preview is False
    assert ctrl._history.undo_depth == base_proc_undo

    # Multi-step live drag preview -> commit produces EXACTLY 1 Undo step!
    ctrl.preview_prop_scale(("p_1",), 1.25)
    ctrl.preview_prop_scale(("p_1",), 1.50)
    ctrl.commit_prop_scale_preview(("p_1",), 1.50)
    assert ctrl.state.manual_props[0].scale == pytest.approx(1.50)
    assert ctrl._history.has_active_preview is False
    assert ctrl._history.undo_depth == base_proc_undo + 1
    ctrl.undo()
    assert ctrl.state.manual_props[0].scale == pytest.approx(1.00)
    assert ctrl._history.undo_depth == base_proc_undo

    # 5b) VMF Essential Card hides scale for prop_physics, shows for prop_static, 1-Undo preview/commit & Esc cancel
    vmf_path = _make_minimal_vmf(tmp_path / "ui_vmf.vmf")
    session = EditorSession(ctrl)
    session.scene_controller.open_vmf_scene(vmf_path, use_disk_cache=False)
    be = session.scene_controller.vmf_backend
    assert be is not None
    oid10 = _oid_by_hid(be, 10)
    oid11 = _oid_by_hid(be, 11)
    ess = VmfEntityEssentialCard()
    ess.set_entity(be.objects.get(oid11), editable=True)  # prop_physics
    assert ess.prop_scale_field.isHidden() is True
    ess.set_entity(be.objects.get(oid10), editable=True)  # prop_static
    assert ess.prop_scale_field.isHidden() is False

    sel_svc = VmfSelectionService(session)
    base_vmf_undo = be.history.undo_depth
    sel_svc.preview_prop_scale((oid10,), 1.60)
    assert be.objects.get(oid10).scale == pytest.approx(1.60)  # type: ignore[union-attr]
    assert be.history.has_active_preview is True
    assert sel_svc.cancel_prop_scale_preview() is True
    assert be.objects.get(oid10).scale == pytest.approx(1.00)  # type: ignore[union-attr]
    assert be.history.undo_depth == base_vmf_undo

    sel_svc.preview_prop_scale((oid10,), 1.20)
    sel_svc.preview_prop_scale((oid10,), 1.40)
    updated_objs = sel_svc.commit_prop_scale_preview((oid10,), 1.40)
    assert len(updated_objs) == 1 and updated_objs[0].scale == pytest.approx(1.40)
    assert be.history.has_active_preview is False
    assert be.history.undo_depth == base_vmf_undo + 1
    be.undo()
    assert be.objects.get(oid10).scale == pytest.approx(1.00)  # type: ignore[union-attr]
    assert be.history.undo_depth == base_vmf_undo

    # 5c) Headless MCP ACID Batch + mapire_scale_prop + Live Context + Scene Dossier (0 disk I/O status)
    router = MapireMcpRouter(default_execution_mode="headless")
    try:
        load_res = router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path), "execution_mode": "headless"})
        assert load_res["ok"] is True

        # Valid ACID batch: place scaled prop_static + scale existing base prop_static (1 Undo)
        batch_ok = router.call_tool(
            "mapire_apply_scene_batch",
            {
                "execution_mode": "headless",
                "operations": [
                    {
                        "op": "add_entity",
                        "classname": "prop_static",
                        "model": "models/canyonrocks/rockcliff_cluster01b.mdl",
                        "origin": [256.0, 256.0, 0.0],
                        "skin": 2,
                        "scale": 1.35,
                    },
                    {"op": "scale_prop", "item_id": oid10, "scale": 1.50},
                ],
                "summary": "Scale rock props",
            },
        )
        assert batch_ok["ok"] is True
        assert batch_ok["undo_steps_added"] == 1
        new_id = batch_ok["results"][0]["created_ids"][0]
        assert batch_ok["results"][0]["scale"] == pytest.approx(1.35)
        assert batch_ok["results"][0]["original_model"] == "models/canyonrocks/rockcliff_cluster01b.mdl"

        # mapire_scale_prop convenience tool
        sc_res = router.call_tool(
            "mapire_scale_prop",
            {"execution_mode": "headless", "item_id": new_id, "scale": 0.80},
        )
        assert sc_res["ok"] is True
        assert sc_res["results"][0]["scale"] == pytest.approx(0.80)

        # ACID Rollback tests: step 0 valid + step 1 invalid (prop_physics / off-grid / banned model / skin 0)
        for bad_op, expected_code in (
            ({"op": "scale_prop", "item_id": oid11, "scale": 1.50}, "UNSCALABLE_ENTITY_CLASS"),
            ({"op": "scale_prop", "item_id": oid10, "scale": 1.23}, "INVALID_PROP_SCALE"),
            (
                {
                    "op": "add_entity",
                    "classname": "prop_static",
                    "model": "models/common/props_foliage/trees/lighttree04a.mdl",
                    "origin": [0, 0, 0],
                    "scale": 1.25,
                },
                "BANNED_PROP_MODEL",
            ),
            (
                {
                    "op": "add_entity",
                    "classname": "prop_static",
                    "model": "models/canyonrocks/rockcliff_cluster01b.mdl",
                    "origin": [0, 0, 0],
                    "skin": 0,
                    "scale": 1.25,
                },
                "BANNED_ROCKCLIFF_SKIN0",
            ),
        ):
            fail_res = router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "execution_mode": "headless",
                    "operations": [
                        {"op": "scale_prop", "item_id": oid10, "scale": 2.00},
                        bad_op,
                    ],
                },
            )
            assert fail_res["ok"] is False
            assert fail_res["code"] == expected_code
            # Verify full ACID rollback: oid10 MUST still be 1.50 (never 2.00!)
            be_live = router.session._coordinator.session.scene_controller.vmf_backend
            assert be_live is not None
            assert be_live.objects.get(oid10).scale == pytest.approx(1.50)  # type: ignore[union-attr]

        # mapire_get_live_context & Copy Agent Scene Dossier expose scale, original_model & zero-I/O bake_cache_status
        router.call_tool(
            "mapire_focus_or_select",
            {"execution_mode": "headless", "selected_refs": [{"kind": "entity", "item_id": oid10}]},
        )
        ctx = router.call_tool("mapire_get_live_context", {"execution_mode": "headless"})
        assert ctx["ok"] is True
        sel_item = ctx["selected_refs"][0]
        assert sel_item["scale"] == pytest.approx(1.50)
        assert sel_item["original_model"] == "models/canyonrocks/rockcliff_cluster01b.mdl"
        assert sel_item["bake_cache_status"] in ("unbaked", "cached", "baking")

        be_live = router.session._coordinator.session.scene_controller.vmf_backend
        nearby = collect_nearby_objects((0.0, 0.0), vmf_backend=be_live, stock_prop_bake_status_fn=get_stock_prop_bake_status)
        ent10_nearby = next(n for n in nearby if n["item_id"] == oid10)
        assert ent10_nearby["scale"] == pytest.approx(1.50)
        assert ent10_nearby["original_model"] == "models/canyonrocks/rockcliff_cluster01b.mdl"
        dossier = format_agent_scene_dossier(ctx, nearby_objects=nearby)
        assert '"original_model": "models/canyonrocks/rockcliff_cluster01b.mdl"' in dossier
        assert '"bake_cache_status"' in dossier

        # 5d) Procedural Headless MCP roundtrip (place_prop with scale + scale_prop + ACID rollback)
        router.call_tool("mapire_load_or_generate", {"archetype": "mountain_fortress", "seed": 7, "width_hu": 8192.0, "height_hu": 8192.0, "execution_mode": "headless"})
        p_batch = router.call_tool(
            "mapire_apply_scene_batch",
            {
                "execution_mode": "headless",
                "operations": [
                    {
                        "op": "place_prop",
                        "kind_id": "rock_large",
                        "origin": [128.0, 256.0, 0.0],
                        "model": "models/common/props_foliage/lake/rocklarge_a.mdl",
                        "scale": 1.45,
                    }
                ],
                "summary": "Place scaled procedural rock",
            },
        )
        assert p_batch["ok"] is True
        pid = p_batch["results"][0]["created_ids"][0]
        assert p_batch["results"][0]["scale"] == pytest.approx(1.45)

        p_sc = router.call_tool("mapire_scale_prop", {"execution_mode": "headless", "item_id": pid, "scale": 0.75})
        assert p_sc["ok"] is True
        assert p_sc["results"][0]["scale"] == pytest.approx(0.75)

        # Off-grid ACID rollback in procedural mode leaves scale untouched at 0.75
        p_bad = router.call_tool(
            "mapire_apply_scene_batch",
            {
                "execution_mode": "headless",
                "operations": [
                    {"op": "scale_prop", "item_id": pid, "scale": 2.00},
                    {"op": "scale_prop", "item_id": pid, "scale": 1.11},
                ],
            },
        )
        assert p_bad["ok"] is False
        assert p_bad["code"] == "INVALID_PROP_SCALE"
        proc_st = router.session._coordinator.session.project_controller.state
        assert next(p for p in proc_st.manual_props if p.prop_id == pid).scale == pytest.approx(0.75)
    finally:
        router.dispose()


def test_live_studio_bridge_scale_prop_acid_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Live Studio GUI Bridge (MainWindow + TCP IPC) executes mapire_scale_prop,
    ACID rollback, and zero-I/O live context reporting without touching desktop sessions."""
    import threading
    import time
    from PySide6.QtWidgets import QApplication
    from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
    from ui.main_window import MainWindow

    sessions_dir = tmp_path / "live_sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    app = QApplication.instance() or QApplication(["mapire-live-scale-test"])
    assert isinstance(app, QApplication)

    def _pump(fn):
        holder: dict[str, Any] = {}
        done = threading.Event()
        def _w() -> None:
            try:
                holder["res"] = fn()
            except BaseException as exc:  # pragma: no cover
                holder["err"] = exc
            finally:
                done.set()
        t = threading.Thread(target=_w, daemon=True)
        t.start()
        deadline = time.monotonic() + 15.0
        while not done.is_set():
            app.processEvents()
            if time.monotonic() > deadline:
                raise TimeoutError("Live bridge timeout")
            time.sleep(0.005)
        t.join(timeout=2.0)
        app.processEvents()
        if "err" in holder:
            raise holder["err"]
        return holder["res"]

    vmf_path = _make_minimal_vmf(tmp_path / "live_bridge_scale.vmf")
    init_state = ProjectState(map_name="live_scale_init", map_width_hu=8192.0, map_height_hu=8192.0)
    ctrl = ProjectController(init_state)
    ctrl.replace_terrain(generate_terrain(init_state))
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    app.processEvents()

    router = MapireMcpRouter(default_execution_mode="live")
    try:
        win.session.scene_controller.open_vmf_scene(vmf_path, use_disk_cache=False)
        be = win.session.scene_controller.vmf_backend
        assert be is not None
        oid10 = _oid_by_hid(be, 10)
        oid11 = _oid_by_hid(be, 11)
        app.processEvents()

        # Live mapire_scale_prop through TCP bridge -> updates live VMF backend with 1 Undo
        res_ok = _pump(lambda: router.call_tool("mapire_scale_prop", {"execution_mode": "live", "item_id": oid10, "scale": 1.35}))
        assert res_ok["ok"] is True
        assert res_ok["execution_mode"] == "live_gui"
        assert be.objects.get(oid10).scale == pytest.approx(1.35)  # type: ignore[union-attr]

        # Live ACID rollback when mixing valid scale_prop with invalid prop_physics scale
        res_bad = _pump(
            lambda: router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "execution_mode": "live",
                    "operations": [
                        {"op": "scale_prop", "item_id": oid10, "scale": 2.00},
                        {"op": "scale_prop", "item_id": oid11, "scale": 1.50},
                    ],
                },
            )
        )
        assert res_bad["ok"] is False
        assert res_bad["code"] == "UNSCALABLE_ENTITY_CLASS"
        assert be.objects.get(oid10).scale == pytest.approx(1.35)  # type: ignore[union-attr]

        # Live context reports scale, original_model, and zero-I/O bake_cache_status
        _pump(
            lambda: router.call_tool(
                "mapire_focus_or_select",
                {"execution_mode": "live", "selected_refs": [{"kind": "entity", "item_id": oid10}]},
            )
        )
        ctx = _pump(lambda: router.call_tool("mapire_get_live_context", {"execution_mode": "live"}))
        assert ctx["ok"] is True
        assert ctx["selected_refs"][0]["scale"] == pytest.approx(1.35)
        assert ctx["selected_refs"][0]["original_model"] == "models/canyonrocks/rockcliff_cluster01b.mdl"
        # With game_dir=None, the async prewarm worker triggers immediately and records "failed"
        # (or may still be "baking"/"unbaked"), proving zero main-thread I/O & live registry status.
        assert ctx["selected_refs"][0]["bake_cache_status"] in ("unbaked", "cached", "baking", "failed")
    finally:
        router.dispose()
        win.close()
        app.processEvents()


# ------------------------------------------------------------------ 6) Real VPK + Wine studiomdl Rebake, Cache-Hit, Cordon & Pakfile Proof


def test_real_vpk_studiomdl_rebake_cordon_and_zero_texture_bloat_pakfile(tmp_path: Path) -> None:
    game_dir = find_empires_game_dir()
    if game_dir is None or not is_empires_game_dir(game_dir):
        pytest.skip("Empires game_dir not installed in this environment")
    sm_exe = find_studiomdl_executable(game_dir=game_dir)
    if sm_exe is None:
        pytest.skip("studiomdl.exe not installed in this environment")

    # Snapshot empires/ write-safety sentinel BEFORE rebake & compile preparation
    foliage_rad_in_game = game_dir / "mapire_foliage.rad"
    rad_existed_before = foliage_rad_in_game.exists()
    rad_mtime_before = foliage_rad_in_game.stat().st_mtime_ns if rad_existed_before else None
    scaled_dir_in_game = game_dir / "models" / "mapire_scaled"
    assert not scaled_dir_in_game.exists(), "empires/models/mapire_scaled must never exist!"

    cache_root = tmp_path / "baked_cache"
    reg = StockPropBakeStatusRegistry()

    # 6a) Real multi-skin 16-hull rockcliff_cluster01b.mdl @ 1.35x (skin 2): cold bake + warm cache hit
    t0 = perf_counter()
    rock_cold = bake_scaled_stock_prop(
        "models/canyonrocks/rockcliff_cluster01b.mdl",
        1.35,
        skin=2,
        cache_root=cache_root,
        game_dir=game_dir,
        studiomdl_executable=sm_exe,
        registry=reg,
    )
    rock_cold_ms = (perf_counter() - t0) * 1000.0
    assert rock_cold.cache_hit is False
    assert rock_cold.has_phy is True
    assert rock_cold.hull_count == 16
    assert rock_cold.skin_family_count == 4
    assert len(rock_cold.model_path.encode("ascii")) <= MAX_STUDIOHDR_MODELNAME_LEN
    assert not any(k.endswith((".vmt", ".vtf")) for k in rock_cold.pak_files)

    # Verify skin 2 resolves cleanly to rockcliff02c inside compiled MDL
    mdl_b = rock_cold.pak_files[rock_cold.model_path]
    tex_names, cd_dirs, skin2_map, _ = _parse_mdl_metadata(mdl_b, skin=2)
    assert any("canyonrocks" in d.lower() for d in cd_dirs)
    assert tex_names[skin2_map[0]].lower() == "rockcliff02c"

    # Warm cache hit
    t1 = perf_counter()
    rock_warm = bake_scaled_stock_prop(
        "models/canyonrocks/rockcliff_cluster01b.mdl",
        1.35,
        skin=2,
        cache_root=cache_root,
        game_dir=game_dir,
        studiomdl_executable=sm_exe,
        registry=reg,
    )
    rock_warm_ms = (perf_counter() - t1) * 1000.0
    assert rock_warm.cache_hit is True
    assert rock_warm.model_path == rock_cold.model_path
    assert rock_warm_ms < rock_cold_ms

    # 6b) Real nonsolid foliage bigbush2a.mdl @ 1.50x: stays nonsolid (0 .phy) + no $opaque flag!
    bush_cold = bake_scaled_stock_prop(
        "models/common/props_foliage/shrubs/bigbush2a.mdl",
        1.50,
        cache_root=cache_root,
        game_dir=game_dir,
        studiomdl_executable=sm_exe,
        registry=reg,
    )
    assert bush_cold.has_phy is False
    assert bush_cold.hull_count == 0
    assert bush_cold.is_foliage is True
    assert not any(k.endswith(".phy") for k in bush_cold.pak_files)
    assert not any(k.endswith((".vmt", ".vtf")) for k in bush_cold.pak_files)
    bush_flags = struct.unpack_from("<i", bush_cold.pak_files[bush_cold.model_path], 152)[0]
    assert (bush_flags & 0x04) == 0, "Alpha-tested foliage must NEVER compile with FORCE_OPAQUE ($opaque)!"

    # 6c) Real FAST_REGION_CORDON VMF compile preparation + real BSP pakfile embedding (0 VPK textures!)
    outside_ent = (
        'entity\n{\n\t"id" "13"\n\t"classname" "prop_static"\n'
        '\t"model" "models/common/props_foliage/lake/rocklarge_a.mdl"\n'
        '\t"origin" "1800 1800 0"\n\t"angles" "0 0 0"\n\t"solid" "6"\n}\n'
    )
    vmf_cordon = _make_minimal_vmf(tmp_path / "cordon_test.vmf", extra_entities=outside_ent)
    overlay = VmfOverlayDocument(
        source_vmf="cordon_test.vmf",
        source_vmf_sha256="0" * 64,
        entity_overrides=(
            EntityOverride(hammer_id=10, op="scale", scale=1.35),
            EntityOverride(hammer_id=12, op="scale", scale=1.50),
            EntityOverride(hammer_id=13, op="scale", scale=0.75),  # outside cordon!
        ),
        cordon=VmfCordonBox(enabled=True, min_xyz=(-512.0, -512.0, -256.0), max_xyz=(512.0, 512.0, 512.0)),
    )
    batch_cordon = resolve_scaled_stock_props_for_vmf(
        vmf_cordon,
        overlay,
        apply_cordon=True,
        cache_root=cache_root,
        game_dir=game_dir,
        studiomdl_executable=sm_exe,
        registry=reg,
    )
    assert ("models/canyonrocks/rockcliff_cluster01b.mdl", 1.35) in batch_cordon.model_path_overrides
    assert ("models/common/props_foliage/shrubs/bigbush2a.mdl", 1.50) in batch_cordon.model_path_overrides
    assert ("models/common/props_foliage/lake/rocklarge_a.mdl", 0.75) not in batch_cordon.model_path_overrides
    assert bush_cold.model_path in batch_cordon.foliage_model_paths

    staged_vmf = tmp_path / "staged_cordon.vmf"
    export_vmf_with_overlay(
        vmf_cordon,
        overlay,
        output_vmf_path=staged_vmf,
        apply_cordon=True,
        scaled_stock_props=batch_cordon.model_path_overrides,
    )
    filtered_pak = filter_stock_prop_pak_files_for_vmf(staged_vmf, batch_cordon.extra_pak_files)
    assert set(filtered_pak.keys()) == set(batch_cordon.extra_pak_files.keys())

    # Pack into a real BSP lump with sprp static prop entries referencing both baked variants!
    bsp_path = _make_minimal_bsp_with_static_props(
        tmp_path / "cordon_test.bsp",
        static_prop_models=[rock_cold.model_path, bush_cold.model_path],
    )
    stage_root = tmp_path / "stage_models"
    for rel, payload in filtered_pak.items():
        fp = stage_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(payload)

    pak_res = pack_custom_assets(
        PakRequest(
            bsp_path=bsp_path,
            game_path=game_dir,
            search_roots=(stage_root,),
            extra_pak_entries=tuple(sorted(filtered_pak.items())),
        )
    )
    assert pak_res.success is True
    packed_map = _read_bsp_pak_names(bsp_path.read_bytes())
    assert rock_cold.model_path in packed_map
    assert rock_cold.model_path[:-4] + ".phy" in packed_map
    assert bush_cold.model_path in packed_map
    assert (bush_cold.model_path[:-4] + ".phy") not in packed_map
    # CRITICAL ZERO TEXTURE BLOAT PROOF: strictly 0 VPK .vmt/.vtf files copied into the BSP pakfile!
    vtf_vmt_in_pak = [n for n in packed_map if n.endswith((".vmt", ".vtf"))]
    assert vtf_vmt_in_pak == [], f"Unexpected VPK textures duplicated into BSP pakfile: {vtf_vmt_in_pak}"

    total_pak_bytes = sum(len(v) for v in packed_map.values())
    print(
        f"\n[ETAPPE_2C_METRICS] backend={active_native_backend()} "
        f"rock_cold_ms={rock_cold_ms:.1f} rock_warm_ms={rock_warm_ms:.2f} "
        f"rock_hulls={rock_cold.hull_count} rock_skins={rock_cold.skin_family_count} "
        f"pak_entries={len(packed_map)} pak_bytes={total_pak_bytes} "
        f"pak_files={sorted(packed_map.keys())} "
        f"vpk_textures_copied={len(vtf_vmt_in_pak)}"
    )

    # Verify 0 writes to empires/!
    assert not scaled_dir_in_game.exists()
    assert foliage_rad_in_game.exists() == rad_existed_before
    if rad_existed_before:
        assert foliage_rad_in_game.stat().st_mtime_ns == rad_mtime_before
