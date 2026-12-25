"""Comprehensive native verification suite for Mapire 3.0 Schritt 2 (Etappen 2A–2D).

Covers every acceptance gate under ``MAPIRE_BACKEND=native MAPIRE_REQUIRE_NATIVE=1``:
- **2A.1**: Real ``.phy`` multi-hull collision extraction into pure ``core/`` geometry
  and ``CompositeBVH`` so ``be_heavy`` drives smoothly through drive-through ``.mprefab``s
  (synthetic archway + real ``alpine_avalanche_gallery_01`` & ``alpine_viaduct_bridge_01``)
  in pure procedural mode with 0 stucks while solid pillars/walls still block.
- **2A.2 & 2A.3**: Atomic ``mapire_save_checkpoint`` RPC (main + named snapshot without
  re-pointing), ``has_unsaved_changes`` lifecycle (``False -> Mutation -> True ->
  Checkpoint -> False``), and tiered bridge timeouts (``30s / 75s / 180s`` + escalation).
- **2B**: Lossless ``scene_revision`` delta transport (1,200+ entity scene, ``>75%``
  payload reduction), 3D sector focus, Undo/Rollback delta, map-switch fallback,
  ``compact_receipt`` + ACID rollback error diagnostics, and Screenshot SHA-256 hash gate.
- **2C**: Pure-core 3D Dirty-Box ``SpatialProbeCache`` + ``EditorSession`` invalidation:
  SW mutation keeps NW tank route & build yard at ``cache_hit=True`` (``< 1 ms``),
  NW route mutation evicts NW immediately matching ``force_recompute=True``, and
  ``Ctrl+Z`` Undo cleanly invalidates too (Procedural + VMF-Overlay).
- **2D**: All 4 deterministic ``build_recipes`` (``fortified_parapet_line``,
  ``bunker_emplacement``, ``cleared_build_yard``, ``armored_seeder_gate``) with
  ``mirror_180=True``, 1-Undo ``Ctrl+Z``, 0 VIS splitters, 0 leaks, and
  ``clearance_gauge == PASS`` (Procedural + VMF-Overlay).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from core.analysis import analyze_scene
from core.agent_context import build_live_context_payload
from core.agent_guardians import run_studio_guardians_for_procedural, run_studio_guardians_for_vmf
from core.agent_procedural_batch import validate_and_build_procedural_batch
from core.agent_scene_batch import validate_and_build_vmf_batch
from core.agent_tactics_probe import probe_tactics_and_vehicle
from core.build_recipes import BUILD_RECIPE_NAMES, expand_build_recipe_ops
from core.convex_brush import make_box_brush
from core.convex_brush_commands import ReplaceConvexBrushes
from core.layout import ManualProp, Resource
from core.live_bridge_protocol import (
    BRIDGE_TIMEOUT_SECONDS,
    BridgeTimeoutClass,
    classify_bridge_timeout,
    resolve_bridge_timeout_s,
)
from core.mprefab import MprefabDefinition, MprefabInstance
from core.mprefab_collision import MprefabCollisionHull
from core.project_state import ProjectState
from core.scene.interfaces import SceneAnchors, SceneBounds, SceneObject, TriangleMeshData
from core.scene.overlay import AddedEntity, VmfOverlayDocument
from core.scene.vmf_backend import VmfBaseSceneData, VmfLoadStats, VmfOverlaySceneBackend
from core.scene.vmf_displacements import VmfDisplacementPatch
from core.scene_snapshot import build_vmf_inventory_snapshot
from core.spatial_probe_cache import SpatialProbeCache, aabb_intersects
from core.terrain.generator import generate_terrain
from core.terrain.heightfield import HeightField
from core.terrain_settings import SculptFalloff, SculptKind, SculptStroke, TerrainSettings, TerrainStyle
from source.mprefab_bundle import load_mprefab_bundle
from source.vmf_scene_io_types import VmfSceneLoadResult
from tools.mcp_delta_tracker import McpDeltaTracker
from tools.mcp_router import MapireMcpRouter
from ui.editor_session import EditorSession
from ui.project_controller import ProjectController
from ui.scene_controller import SceneController


# ---------------------------------------------------------------- Helpers


def _box_hull(
    hull_id: int,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> MprefabCollisionHull:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    )
    tris = (
        (0, 2, 1), (0, 3, 2),  # -Z
        (4, 5, 6), (4, 6, 7),  # +Z
        (0, 1, 5), (0, 5, 4),  # -Y
        (2, 3, 7), (2, 7, 6),  # +Y
        (0, 4, 7), (0, 7, 3),  # -X
        (1, 2, 6), (1, 6, 5),  # +X
    )
    return MprefabCollisionHull(vertices_hu=verts, triangles=tris, bounds_min_hu=bmin, bounds_max_hu=bmax)


def _make_disp_vmf_backend(
    tmp_path: Path,
    *,
    name: str = "step2_vmf_test",
    half_extent: float = 4096.0,
    bump_fn=None,
    extra_objects: tuple[SceneObject, ...] = (),
) -> VmfOverlaySceneBackend:
    """Build a synthetic sealed VMF scene with a Power-3 displacement grid & optional bumps."""
    size = 9  # Power 3 (9x9)
    xs = np.linspace(-half_extent, half_extent, size, dtype=np.float32)
    ys = np.linspace(-half_extent, half_extent, size, dtype=np.float32)
    verts_list: list[list[float]] = []
    for y in ys:
        for x in xs:
            z = float(bump_fn(float(x), float(y))) if bump_fn is not None else 0.0
            verts_list.append([float(x), float(y), z])
    verts = np.asarray(verts_list, dtype=np.float32)
    tris: list[list[int]] = []
    for r in range(size - 1):
        for c in range(size - 1):
            v00 = r * size + c
            v10 = v00 + 1
            v01 = v00 + size
            v11 = v01 + 1
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    idx = np.asarray(tris, dtype=np.int32)
    n_t = int(idx.shape[0])
    mesh = TriangleMeshData(
        vertices=verts,
        indices=idx,
        vertex_normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (verts.shape[0], 1)),
        vertex_alphas=np.zeros((verts.shape[0],), dtype=np.float32),
        surface_kinds=np.full((n_t,), TriangleMeshData.KIND_DISPLACEMENT, dtype=np.uint8),
        source_ids=np.full((n_t,), 101, dtype=np.int32),
    )
    patch = VmfDisplacementPatch(
        side_id=101, size=size, power=3, vertex_start=0, base_normal=(0.0, 0.0, 1.0), material_name="nature/blendgrassgravel001a"
    )
    vmf_path = tmp_path / f"{name}.vmf"
    vmf_path.write_text("// synthetic test VMF\n", encoding="utf-8")
    base_objs = (
        SceneObject(
            object_id="hammer:1",
            kind="spawn",
            classname="info_player_imp",
            origin=(0.0, 0.0, 64.0),
            hammer_id=1,
        ),
        *extra_objects,
    )
    z_min = float(verts[:, 2].min()) - 256.0
    z_max = float(verts[:, 2].max()) + 1024.0
    z_grid = verts[:, 2].reshape((size, size)).astype(np.float64)
    hf = HeightField(
        values=z_grid,
        world_width_hu=2.0 * half_extent,
        world_height_hu=2.0 * half_extent,
    )
    base = VmfBaseSceneData(
        scene_name=name,
        source_vmf_path=str(vmf_path),
        source_vmf_sha256="0" * 64,
        bounds=SceneBounds(-half_extent, half_extent, -half_extent, half_extent, z_min, z_max),
        mesh=mesh,
        primary_heightfield=hf,
        objects=base_objs,
        anchors=SceneAnchors(),
        inspection_volumes=(),
        warnings=(),
        stats=VmfLoadStats(),
        displacement_patches=(patch,),
    )
    return VmfOverlaySceneBackend(base)


# ---------------------------------------------------------------- ETAPPE 2A TESTS


def test_2a1_phy_multi_hull_drive_through_procedural_mode() -> None:
    """Etappe 2A.1: be_heavy drives cleanly through multi-hull .mprefab archway in procedural mode (0 stucks)."""
    arch_hulls = (
        _box_hull(0, (-128.0, -320.0, 0.0), (128.0, -200.0, 320.0)),   # right pillar
        _box_hull(1, (-128.0, 200.0, 0.0), (128.0, 320.0, 320.0)),     # left pillar
        _box_hull(2, (-128.0, -320.0, 240.0), (128.0, 320.0, 320.0)),  # overhead lintel (400x240 clear opening)
    )
    arch_def = MprefabDefinition(
        asset_id="test_multi_hull_arch",
        bundle_path="test_multi_hull_arch.mprefab",
        model_path="models/mapire_custom/test_multi_hull_arch/test_multi_hull_arch.mdl",
        bounds_min_hu=(-128.0, -320.0, 0.0),
        bounds_max_hu=(128.0, 320.0, 320.0),
        collision_hulls=arch_hulls,
    )
    assert len(arch_def.collision_hull_bounds_hu) == 3

    st = ProjectState(
        map_name="phy_multihull_proc",
        map_width_hu=4096.0,
        map_height_hu=4096.0,
        seed=11,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
        mprefab_definitions=(arch_def,),
        mprefab_instances=(
            MprefabInstance(instance_id="arch_01", asset_id="test_multi_hull_arch", x=0.0, y=0.0, yaw_degrees=0.0),
        ),
    )
    tr = generate_terrain(st)

    # Drive straight through the 400x240 HU opening -> MUST PASS with 0 stucks!
    thru = probe_tactics_and_vehicle(
        project_state=st,
        terrain_result=tr,
        start_xy=(-600.0, 0.0),
        goal_xy=(600.0, 0.0),
        unit="be_heavy",
        include_check_report=False,
    )["drive_probe"]
    assert thru["reached_goal"] is True, f"be_heavy blocked by hollow multi-hull archway: {thru}"
    assert thru["stuck"] is False

    # Drive straight into the solid left pillar (y=260) -> MUST BLOCK!
    pillar = probe_tactics_and_vehicle(
        project_state=st,
        terrain_result=tr,
        start_xy=(-600.0, 260.0),
        goal_xy=(600.0, 260.0),
        unit="be_heavy",
        include_check_report=False,
    )["drive_probe"]
    assert pillar["reached_goal"] is False, f"be_heavy drove through solid pillar: {pillar}"


def test_2a1_real_forge_gallery_and_viaduct_multi_hull_procedural() -> None:
    """Etappe 2A.1: Real alpine_avalanche_gallery_01 & alpine_viaduct_bridge_01 .phy hulls in procedural mode."""
    forge_dist = Path(__file__).resolve().parents[2] / "mapire-asset-forge" / "dist"
    gal_path = forge_dist / "alpine_avalanche_gallery_01.mprefab"
    bridge_path = forge_dist / "alpine_viaduct_bridge_01.mprefab"
    if not (gal_path.is_file() and bridge_path.is_file()):
        pytest.skip("External mapire-asset-forge/dist .mprefab bundles not present.")

    gal_def = load_mprefab_bundle(gal_path).definition
    br_def = load_mprefab_bundle(bridge_path).definition
    assert len(gal_def.collision_hulls) > 1
    assert len(br_def.collision_hulls) > 1

    # 1) Drive be_heavy cleanly through alpine_avalanche_gallery_01 in procedural mode
    st_gal = ProjectState(
        map_name="gallery_proc",
        map_width_hu=4096.0,
        map_height_hu=4096.0,
        seed=5,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
        mprefab_definitions=(gal_def,),
        mprefab_instances=(MprefabInstance(instance_id="gal_1", asset_id=gal_def.asset_id, x=0.0, y=0.0, yaw_degrees=0.0),),
    )
    res_gal = probe_tactics_and_vehicle(
        project_state=st_gal,
        terrain_result=generate_terrain(st_gal),
        start_xy=(-700.0, 0.0),
        goal_xy=(700.0, 0.0),
        unit="be_heavy",
        include_check_report=False,
    )["drive_probe"]
    assert res_gal["reached_goal"] is True and res_gal["stuck"] is False, f"Gallery drive failed: {res_gal}"

    # 2) Drive be_heavy cleanly over alpine_viaduct_bridge_01 spanning a lowered ravine
    st_br = ProjectState(
        map_name="bridge_proc",
        map_width_hu=4096.0,
        map_height_hu=4096.0,
        seed=6,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.FLAT,
            sculpt_strokes=(
                SculptStroke(
                    kind=SculptKind.LOWER,
                    points=(
                        __import__("core.layout", fromlist=["Point2D"]).Point2D(0.0, -500.0),
                        __import__("core.layout", fromlist=["Point2D"]).Point2D(0.0, 500.0),
                    ),
                    radius_hu=260.0,
                    strength=380.0,
                    falloff=SculptFalloff.SOFT,
                ),
            ),
        ),
        mprefab_definitions=(br_def,),
        mprefab_instances=(
            MprefabInstance(
                instance_id="bridge_1",
                asset_id=br_def.asset_id,
                x=0.0,
                y=0.0,
                yaw_degrees=0.0,
                z_offset_hu=380.0,
            ),
        ),
    )
    res_br = probe_tactics_and_vehicle(
        project_state=st_br,
        terrain_result=generate_terrain(st_br),
        start_xy=(-900.0, 0.0),
        goal_xy=(900.0, 0.0),
        unit="be_heavy",
        include_check_report=False,
    )["drive_probe"]
    assert res_br["reached_goal"] is True and res_br["stuck"] is False, f"Bridge drive failed: {res_br}"


def test_2a2_atomic_save_checkpoint_and_unsaved_changes_cycle_and_timeouts(tmp_path: Path) -> None:
    """Etappe 2A.2 & 2A.3: Atomic save_checkpoint + has_unsaved_changes cycle + tiered timeouts."""
    be = _make_disp_vmf_backend(tmp_path, name="ckpt_map")
    pc = ProjectController(ProjectState(map_name="ckpt_base", map_width_hu=4096.0, map_height_hu=4096.0, seed=1))
    sc = SceneController(pc)
    sidecar = tmp_path / "ckpt_map.mapire.json"
    sc.commit_loaded_vmf_scene(VmfSceneLoadResult(backend=be, analysis_report=analyze_scene(be), sidecar_path=sidecar))
    sess = EditorSession(pc, sc)

    def _ctx():
        return build_live_context_payload(
            mode="vmf_overlay",
            document_path=str(be.base_data.source_vmf_path),
            map_name="ckpt_map",
            is_dirty=sess.is_dirty,
            revision_id=str(sess.scene_revision),
            camera={"pos": [0.0, 0.0, 256.0], "yaw": 0.0, "pitch": 0.0},
            bounds_xy=(-4096.0, 4096.0, -4096.0, 4096.0),
            vmf_backend=sc.vmf_backend,
            scene_revision=sess.scene_revision,
            last_saved_revision=sess.last_saved_revision,
            overlay_path=str(sess.overlay_path) if sess.overlay_path else None,
        )

    # Initial save sets baseline -> has_unsaved_changes == False
    save0 = sc.save_checkpoint(path=sidecar)
    assert save0["ok"] is True and sidecar.is_file()
    ctx0 = _ctx()
    assert ctx0["has_unsaved_changes"] is False
    assert ctx0["last_saved_revision"] == sess.scene_revision
    assert ctx0["overlay_path"] == str(sidecar)

    # Mutate scene via batch -> has_unsaved_changes == True
    next_doc, _ = validate_and_build_vmf_batch(
        sc.vmf_backend,
        [{"op": "create_convex_brush", "brush_id": "ckpt_b1", "bounds_min": [0, 0, 0], "bounds_max": [128, 128, 128]}],
    )
    sc.vmf_backend.apply_overlay(next_doc)
    sc.notify_vmf_overlay_mutated()
    ctx1 = _ctx()
    assert ctx1["has_unsaved_changes"] is True

    # Atomic checkpoint with label -> writes main + <stem>.checkpoint_etappe1.mapire.json without re-pointing!
    save1 = sc.save_checkpoint(checkpoint_label="etappe1")
    ckpt_path = Path(save1["checkpoint_path"])
    assert ckpt_path.name == "ckpt_map.checkpoint_etappe1.mapire.json"
    assert ckpt_path.is_file() and sidecar.is_file()
    assert sess.overlay_path == sidecar  # active file NOT re-pointed!
    assert json.loads(ckpt_path.read_text(encoding="utf-8"))["source_vmf_sha256"] == "0" * 64

    ctx2 = _ctx()
    assert ctx2["has_unsaved_changes"] is False
    assert ctx2["last_saved_revision"] == sess.scene_revision

    with pytest.raises(ValueError):
        sc.save_checkpoint(checkpoint_label="../escape")

    # Etappe 2A.3: Tiered bridge timeout classes & batch auto-escalation
    assert classify_bridge_timeout("get_live_context") is BridgeTimeoutClass.FAST_QUERY
    assert resolve_bridge_timeout_s("get_live_context") == BRIDGE_TIMEOUT_SECONDS[BridgeTimeoutClass.FAST_QUERY] == 30.0
    assert classify_bridge_timeout("apply_scene_batch", {"operations": [{"op": "create_convex_brush"}]}) is BridgeTimeoutClass.SCENE_BATCH
    assert resolve_bridge_timeout_s("apply_scene_batch", {"operations": [{"op": "create_convex_brush"}]}) == 75.0
    assert classify_bridge_timeout("scale_prop") is BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE
    assert resolve_bridge_timeout_s("audit_and_compile") == 180.0
    assert classify_bridge_timeout(
        "apply_scene_batch", {"operations": [{"op": "scale_prop", "scale": 1.25}]}
    ) is BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE
    assert resolve_bridge_timeout_s(
        "apply_scene_batch", {"operations": [{"op": "replace_blockout_with_model", "glb_path": "x.glb"}]}
    ) == 180.0


# ---------------------------------------------------------------- ETAPPE 2B TESTS


def test_2b_delta_tracker_1200_entities_compact_receipt_and_sha256_gate(tmp_path: Path) -> None:
    """Etappe 2B: Revision-delta (>75% reduction on 1,200+ entities), Undo delta, compact receipt & SHA-256 gate."""
    extra_objs = tuple(
        SceneObject(
            object_id=f"hammer:{100 + i}",
            kind="prop",
            classname="prop_static",
            origin=(-3600.0 + (i % 40) * 180.0, -3600.0 + (i // 40) * 180.0, 0.0),
            model="models/props_foliage/tree_pine01.mdl",
            hammer_id=100 + i,
        )
        for i in range(1200)
    )
    be = _make_disp_vmf_backend(tmp_path, name="delta_1200", extra_objects=extra_objs)
    tracker = McpDeltaTracker()

    # 1) Full snapshot at rev 0
    snap0 = build_vmf_inventory_snapshot(be, scene_revision=0, document_path=str(be.base_data.source_vmf_path))
    assert snap0.item_count >= 1201
    full_env = tracker.apply_delta_or_focus(
        "mapire_get_scene_and_pockets", {"ok": True, "mode": "vmf_overlay"}, snap0, since_revision=None, full_snapshot=True
    )
    assert full_env["delta_mode"] == "full_snapshot"
    full_bytes = len(json.dumps(full_env, separators=(",", ":")))

    # 2) Mutate 2 entities -> since_revision="auto" returns compact delta (>75% reduction!)
    doc1, _ = validate_and_build_vmf_batch(
        be,
        [
            {"op": "create_convex_brush", "brush_id": "delta_b1", "bounds_min": [100, 100, 0], "bounds_max": [228, 228, 128]},
            {"op": "delete", "kind": "entity", "item_id": "hammer:100"},
        ],
    )
    be.apply_overlay(doc1)
    snap1 = build_vmf_inventory_snapshot(be, scene_revision=1, document_path=str(be.base_data.source_vmf_path))
    delta_env = tracker.apply_delta_or_focus(
        "mapire_get_scene_and_pockets", {"ok": True, "mode": "vmf_overlay"}, snap1, since_revision="auto", full_snapshot=False
    )
    assert delta_env["delta_mode"] == "revision_delta"
    assert delta_env["base_revision"] == 0 and delta_env["current_revision"] == 1
    assert any(it["id"] == "delta_b1" for it in delta_env["added"])
    assert "entity:hammer:100" in delta_env["removed_ids"]
    assert delta_env["touched_bounds_hu"] is not None
    delta_bytes = len(json.dumps(delta_env, separators=(",", ":")))
    reduction_pct = (1.0 - delta_bytes / full_bytes) * 100.0
    assert reduction_pct > 90.0, f"Expected >75% reduction, got {reduction_pct:.1f}%"

    # 3) Sector focus bounds filters full snapshot cleanly
    focused = tracker.apply_delta_or_focus(
        "mapire_get_scene_and_pockets",
        {"ok": True, "mode": "vmf_overlay"},
        snap1,
        since_revision=None,
        full_snapshot=True,
        focus_bounds_hu=(0.0, 0.0, -128.0, 400.0, 400.0, 256.0),
    )
    assert focused["delta_mode"] == "full_snapshot"
    assert focused["focused_item_count"] < 20 and focused["total_item_count"] >= 1200

    # 4) Undo/Rollback -> delta reports removal of delta_b1 and restoration of hammer:100
    be.undo()
    snap2 = build_vmf_inventory_snapshot(be, scene_revision=2, document_path=str(be.base_data.source_vmf_path))
    undo_delta = tracker.apply_delta_or_focus(
        "mapire_get_scene_and_pockets", {"ok": True, "mode": "vmf_overlay"}, snap2, since_revision="auto", full_snapshot=False
    )
    assert undo_delta["delta_mode"] == "revision_delta"
    assert "convex_brush:delta_b1" in undo_delta["removed_ids"]
    assert any(it["id"] == "hammer:100" for it in undo_delta["added"])

    # 5) Unknown revision or map switch falls back cleanly to full_snapshot
    unknown_fb = tracker.apply_delta_or_focus(
        "mapire_get_scene_and_pockets", {"ok": True, "mode": "vmf_overlay"}, snap2, since_revision=999, full_snapshot=False
    )
    assert unknown_fb["delta_mode"] == "full_snapshot"

    # 6) Compact batch receipt strips bulky geometry echoes while preserving full diagnostics on rollback error
    raw_ok = {
        "ok": True,
        "scene_revision": 1,
        "applied_op_count": 1,
        "created_ids": ["delta_b1"],
        "modified_ids": [],
        "deleted_ids": [],
        "touched_bounds_hu": [100, 100, 0, 228, 228, 128],
        "symmetry_ok": True,
        "vis_splitter_delta": 0,
        "results": [{"step": 0, "op": "create_convex_brush", "brush_id": "delta_b1", "brush": {"faces": [1] * 200}}],
    }
    compact_ok = tracker.build_batch_receipt(
        raw_ok, compact_receipt=True, before_snapshot=snap0, after_snapshot=snap1
    )
    assert compact_ok["compact_receipt"] is True
    assert "brush" not in compact_ok["results"][0]
    assert compact_ok["results"][0]["brush_id"] == "delta_b1"
    raw_err = {"ok": False, "error_code": "BATCH_VALIDATION_FAILED", "step_index": 2, "error": "Detailed ACID rollback diagnostics"}
    assert tracker.build_batch_receipt(raw_err, compact_receipt=True, before_snapshot=snap0, after_snapshot=snap1) == raw_err

    # 7) Screenshot SHA-256 hash gate (unchanged=True on identical frame, unchanged=False after visible change)
    img_path = tmp_path / "shot_01.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nFRAME_A_PIXEL_BYTES")
    cap1 = tracker.apply_screenshot_hash_gate(
        {"ok": True, "views": [{"view_id": "main_view", "png_path": str(img_path), "size_px": [960, 540], "camera": {"pos": [0, 0, 100]}}]},
        scene_key=snap1.scene_key,
        skip_unchanged=True,
        scene_revision=1,
    )
    assert cap1["views"][0]["unchanged"] is False
    assert cap1["views"][0]["png_path"] == str(img_path)
    sha_a = cap1["views"][0]["sha256"]

    cap2 = tracker.apply_screenshot_hash_gate(
        {"ok": True, "views": [{"view_id": "main_view", "png_path": str(img_path), "size_px": [960, 540], "camera": {"pos": [0, 0, 100]}}]},
        scene_key=snap1.scene_key,
        skip_unchanged=True,
        scene_revision=2,
    )
    assert cap2["views"][0]["unchanged"] is True
    assert cap2["views"][0]["sha256"] == sha_a
    assert cap2["views"][0]["since_revision"] == 1
    assert "png_path" not in cap2["views"][0]

    img_path.write_bytes(b"\x89PNG\r\n\x1a\nFRAME_B_VISIBLE_MUTATION")
    cap3 = tracker.apply_screenshot_hash_gate(
        {"ok": True, "views": [{"view_id": "main_view", "png_path": str(img_path), "size_px": [960, 540], "camera": {"pos": [0, 0, 100]}}]},
        scene_key=snap1.scene_key,
        skip_unchanged=True,
        scene_revision=3,
    )
    assert cap3["views"][0]["unchanged"] is False
    assert cap3["views"][0]["sha256"] != sha_a
    assert cap3["views"][0]["png_path"] == str(img_path)


# ---------------------------------------------------------------- ETAPPE 2C TESTS


def test_2c_dirty_box_spatial_probe_cache_sw_isolation_nw_invalidation_and_undo() -> None:
    """Etappe 2C: SW edit keeps NW route on cache_hit=True (<1ms); NW edit & Ctrl+Z invalidate losslessly."""
    st = ProjectState(
        map_name="dirty_box_proc",
        map_width_hu=12288.0,
        map_height_hu=12288.0,
        seed=19,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    pc = ProjectController(st)
    pc.replace_terrain(generate_terrain(st))
    sess = EditorSession(pc)

    nw_route = {"start_xy": (-2500.0, 1400.0), "goal_xy": (-1500.0, 1400.0), "unit": "be_heavy"}
    nw_yard = [{"building_kind": "barracks", "faction": "BE", "x": -2000.0, "y": 2800.0, "profile": "empires_ingame"}]

    # 1) Cold probe in NW
    r_cold = probe_tactics_and_vehicle(
        project_state=pc.state,
        terrain_result=pc.terrain_result,
        **nw_route,
        build_probes=nw_yard,
        include_check_report=False,
        spatial_cache=sess.spatial_probe_cache,
        scene_revision=sess.scene_revision,
    )
    assert r_cold["cache_hit"] is False
    assert r_cold["drive_probe"]["reached_goal"] is True
    assert r_cold["build_probes"][0]["fits"] is True

    # 2) Mutate far away in SW sector -> NW tank route AND NW build probe MUST remain cache_hit=True (< 1 ms)!
    sw_wall = make_box_brush("sw_wall", (-2800, -2800, -64), (-2600, -2600, 256), target_class="func_detail")
    pc.execute(ReplaceConvexBrushes((sw_wall,)))

    t0 = time.perf_counter()
    r_warm = probe_tactics_and_vehicle(
        project_state=pc.state,
        terrain_result=pc.terrain_result,
        **nw_route,
        build_probes=nw_yard,
        include_check_report=False,
        spatial_cache=sess.spatial_probe_cache,
        scene_revision=sess.scene_revision,
    )
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert r_warm["cache_hit"] is True
    assert r_warm["drive_probe"]["cache_hit"] is True
    assert r_warm["build_probes"][0]["cache_hit"] is True
    assert warm_ms < 1.0, f"Expected Dirty-Box cache hit < 1 ms, got {warm_ms:.3f} ms"

    # 3) Mutate ON the NW tank route -> ONLY the NW tank route is invalidated; NW build yard at y=2800 stays cached!
    nw_blocker = make_box_brush("nw_blocker", (-2064, 1250, -64), (-1936, 1550, 256), target_class="func_detail")
    pc.execute(ReplaceConvexBrushes((sw_wall, nw_blocker)))
    assert sess.spatial_probe_cache.entry_count == 1  # build yard survived, drive route evicted!

    r_after = probe_tactics_and_vehicle(
        project_state=pc.state,
        terrain_result=pc.terrain_result,
        **nw_route,
        build_probes=nw_yard,
        include_check_report=False,
        spatial_cache=sess.spatial_probe_cache,
        scene_revision=sess.scene_revision,
    )
    r_forced = probe_tactics_and_vehicle(
        project_state=pc.state,
        terrain_result=pc.terrain_result,
        **nw_route,
        build_probes=nw_yard,
        include_check_report=False,
        spatial_cache=sess.spatial_probe_cache,
        force_recompute=True,
        scene_revision=sess.scene_revision,
    )
    assert r_after["drive_probe"]["cache_hit"] is False
    assert r_after["build_probes"][0]["cache_hit"] is True
    assert r_after["drive_probe"]["reached_goal"] is False
    assert r_after["drive_probe"]["reached_goal"] == r_forced["drive_probe"]["reached_goal"]
    assert r_after["drive_probe"]["final_position_hu"] == r_forced["drive_probe"]["final_position_hu"]

    # 4) Ctrl+Z Undo removes nw_blocker -> immediately invalidates the NW tank route!
    pc.undo()
    assert sess.spatial_probe_cache.entry_count == 1  # drive route evicted on Undo, yard kept
    r_undo = probe_tactics_and_vehicle(
        project_state=pc.state,
        terrain_result=pc.terrain_result,
        **nw_route,
        include_check_report=False,
        spatial_cache=sess.spatial_probe_cache,
        scene_revision=sess.scene_revision,
    )
    assert r_undo["cache_hit"] is False
    assert r_undo["drive_probe"]["reached_goal"] is True


def test_2c_dirty_box_cache_vmf_overlay_and_map_reload(tmp_path: Path) -> None:
    """Etappe 2C: SpatialProbeCache works identically in VMF-Overlay mode and clears globally on reload."""
    be = _make_disp_vmf_backend(tmp_path, name="dirty_vmf")
    pc = ProjectController(ProjectState(map_name="base", map_width_hu=4096.0, map_height_hu=4096.0, seed=1))
    sc = SceneController(pc)
    sc.commit_loaded_vmf_scene(
        VmfSceneLoadResult(backend=be, analysis_report=analyze_scene(be), sidecar_path=tmp_path / "dirty_vmf.mapire.json")
    )
    sess = EditorSession(pc, sc)

    r1 = probe_tactics_and_vehicle(
        vmf_backend=sc.vmf_backend,
        start_xy=(-2000.0, 1500.0),
        goal_xy=(-1000.0, 1500.0),
        unit="nf_heavy",
        include_check_report=False,
        spatial_cache=sess.spatial_probe_cache,
        scene_revision=sess.scene_revision,
    )
    assert r1["cache_hit"] is False and r1["drive_probe"]["reached_goal"] is True

    # Edit far away in SE -> NW route stays cached!
    d_se, _ = validate_and_build_vmf_batch(
        sc.vmf_backend,
        [{"op": "create_convex_brush", "brush_id": "se_box", "bounds_min": [2000, -2500, 0], "bounds_max": [2200, -2300, 256]}],
    )
    sc.vmf_backend.apply_overlay(d_se)
    sc.notify_vmf_overlay_mutated()

    r2 = probe_tactics_and_vehicle(
        vmf_backend=sc.vmf_backend,
        start_xy=(-2000.0, 1500.0),
        goal_xy=(-1000.0, 1500.0),
        unit="nf_heavy",
        include_check_report=False,
        spatial_cache=sess.spatial_probe_cache,
        scene_revision=sess.scene_revision,
    )
    assert r2["cache_hit"] is True

    # Reload a different VMF -> global cache clear!
    be2 = _make_disp_vmf_backend(tmp_path, name="dirty_vmf_reloaded")
    sc.commit_loaded_vmf_scene(
        VmfSceneLoadResult(backend=be2, analysis_report=analyze_scene(be2), sidecar_path=tmp_path / "dirty_vmf_reloaded.mapire.json")
    )
    assert sess.spatial_probe_cache.entry_count == 0


# ---------------------------------------------------------------- ETAPPE 2D TESTS


def test_2d_all_four_build_recipes_procedural_mirror_180_guardians_clearance_and_1_undo() -> None:
    """Etappe 2D: All 4 build_recipes in procedural mode with mirror_180=True, 0 VIS, 0 leaks, clearance PASS & 1 Ctrl+Z."""
    st = ProjectState(
        map_name="recipes_proc_test",
        map_width_hu=12288.0,
        map_height_hu=12288.0,
        seed=77,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.FLAT,
            sculpt_strokes=(
                # Create a valley on the -Y (right) side of y=1200 to verify valley_side="auto" detection!
                SculptStroke(
                    kind=SculptKind.LOWER,
                    points=(
                        __import__("core.layout", fromlist=["Point2D"]).Point2D(-1400.0, 1000.0),
                        __import__("core.layout", fromlist=["Point2D"]).Point2D(-400.0, 1000.0),
                    ),
                    radius_hu=220.0,
                    strength=160.0,
                ),
            ),
        ),
        resources=(Resource("res_nw", -2600.0, 2600.0), Resource("res_se", 2600.0, -2600.0)),
        manual_props=(
            ManualProp("tree_inside", "tree", -2400.0, 2400.0, 0.0, model_path="models/trees/pine01.mdl"),
            ManualProp("rock_inside_mirror", "rock_medium", 2400.0, -2400.0, 0.0, model_path="models/rocks/rock01.mdl"),
            ManualProp("tree_outside", "tree", 0.0, 4200.0, 0.0, model_path="models/trees/pine01.mdl"),
        ),
        mprefab_definitions=(
            MprefabDefinition(
                asset_id="protected_bunker_mp",
                bundle_path="protected_bunker.mprefab",
                model_path="models/mapire_custom/protected_bunker_mp/protected_bunker_mp.mdl",
                bounds_min_hu=(-64.0, -64.0, 0.0),
                bounds_max_hu=(64.0, 64.0, 128.0),
            ),
        ),
        mprefab_instances=(
            MprefabInstance(instance_id="mp_inside_yard", asset_id="protected_bunker_mp", x=-3450.0, y=3450.0, yaw_degrees=0.0),
        ),
    )
    pc = ProjectController(st)
    pc.replace_terrain(generate_terrain(st))

    recipe_ops = [
        {
            "op": "expand_recipe",
            "recipe": "fortified_parapet_line",
            "mirror_180": True,
            "params": {
                "centerline_hu": [[-1200.0, 1200.0], [-600.0, 1200.0]],
                "valley_side": "auto",
                "style": "convex_concrete",
                "auto_foundation": True,
                "add_playerclip_bevel": True,
            },
        },
        {
            "op": "expand_recipe",
            "recipe": "bunker_emplacement",
            "mirror_180": True,
            "params": {
                "origin_hu": [-1500.0, 400.0, 0.0],
                "facing_yaw_deg": 30.0,
                "footprint_hu": [384.0, 320.0],
                "slit_direction_deg": 30.0,
                "theme": "be",
            },
        },
        {
            "op": "expand_recipe",
            "recipe": "cleared_build_yard",
            "mirror_180": True,
            "params": {
                "center_hu": [-2400.0, 2400.0],
                "size_hu": [2400.0, 2400.0],
                "target_z_hu": 0.0,
                "skirt_width_hu": 384.0,
                "verify_empires_yard": True,
                "faction": "BE",
            },
        },
        {
            "op": "expand_recipe",
            "recipe": "armored_seeder_gate",
            "mirror_180": True,
            "params": {
                "origin_hu": [-800.0, -500.0, 0.0],
                "yaw_deg": 0.0,
                "clear_width_hu": 480.0,
                "clear_height_hu": 282.0,
                "gate_id_prefix": "pass_gate",
            },
        },
    ]

    cmd, step_res = validate_and_build_procedural_batch(pc.state, pc.terrain_result, recipe_ops, summary="All 4 recipes")
    pc.execute(cmd)
    pc.replace_terrain(generate_terrain(pc.state))

    # 1) Valley-side auto-detection picked "right" (-Y valley) for original parapet line
    assert step_res[0]["recipe_details"][0]["valley_side_resolved"] == "right"
    assert any("parapet_pclip" in bid for bid in step_res[0]["created_ids"])

    # 2) Bunker swapped theme be -> nf on mirror_180 & created 16-HU toolsnodraw VIS-sealer core
    assert step_res[1]["recipe_details"][0]["theme"] == "be"
    assert step_res[1]["recipe_details"][1]["theme"] == "nf"

    # 3) Cleared build yard removed decorative trees/rocks inside both mirrored yards while preserving outside tree & .mprefab
    remaining_props = {p.prop_id for p in pc.state.manual_props}
    assert "tree_inside" not in remaining_props
    assert "rock_inside_mirror" not in remaining_props
    assert "tree_outside" in remaining_props
    assert len(pc.state.mprefab_instances) == 1 and pc.state.mprefab_instances[0].instance_id == "mp_inside_yard"
    for yard_info in step_res[2]["recipe_details"]:
        assert yard_info["empires_yard_verification"]["all_fit"] is True

    # 4) Armored seeder gate created 4 split func_door leaves (2 original + 2 mirror) with wait=-1, 1 HU overlap, Red/Gold lights
    doors = [be for be in pc.state.brush_entities if be.classname == "func_door"]
    assert len(doors) == 4
    assert all(d.get_property("wait") == "-1" for d in doors)
    lights = [e for e in pc.state.added_entities if e.classname == "light"]
    assert len(lights) == 4  # 2 per gate (red + gold)

    # 5) 0 VIS splitters & 0 leaks across the entire combined scene!
    guardians = run_studio_guardians_for_procedural(pc.state, pc.terrain_result)
    assert guardians["vis_splitters"]["splitter_count"] == 0, f"VIS splitters: {guardians['vis_splitters']}"
    assert guardians["leak_radar"]["has_leak"] is False, f"Leaks: {guardians['leak_radar']}"

    # 6) clearance_gauge == PASS on BOTH original and mirrored armored_seeder_gate!
    for g_info in step_res[3]["recipe_details"]:
        cg = run_studio_guardians_for_procedural(
            pc.state,
            pc.terrain_result,
            include_vis_splitters=False,
            include_areaportals=False,
            include_leak_radar=False,
            include_tracktrain=False,
            vehicle="be_heavy",
            corridor_origin_hu=g_info["corridor_origin_hu"],
            corridor_forward_xy=g_info["corridor_forward_xy"],
        )["clearance"]
        assert cg["chokepoints"] and cg["chokepoints"][0]["status"] == "PASS"
        assert cg["chokepoints"][0]["clear_width_hu"] >= 479.0
        assert cg["chokepoints"][0]["clear_height_hu"] >= 281.0

    # 7) 1 atomic Ctrl+Z undoes ALL 4 recipes completely!
    pc.undo()
    assert len(pc.state.convex_brushes) == 0
    assert len(pc.state.brush_entities) == 0
    assert len(pc.state.added_entities) == 0
    assert {p.prop_id for p in pc.state.manual_props} == {"tree_inside", "rock_inside_mirror", "tree_outside"}


def test_2d_all_four_build_recipes_vmf_overlay_mode_and_payload_savings(tmp_path: Path) -> None:
    """Etappe 2D: All 4 build_recipes in VMF-Overlay mode (displacement flatten + protected entities + guardians)."""
    extra = (
        SceneObject(object_id="hammer:200", kind="prop", classname="prop_static", origin=(-1800.0, 1800.0, 120.0), model="models/trees/pine01.mdl", hammer_id=200),
        SceneObject(object_id="hammer:201", kind="resource", classname="emp_resource_point", origin=(-1900.0, 1900.0, 120.0), hammer_id=201),
    )
    be = _make_disp_vmf_backend(
        tmp_path,
        name="recipes_vmf",
        half_extent=4096.0,
        bump_fn=lambda x, y: 120.0 if (-2600.0 <= x <= -1000.0 and 1000.0 <= y <= 2600.0) else 0.0,
        extra_objects=extra,
    )
    ops = [
        {"op": "expand_recipe", "recipe": "fortified_parapet_line", "params": {"centerline_hu": [[500.0, 500.0, 0.0], [1100.0, 500.0, 0.0]], "style": "nf_wall"}},
        {"op": "expand_recipe", "recipe": "bunker_emplacement", "params": {"origin_hu": [1200.0, -800.0, 0.0], "facing_yaw_deg": 0.0, "theme": "nf"}},
        {"op": "expand_recipe", "recipe": "cleared_build_yard", "params": {"center_hu": [-1800.0, 1800.0], "size_hu": [2200.0, 2200.0], "target_z_hu": 0.0, "skirt_width_hu": 384.0, "verify_empires_yard": True, "faction": "NF"}},
        {"op": "expand_recipe", "recipe": "armored_seeder_gate", "params": {"origin_hu": [0.0, -1400.0, 0.0], "yaw_deg": 90.0, "clear_width_hu": 480.0, "clear_height_hu": 282.0, "gate_id_prefix": "south_gate"}},
    ]
    nxt_doc, step_res = validate_and_build_vmf_batch(be, ops, summary="VMF 4 recipes")
    be.apply_overlay(nxt_doc)

    # Decorative tree removed, protected emp_resource_point preserved, displacement vertices flattened!
    assert "hammer:200" in step_res[2]["deleted_ids"]
    active_ids = {o.object_id for o in be.objects.active_objects()}
    assert "hammer:200" not in active_ids and "hammer:201" in active_ids
    assert step_res[2]["recipe_details"]["modified_disp_vertices"] > 0
    assert step_res[2]["recipe_details"]["empires_yard_verification"]["all_fit"] is True

    # 0 VIS splitters & clearance_gauge PASS on gate!
    g = run_studio_guardians_for_vmf(
        be,
        include_leak_radar=False,
        vehicle="nf_heavy",
        corridor_origin_hu=step_res[3]["recipe_details"]["corridor_origin_hu"],
        corridor_forward_xy=step_res[3]["recipe_details"]["corridor_forward_xy"],
    )
    assert g["vis_splitters"]["splitter_count"] == 0
    assert g["clearance"]["chokepoints"][0]["status"] == "PASS"

    # 1 atomic Ctrl+Z undoes the entire VMF recipe batch!
    be.undo()
    assert len(be.overlay.convex_brushes) == 0
    assert "hammer:200" in {o.object_id for o in be.objects.active_objects()}

    # Verify expand_recipe achieves massive input-token compression vs raw expanded primitive ops
    expanded_gate = expand_build_recipe_ops("armored_seeder_gate", ops[3]["params"], mirror_180=True)
    raw_bytes = len(json.dumps(expanded_gate, separators=(",", ":")))
    recipe_bytes = len(json.dumps({**ops[3], "mirror_180": True}, separators=(",", ":")))
    assert recipe_bytes < raw_bytes * 0.15, f"Expected >85% recipe compression: {recipe_bytes} vs {raw_bytes}"
    assert set(BUILD_RECIPE_NAMES) == {
        "fortified_parapet_line",
        "bunker_emplacement",
        "cleared_build_yard",
        "armored_seeder_gate",
        "mountain_tunnel_blast_gate",
    }
