"""Tests for Package B MCP workflow boosters (surface/raycast, scene/objects, history, inline images & camera targets)."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, TypeVar

from PySide6.QtWidgets import QApplication
import pytest

from core import (
    Base,
    Faction,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    ensure_valid,
    generate_terrain,
)
from core.live_bridge_protocol import (
    ERR_LOCKED_BY_USER,
    SESSIONS_DIR_ENV_VAR,
    WRITE_BRIDGE_METHODS,
)
from tools.mapire_mcp import MapireMcpServer
from tools.mcp_router import MapireMcpRouter
from ui.main_window import MainWindow
from ui.project_controller import ProjectController

T = TypeVar("T")

_SIMPLE_VMF = """versioninfo
{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}
world
{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_05"
\tsolid
\t{
\t\t"id" "2"
\t\tside
\t\t{
\t\t\t"id" "1"
\t\t\t"plane" "(-1024 1024 0) (1024 1024 0) (1024 -1024 0)"
\t\t\t"material" "CONCRETE/CONCRETEFLOOR001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "2"
\t\t\t"plane" "(-1024 -1024 -64) (1024 -1024 -64) (1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "3"
\t\t\t"plane" "(-1024 1024 0) (-1024 -1024 0) (-1024 -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "4"
\t\t\t"plane" "(1024 1024 -64) (1024 -1024 -64) (1024 -1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "5"
\t\t\t"plane" "(1024 1024 0) (-1024 1024 0) (-1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "6"
\t\t\t"plane" "(-1024 -1024 0) (1024 -1024 0) (1024 -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t}
}
entity
{
\t"id" "10"
\t"classname" "emp_info_params"
\t"origin" "0 0 64"
}
entity
{
\t"id" "11"
\t"classname" "logic_relay"
\t"targetname" "relay_gate_open"
\t"origin" "128 0 64"
\tconnections
\t{
\t\t"OnTrigger" "gate_door_01,Open,,0.5,-1"
\t}
}
"""


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _run_while_pumping_qt(app: QApplication, fn: Callable[[], T], *, timeout_s: float = 15.0) -> T:
    box: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:
            box["error"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        app.processEvents()
        time.sleep(0.005)
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out while pumping Qt events for live bridge call")
    t.join(timeout=1.0)
    app.processEvents()
    if "error" in box:
        raise box["error"]
    return box["value"]


def _flat_state() -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name="emp_paket_b_test",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=17,
            be_base=Base(faction=Faction.BE, x=-2400.0, y=0.0),
            nf_base=Base(faction=Faction.NF, x=2400.0, y=0.0),
            resources=(Resource("res_south", x=0.0, y=-1200.0), Resource("res_north", x=0.0, y=1200.0)),
            symmetry_mode=SymmetryMode.OFF,
            terrain_settings=TerrainSettings(
                style=TerrainStyle.FLAT,
                wall_shape=WallShape.CLIFF,
                terrain_height_hu=512.0,
                wall_roughness_hu=0.0,
                wall_erosion_hu=0.0,
                wall_terrace_hu=0.0,
                edge_ridge_hu=0.0,
                floor_hills_hu=0.0,
                floor_relief_hu=0.0,
                smoothing_sigma_hu=64.0,
                base_pad_radius_hu=1024.0,
            ),
        )
    )


def _make_headless_router(tmp_path: Path) -> MapireMcpRouter:
    return MapireMcpRouter(
        sessions_dir=tmp_path / "empty_sessions",
        default_execution_mode="headless",
        use_catalog_disk_cache=False,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ B2: mapire_sample_surface


def test_b2_sample_surface_vmf_bvh_points_layers_and_raycasts(tmp_path: Path) -> None:
    """Verify exact BVH ground/layer sampling, material/base_solid/brush resolution, and LOS raycasts."""
    vmf_path = tmp_path / "surface_test.vmf"
    vmf_path.write_text(_SIMPLE_VMF, encoding="utf-8")

    router = _make_headless_router(tmp_path)
    try:
        opened = router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})
        assert opened["ok"] is True

        # Place a concrete wall ConvexBrush from x=[-64,64], y=[-256,256], z=[0,128]
        batch = router.call_tool(
            "mapire_apply_scene_batch",
            {
                "operations": [
                    {
                        "op": "create_convex_brush",
                        "brush_id": "wall_01",
                        "bounds_min": [-64.0, -256.0, 0.0],
                        "bounds_max": [64.0, 256.0, 128.0],
                        "material": "brick/brickwall001a",
                    }
                ]
            },
        )
        assert batch["ok"] is True

        res = router.call_tool(
            "mapire_sample_surface",
            {
                "points_xy": [
                    [512.0, 0.0],  # base VMF floor
                    [0.0, 0.0],  # top of wall_01 (z=128)
                    [0.0, 0.0, 20.0],  # lower floor layer via ref_z
                    [9999.0, 9999.0],  # outside map void
                ],
                "include_layers": True,
                "rays": [
                    # Blocked horizontal LOS through wall_01
                    {"origin_hu": [-300.0, 0.0, 64.0], "target_hu": [300.0, 0.0, 64.0]},
                    # Clear horizontal LOS above wall_01
                    {"origin_hu": [-300.0, 0.0, 200.0], "target_hu": [300.0, 0.0, 200.0]},
                    # Downward directional ray hitting base solid #2
                    {"origin_hu": [512.0, 256.0, 200.0], "direction": [0.0, 0.0, -1.0], "max_dist_hu": 1000.0},
                ],
            },
        )
        assert res["ok"] is True
        assert res["workflow"] == "vmf_overlay"
        assert res["point_count"] == 4
        assert res["ray_count"] == 3
        assert isinstance(res["elapsed_ms"], float)

        p_floor, p_wall_top, p_under, p_void = res["points"]
        assert p_floor["hit"] is True
        assert p_floor["z"] == pytest.approx(0.0, abs=0.5)
        assert p_floor["slope_deg"] == pytest.approx(0.0, abs=0.5)
        assert p_floor["material"] == "concrete/concretefloor001a"
        assert p_floor["base_solid_id"] == 2
        assert p_floor["sector"] is not None

        assert p_wall_top["hit"] is True
        assert p_wall_top["z"] == pytest.approx(128.0, abs=0.5)
        assert p_wall_top["brush_id"] == "wall_01"
        assert p_wall_top["material"] == "brick/brickwall001a"
        assert len(p_wall_top["layers"]) >= 2

        assert p_under["hit"] is True
        assert p_under["z"] == pytest.approx(0.0, abs=0.5)

        assert p_void["hit"] is False
        assert p_void["z"] is None

        r_blocked, r_clear, r_down = res["rays"]
        assert r_blocked["hit"] is True
        assert r_blocked["has_line_of_sight"] is False
        assert r_blocked["brush_id"] == "wall_01"
        assert r_blocked["material"] == "brick/brickwall001a"
        assert r_blocked["distance_hu"] == pytest.approx(236.0, abs=2.0)

        assert r_clear["hit"] is False
        assert r_clear["has_line_of_sight"] is True

        assert r_down["hit"] is True
        assert r_down["has_line_of_sight"] is False
        assert r_down["base_solid_id"] == 2
        assert r_down["material"] == "concrete/concretefloor001a"
        assert r_down["distance_hu"] == pytest.approx(200.0, abs=1.0)

        # Validation limits (> 128 points / > 64 rays / empty)
        err_empty = router.call_tool("mapire_sample_surface", {})
        assert err_empty["ok"] is False and err_empty["error_code"] == "INVALID_SURFACE_QUERY"
        err_pts = router.call_tool("mapire_sample_surface", {"points_xy": [[0, 0]] * 129})
        assert err_pts["ok"] is False and err_pts["error_code"] == "INVALID_SURFACE_QUERY"
        err_rays = router.call_tool(
            "mapire_sample_surface",
            {"rays": [{"origin_hu": [0, 0, 100], "direction": [0, 0, -1]}] * 65},
        )
        assert err_rays["ok"] is False and err_rays["error_code"] == "INVALID_SURFACE_QUERY"
    finally:
        router.dispose()


def test_b2_sample_surface_procedural_heightfield_and_brush(tmp_path: Path) -> None:
    """Verify exact HeightField + procedural ConvexBrush point sampling and raycasts."""
    router = _make_headless_router(tmp_path)
    try:
        st = _flat_state()
        tr = generate_terrain(st)
        ctrl = router._session._coordinator.project_controller
        ctrl.new_project(st)
        ctrl.replace_terrain(tr)

        res_batch = router.call_tool(
            "mapire_apply_scene_batch",
            {
                "auto_promote_vmf": False,
                "operations": [
                    {
                        "op": "create_convex_brush",
                        "brush_id": "proc_pillar",
                        "bounds_min": [-64.0, -64.0, 512.0],
                        "bounds_max": [64.0, 64.0, 800.0],
                        "material": "metal/metalwall001a",
                    }
                ],
            },
        )
        assert res_batch["ok"] is True

        res = router.call_tool(
            "mapire_sample_surface",
            {
                "points_xy": [[0.0, 0.0], [1000.0, 0.0], [99999.0, 0.0]],
                "rays": [
                    {"origin_hu": [-300.0, 0.0, 650.0], "target_hu": [300.0, 0.0, 650.0]},
                    {"origin_hu": [-300.0, 0.0, 900.0], "target_hu": [300.0, 0.0, 900.0]},
                ],
            },
        )
        assert res["ok"] is True
        assert res["workflow"] == "procedural"
        p_pillar, p_terrain, p_oob = res["points"]
        assert p_pillar["hit"] is True
        assert p_pillar["z"] == pytest.approx(800.0, abs=1.0)
        assert p_pillar["brush_id"] == "proc_pillar"
        assert p_pillar["material"] == "metal/metalwall001a"

        assert p_terrain["hit"] is True
        assert p_terrain["surface_kind"] == "heightfield"
        assert p_terrain["z"] == pytest.approx(float(tr.heightfield.sample_world(1000.0, 0.0)), abs=0.5)

        assert p_oob["hit"] is False

        assert res["rays"][0]["has_line_of_sight"] is False
        assert res["rays"][0]["brush_id"] == "proc_pillar"
        assert res["rays"][1]["has_line_of_sight"] is True

        # Procedural mapire://scene/objects parity (bases, resources, convex_brush)
        proc_objs = router.read_resource("mapire://scene/objects?ids=proc_pillar,be_base,res_south")
        assert proc_objs["ok"] is True
        assert proc_objs["workflow"] == "procedural"
        assert proc_objs["detail"] == "full"
        assert {o["item_id"] for o in proc_objs["objects"]} == {"proc_pillar", "be_base", "res_south"}

        # Procedural mapire_history parity (checkpoint save + list + restore + 1-step undo)
        proj_path = tmp_path / "proc_proj.json"
        cp1 = router.call_tool("mapire_save_checkpoint", {"overlay_path": str(proj_path), "checkpoint_label": "proc_v1"})
        assert cp1["ok"] is True
        assert router.call_tool(
            "mapire_apply_scene_batch",
            {
                "auto_promote_vmf": False,
                "operations": [
                    {"op": "create_convex_brush", "brush_id": "proc_pillar_2", "bounds_min": [200, 0, 512], "bounds_max": [300, 100, 650]}
                ],
            },
        )["ok"] is True
        listed_p = router.call_tool("mapire_history", {"action": "list_checkpoints"})
        assert listed_p["ok"] is True and listed_p["checkpoint_count"] == 1
        restored_p = router.call_tool("mapire_history", {"action": "restore_checkpoint", "checkpoint_label": "proc_v1"})
        assert restored_p["ok"] is True and restored_p["undo_steps_added"] == 1
        only_p1 = router.read_resource("mapire://scene/objects?kind=convex_brush")
        assert [o["item_id"] for o in only_p1["objects"]] == ["proc_pillar"]
        undid_p = router.call_tool("mapire_history", {"action": "undo", "steps": 1})
        assert undid_p["ok"] is True and undid_p["steps_applied"] == 1
        both_p = router.read_resource("mapire://scene/objects?kind=convex_brush")
        assert sorted(o["item_id"] for o in both_p["objects"]) == ["proc_pillar", "proc_pillar_2"]
    finally:
        router.dispose()


# ------------------------------------------------------------------ B3: mapire://scene/objects


def test_b3_scene_objects_resource_filters_full_detail_and_compact_budget(tmp_path: Path) -> None:
    """Verify mapire://scene/objects targeted inspection (faces/UVs/KVs/I/O) and < 6 KB compact budget."""
    vmf_path = tmp_path / "objects_test.vmf"
    vmf_path.write_text(_SIMPLE_VMF, encoding="utf-8")

    router = _make_headless_router(tmp_path)
    try:
        assert router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})["ok"] is True

        ops: list[dict[str, Any]] = [
            {
                "op": "create_convex_brush",
                "brush_id": f"crate_{i:02d}",
                "bounds_min": [-800.0 + (i % 10) * 140.0, -800.0 + (i // 10) * 140.0, 0.0],
                "bounds_max": [-720.0 + (i % 10) * 140.0, -720.0 + (i // 10) * 140.0, 96.0],
                "material": "concrete/concretewall001a",
            }
            for i in range(40)
        ]
        ops.append(
            {
                "op": "tie_brushes_to_entity",
                "brush_ids": ["crate_00"],
                "classname": "func_door",
                "properties": {"targetname": "gate_door_01", "speed": "120"},
                "connections": [["OnOpen", "relay_gate_open,Disable,,0.0,-1"]],
            }
        )
        batch_out = router.call_tool("mapire_apply_scene_batch", {"operations": ops})
        assert batch_out["ok"] is True
        door_eid = str(batch_out["results"][-1]["brush_entity_id"])

        # 1) Targeted ID lookup -> auto-full (<= 8 hits) with exact faces/UVs + brush entity I/O + missing_ids
        by_ids = router.read_resource(f"mapire://scene/objects?ids=crate_00,{door_eid},nonexistent_id")
        assert by_ids["ok"] is True
        assert by_ids["detail"] == "full"
        assert by_ids["returned_count"] == 2
        assert by_ids["missing_ids"] == ["nonexistent_id"]

        by_id_map = {obj["item_id"]: obj for obj in by_ids["objects"]}
        crate = by_id_map["crate_00"]
        assert crate["kind"] == "convex_brush"
        assert crate["brush_entity_id"] == door_eid
        assert len(crate["faces"]) == 6
        f0 = crate["faces"][0]
        assert f0["material"] == "concrete/concretewall001a"
        assert len(f0["uaxis"]) == 4 and len(f0["vaxis"]) == 4
        assert f0["u_scale"] > 0 and f0["lightmap_scale"] >= 4

        door = by_id_map[door_eid]
        assert door["kind"] == "brush_entity"
        assert door["classname"] == "func_door"
        assert door["keyvalues"]["speed"] == "120"
        assert door["connections"][0]["output"] == "OnOpen"
        assert door["connections"][0]["target"] == "relay_gate_open"

        # 2) Filter by classname=logic_relay -> point entity KVs + parsed connections
        relays = router.read_resource("mapire://scene/objects?classname=logic_relay")
        assert relays["ok"] is True
        assert relays["detail"] == "full"
        assert relays["returned_count"] == 1
        relay_obj = relays["objects"][0]
        assert relay_obj["targetname"] == "relay_gate_open"
        assert relay_obj["connections"][0]["target"] == "gate_door_01"
        assert relay_obj["connections"][0]["input"] == "Open"

        # 3) Broad unfiltered query (> 8 hits) -> auto-compact & strictly < 6 KB
        broad = router.read_resource("mapire://scene/objects?kind=convex_brush")
        assert broad["ok"] is True
        assert broad["detail"] == "compact"
        assert broad["total_matches"] == 40
        assert broad["truncated"] is True
        raw_bytes = len(json.dumps(broad, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        assert raw_bytes < 6144, f"Compact scene/objects exceeded 6 KB: {raw_bytes} B"
        assert "faces" not in broad["objects"][0]

        # 4) Opt-in base_solid inspection
        solids = router.read_resource("mapire://scene/objects?kind=base_solid&limit=2")
        assert solids["ok"] is True
        assert solids["returned_count"] == 1
        assert solids["objects"][0]["solid_id"] == 2
        assert len(solids["objects"][0]["faces"]) == 6
    finally:
        router.dispose()


# ------------------------------------------------------------------ B4: mapire_history


def test_b4_history_undo_redo_and_checkpoint_restore_headless(tmp_path: Path) -> None:
    """Verify multi-step undo/redo, list_checkpoints, and 1-Undo non-destructive checkpoint restore."""
    vmf_path = tmp_path / "history_map.vmf"
    vmf_path.write_text(_SIMPLE_VMF, encoding="utf-8")
    vmf_sha_before = _sha256(vmf_path)

    router = _make_headless_router(tmp_path)
    try:
        assert router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})["ok"] is True

        # Step 1: add box_a + save checkpoint "stage_a"
        assert router.call_tool(
            "mapire_apply_scene_batch",
            {"operations": [{"op": "create_convex_brush", "brush_id": "box_a", "bounds_min": [0, 0, 0], "bounds_max": [64, 64, 64]}]},
        )["ok"] is True
        cp_a = router.call_tool("mapire_save_checkpoint", {"checkpoint_label": "stage_a"})
        assert cp_a["ok"] is True

        # Step 2: add box_b; Step 3: add box_c + save checkpoint "stage_b"
        assert router.call_tool(
            "mapire_apply_scene_batch",
            {"operations": [{"op": "create_convex_brush", "brush_id": "box_b", "bounds_min": [128, 0, 0], "bounds_max": [192, 64, 64]}]},
        )["ok"] is True
        assert router.call_tool(
            "mapire_apply_scene_batch",
            {"operations": [{"op": "create_convex_brush", "brush_id": "box_c", "bounds_min": [256, 0, 0], "bounds_max": [320, 64, 64]}]},
        )["ok"] is True
        cp_b = router.call_tool("mapire_save_checkpoint", {"checkpoint_label": "stage_b"})
        assert cp_b["ok"] is True

        # Multi-step undo (2 steps removes box_c and box_b)
        u2 = router.call_tool("mapire_history", {"action": "undo", "steps": 2})
        assert u2["ok"] is True and u2["steps_applied"] == 2
        objs_after_undo = router.read_resource("mapire://scene/objects?kind=convex_brush")
        assert [o["item_id"] for o in objs_after_undo["objects"]] == ["box_a"]

        # Multi-step redo (2 steps restores box_b and box_c)
        r2 = router.call_tool("mapire_history", {"action": "redo", "steps": 2})
        assert r2["ok"] is True and r2["steps_applied"] == 2
        objs_after_redo = router.read_resource("mapire://scene/objects?kind=convex_brush")
        assert sorted(o["item_id"] for o in objs_after_redo["objects"]) == ["box_a", "box_b", "box_c"]

        # List checkpoints
        listed = router.call_tool("mapire_history", {"action": "list_checkpoints"})
        assert listed["ok"] is True
        assert listed["checkpoint_count"] == 2
        assert {c["checkpoint_label"] for c in listed["checkpoints"]} == {"stage_a", "stage_b"}

        # Restore stage_a as 1 atomic Undo step (original VMF untouched)
        restored = router.call_tool("mapire_history", {"action": "restore_checkpoint", "checkpoint_label": "stage_a"})
        assert restored["ok"] is True
        assert restored["undo_steps_added"] == 1
        assert restored["sha256_matches"] is True
        assert _sha256(vmf_path) == vmf_sha_before
        objs_restored = router.read_resource("mapire://scene/objects?kind=convex_brush")
        assert [o["item_id"] for o in objs_restored["objects"]] == ["box_a"]

        # 1 Undo reverts the checkpoint restore cleanly back to all 3 boxes
        u1 = router.call_tool("mapire_history", {"action": "undo", "steps": 1})
        assert u1["ok"] is True and u1["steps_applied"] == 1
        objs_reverted = router.read_resource("mapire://scene/objects?kind=convex_brush")
        assert sorted(o["item_id"] for o in objs_reverted["objects"]) == ["box_a", "box_b", "box_c"]

        # Validation errors
        assert router.call_tool("mapire_history", {"action": "undo", "steps": 11})["error_code"] == "INVALID_HISTORY_PARAMS"
        assert router.call_tool("mapire_history", {"action": "restore_checkpoint", "checkpoint_label": "missing"})["error_code"] == "CHECKPOINT_NOT_FOUND"
        assert router.call_tool("mapire_history", {"action": "restore_checkpoint", "checkpoint_label": "../bad"})["error_code"] == "INVALID_CHECKPOINT_LABEL"
    finally:
        router.dispose()


# ------------------------------------------------------------------ B1: Inline MCP Images, Ref/Sector Cameras & Batch Capture


def test_b1_inline_mcp_image_blocks_hash_gate_ref_sector_and_batch_capture(tmp_path: Path) -> None:
    """Verify native MCP image content blocks, hash-gate suppression, ref/sector cameras, and 1-call batch capture."""
    router = _make_headless_router(tmp_path)
    server = MapireMcpServer(router=router)
    try:
        st = _flat_state()
        tr = generate_terrain(st)
        ctrl = router._session._coordinator.project_controller
        ctrl.new_project(st)
        ctrl.replace_terrain(tr)

        # Verify resources/list & resources/templates/list include mapire://scene/objects
        res_list = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list", "params": {}})
        assert res_list is not None
        assert "mapire://scene/objects" in {r["uri"] for r in res_list["result"]["resources"]}
        tpl_list = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "resources/templates/list", "params": {}})
        assert tpl_list is not None
        assert any("mapire://scene/objects" in t["uriTemplate"] for t in tpl_list["result"]["resourceTemplates"])

        # 1) dry_run with capture_views=True must skip capture cleanly
        dry = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mapire_apply_scene_batch",
                    "arguments": {
                        "auto_promote_vmf": False,
                        "dry_run": True,
                        "capture_views": True,
                        "operations": [
                            {"op": "create_convex_brush", "brush_id": "dry_box", "bounds_min": [0, 0, 100], "bounds_max": [128, 128, 228]}
                        ],
                    },
                },
            }
        )
        assert dry is not None
        dry_sc = dry["result"]["structuredContent"]
        assert dry_sc["ok"] is True
        assert dry_sc["capture_views"] == {"captured": False, "skipped_reason": "dry_run"}
        assert len(dry["result"]["content"]) == 1

        # 2) 1-call Commit + ref-targeted inline JPEG screenshot
        commit = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "mapire_apply_scene_batch",
                    "arguments": {
                        "auto_promote_vmf": False,
                        "operations": [
                            {"op": "create_convex_brush", "brush_id": "fresh_box", "bounds_min": [200, 300, 96], "bounds_max": [328, 428, 224]}
                        ],
                        "capture_views": {
                            "include_current_view": False,
                            "cameras": [
                                {"ref": {"kind": "convex_brush", "item_id": "fresh_box"}},
                                {"sector": "B2"},
                            ],
                            "return_inline_images": True,
                            "image_format": "jpeg",
                            "jpeg_quality": 80,
                            "width": 320,
                            "height": 180,
                        },
                    },
                },
            }
        )
        assert commit is not None
        c_blocks = commit["result"]["content"]
        c_data = commit["result"]["structuredContent"]
        assert c_data["ok"] is True
        assert "_inline_images" not in c_data
        assert "_inline_images" not in c_blocks[0]["text"]
        assert len(c_blocks) == 3  # 1 JSON text + 2 JPEG image blocks
        for img_block in c_blocks[1:]:
            assert img_block["type"] == "image"
            assert img_block["mimeType"] == "image/jpeg"
            raw_bytes = base64.b64decode(img_block["data"])
            assert raw_bytes.startswith(b"\xff\xd8\xff")
            assert len(raw_bytes) < 90_000

        cap_views = c_data["capture_views"]["views"]
        assert cap_views[0]["resolved_from"] == "ref:convex_brush:fresh_box"
        assert cap_views[0]["resolved_target_hu"] == pytest.approx([264.0, 364.0, 160.0], abs=1.0)
        assert cap_views[1]["resolved_from"] == "sector:B2"

        # 3) Repeat exact same capture with skip_unchanged=True -> hash gate suppresses ALL image blocks!
        repeat = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "mapire_capture_live_views",
                    "arguments": {
                        "include_current_view": False,
                        "cameras": [
                            {"ref": {"kind": "convex_brush", "item_id": "fresh_box"}},
                            {"sector": "B2"},
                        ],
                        "return_inline_images": True,
                        "skip_unchanged": True,
                        "width": 320,
                        "height": 180,
                    },
                },
            }
        )
        assert repeat is not None
        assert len(repeat["result"]["content"]) == 1  # zero image blocks when unchanged!
        r_data = repeat["result"]["structuredContent"]
        assert r_data["unchanged_count"] == 2
        assert r_data["inline_image_count"] == 0

        # 4) Default return_inline_images=False emits only text block
        no_inline = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "mapire_capture_live_views",
                    "arguments": {"include_current_view": True, "skip_unchanged": False, "width": 320, "height": 180},
                },
            }
        )
        assert no_inline is not None
        assert len(no_inline["result"]["content"]) == 1

        # 5) mapire_render_visual_sheet with opt-in PNG inline image block
        sheet_png = tmp_path / "sheet.png"
        sheet_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "mapire_render_visual_sheet",
                    "arguments": {
                        "output_png": str(sheet_png),
                        "panel_width": 320,
                        "panel_height": 180,
                        "return_inline_images": True,
                        "image_format": "png",
                    },
                },
            }
        )
        assert sheet_resp is not None
        s_blocks = sheet_resp["result"]["content"]
        assert len(s_blocks) == 2
        assert s_blocks[1]["type"] == "image"
        assert s_blocks[1]["mimeType"] == "image/png"
        assert base64.b64decode(s_blocks[1]["data"]).startswith(b"\x89PNG")
        assert "_inline_images" not in sheet_resp["result"]["structuredContent"]
    finally:
        server.dispose()


# ------------------------------------------------------------------ Live GUI End-to-End Parity & Lock Gate


def test_paket_b_live_gui_tcp_parity_and_history_lock_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify live TCP parity for sample_surface, scene/objects, history (+ [Lock] gate), and inline capture without waking headless session."""
    assert "history" in WRITE_BRIDGE_METHODS
    app = _ensure_qapp()
    sessions_dir = tmp_path / "studio_sessions"
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    vmf_path = tmp_path / "live_paket_b.vmf"
    vmf_path.write_text(_SIMPLE_VMF, encoding="utf-8")

    st = _flat_state()
    tr = generate_terrain(st)
    ctrl = ProjectController(st)
    ctrl.replace_terrain(tr)

    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    router = MapireMcpRouter(sessions_dir=sessions_dir, use_catalog_disk_cache=False)
    server = MapireMcpServer(router=router)
    try:
        assert win.open_workspace_file(vmf_path, interactive_bsp=False, check_dirty=False) is True
        if win._vmf_presenter.io_running:
            win._vmf_presenter.wait_for_io()
        app.processEvents()

        # 1) Commit brush + capture inline image via ref in 1 call over live TCP
        batch_resp = _run_while_pumping_qt(
            app,
            lambda: server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "mapire_apply_scene_batch",
                        "arguments": {
                            "operations": [
                                {"op": "create_convex_brush", "brush_id": "live_wall", "bounds_min": [-64, -128, 0], "bounds_max": [64, 128, 96], "material": "concrete/concretewall002a"}
                            ],
                            "save_checkpoint": "live_cp1",
                            "capture_views": {
                                "include_current_view": False,
                                "cameras": [{"ref": {"kind": "convex_brush", "item_id": "live_wall"}}],
                                "return_inline_images": True,
                                "width": 320,
                                "height": 180,
                            },
                        },
                    },
                }
            ),
        )
        assert batch_resp is not None
        assert batch_resp["result"]["structuredContent"]["ok"] is True
        assert batch_resp["result"]["structuredContent"]["execution_mode"] == "live_gui"
        assert len(batch_resp["result"]["content"]) == 2
        assert batch_resp["result"]["content"][1]["mimeType"] == "image/jpeg"

        # 2) mapire_sample_surface over live TCP
        surf = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_sample_surface",
                {
                    "points_xy": [[0.0, 0.0], [512.0, 0.0]],
                    "rays": [{"origin_hu": [-256.0, 0.0, 48.0], "target_hu": [256.0, 0.0, 48.0]}],
                },
            ),
        )
        assert surf["ok"] is True and surf["execution_mode"] == "live_gui"
        assert surf["points"][0]["brush_id"] == "live_wall"
        assert surf["points"][1]["base_solid_id"] == 2
        assert surf["rays"][0]["has_line_of_sight"] is False

        # 3) mapire://scene/objects over live TCP
        objs = _run_while_pumping_qt(
            app,
            lambda: router.read_resource("mapire://scene/objects?ids=live_wall"),
        )
        assert objs["ok"] is True and objs["execution_mode"] == "live_gui"
        assert objs["detail"] == "full"
        assert objs["objects"][0]["item_id"] == "live_wall"
        assert len(objs["objects"][0]["faces"]) == 6

        # 4) Lock Studio -> mutating history actions blocked, read-only list_checkpoints allowed
        win.live_bridge.set_studio_locked(True)
        locked_undo = _run_while_pumping_qt(app, lambda: router.call_tool("mapire_history", {"action": "undo"}))
        assert locked_undo["ok"] is False
        assert locked_undo["error_code"] == ERR_LOCKED_BY_USER

        listed_while_locked = _run_while_pumping_qt(
            app, lambda: router.call_tool("mapire_history", {"action": "list_checkpoints"})
        )
        assert listed_while_locked["ok"] is True
        assert listed_while_locked["checkpoint_count"] == 1
        assert listed_while_locked["checkpoints"][0]["checkpoint_label"] == "live_cp1"

        # 5) Unlock Studio -> undo + restore_checkpoint work over live TCP
        win.live_bridge.set_studio_locked(False)
        undid = _run_while_pumping_qt(app, lambda: router.call_tool("mapire_history", {"action": "undo"}))
        assert undid["ok"] is True and undid["steps_applied"] == 1
        objs_empty = _run_while_pumping_qt(app, lambda: router.read_resource("mapire://scene/objects?kind=convex_brush"))
        assert objs_empty["returned_count"] == 0

        restored = _run_while_pumping_qt(
            app,
            lambda: router.call_tool("mapire_history", {"action": "restore_checkpoint", "checkpoint_label": "live_cp1"}),
        )
        assert restored["ok"] is True and restored["undo_steps_added"] == 1
        objs_back = _run_while_pumping_qt(app, lambda: router.read_resource("mapire://scene/objects?kind=convex_brush"))
        assert [o["item_id"] for o in objs_back["objects"]] == ["live_wall"]

        # Live GUI mode must NEVER have instantiated the lazy headless WarmMapireSession!
        assert router.has_headless_session is False
    finally:
        server.dispose()
        win.close()
        app.processEvents()
