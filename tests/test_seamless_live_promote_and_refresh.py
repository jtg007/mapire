"""Hardening tests for Mapire 3.1 Seamless Live Workflow:
- Auto-promote ``procedural -> vmf_overlay`` (live GUI + headless, camera preservation,
  ``strip_auto_dressing=True`` -> 0 auto-trees/props, immediate ``place_entity`` +
  ``add_entity_io`` + ``sculpt_plateau_region`` in the same workflow).
- Intelligent batch guard in ``procedural`` mode (``auto_promote_vmf=True`` vs ``False``
  with concise 1-line promotion hint).
- ``clean_canvas=True`` (`24,576 × 24,576 HU`) sealed start stage (`SEALED_OK`, 0 leaks,
  0 VIS splitters, 0 auto-props/roads, valid 3D skybox & undivided fog, `emp_info_params`,
  kill trigger, 2 test spawns, exact 1,024 seamless Power-3 displacements).
- Guaranteed real-time 3D OpenGL terrain VBO refresh on ``sculpt_plateau_region`` and
  ``carve_graded_corridor`` for ``dry_run=False`` vs zero GPU uploads/mutations on
  ``dry_run=True`` (both ``vmf_overlay`` and ``procedural``).

All VMF exports and session registries are isolated strictly inside ``tmp_path``.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from core.agent_scene_batch import BatchValidationError
from core.agent_guardians import run_studio_guardians_for_vmf
from core.layout import Base, Faction
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
from core.native_backend import active_native_backend
from core.project_state import DEFAULT_EXPORT_Z_OFFSET_HU, ProjectState
from core.seamless_live_workflow import SAVES_DIR_ENV_VAR
from core.terrain.generator import generate_terrain
from core.terrain_settings import TerrainSettings
from core.validation import ensure_valid
from source.vmf.raw_parser import parse_vmf_text
from tools.mcp_router import MapireMcpRouter
from ui.gl_scene_3d import GLVmfMaterialBatch
from ui.main_window import MainWindow
from ui.map_editor import VIEW_3D, VIEW_TERRAIN
from ui.project_controller import ProjectController
from ui.studio_live_bridge_ops import apply_camera_pose_to_viewport
from ui.studio_live_promote_ops import capture_live_viewport_camera_state
from ui.viewport_3d_vmf_mesh import flush_canvas_uploads_3d

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mapire-seamless-live-test"])
    return app  # type: ignore[return-value]


def _assert_native_if_required() -> None:
    if os.environ.get("MAPIRE_REQUIRE_NATIVE") == "1":
        assert active_native_backend() == "native"


def _props_map(block: Any) -> dict[str, str]:
    return {str(p.key).lower(): str(p.value) for p in block.properties}


def _inspect_raw_vmf(vmf_path: Path) -> dict[str, Any]:
    doc = parse_vmf_text(vmf_path.read_text(encoding="utf-8"))
    world = next(b for b in doc.blocks if b.name.lower() == "world")
    world_props = _props_map(world)

    disp_powers: list[int] = []
    playable_disp_powers: list[int] = []
    skybox_disp_powers: list[int] = []
    for solid in world.blocks:
        if solid.name.lower() != "solid":
            continue
        for side in solid.blocks:
            if side.name.lower() != "side":
                continue
            for sub in side.blocks:
                if sub.name.lower() == "dispinfo":
                    sub_props = _props_map(sub)
                    pw = int(sub_props.get("power", "0"))
                    disp_powers.append(pw)
                    sp = sub_props.get("startposition", "").strip("[] ").split()
                    if len(sp) == 3 and float(sp[2]) >= 0.0:
                        playable_disp_powers.append(pw)
                    else:
                        skybox_disp_powers.append(pw)

    entities_by_class: dict[str, list[dict[str, str]]] = {}
    for blk in doc.blocks:
        if blk.name.lower() != "entity":
            continue
        pm = _props_map(blk)
        cls = pm.get("classname", "").lower()
        entities_by_class.setdefault(cls, []).append(pm)

    return {
        "world_props": world_props,
        "disp_powers": disp_powers,
        "playable_disp_powers": playable_disp_powers,
        "skybox_disp_powers": skybox_disp_powers,
        "entities_by_class": entities_by_class,
    }


def _max_displacement_seam_error_hu(be: Any) -> float:
    """Measure max Z discrepancy between coincident XY vertices on different displacement tiles."""
    eng = be.displacement_engine
    assert eng is not None
    verts, _, _ = eng.current_channels_readonly()
    xy_z: dict[tuple[int, int], list[float]] = {}
    for patch in eng._patches:
        s = patch.size
        st = patch.vertex_start
        pts = verts[st : st + s * s]
        # Sample all 4 border edges of every Power-3 tile.
        edge_idx: set[int] = set()
        for k in range(s):
            edge_idx.add(k)
            edge_idx.add((s - 1) * s + k)
            edge_idx.add(k * s)
            edge_idx.add(k * s + (s - 1))
        for i in edge_idx:
            key = (int(round(float(pts[i, 0]) * 2.0)), int(round(float(pts[i, 1]) * 2.0)))
            xy_z.setdefault(key, []).append(float(pts[i, 2]))
    max_err = 0.0
    for zs in xy_z.values():
        if len(zs) > 1:
            err = max(zs) - min(zs)
            if err > max_err:
                max_err = err
    return max_err


def _make_live_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    state: ProjectState | None = None,
    generate_initial_terrain: bool = True,
) -> tuple[QApplication, MainWindow]:
    sessions_dir = tmp_path / "live_sessions"
    saves_dir = tmp_path / "saves"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    saves_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))
    monkeypatch.setenv(SAVES_DIR_ENV_VAR, str(saves_dir))

    app = _ensure_qapp()
    init_state = state or ensure_valid(
        ProjectState(
            map_name="emp_live_seamless",
            map_width_hu=4096.0,
            map_height_hu=4096.0,
            seed=77,
            be_base=Base(Faction.BE, -1200.0, 0.0),
            nf_base=Base(Faction.NF, 1200.0, 0.0),
        )
    )
    ctrl = ProjectController(init_state)
    if generate_initial_terrain:
        ctrl.replace_terrain(generate_terrain(init_state))
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    app.processEvents()
    return app, win


# ============================================================================
# 1. Live Auto-Promote (procedural -> vmf_overlay), Camera Preservation & Strip
# ============================================================================


def test_live_auto_promote_preserves_camera_strips_dressing_and_runs_vmf_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_native_if_required()
    app, win = _make_live_window(tmp_path, monkeypatch)
    try:
        bridge = win.live_bridge
        assert bridge is not None
        assert win.session.is_vmf_overlay_mode is False

        # Open 3D viewport and set an explicit non-default camera pose.
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        apply_camera_pose_to_viewport(
            vp,
            {
                "target": [320.0, -480.0, 210.0],
                "yaw_deg": 137.5,
                "pitch_deg": 29.0,
                "distance_hu": 1950.0,
                "fov_deg": 68.0,
            },
        )
        cam_before = capture_live_viewport_camera_state(win)
        assert cam_before is not None

        # Promote current live procedural project straight into vmf_overlay with strip_auto_dressing=True.
        promo = bridge.dispatch_method(
            "load_or_generate",
            {
                "promote_current": True,
                "target_mode": "vmf_overlay",
                "strip_auto_dressing": True,
                "map_name": "emp_live_promote_demo",
            },
        )
        app.processEvents()

        assert promo["ok"] is True
        assert promo["execution_mode"] == "live_gui"
        assert promo["workflow"] == "vmf_overlay"
        assert promo["promoted"] is True
        assert promo["strip_auto_dressing"] is True
        assert promo["camera_preserved"] is True

        expected_vmf = tmp_path / "saves" / "emp_live_promote_demo" / "emp_live_promote_demo.vmf"
        assert Path(promo["document_path"]).resolve() == expected_vmf.resolve()
        assert expected_vmf.is_file()
        assert win.session.is_vmf_overlay_mode is True
        be = win.scene_controller.vmf_backend
        assert be is not None

        # Camera pose preserved (XY/yaw/pitch/distance/fov exact, Z shifted by +export_z_offset_hu).
        cam_after = capture_live_viewport_camera_state(win)
        assert cam_after is not None
        z_off = float(promo["camera_z_offset_applied_hu"])
        assert z_off == pytest.approx(DEFAULT_EXPORT_Z_OFFSET_HU, abs=1.0)
        assert cam_after["was_3d_active"] is True
        assert cam_after["yaw_deg"] == pytest.approx(137.5, abs=0.25)
        assert cam_after["pitch_deg"] == pytest.approx(29.0, abs=0.25)
        assert cam_after["distance_hu"] == pytest.approx(1950.0, abs=1.0)
        assert cam_after["fov_deg"] == pytest.approx(68.0, abs=0.25)
        assert cam_after["target_hu"][0] == pytest.approx(320.0, abs=1.0)
        assert cam_after["target_hu"][1] == pytest.approx(-480.0, abs=1.0)
        assert cam_after["target_hu"][2] == pytest.approx(210.0 + z_off, abs=2.0)

        # strip_auto_dressing=True -> 0 procedural prop_static trees/rocks/random props.
        vmf_info = _inspect_raw_vmf(expected_vmf)
        assert len(vmf_info["entities_by_class"].get("prop_static", [])) == 0
        assert not any(
            getattr(obj, "classname", "").lower() == "prop_static"
            for obj in be.objects.active_objects()
        )

        # Immediately execute place_entity + add_entity_io + sculpt_plateau_region in the SAME live workflow!
        before_center_z = float(be.displacement_engine.sample_vertex_height(0.0, 0.0) or 0.0)
        target_plateau_z = before_center_z + 256.0
        batch = bridge.apply_scene_batch(
            {
                "summary": "Immediate VMF entity + IO + plateau after auto-promote",
                "run_guardians": True,
                "operations": [
                    {
                        "op": "place_entity",
                        "classname": "logic_relay",
                        "origin": [0.0, 0.0, target_plateau_z + 64.0],
                        "keyvalues": {"targetname": "seeder_master_relay"},
                    },
                    {
                        "op": "add_entity_io",
                        "object_id": "$step_0",
                        "output": "OnTrigger",
                        "target": "!self",
                        "input_name": "Disable",
                        "params": "",
                    },
                    {
                        "op": "sculpt_plateau_region",
                        "polygon_hu": [[-384.0, -384.0], [384.0, -384.0], [384.0, 384.0], [-384.0, 384.0]],
                        "target_z_hu": target_plateau_z,
                        "falloff_hu": 256.0,
                    },
                ],
            }
        )
        assert batch["ok"] is True
        assert batch["workflow"] == "vmf_overlay"
        assert batch["terrain_refreshed"] is True
        assert batch["guardians"]["summary"]["has_void_leak"] is False
        assert batch["guardians"]["summary"]["areaportal_leak_count"] == 0

        after_center_z = float(be.displacement_engine.sample_vertex_height(0.0, 0.0) or 0.0)
        assert after_center_z > before_center_z + 180.0
        relay = next(
            e
            for e in be.overlay.added_entities
            if e.classname == "logic_relay" and dict(e.keyvalues).get("targetname") == "seeder_master_relay"
        )
        assert len(relay.connections) == 1
    finally:
        win.close()
        app.processEvents()


def test_live_promote_from_blank_new_project_works_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dedicated ``promote_to_vmf_overlay`` succeeds even immediately after ``File -> New`` (no terrain yet)."""
    _assert_native_if_required()
    blank = ensure_valid(
        ProjectState(
            map_name="emp_blank_new",
            map_width_hu=4096.0,
            map_height_hu=4096.0,
            seed=11,
            be_base=Base(Faction.BE, -1000.0, 0.0),
            nf_base=Base(Faction.NF, 1000.0, 0.0),
        )
    )
    app, win = _make_live_window(tmp_path, monkeypatch, state=blank, generate_initial_terrain=False)
    try:
        assert win.project_controller.terrain_result is None
        bridge = win.live_bridge
        assert bridge is not None
        res = bridge.promote_to_vmf_overlay({"strip_auto_dressing": True})
        assert res["ok"] is True
        assert res["workflow"] == "vmf_overlay"
        assert res["promoted"] is True
        assert win.session.is_vmf_overlay_mode is True
        assert Path(res["document_path"]).is_file()
    finally:
        win.close()
        app.processEvents()


# ============================================================================
# 2. Intelligent Batch Guard (auto_promote_vmf=False vs True)
# ============================================================================


def test_batch_guard_hint_and_auto_promote_live_and_headless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_native_if_required()
    app, win = _make_live_window(tmp_path, monkeypatch)
    try:
        bridge = win.live_bridge
        assert bridge is not None
        assert win.session.is_vmf_overlay_mode is False

        vmf_ops = [
            {
                "op": "place_entity",
                "classname": "logic_relay",
                "origin": [0.0, 0.0, 1280.0],
                "keyvalues": {"targetname": "guard_test_relay"},
            },
            {
                "op": "add_entity_io",
                "object_id": "$step_0",
                "output": "OnTrigger",
                "target": "!self",
                "input_name": "Kill",
                "params": "",
            },
        ]

        # auto_promote_vmf=False -> crisp 1-line hint, Studio stays in procedural mode.
        with pytest.raises(BatchValidationError) as exc_info:
            bridge.apply_scene_batch({"auto_promote_vmf": False, "operations": vmf_ops})
        assert exc_info.value.code == "VMF_OVERLAY_REQUIRED"
        assert "mapire_load_or_generate(promote_current=True, target_mode='vmf_overlay')" in exc_info.value.message
        assert win.session.is_vmf_overlay_mode is False

        # Default auto_promote_vmf=True -> seamlessly promotes and completes VMF ops in one call!
        res = bridge.apply_scene_batch(
            {"strip_auto_dressing": True, "map_name": "emp_auto_guard_live", "operations": vmf_ops}
        )
        assert res["ok"] is True
        assert res["workflow"] == "vmf_overlay"
        assert res["auto_promoted"] is True
        assert Path(res["promoted_vmf_path"]).is_file()
        assert win.session.is_vmf_overlay_mode is True
        be = win.scene_controller.vmf_backend
        assert be is not None
        relay = next(
            e for e in be.overlay.added_entities if dict(e.keyvalues).get("targetname") == "guard_test_relay"
        )
        assert len(relay.connections) == 1
    finally:
        win.close()
        app.processEvents()

    # Headless router parity check (all outputs strictly inside tmp_path/saves).
    router = MapireMcpRouter(
        default_execution_mode="headless",
        catalog_cache_dir=tmp_path / "cat_cache",
        use_catalog_disk_cache=False,
    )
    gen = router.call_tool(
        "mapire_load_or_generate",
        {"archetype": "mountain_fortress", "seed": 77, "width_hu": 4096, "height_hu": 4096},
    )
    assert gen["ok"] is True
    assert router._session._coordinator.session.is_vmf_overlay_mode is False

    blocked = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "auto_promote_vmf": False,
            "operations": [{"op": "place_entity", "classname": "info_target", "origin": [0, 0, 1200]}],
        },
    )
    assert blocked["ok"] is False
    assert blocked["error_code"] == "BATCH_VALIDATION_FAILED"
    assert blocked["code"] == "VMF_OVERLAY_REQUIRED"
    assert "mapire_load_or_generate(promote_current=True, target_mode='vmf_overlay')" in blocked["error"]

    promoted = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "auto_promote_vmf": True,
            "strip_auto_dressing": True,
            "map_name": "emp_auto_guard_headless",
            "operations": [{"op": "place_entity", "classname": "info_target", "origin": [0, 0, 1200]}],
        },
    )
    assert promoted["ok"] is True
    assert promoted["workflow"] == "vmf_overlay"
    assert promoted["auto_promoted"] is True
    assert str(tmp_path / "saves") in str(promoted["promoted_vmf_path"])


# ============================================================================
# 3. clean_canvas=True (24,576 x 24,576 HU): SEALED_OK, 0 Auto-Props, 1024 P3 Disps
# ============================================================================


def test_clean_canvas_24576_sealed_zero_auto_dressing_1024_power3_displacements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_native_if_required()
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(tmp_path / "sessions"))
    monkeypatch.setenv(SAVES_DIR_ENV_VAR, str(tmp_path / "saves"))

    router = MapireMcpRouter(
        default_execution_mode="headless",
        catalog_cache_dir=tmp_path / "cat_cache",
        use_catalog_disk_cache=False,
    )
    res = router.call_tool(
        "mapire_load_or_generate",
        {
            "clean_canvas": True,
            "target_mode": "vmf_overlay",
            "map_name": "emp_clean_canvas_audit",
            "atmosphere": "alpine_moon_env",
        },
    )
    assert res["ok"] is True
    assert res["workflow"] == "vmf_overlay"
    assert res["clean_canvas"] is True
    assert float(res["map_size_hu"][0]) >= 24576.0
    assert float(res["map_size_hu"][1]) >= 24576.0

    vmf_path = Path(res["document_path"])
    assert vmf_path.is_file()
    assert str(tmp_path / "saves") in str(vmf_path)

    # Raw VMF inspection: exact 1,024 playable Power-3 displacements (+ 3D skybox Power-3 ring),
    # 0 prop_static, 0 info_overlay, valid skybox & entities (external pack or stock fallback).
    from source.alpine_env_pack import is_alpine_moon_env_available

    info = _inspect_raw_vmf(vmf_path)
    expected_sky = "mapire_alpine_moon" if is_alpine_moon_env_available() else "empsky_overcast1"
    assert info["world_props"].get("skyname") == expected_sky
    assert len(info["playable_disp_powers"]) == 1024
    assert all(p == 3 for p in info["playable_disp_powers"])
    assert len(info["skybox_disp_powers"]) > 0

    ents = info["entities_by_class"]
    assert len(ents.get("prop_static", [])) == 0
    assert len(ents.get("info_overlay", [])) == 0
    assert len(ents.get("emp_info_params", [])) == 1
    assert len(ents.get("emp_info_player_imp", [])) == 1
    assert len(ents.get("emp_info_player_nf", [])) == 1
    assert len(ents.get("trigger_hurt", [])) >= 1
    assert len(ents.get("sky_camera", [])) == 1
    assert len(ents.get("env_fog_controller", [])) == 1
    assert len(ents.get("func_brush", [])) >= 1  # Alpine moon 3D skybox cloud sea

    # Hard Source Engine Rules: env_fog_controller master + farz >= 49152, sky_camera undivided fog.
    fog = ents["env_fog_controller"][0]
    sky_cam = ents["sky_camera"][0]
    assert fog.get("fogenable") == "1"
    assert fog.get("spawnflags") == "1"
    assert float(fog.get("farz", "0")) >= 49152.0
    assert sky_cam.get("fogstart") == fog.get("fogstart")
    assert sky_cam.get("fogend") == fog.get("fogend")

    # Live backend seam stitching + Studio Guardians: SEALED_OK, 0 leaks, 0 splitters, 0 issues.
    be = router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    assert _max_displacement_seam_error_hu(be) <= 1e-3

    guardians = run_studio_guardians_for_vmf(be)
    summary = guardians["summary"]
    assert guardians["leak_radar"]["code"] == "SEALED_OK"
    assert summary["has_void_leak"] is False
    assert summary["areaportal_leak_count"] == 0
    assert summary["vis_splitter_count"] == 0
    assert summary["total_issues"] == 0


def test_clean_canvas_live_gui_opens_directly_in_vmf_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_native_if_required()
    app, win = _make_live_window(tmp_path, monkeypatch, generate_initial_terrain=False)
    try:
        bridge = win.live_bridge
        assert bridge is not None
        res = bridge.dispatch_method(
            "load_or_generate",
            {
                "clean_canvas": True,
                "target_mode": "vmf_overlay",
                "map_name": "emp_clean_live_gui",
                "width_hu": 4096.0,
                "height_hu": 4096.0,
                "atmosphere": "alpine_moon_env",
            },
        )
        assert res["ok"] is True
        assert res["execution_mode"] == "live_gui"
        assert res["workflow"] == "vmf_overlay"
        assert res["clean_canvas"] is True
        assert win.session.is_vmf_overlay_mode is True
        info = _inspect_raw_vmf(Path(res["document_path"]))
        assert len(info["entities_by_class"].get("prop_static", [])) == 0
        assert len(info["entities_by_class"].get("info_overlay", [])) == 0
        assert len(info["entities_by_class"].get("emp_info_params", [])) == 1
    finally:
        win.close()
        app.processEvents()


# ============================================================================
# 4. Real-Time 3D Terrain VBO Refresh (dry_run=False vs dry_run=True)
# ============================================================================


def test_vmf_overlay_live_terrain_refresh_and_dry_run_zero_gpu_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_native_if_required()
    app, win = _make_live_window(tmp_path, monkeypatch)
    try:
        bridge = win.live_bridge
        assert bridge is not None
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        canvas = vp.canvas

        promo = bridge.dispatch_method(
            "load_or_generate",
            {
                "clean_canvas": True,
                "target_mode": "vmf_overlay",
                "map_name": "emp_refresh_vmf",
                "width_hu": 4096.0,
                "height_hu": 4096.0,
            },
        )
        assert promo["ok"] is True
        be = win.scene_controller.vmf_backend
        assert be is not None
        eng = be.displacement_engine
        assert eng is not None

        # Simulate an active textured VMF viewport state with clean baseline flags.
        canvas._vmf_has_textured_base = True
        canvas._pending_vmf_disp_refresh = False
        canvas._shadow_map.dirty = False
        eng._dirty_all_sides = False
        eng._dirty_side_ids.clear()

        update_calls: list[int] = []
        orig_update = canvas.update

        def _spy_update(*args: Any, **kwargs: Any) -> Any:
            update_calls.append(1)
            return orig_update(*args, **kwargs)

        monkeypatch.setattr(canvas, "update", _spy_update)

        verts_before = eng.current_channels_readonly()[0].copy()
        rev_before = int(win.session.scene_revision)
        disp_rev_before = int(be.displacement_revision)
        dirty_before = bool(win.session.is_dirty)

        # 4A) dry_run=True -> ZERO GPU refresh flags, ZERO canvas.update() calls, ZERO residual changes.
        dry = bridge.apply_scene_batch(
            {
                "dry_run": True,
                "operations": [
                    {
                        "op": "sculpt_plateau_region",
                        "polygon_hu": [[-384, -384], [384, -384], [384, 384], [-384, 384]],
                        "target_z_hu": 1400.0,
                        "falloff_hu": 256.0,
                    },
                    {
                        "op": "carve_graded_corridor",
                        "waypoints_hu": [[-768, 0, 1100.0], [768, 0, 1300.0]],
                        "road_width_hu": 384.0,
                        "shoulder_falloff_hu": 256.0,
                        "max_slope_deg": 14.0,
                    },
                ],
            }
        )
        assert dry["ok"] is True
        assert dry["dry_run"] is True
        assert dry["dry_run_rolled_back"] is True
        assert len(update_calls) == 0
        assert canvas._pending_vmf_disp_refresh is False
        assert canvas._shadow_map.dirty is False
        assert eng._dirty_all_sides is False
        assert len(eng._dirty_side_ids) == 0
        assert int(win.session.scene_revision) == rev_before
        assert int(be.displacement_revision) == disp_rev_before
        assert bool(win.session.is_dirty) == dirty_before
        assert np.array_equal(eng.current_channels_readonly()[0], verts_before)

        # 4B) dry_run=False on textured base -> queues displacement VBO refresh + shadow dirty + update().
        live_plat = bridge.apply_scene_batch(
            {
                "dry_run": False,
                "operations": [
                    {
                        "op": "sculpt_plateau_region",
                        "polygon_hu": [[-384, -384], [384, -384], [384, 384], [-384, 384]],
                        "target_z_hu": 1400.0,
                        "falloff_hu": 256.0,
                    }
                ],
            }
        )
        assert live_plat["ok"] is True
        assert live_plat["terrain_refreshed"] is True
        assert int(be.displacement_revision) > disp_rev_before
        assert canvas._pending_vmf_disp_refresh is True
        assert canvas._shadow_map.dirty is True
        assert len(update_calls) >= 1
        assert float(eng.sample_vertex_height(0.0, 0.0) or 0.0) > 1300.0

        # 4C) Verify flush_canvas_uploads_3d keeps _pending_vmf_disp_refresh when batches aren't uploaded yet,
        #     and refreshes VBO even if dirty_sides is empty once a GL batch exists.
        class _FakeVbo:
            def __init__(self) -> None:
                self.binds = 0
                self.releases = 0
                self.writes = 0

            def bind(self) -> None:
                self.binds += 1

            def write(self, _offset: int, _data: Any, _nbytes: int) -> None:
                self.writes += 1

            def release(self) -> None:
                self.releases += 1

        fake_canvas = SimpleNamespace(
            _pending_sky_dirty=False,
            _pending_gpu_dirty=False,
            _pending_splat_preview_rgba=None,
            _pending_terrain_mesh=None,
            _pending_terrain_row_patches=[],
            _pending_horizon_mesh=None,
            _pending_skybox_bounds_dirty=False,
            _pending_grass_dirty=False,
            _pending_base_rgb=None,
            _pending_overlay_dirty=False,
            _pending_water_dirty=False,
            _pending_colored={},
            _pending_structure_batches_dirty=False,
            _pending_vmf_batches_dirty=False,
            _pending_vmf_disp_refresh=True,
            _vmf_has_textured_base=True,
            _scene_backend=be,
            _vmf_gl_batches=[],
            _vmf_uploaded_vg_rev=int(getattr(be, "visgroup_revision", 0)),
            _shadow_map=SimpleNamespace(dirty=False, mark_dirty=lambda: None),
        )
        # No GL batches yet -> flag MUST remain True so upload happens once batches arrive.
        flush_canvas_uploads_3d(fake_canvas)
        assert fake_canvas._pending_vmf_disp_refresh is True

        # Now attach a displacement GL batch with an empty dirty_sides set -> MUST still upload new Z!
        p0 = eng._patches[0]
        fi = np.arange(p0.vertex_start, p0.vertex_start + p0.size * p0.size, dtype=np.int32)
        vbuf = np.zeros((fi.size, 9), dtype=np.float32)
        fake_vbo = _FakeVbo()
        batch = GLVmfMaterialBatch(
            vbo=fake_vbo,
            vertex_count=int(fi.size),
            tex0=None,
            tex1=None,
            tex0_inv_size=(1.0, 1.0),
            tex1_inv_size=(1.0, 1.0),
            scale0=1.0,
            scale1=1.0,
            seamless_scale=0.0,
            tint_rgb=(1.0, 1.0, 1.0),
            source_vertex_indices=fi,
            vertices_buf=vbuf,
            side_id_set=frozenset({int(p0.side_id)}),
        )
        fake_canvas._vmf_gl_batches = [batch]
        eng._dirty_all_sides = False
        eng._dirty_side_ids.clear()
        flush_canvas_uploads_3d(fake_canvas)
        assert fake_canvas._pending_vmf_disp_refresh is False
        assert fake_vbo.binds == 1 and fake_vbo.writes == 1 and fake_vbo.releases == 1
        assert np.allclose(vbuf[:, 0:3], eng.current_channels_readonly()[0][fi])

        # 4D) Colored fallback (_vmf_has_textured_base=False) -> carve_graded_corridor refreshes scene_mesh.
        canvas._vmf_has_textured_base = False
        canvas._pending_colored.pop("scene_mesh", None)
        update_calls.clear()
        live_corr = bridge.apply_scene_batch(
            {
                "dry_run": False,
                "operations": [
                    {
                        "op": "carve_graded_corridor",
                        "waypoints_hu": [[-768, 0, 1100.0], [768, 0, 1300.0]],
                        "road_width_hu": 384.0,
                        "shoulder_falloff_hu": 256.0,
                        "max_slope_deg": 14.0,
                    }
                ],
            }
        )
        assert live_corr["ok"] is True
        assert live_corr["terrain_refreshed"] is True
        assert "scene_mesh" in canvas._pending_colored
        assert canvas._pending_colored["scene_mesh"].vertex_count > 0
        assert len(update_calls) >= 1

        # 1-Undo reverts the corridor edit cleanly.
        assert win._vmf_presenter.undo_overlay_edit() is True
    finally:
        win.close()
        app.processEvents()


def test_procedural_live_terrain_refresh_even_when_2d_tab_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_native_if_required()
    app, win = _make_live_window(tmp_path, monkeypatch)
    try:
        bridge = win.live_bridge
        assert bridge is not None
        assert win.session.is_vmf_overlay_mode is False

        # Ensure 3D viewport exists, then switch back to 2D tab to prove hidden 3D viewport STILL refreshes!
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        win.map_editor.set_view_mode(VIEW_TERRAIN, user=True)
        app.processEvents()
        assert win.map_stack.currentWidget() is not vp

        canvas = vp.canvas
        canvas._pending_terrain_mesh = None
        canvas._shadow_map.dirty = False

        update_calls: list[int] = []
        orig_update = canvas.update

        def _spy_update(*args: Any, **kwargs: Any) -> Any:
            update_calls.append(1)
            return orig_update(*args, **kwargs)

        monkeypatch.setattr(canvas, "update", _spy_update)

        ctrl = win.project_controller
        hf_before = ctrl.terrain_result.heightfield.heights.copy()

        # dry_run=True -> zero canvas.update(), zero _pending_terrain_mesh, heights bit-identical.
        dry = bridge.apply_scene_batch(
            {
                "dry_run": True,
                "operations": [
                    {
                        "op": "sculpt_plateau_region",
                        "polygon_hu": [[-384, -384], [384, -384], [384, 384], [-384, 384]],
                        "target_z_hu": 512.0,
                        "falloff_hu": 256.0,
                    }
                ],
            }
        )
        assert dry["ok"] is True
        assert dry["dry_run_rolled_back"] is True
        assert len(update_calls) == 0
        assert canvas._pending_terrain_mesh is None
        assert ctrl.terrain_generation_pending is False
        assert np.array_equal(ctrl.terrain_result.heightfield.heights, hf_before)

        # dry_run=False -> immediate synchronous terrain update + 3D mesh queued + shadow dirty + update().
        live = bridge.apply_scene_batch(
            {
                "dry_run": False,
                "operations": [
                    {
                        "op": "sculpt_plateau_region",
                        "polygon_hu": [[-384, -384], [384, -384], [384, 384], [-384, 384]],
                        "target_z_hu": 512.0,
                        "falloff_hu": 256.0,
                    },
                    {
                        "op": "carve_graded_corridor",
                        "waypoints_hu": [[-768, 0, 220.0], [768, 0, 420.0]],
                        "road_width_hu": 384.0,
                        "shoulder_falloff_hu": 256.0,
                        "max_slope_deg": 14.0,
                    },
                ],
            }
        )
        assert live["ok"] is True
        assert live["workflow"] == "procedural"
        assert live["terrain_refreshed"] is True
        assert ctrl.terrain_generation_pending is False
        assert not np.array_equal(ctrl.terrain_result.heightfield.heights, hf_before)
        assert canvas._pending_terrain_mesh is not None
        assert canvas._shadow_map.dirty is True
        assert len(update_calls) >= 1

        # 1-Undo reverts cleanly in one step back to original heightfield.
        assert ctrl.undo() is not None
        assert np.array_equal(ctrl.terrain_result.heightfield.heights, hf_before)
    finally:
        win.close()
        app.processEvents()


# ============================================================================
# 5. Skill Documentation Guard (< 115 lines)
# ============================================================================


def test_mapire_live_architect_skill_anchors_seamless_workflow_under_115_lines() -> None:
    skill_path = REPO_ROOT / ".agents" / "skills" / "mapire-live-architect" / "SKILL.md"
    assert skill_path.is_file()
    text = skill_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) < 115, f"SKILL.md must remain < 115 lines, got {len(lines)}"
    assert "promote_current=True" in text
    assert 'target_mode="vmf_overlay"' in text
    assert "clean_canvas=True" in text
    assert "strip_auto_dressing=True" in text
    assert "save_checkpoint=" in text
    assert "Zero-Manual-Export" in text
    assert "Interactive Director Cadence" in text
