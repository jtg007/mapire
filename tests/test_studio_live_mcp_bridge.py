"""End-to-end tests for Etappe 1: Studio Live GUI Bridge, ACID 1-Undo Batches,
Tactical/Vehicle Probe, MCP Resources, and Ctrl+K Agent Scene Dossier.

Covers both ``MAPIRE_BACKEND=native`` and ``MAPIRE_BACKEND=python`` with isolated
session directories so desktop Studio sessions, ``.cache/``, and ``saves/`` are
never touched.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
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
    ERR_AUTH_FAILED,
    ERR_BUSY_ACTIVE_GESTURE,
    ERR_NO_LIVE_STUDIO,
    SESSIONS_DIR_ENV_VAR,
    StudioSessionManifest,
    discover_live_sessions,
    send_bridge_request,
    write_session_manifest,
)
from core.native_backend import active_native_backend, reset_native_backend_cache
from core.scene.transform_gizmo import TransformGizmoDragSession
from tools.mapire_mcp import MapireMcpServer, RESOURCE_DEFINITIONS
from ui.main_window import MainWindow
from ui.project_controller import ProjectController

T = TypeVar("T")

MINIMAL_VMF_TEXT = """versioninfo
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
\t\t\t"material" "NATURE/DIRTFLOOR001A"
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
\t\t\t"plane" "(1024 -1024 -64) (-1024 -1024 -64) (-1024 -1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t}
\tsolid
\t{
\t\t"id" "3"
\t\tside
\t\t{
\t\t\t"id" "7"
\t\t\t"plane" "(-1024 1024 512) (1024 1024 512) (1024 960 512)"
\t\t\t"material" "CONCRETE/CONCRETEWALL001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "8"
\t\t\t"plane" "(-1024 960 0) (1024 960 0) (1024 1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "9"
\t\t\t"plane" "(-1024 1024 512) (-1024 960 512) (-1024 960 0)"
\t\t\t"material" "CONCRETE/CONCRETEWALL001A"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "10"
\t\t\t"plane" "(1024 1024 0) (1024 960 0) (1024 960 512)"
\t\t\t"material" "CONCRETE/CONCRETEWALL001A"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "11"
\t\t\t"plane" "(1024 1024 512) (-1024 1024 512) (-1024 1024 0)"
\t\t\t"material" "CONCRETE/CONCRETEWALL001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "12"
\t\t\t"plane" "(1024 960 0) (-1024 960 0) (-1024 960 512)"
\t\t\t"material" "CONCRETE/CONCRETEWALL001A"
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
\t"classname" "emp_info_player_imp"
\t"origin" "-256 0 16"
\t"angles" "0 0 0"
}
entity
{
\t"id" "11"
\t"classname" "emp_info_player_nf"
\t"origin" "256 0 16"
\t"angles" "0 180 0"
}
entity
{
\t"id" "12"
\t"classname" "env_fog_controller"
\t"origin" "0 0 128"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"farz" "65536"
\t"fogstart" "4000"
\t"fogend" "24000"
\t"fogcolor" "180 200 220"
}
"""


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mapire-live-bridge-test"])
    assert isinstance(app, QApplication)
    return app


def _run_while_pumping_qt(app: QApplication, fn: Callable[[], T], *, timeout_s: float = 15.0) -> T:
    """Run a blocking TCP client call on a worker thread while pumping Qt's main-thread event loop."""

    holder: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            holder["result"] = fn()
        except BaseException as exc:
            holder["error"] = exc
        finally:
            done.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        app.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt main-thread bridge response")
        time.sleep(0.005)
    thread.join(timeout=2.0)
    app.processEvents()
    if "error" in holder:
        raise holder["error"]
    return holder["result"]


def _flat_procedural_state(*, width_hu: float = 8192.0, height_hu: float = 8192.0) -> ProjectState:
    ts = TerrainSettings(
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
        resource_pad_radius_hu=512.0,
    )
    return ensure_valid(
        ProjectState(
            map_name="emp_bridge_test",
            seed=17,
            map_width_hu=width_hu,
            map_height_hu=height_hu,
            be_base=Base(Faction.BE, -width_hu * 0.32, 0.0, radius_hu=1024.0),
            nf_base=Base(Faction.NF, width_hu * 0.32, 0.0, radius_hu=1024.0),
            resources=(
                Resource("res_be_1", -width_hu * 0.18, 1024.0, radius_hu=512.0),
                Resource("res_nf_1", width_hu * 0.18, -1024.0, radius_hu=512.0),
            ),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=ts,
        )
    )


def _create_live_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_terrain: bool = True,
) -> tuple[QApplication, MainWindow, Path]:
    sessions_dir = tmp_path / "studio_sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))
    app = _ensure_qapp()
    state = _flat_procedural_state()
    ctrl = ProjectController(state)
    if with_terrain:
        ctrl.replace_terrain(generate_terrain(state))
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    app.processEvents()
    return app, win, sessions_dir


# ------------------------------------------------------------------ 1. Auth, Dead-PID Cleanup & Permissions


def test_live_bridge_auth_rejection_dead_pid_cleanup_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, win, sessions_dir = _create_live_window(tmp_path, monkeypatch)
    try:
        bridge = win.live_bridge
        assert bridge.is_listening is True
        assert bridge.port > 0
        assert bridge.manifest is not None
        assert bridge.manifest_path is not None and bridge.manifest_path.is_file()
        assert len(bridge.auth_token) == 64  # 256-bit hex

        if sys.platform != "win32":
            mode_bits = stat.S_IMODE(bridge.manifest_path.stat().st_mode)
            assert mode_bits == 0o600

        # Plant dead-PID and corrupt manifests; discovery must prune them while keeping the live session.
        dead_manifest = StudioSessionManifest(
            pid=99999999,
            host="127.0.0.1",
            port=59999,
            auth_token="0" * 64,
            mode="procedural",
            started_at=1.0,
            updated_at=1.0,
        )
        dead_path = write_session_manifest(dead_manifest, sessions_dir=sessions_dir)
        corrupt_path = sessions_dir / "session_corrupt.json"
        corrupt_path.write_text("{not valid json", encoding="utf-8")

        live_sessions = discover_live_sessions(sessions_dir=sessions_dir, cleanup_dead=True)
        assert len(live_sessions) == 1
        assert live_sessions[0].pid == os.getpid()
        assert live_sessions[0].port == bridge.port
        assert not dead_path.exists()
        assert not corrupt_path.exists()

        # Wrong auth token MUST be rejected with STUDIO_AUTH_FAILED.
        bad_resp = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(live_sessions[0], "bridge_status", {}, auth_token="f" * 64),
        )
        assert bad_resp["ok"] is False
        assert bad_resp["error_code"] == ERR_AUTH_FAILED

        # Missing/empty auth token MUST be rejected.
        empty_resp = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(live_sessions[0], "bridge_status", {}, auth_token=""),
        )
        assert empty_resp["ok"] is False
        assert empty_resp["error_code"] == ERR_AUTH_FAILED

        # Valid auth token succeeds.
        ok_resp = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(live_sessions[0], "bridge_status", {}),
        )
        assert ok_resp["ok"] is True
        assert ok_resp["data"]["execution_mode"] == "live_gui"
        assert ok_resp["data"]["port"] == bridge.port
        manifest_path = bridge.manifest_path
    finally:
        win.close()
        app.processEvents()

    # Manifest must be cleanly removed on closeEvent / shutdown.
    assert manifest_path is not None and not manifest_path.exists()


# ------------------------------------------------------------------ 2. Active-Drag / Gizmo Guard


def test_live_bridge_active_drag_guard_blocks_writes_with_zero_history_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, win, sessions_dir = _create_live_window(tmp_path, monkeypatch, with_terrain=False)
    vmf_file = tmp_path / "arena.vmf"
    vmf_file.write_text(MINIMAL_VMF_TEXT, encoding="utf-8", newline="\n")
    try:
        assert win.open_vmf_scene(vmf_file, use_disk_cache=False) is True
        win.wait_for_pending_io()
        app.processEvents()

        be = win.scene_controller.vmf_backend
        assert be is not None
        baseline_overlay = be.overlay
        baseline_rev = be.objects.overlay_revision
        assert be.history.can_undo is False

        manifest = discover_live_sessions(sessions_dir=sessions_dir, cleanup_dead=False)[0]

        # Simulate active user gizmo/2D drag gesture + uncommitted preview_key.
        win.map_editor._panning = True
        assert win.has_active_drag_gesture() is True

        # Read calls remain allowed during active drag.
        read_reply = _run_while_pumping_qt(
            app, lambda: send_bridge_request(manifest, "get_live_context", {})
        )
        assert read_reply["ok"] is True
        assert read_reply["data"]["mode"] == "vmf_overlay"

        # Mutating batch MUST be rejected with STUDIO_BUSY_ACTIVE_GESTURE & 0 history corruption.
        write_reply = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "Blocked drag mutation",
                    "operations": [
                        {"op": "place_entity", "classname": "info_target", "origin": [0.0, 0.0, 64.0]}
                    ],
                },
            ),
        )
        assert write_reply["ok"] is False
        assert write_reply["error_code"] == ERR_BUSY_ACTIVE_GESTURE
        assert be.overlay == baseline_overlay
        assert be.objects.overlay_revision == baseline_rev
        assert be.history.can_undo is False

        # Also test 3D transform gizmo drag guard directly on Viewport3D canvas.
        win.map_editor._panning = False
        vp = win._ensure_viewport_3d()
        gizmo = vp.canvas._transform_gizmo_3d
        gizmo._drag_session = TransformGizmoDragSession(
            handle="x",
            start_origin=(0.0, 0.0, 16.0),
            start_angles=(0.0, 0.0, 0.0),
            scale_hu=96.0,
            z_scale=1.0,
        )
        gizmo._drag_object_id = "base:10"
        assert gizmo.is_dragging is True
        assert win.has_active_drag_gesture() is True
        write_reply_3d = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "Blocked 3D gizmo drag mutation",
                    "operations": [
                        {"op": "place_entity", "classname": "info_target", "origin": [64.0, 0.0, 64.0]}
                    ],
                },
            ),
        )
        assert write_reply_3d["ok"] is False
        assert write_reply_3d["error_code"] == ERR_BUSY_ACTIVE_GESTURE
        assert be.overlay == baseline_overlay
        assert be.history.can_undo is False

        # Once drag ends, the exact same write succeeds cleanly.
        gizmo._drag_session = None
        gizmo._drag_object_id = None
        assert win.has_active_drag_gesture() is False
        ok_write = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "Post-drag placement",
                    "operations": [
                        {"op": "place_entity", "classname": "info_target", "origin": [64.0, 0.0, 64.0]}
                    ],
                },
            ),
        )
        assert ok_write["ok"] is True
        assert be.history.can_undo is True
    finally:
        win.close()
        app.processEvents()


# ------------------------------------------------------------------ 3. JSON-RPC Roundtrip: Procedural 3-Op Batch + 1 Undo + Rollback


def test_jsonrpc_live_roundtrip_procedural_3op_batch_exact_1_undo_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, win, sessions_dir = _create_live_window(tmp_path, monkeypatch, with_terrain=True)
    server = MapireMcpServer(sessions_dir=sessions_dir)
    try:
        def rpc(method: str, params: dict[str, Any], rid: int) -> dict[str, Any]:
            resp = _run_while_pumping_qt(
                app, lambda: server.handle_message({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            )
            assert resp is not None
            return resp

        # 1) Bridge status confirms live_gui routing
        st_resp = rpc("tools/call", {"name": "mapire_bridge_status", "arguments": {}}, 1)
        assert st_resp["result"]["isError"] is False
        st_data = st_resp["result"]["structuredContent"]
        assert st_data["execution_mode"] == "live_gui"
        assert st_data["workflow"] == "procedural"

        # 2) Live context reports camera & heightfield crosshair hit
        ctx_resp = rpc("tools/call", {"name": "mapire_get_live_context", "arguments": {}}, 2)
        assert ctx_resp["result"]["isError"] is False
        ctx_data = ctx_resp["result"]["structuredContent"]
        assert ctx_data["mode"] == "procedural"
        assert ctx_data["crosshair_hit"]["hit"] is True
        assert ctx_data["crosshair_hit"]["hit_kind"] == "heightfield_terrain"
        assert ctx_data["crosshair_hit"]["sector"] is not None

        # 3) Apply 3-operation atomic batch -> verify exactly 1 Undo step & 1:1 Ctrl+Z restore
        orig_state = win.project_controller.state
        batch_resp = rpc(
            "tools/call",
            {
                "name": "mapire_apply_scene_batch",
                "arguments": {
                    "summary": "Place bunker cover cluster",
                    "operations": [
                        {"op": "place_prop", "kind_id": "tree", "x": 128.0, "y": 256.0, "yaw_degrees": 45.0},
                        {"op": "place_structure", "kind": "bunker", "x": 384.0, "y": 0.0, "yaw_degrees": 90.0},
                        {
                            "op": "place_zone",
                            "zone_kind": "comm_restrict",
                            "bounds_min": [-256.0, -256.0, 0.0],
                            "bounds_max": [256.0, 256.0, 512.0],
                            "label": "Agent No-Build",
                        },
                    ],
                },
            },
            3,
        )
        assert batch_resp["result"]["isError"] is False
        bdata = batch_resp["result"]["structuredContent"]
        assert bdata["ok"] is True
        assert bdata["undo_steps_added"] == 1
        assert bdata["operation_count"] == 3
        assert len(win.project_controller.state.manual_props) == len(orig_state.manual_props) + 1
        assert len(win.project_controller.state.structures) == len(orig_state.structures) + 1
        assert len(win.project_controller.state.map_zones) == len(orig_state.map_zones) + 1

        # Trigger Ctrl+Z once -> entire 3-op batch must revert 1:1!
        win._actions["undo"].trigger()
        app.processEvents()
        assert win.project_controller.state == orig_state

        # 4) Invalid step 3 (index 2: banned prop model) must roll back ALL 3 ops cleanly
        bad_resp = rpc(
            "tools/call",
            {
                "name": "mapire_apply_scene_batch",
                "arguments": {
                    "summary": "Must fail at step 3",
                    "operations": [
                        {"op": "place_prop", "kind_id": "tree", "x": 128.0, "y": 128.0},
                        {"op": "place_structure", "kind": "bunker", "x": 512.0, "y": 128.0},
                        {"op": "place_prop", "kind_id": "tree", "x": 256.0, "y": 256.0, "model": "models/trees/lighttree04a.mdl"},
                    ],
                },
            },
            4,
        )
        assert bad_resp["result"]["isError"] is True
        err_data = bad_resp["result"]["structuredContent"]
        assert err_data["ok"] is False
        assert err_data["step_index"] == 2
        assert err_data["code"] == "BANNED_PROP_MODEL"
        assert win.project_controller.state == orig_state

        # 5) Capture live view PNG into isolated temp dir
        cap_dir = tmp_path / "live_caps"
        cap_resp = rpc(
            "tools/call",
            {
                "name": "mapire_capture_live_views",
                "arguments": {"include_current_view": True, "width": 320, "height": 200, "output_dir": str(cap_dir)},
            },
            5,
        )
        assert cap_resp["result"]["isError"] is False
        cap_data = cap_resp["result"]["structuredContent"]
        assert cap_data["ok"] is True
        assert cap_data["view_count"] == 1
        assert Path(cap_data["views"][0]["png_path"]).is_file()
    finally:
        server.dispose()
        win.close()
        app.processEvents()


# ------------------------------------------------------------------ 4. JSON-RPC Roundtrip: VMF Mode, Hard Rules & Focus/Cutaway


def test_jsonrpc_live_roundtrip_vmf_3op_batch_hard_rules_and_focus_cutaway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, win, sessions_dir = _create_live_window(tmp_path, monkeypatch, with_terrain=False)
    vmf_file = tmp_path / "fortress_test.vmf"
    vmf_file.write_text(MINIMAL_VMF_TEXT, encoding="utf-8", newline="\n")
    server = MapireMcpServer(sessions_dir=sessions_dir)
    try:
        assert win.open_vmf_scene(vmf_file, use_disk_cache=False) is True
        win.wait_for_pending_io()
        app.processEvents()

        be = win.scene_controller.vmf_backend
        assert be is not None
        baseline_overlay = be.overlay

        def rpc(method: str, params: dict[str, Any], rid: int) -> dict[str, Any]:
            resp = _run_while_pumping_qt(
                app, lambda: server.handle_message({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            )
            assert resp is not None
            return resp

        # 1) Valid 3-op VMF batch: foliage prop (auto VRAD flags) + valid I/O on $step_0 + bunker structure
        ok_batch = rpc(
            "tools/call",
            {
                "name": "mapire_apply_scene_batch",
                "arguments": {
                    "summary": "VMF 3-op atomic test",
                    "operations": [
                        {
                            "op": "place_prop",
                            "model": "models/props_foliage/tree_pine01.mdl",
                            "origin": [128.0, 128.0, 0.0],
                            "ground_snap": True,
                        },
                        {
                            "op": "add_entity_io",
                            "object_id": "$step_0",
                            "output": "OnUser1",
                            "target": "!self",
                            "input_name": "Kill",
                            "params": "",
                        },
                        {
                            "op": "place_structure",
                            "kind": "bunker",
                            "origin": [-256.0, 256.0, 0.0],
                            "yaw_degrees": 45.0,
                        },
                    ],
                },
            },
            10,
        )
        assert ok_batch["result"]["isError"] is False
        bdata = ok_batch["result"]["structuredContent"]
        assert bdata["undo_steps_added"] == 1
        assert bdata["operation_count"] == 3
        created_eid = bdata["results"][0]["ref"]["item_id"]
        created_ent = be.objects.get(created_eid)
        assert created_ent is not None
        kv_map = dict(created_ent.kv)
        assert kv_map.get("disableselfshadowing") == "1"
        assert kv_map.get("ignorenormals") == "1"

        # Focus & select the newly created entity + enable Z-Cutaway via mapire_focus_or_select
        foc_resp = rpc(
            "tools/call",
            {
                "name": "mapire_focus_or_select",
                "arguments": {
                    "selected_refs": [{"kind": "entity", "item_id": created_eid}],
                    "z_cutaway": {"enabled": True, "cut_z_hu": 256.0},
                },
            },
            11,
        )
        assert foc_resp["result"]["isError"] is False
        fctx = foc_resp["result"]["structuredContent"]
        assert fctx["selection_count"] == 1
        assert fctx["selected_refs"][0]["item_id"] == created_eid
        assert fctx["z_cutaway"]["enabled"] is True
        assert fctx["z_cutaway"]["cut_z_hu"] == 256.0

        # Single Ctrl+Z reverts ALL 3 VMF ops cleanly!
        win._actions["undo"].trigger()
        app.processEvents()
        assert be.overlay == baseline_overlay

        # 2) Hard Source Engine Rule ACID rollbacks (step 3 fails -> 0 changes)
        for idx_case, bad_step3 in enumerate(
            [
                {"op": "place_prop", "model": "models/props_wasteland/rockcliff_cluster01a.mdl", "skin": 0, "origin": [0.0, 0.0, 0.0]},
                {"op": "set_atmosphere", "farz": -1},
                {"op": "add_entity_io", "object_id": "$step_0", "output": "OnTrigger", "target": "door,bad", "input_name": "Open"},
                {"op": "place_block_volume", "zone_kind": "clip_all", "bounds_min": [-20000.0, 0.0, 0.0], "bounds_max": [0.0, 256.0, 256.0]},
            ],
            start=20,
        ):
            fail_resp = rpc(
                "tools/call",
                {
                    "name": "mapire_apply_scene_batch",
                    "arguments": {
                        "summary": f"Hard-rule rollback {idx_case}",
                        "operations": [
                            {"op": "place_entity", "classname": "info_target", "origin": [32.0, 32.0, 16.0]},
                            {"op": "set_keyvalues", "object_id": "$step_0", "keyvalues": {"targetname": "tmp_target"}},
                            bad_step3,
                        ],
                    },
                },
                idx_case,
            )
            assert fail_resp["result"]["isError"] is True
            err = fail_resp["result"]["structuredContent"]
            assert err["step_index"] == 2
            assert be.overlay == baseline_overlay
            assert be.history.can_undo is False
    finally:
        server.dispose()
        win.close()
        app.processEvents()


# ------------------------------------------------------------------ 5. Vehicle Probe, MCP Resources & Scene Dossier (native + python)


@pytest.mark.parametrize("backend_mode", ["native", "python"])
def test_probe_tactics_resources_and_scene_dossier_both_backends(
    backend_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MAPIRE_REQUIRE_NATIVE", raising=False)
    monkeypatch.setenv("MAPIRE_BACKEND", backend_mode)
    reset_native_backend_cache()
    if backend_mode == "native":
        try:
            assert active_native_backend() == "native"
        except Exception:
            pytest.skip("mapire_native extension not available in this environment")
    else:
        assert active_native_backend() == "python"

    app, win, sessions_dir = _create_live_window(tmp_path, monkeypatch, with_terrain=True)
    server = MapireMcpServer(sessions_dir=sessions_dir)
    try:
        def rpc(method: str, params: dict[str, Any], rid: int) -> dict[str, Any]:
            resp = _run_while_pumping_qt(
                app, lambda: server.handle_message({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            )
            assert resp is not None
            return resp

        # 1) mapire_probe_tactics_and_vehicle for NF Heavy Tank, BE Commander, and Infantry + EMPIRES_INGAME build probe
        for rid, unit in ((1, "nf_heavy"), (2, "be_command"), (3, "infantry")):
            probe_resp = rpc(
                "tools/call",
                {
                    "name": "mapire_probe_tactics_and_vehicle",
                    "arguments": {
                        "start_xy": [-1024.0, 0.0],
                        "goal_xy": [1024.0, 0.0],
                        "unit": unit,
                        "max_time_s": 30.0,
                        "build_probes": [
                            {"x": 0.0, "y": 0.0, "building_kind": "barracks", "faction": "BE"},
                            {"x": 0.0, "y": 512.0, "building_kind": "vf", "faction": "NF"},
                        ],
                        "include_check_report": True,
                    },
                },
                rid,
            )
            assert probe_resp["result"]["isError"] is False
            pdata = probe_resp["result"]["structuredContent"]
            assert pdata["ok"] is True
            dp = pdata["drive_probe"]
            assert dp["reached_goal"] is True
            assert dp["stuck"] is False
            assert dp["travel_time_s"] > 0.0
            assert dp["min_belly_clearance_hu"] > 0.0
            assert len(pdata["build_probes"]) == 2
            assert pdata["build_probes"][0]["profile"] == "empires_ingame"
            assert pdata["build_probes"][0]["fits"] is True
            assert "check_report" in pdata

        # 1b) Place a blocking vehicle clip zone across x=0 and verify stuck_at_hu triggers cleanly
        block_batch = rpc(
            "tools/call",
            {
                "name": "mapire_apply_scene_batch",
                "arguments": {
                    "summary": "Place test vehicle blocker",
                    "operations": [
                        {
                            "op": "place_zone",
                            "kind": "clip_all",
                            "points": [[-64.0, -512.0], [64.0, -512.0], [64.0, 512.0], [-64.0, 512.0]],
                            "mirror": False,
                        }
                    ],
                },
            },
            4,
        )
        assert block_batch["result"]["isError"] is False
        stuck_resp = rpc(
            "tools/call",
            {
                "name": "mapire_probe_tactics_and_vehicle",
                "arguments": {
                    "start_xy": [-768.0, 0.0],
                    "goal_xy": [768.0, 0.0],
                    "unit": "nf_heavy",
                    "max_time_s": 18.0,
                    "include_check_report": False,
                },
            },
            5,
        )
        assert stuck_resp["result"]["isError"] is False
        s_dp = stuck_resp["result"]["structuredContent"]["drive_probe"]
        assert s_dp["reached_goal"] is False
        assert s_dp["stuck"] is True
        assert s_dp["stuck_at_hu"] is not None
        win._actions["undo"].trigger()
        app.processEvents()
        assert len(win.project_controller.state.map_zones) == 0

        # 2) resources/list + resources/read (with ?q= query filter)
        rlist = rpc("resources/list", {}, 10)
        listed_uris = {r["uri"] for r in rlist["result"]["resources"]}
        assert listed_uris == {r["uri"] for r in RESOURCE_DEFINITIONS}

        for rid, uri, check_key in (
            (11, "mapire://catalog/entities?q=emp_", "entities"),
            (12, "mapire://catalog/props?q=tree", "procedural_prop_kinds"),
            (13, "mapire://catalog/mprefabs", "mprefabs"),
            (14, "mapire://catalog/materials?q=terrain", "materials"),
            (15, "mapire://catalog/zones?q=clip", "map_zones"),
            (16, "mapire://scene/check_report", "issues"),
        ):
            rread = rpc("resources/read", {"uri": uri}, rid)
            contents = rread["result"]["contents"]
            assert len(contents) == 1
            parsed = json.loads(contents[0]["text"])
            assert check_key in parsed

        # 3) Ctrl+K Command Palette -> "Copy Agent Scene Dossier"
        matches = win.command_palette_controller.search("Copy Agent Scene Dossier")
        assert matches, "Expected 'Copy Agent Scene Dossier' in Command Palette search results"
        top = matches[0]
        assert top.command.command_id == "agent:copy_scene_dossier"
        executed = win.command_palette_controller.execute_match(top)
        assert executed is True
        clip = QApplication.clipboard()
        assert clip is not None
        dossier_text = clip.text()
        assert "# Mapire Studio — Agent Scene Dossier" in dossier_text
        assert "```json" in dossier_text
        json_block = dossier_text.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
        dossier_obj = json.loads(json_block)
        assert dossier_obj["bridge_status"]["execution_mode"] == "live_gui"
        assert dossier_obj["context"]["map_name"] == "emp_bridge_test"
        assert "nearby_objects" in dossier_obj
        assert "check_warnings" in dossier_obj
    finally:
        server.dispose()
        win.close()
        app.processEvents()
        reset_native_backend_cache()


# ------------------------------------------------------------------ 6. Dual-Mode Headless Fallback & Strict Live Error


def test_dual_mode_headless_fallback_and_strict_live_error(tmp_path: Path) -> None:
    empty_sessions = tmp_path / "empty_sessions"
    empty_sessions.mkdir(parents=True, exist_ok=True)
    server = MapireMcpServer(sessions_dir=empty_sessions)
    try:
        # Auto mode falls back seamlessly to headless_warm when no Studio is running.
        auto_resp = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mapire_bridge_status", "arguments": {}}}
        )
        assert auto_resp is not None and auto_resp["result"]["isError"] is False
        assert auto_resp["result"]["structuredContent"]["execution_mode"] == "headless_warm"

        # Strict execution_mode="live" returns structured NO_LIVE_STUDIO error.
        live_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "mapire_bridge_status", "arguments": {"execution_mode": "live"}},
            }
        )
        assert live_resp is not None and live_resp["result"]["isError"] is True
        assert live_resp["result"]["structuredContent"]["error_code"] == ERR_NO_LIVE_STUDIO
    finally:
        server.dispose()
