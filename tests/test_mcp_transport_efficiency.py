"""Tests for Package A MCP transport efficiency, lazy startup, keep-alive TCP, and temp PNG pruning."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile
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
from core.atomic_io import prune_temp_capture_dirs
from core.live_bridge_protocol import (
    BRIDGE_HOST,
    BridgeConnectionClient,
    LiveSessionCache,
    SESSIONS_DIR_ENV_VAR,
    StudioSessionManifest,
    decode_bridge_line,
    encode_bridge_line,
    write_session_manifest,
)
from core.scene_snapshot import (
    build_procedural_inventory_snapshot,
    build_vmf_inventory_snapshot,
    summarize_procedural_inventory_counts,
    summarize_vmf_inventory_counts,
)
from tools.mcp_delta_tracker import COMPACT_INLINE_MAX_BYTES, _build_class_summary
from tools.mcp_router import MapireMcpRouter
from ui.main_window import MainWindow
from ui.project_controller import ProjectController
from ui.studio_live_bridge_ops import live_render_visual_sheet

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
\t\t\t"plane" "(1024 -1024 -64) (-1024 -1024 -64) (-1024 -1024 0)"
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
        app = QApplication(["mapire-mcp-transport-test"])
    assert isinstance(app, QApplication)
    return app


def _run_while_pumping_qt(app: QApplication, fn: Callable[[], T], *, timeout_s: float = 15.0) -> T:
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
        time.sleep(0.004)
    thread.join(timeout=2.0)
    app.processEvents()
    if "error" in holder:
        raise holder["error"]
    return holder["result"]


def _flat_state() -> ProjectState:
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
            map_name="emp_transport_test",
            seed=23,
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            be_base=Base(Faction.BE, -2048.0, 0.0, radius_hu=1024.0),
            nf_base=Base(Faction.NF, 2048.0, 0.0, radius_hu=1024.0),
            resources=(
                Resource("res_be_1", -1024.0, 512.0, radius_hu=512.0),
                Resource("res_nf_1", 1024.0, -512.0, radius_hu=512.0),
            ),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=ts,
        )
    )


def test_bridge_keep_alive_tcp_reuse_reconnect_and_manifest_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify persistent keep-alive TCP socket reuse, automatic reconnect on peer drop, and mtime manifest caching."""
    accept_count = 0
    drop_after_first_n = {"limit": 0}
    handled = 0
    stop_evt = threading.Event()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((BRIDGE_HOST, 0))
    srv.listen(4)
    srv.settimeout(0.1)
    port = int(srv.getsockname()[1])

    def _serve() -> None:
        nonlocal accept_count, handled
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            accept_count += 1
            conn.settimeout(0.2)
            buf = bytearray()
            try:
                while not stop_evt.is_set():
                    try:
                        chunk = conn.recv(4096)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while (nl := buf.find(b"\n")) >= 0:
                        req = decode_bridge_line(bytes(buf[:nl]))
                        del buf[: nl + 1]
                        handled += 1
                        reply = {"ok": True, "id": req.get("id"), "data": {"handled": handled, "method": req["method"]}}
                        conn.sendall(encode_bridge_line(reply))
                        if drop_after_first_n["limit"] and handled == drop_after_first_n["limit"]:
                            conn.close()
                            raise OSError("forced peer drop")
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    client = BridgeConnectionClient()
    try:
        token = "a" * 64
        manifest = StudioSessionManifest(
            pid=os.getpid(),
            host=BRIDGE_HOST,
            port=port,
            auth_token=token,
            game_dir=str(tmp_path / "empires"),
        )
        # 5 sequential calls reuse a single TCP connection
        for idx in range(5):
            r = client.send_request(manifest, "bridge_status", {})
            assert r["ok"] is True
            assert r["data"]["handled"] == idx + 1
        assert accept_count == 1
        assert client.is_connected is True

        # Force peer disconnect after request #6; request #7 reconnects seamlessly on read call
        drop_after_first_n["limit"] = 6
        r6 = client.send_request(manifest, "bridge_status", {})
        assert r6["ok"] is True
        time.sleep(0.05)
        r7 = client.send_request(manifest, "bridge_status", {})
        assert r7["ok"] is True
        assert accept_count == 2
    finally:
        client.close()
        stop_evt.set()
        thread.join(timeout=2.0)
        srv.close()

    # Verify LiveSessionCache avoids repeated directory scans when mtime is unchanged
    sessions_dir = tmp_path / "sessions"
    write_session_manifest(
        StudioSessionManifest(
            pid=os.getpid(),
            host=BRIDGE_HOST,
            port=port,
            auth_token="b" * 64,
            game_dir=str(tmp_path / "empires_dir"),
        ),
        sessions_dir=sessions_dir,
    )
    import core.live_bridge_protocol as lbp

    scan_calls = 0
    orig_discover = lbp.discover_live_sessions

    def _counting_discover(*args: Any, **kwargs: Any) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return orig_discover(*args, **kwargs)

    monkeypatch.setattr(lbp, "discover_live_sessions", _counting_discover)
    cache = LiveSessionCache(sessions_dir=sessions_dir, ttl_seconds=5.0)
    for _ in range(5):
        found = cache.select_session()
        assert found is not None
        assert found.game_dir == str(tmp_path / "empires_dir")
    assert scan_calls == 1

    cache.invalidate()
    assert cache.select_session() is not None
    assert scan_calls == 2


def test_inventory_summary_parity_and_compact_focus_and_lazy_live_router(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact summary parity, <6KB focus_or_select, zero-inventory compact context, metadata_only catalogs, and lazy WarmMapireSession."""
    app = _ensure_qapp()
    sessions_dir = tmp_path / "studio_sessions"
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    vmf_path = tmp_path / "transport_map.vmf"
    vmf_path.write_text(_SIMPLE_VMF, encoding="utf-8")

    st = _flat_state()
    tr = generate_terrain(st)
    ctrl = ProjectController(st)
    ctrl.replace_terrain(tr)

    # Procedural summary parity check before opening VMF
    proc_snap = build_procedural_inventory_snapshot(st, tr.heightfield, scene_revision=0)
    proc_sum = summarize_procedural_inventory_counts(st)
    assert proc_sum["total_item_count"] == proc_snap.item_count
    assert proc_sum["sector_counts"] == proc_snap.sector_counts
    assert proc_sum["class_summary"] == _build_class_summary(proc_snap)

    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    router = MapireMcpRouter(sessions_dir=sessions_dir, use_catalog_disk_cache=False)
    try:
        # Lazy init: router must NOT instantiate WarmMapireSession on construction
        assert router.has_headless_session is False

        assert win.open_workspace_file(vmf_path, interactive_bsp=False, check_dirty=False) is True
        if win._vmf_presenter.io_running:
            win._vmf_presenter.wait_for_io()
        app.processEvents()

        # Populate 120 ConvexBrushes so an uncompacted get_live_context would be >> 20 KB
        assert win.live_bridge.is_listening is True
        assert win.live_bridge.manifest is not None
        assert win.live_bridge.manifest.game_dir == (str(win.session.game_dir) if win.session.game_dir else None)

        brush_ops = [
            {
                "op": "create_convex_brush",
                "brush_id": f"box_{idx:03d}",
                "bounds_min": [-900.0 + (idx % 12) * 140.0, -900.0 + (idx // 12) * 140.0, 0.0],
                "bounds_max": [-820.0 + (idx % 12) * 140.0, -820.0 + (idx // 12) * 140.0, 96.0],
            }
            for idx in range(120)
        ]
        batch_res = _run_while_pumping_qt(
            app,
            lambda: router.call_tool("mapire_apply_scene_batch", {"operations": brush_ops, "summary": "Add 120 boxes"}),
        )
        assert batch_res["ok"] is True

        # Verify VMF zero-SHA1 summary matches full VMF inventory snapshot 1:1
        be = win.scene_controller.vmf_backend
        assert be is not None
        vmf_snap = build_vmf_inventory_snapshot(be, scene_revision=int(win.session.scene_revision))
        vmf_sum = summarize_vmf_inventory_counts(be)
        assert vmf_sum["total_item_count"] == vmf_snap.item_count
        assert vmf_sum["sector_counts"] == vmf_snap.sector_counts
        assert vmf_sum["class_summary"] == _build_class_summary(vmf_snap)

        # Spy on live bridge dispatch to verify transport wire payloads
        wire_log: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        orig_dispatch = win.live_bridge.dispatch_method

        def _spy_dispatch(method: str, params: Any) -> dict[str, Any]:
            res = orig_dispatch(method, params)
            wire_log.append((method, dict(params), dict(res)))
            return res

        monkeypatch.setattr(win.live_bridge, "dispatch_method", _spy_dispatch)

        # 1) mapire_focus_or_select must be compact (< 6 KB) and omit bulky brush lists
        foc = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_focus_or_select",
                {"origin_hu": [0.0, 0.0, 64.0], "z_cutaway": {"enabled": True, "cut_z_hu": 128.0}},
            ),
        )
        foc_bytes = len(json.dumps(foc, separators=(",", ":")).encode("utf-8"))
        assert foc["ok"] is True
        assert foc["compact_inline"] is True
        assert foc["convex_brush_count"] == 120
        assert "convex_brushes" not in foc
        assert "brush_entities" not in foc
        assert foc["z_cutaway"]["enabled"] is True
        assert foc_bytes < COMPACT_INLINE_MAX_BYTES

        # 2) Default mapire_get_live_context (compact_inline=True) skips _inventory_items & convex_brushes on TCP wire
        wire_log.clear()
        ctx = _run_while_pumping_qt(app, lambda: router.call_tool("mapire_get_live_context", {}))
        assert ctx["ok"] is True
        assert ctx["compact_inline"] is True
        assert ctx["total_item_count"] == vmf_snap.item_count
        assert ctx["sector_counts"] == vmf_snap.sector_counts
        assert len(json.dumps(ctx, separators=(",", ":")).encode("utf-8")) < COMPACT_INLINE_MAX_BYTES
        assert len(wire_log) == 1
        _m, req_p, raw_wire = wire_log[0]
        assert req_p.get("_compact_summary_only") is True
        assert "_inventory_items" not in raw_wire
        assert raw_wire.get("convex_brushes") == []

        # 3) Revision delta caching: first since_revision="auto" caches rev; second reuses rev with 0 _inventory_items
        wire_log.clear()
        _ = _run_while_pumping_qt(
            app, lambda: router.call_tool("mapire_get_live_context", {"since_revision": "auto"})
        )
        assert "_inventory_items" in wire_log[-1][2]
        wire_log.clear()
        d2 = _run_while_pumping_qt(
            app, lambda: router.call_tool("mapire_get_live_context", {"since_revision": "auto"})
        )
        assert d2["delta_mode"] == "revision_delta"
        assert d2["unchanged"] is True
        assert "_inventory_items" not in wire_log[-1][2]
        assert wire_log[-1][2].get("_inventory_reused_revision") == int(win.session.scene_revision)

        # 4) mapire://catalog/zones makes 0 TCP calls; indexed catalogs send metadata_only=True
        wire_log.clear()
        zones = _run_while_pumping_qt(app, lambda: router.read_resource("mapire://catalog/zones?q=clip"))
        assert zones["count"] >= 1
        assert wire_log == []

        mat_res = _run_while_pumping_qt(app, lambda: router.read_resource("mapire://catalog/materials?q=concrete"))
        assert mat_res["count"] >= 1
        assert len(wire_log) == 1
        assert wire_log[0][1].get("metadata_only") is True
        assert "materials" not in wire_log[0][2]
        assert "vmf_materials" in wire_log[0][2]

        # 5) Run guardians, mprefabs resource, bridge_status & capture — WarmMapireSession STILL never created!
        _ = _run_while_pumping_qt(app, lambda: router.call_tool("mapire_bridge_status", {}))
        _ = _run_while_pumping_qt(app, lambda: router.call_tool("mapire_run_studio_guardians", {"include_clearance": False}))
        _ = _run_while_pumping_qt(app, lambda: router.read_resource("mapire://catalog/mprefabs"))
        assert router.has_headless_session is False
    finally:
        router.dispose()
        assert router.has_headless_session is False
        win.close()
        app.processEvents()


def test_prune_temp_capture_dirs_ring_buffer_and_visual_sheet_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify capture temp dir ring-buffer pruning and immediate intermediate cleanup in live_render_visual_sheet."""
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(tmp_path / "studio_sessions"))
    base = tmp_path / "captures"
    base.mkdir()
    unrelated = base / "keep_me_manual"
    unrelated.mkdir()
    created: list[Path] = []
    for idx in range(22):
        d = base / f"capture_{idx:03d}"
        d.mkdir()
        (d / "00_view.png").write_bytes(b"PNG")
        ts = 1_700_000_000 + idx * 10
        os.utime(d, (ts, ts))
        created.append(d)

    newest = created[-1]
    removed = prune_temp_capture_dirs(base, keep_latest=16, exclude=newest)
    assert removed == 6
    remaining = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("capture_"))
    assert len(remaining) == 16
    assert newest.name in remaining
    assert created[0].exists() is False
    assert unrelated.exists() is True

    # Verify live_render_visual_sheet cleans up its intermediate capture_* directory immediately
    app = _ensure_qapp()
    st = _flat_state()
    tr = generate_terrain(st)
    ctrl = ProjectController(st)
    ctrl.replace_terrain(tr)
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    try:
        base_tmp = Path(tempfile.gettempdir()) / "mapire_live_views"
        before_dirs = {p.name for p in base_tmp.iterdir() if p.is_dir()} if base_tmp.is_dir() else set()
        out_png = tmp_path / "sheet.png"
        res = live_render_visual_sheet(win, {"output_png": str(out_png), "panel_width": 320, "panel_height": 200})
        assert res["ok"] is True
        assert out_png.is_file()
        after_dirs = {p.name for p in base_tmp.iterdir() if p.is_dir()} if base_tmp.is_dir() else set()
        # No new intermediate capture_* dir leaked by live_render_visual_sheet
        assert not (after_dirs - before_dirs)
    finally:
        win.close()
        app.processEvents()
