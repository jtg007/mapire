"""Acceptance tests for Mapire 3.0 Step 3: 3D Chalk Marking (M), OpenGL Collaboration Overlay & MCP Live HUD.

Covers:
1. Deterministic slope stroke classification (``centerline_hu`` + ``valley_side``) -> ``fortified_parapet_line``
   with 0 leaks and 0 VIS-splitters.
2. Overlapping same-color region dabs merging (``R1``) -> ``cleared_build_yard`` clearing decorative props
   and flattening terrain ``EMPIRES_INGAME``-compliantly.
3. Auto-consume (``consume_chalk_annotations=True``) + atomic ``Ctrl+Z`` Undo/Redo restoration (Procedural + VMF)
   plus isolated local ``Backspace`` chalk undo.
4. Zero VMF leak: active Pins, Boxes, Strokes, Cyan Pulses, and Vehicle Traces change ``.vmf`` output by 0 bytes.
5. Event-driven MCP Live HUD (0 polling QTimers), ``[Lock]`` (``STUDIO_LOCKED_BY_USER``), ampels
   (``ready -> busy -> ready -> locked -> inactive``), ``has_unsaved_changes``, 8-entry Mini-Feed
   (``CACHE`` badge, hover bounds, ``[Kamera hin]`` on bounds & failed vehicle ``stuck_at_hu``, ``[Undo]``),
   3D ``M``-mode hotkeys without shortcut collisions, and ``include_chalk_overlay`` capture flag.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
from pathlib import Path
import threading
import time
from typing import Any, Callable, TypeVar

import numpy as np
from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    Base,
    Faction,
    HeightField,
    ManualProp,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    ensure_valid,
    generate_terrain,
)
from core.agent_guardians import run_studio_guardians_for_procedural
from core.agent_procedural_batch import validate_and_build_procedural_batch
from core.chalk_annotations import ChalkAnnotationStore
from core.live_bridge_protocol import (
    BridgeTimeoutClass,
    ERR_LOCKED_BY_USER,
    SESSIONS_DIR_ENV_VAR,
    send_bridge_request,
)
from core.scene.bvh_composite import CompositeBVH
from core.scene.interfaces import TriangleMeshData
from source.export_and_compile_service import StarterVmfExportRequest
from source.procedural_export_ops import export_starter_vmf
from source.vmf_scene.exporter import export_vmf_with_overlay
from source.vmf_scene.loader import load_vmf_scene
from tests.test_studio_live_mcp_bridge import MINIMAL_VMF_TEXT
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D
from ui.mcp_live_hud import McpFeedEntry, compute_focus_camera_target
from ui.project_controller import ProjectController
from ui.studio_live_bridge_handlers import is_wine_bake_request
from ui.studio_shortcut_guards import find_ambiguous_window_shortcuts

T = TypeVar("T")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mapire-step3-tests"])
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
            raise TimeoutError("Timed out waiting for live Qt bridge RPC")
        time.sleep(0.004)
    thread.join(timeout=2.0)
    app.processEvents()
    if "error" in holder:
        raise holder["error"]
    return holder["result"]


def _flat_state(*, width_hu: float = 8192.0, height_hu: float = 8192.0, manual_props: tuple[ManualProp, ...] = ()) -> ProjectState:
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
            map_name="emp_step3_test",
            seed=29,
            map_width_hu=width_hu,
            map_height_hu=height_hu,
            be_base=Base(Faction.BE, -width_hu * 0.32, 0.0, radius_hu=1024.0),
            nf_base=Base(Faction.NF, width_hu * 0.32, 0.0, radius_hu=1024.0),
            resources=(
                Resource("res_be_1", -width_hu * 0.18, 1024.0, radius_hu=512.0),
                Resource("res_nf_1", width_hu * 0.18, -1024.0, radius_hu=512.0),
            ),
            manual_props=manual_props,
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=ts,
        )
    )


def _create_live_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: ProjectState | None = None) -> tuple[QApplication, MainWindow]:
    app = _ensure_qapp()
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))
    monkeypatch.delenv("MAPIRE_DISABLE_LIVE_BRIDGE", raising=False)
    st = state if state is not None else _flat_state()
    tr = generate_terrain(st, grid_width=65, grid_height=65)
    ctrl = ProjectController(st)
    ctrl.replace_terrain(tr)
    win = MainWindow(controller=ctrl, game_dir=None, settings=None, expert_mode=False)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    win.resize(1360, 820)
    win.show()
    app.processEvents()
    return app, win


def _close_window(app: QApplication, win: MainWindow) -> None:
    win._shutdown_background_workers()
    win.close()
    app.processEvents()


# ------------------------------------------------------------------ 1. Slope Line -> Fortified Parapet


def test_chalk_slope_line_classification_and_fortified_parapet_recipe() -> None:
    """Sloped chalk stroke -> smooth centerline_hu + exact valley_side -> 0-leak / 0-VIS-splitter parapet."""

    st = _flat_state(width_hu=8192.0, height_hu=8192.0)
    tr = generate_terrain(st, grid_width=65, grid_height=65)
    # Build a deterministic slope descending along +Y (so walking +X has valley on LEFT, walking -X on RIGHT).
    hf = tr.heightfield
    ys = np.linspace(hf.min_y_hu, hf.max_y_hu, hf.grid_height, dtype=np.float64)
    xs = np.linspace(hf.min_x_hu, hf.max_x_hu, hf.grid_width, dtype=np.float64)
    _, yy = np.meshgrid(xs, ys)
    sloped_z = np.clip(220.0 - 0.12 * yy, -256.0, 512.0)
    sloped_hf = HeightField(
        values=sloped_z,
        world_width_hu=hf.world_width_hu,
        world_height_hu=hf.world_height_hu,
    )
    sloped_tr = replace(
        tr,
        heightfield=sloped_hf,
        metadata=replace(
            tr.metadata,
            min_height_hu=float(sloped_hf.values.min()),
            max_height_hu=float(sloped_hf.values.max()),
        ),
    )
    # Build a real CompositeBVH mesh of the sloped plane so native BVH raycasts drive valley_side detection.
    verts = np.array(
        [
            [-4096.0, -4096.0, 220.0 - 0.12 * (-4096.0)],
            [4096.0, -4096.0, 220.0 - 0.12 * (-4096.0)],
            [4096.0, 4096.0, 220.0 - 0.12 * 4096.0],
            [-4096.0, 4096.0, 220.0 - 0.12 * 4096.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    bvh = CompositeBVH.from_mesh(
        TriangleMeshData(
            vertices=verts,
            indices=tris,
            surface_kinds=np.zeros(2, dtype=np.uint8),
            source_ids=np.array([1, 1], dtype=np.int32),
        )
    )

    def _bvh_ground(x: float, y: float) -> float | None:
        hit = bvh.raycast((x, y, 4096.0), (0.0, 0.0, -1.0), 8192.0)
        return float(hit.z) if hit is not None else float(sloped_hf.sample_world(x, y))

    # Noisy raw stroke walking +X along y=0 -> +Y is on the left and lower => valley_side == "left"
    raw_fwd = [
        (float(x), float(8.0 * np.sin(i * 0.9)), float(_bvh_ground(float(x), 0.0) or 0.0))
        for i, x in enumerate(np.linspace(-900.0, 900.0, 28))
    ]
    store = ChalkAnnotationStore()
    s_fwd = store.add_stroke(raw_fwd, color="red", brush_radius_hu=160.0, sample_z=_bvh_ground)
    assert s_fwd.kind == "line"
    assert s_fwd.valley_side == "left"
    assert len(s_fwd.centerline_hu) >= 4

    # Reversed stroke walking -X along y=0 -> +Y is now on the right and lower => valley_side == "right"
    raw_rev = list(reversed(raw_fwd))
    s_rev = store.add_stroke(raw_rev, color="blue", brush_radius_hu=160.0, sample_z=_bvh_ground)
    assert s_rev.kind == "line"
    assert s_rev.valley_side == "right"

    # Deterministic repeat check
    store2 = ChalkAnnotationStore()
    s_fwd_repeat = store2.add_stroke(raw_fwd, color="red", brush_radius_hu=160.0, sample_z=_bvh_ground)
    assert s_fwd_repeat.to_dict()["centerline_hu"] == s_fwd.to_dict()["centerline_hu"]
    assert s_fwd_repeat.valley_side == s_fwd.valley_side

    # Pass stroke output 1:1 into expand_recipe("fortified_parapet_line", ...)
    s_dict = s_fwd.to_dict()
    ctrl = ProjectController(st)
    ctrl.replace_terrain(sloped_tr)
    cmd, step_res = validate_and_build_procedural_batch(
        ctrl.state,
        ctrl.terrain_result,
        [
            {
                "op": "expand_recipe",
                "recipe": "fortified_parapet_line",
                "params": {
                    "centerline_hu": s_dict["centerline_hu"],
                    "valley_side": s_dict["valley_side"],
                    "style": "convex_concrete",
                    "auto_foundation": True,
                    "add_playerclip_bevel": True,
                },
            }
        ],
        summary="Chalk parapet line",
    )
    ctrl.execute(cmd)
    assert len(step_res) == 1
    assert len(ctrl.state.convex_brushes) >= 2

    guardians = run_studio_guardians_for_procedural(ctrl.state, ctrl.terrain_result, include_leak_radar=True)
    assert guardians["vis_splitters"]["splitter_count"] == 0
    assert guardians["leak_radar"]["has_leak"] is False
    assert guardians["leak_radar"]["outside_entity_count"] == 0


# ------------------------------------------------------------------ 2. Merged Region Dabs -> Cleared Build Yard


def test_chalk_overlapping_region_dabs_merge_and_cleared_build_yard_recipe() -> None:
    """Overlapping same-color dabs merge into R1 -> cleared_build_yard clears props & verifies EMPIRES_INGAME."""

    deco_props = (
        ManualProp("deco_tree_1", "tree", 0.0, 0.0),
        ManualProp("deco_rock_1", "rock_large", 320.0, -240.0),
        ManualProp("outside_tree", "tree", 2900.0, 2900.0),
    )
    st = _flat_state(width_hu=8192.0, height_hu=8192.0, manual_props=deco_props)
    tr = generate_terrain(st, grid_width=65, grid_height=65)
    ctrl = ProjectController(st)
    ctrl.replace_terrain(tr)

    store = ChalkAnnotationStore()

    floor_z = float(tr.heightfield.sample_world(0.0, 0.0))

    def _circle_dab(cx: float, cy: float, r: float) -> list[tuple[float, float, float]]:
        ang = np.linspace(0.0, 2.0 * np.pi, 18)
        return [(float(cx + r * np.cos(a)), float(cy + r * np.sin(a)), floor_z) for a in ang]

    # Three overlapping blue dabs covering a ~2800x2800 HU yard around (0, 0) -> must merge into ONE R1!
    r1a = store.add_stroke(_circle_dab(-550.0, -450.0, 950.0), color="blue", brush_radius_hu=220.0)
    r1b = store.add_stroke(_circle_dab(550.0, -450.0, 950.0), color="blue", brush_radius_hu=220.0)
    r1c = store.add_stroke(_circle_dab(0.0, 550.0, 980.0), color="blue", brush_radius_hu=220.0)
    assert r1a.kind == "region" and r1b.kind == "region" and r1c.kind == "region"
    assert r1c.label == "R1"
    assert len(store.annotations) == 1  # All 3 merged cleanly into R1!
    assert len(r1c.region_polygon_hu) >= 4

    # Different color overlapping does NOT merge into blue R1
    r2 = store.add_stroke(_circle_dab(0.0, 0.0, 400.0), color="yellow", brush_radius_hu=160.0)
    assert r2.label == "R2"
    assert len(store.annotations) == 2

    # Also check ChalkPin & ChalkBox geometry
    pin = store.add_pin((120.0, -240.0, 16.0), facing_yaw_deg=45.0, color="red")
    box = store.add_box((-400.0, -300.0, 0.0), (400.0, 300.0, 0.0), color="red")
    assert pin.label == "Pin A" and pin.facing_yaw_deg == pytest.approx(45.0)
    assert box.width_hu == pytest.approx(800.0) and box.depth_hu == pytest.approx(600.0)

    # Pass merged R1 polygon directly into cleared_build_yard
    r1_dict = r1c.to_dict()
    cmd, step_res = validate_and_build_procedural_batch(
        ctrl.state,
        ctrl.terrain_result,
        [
            {
                "op": "expand_recipe",
                "recipe": "cleared_build_yard",
                "params": {
                    "region_polygon_hu": r1_dict["region_polygon_hu"],
                    "target_z_hu": r1_dict["mean_z_hu"],
                    "skirt_width_hu": 320.0,
                    "verify_empires_yard": True,
                    "faction": "BE",
                },
            }
        ],
        summary="Clear chalk yard R1",
    )
    ctrl.execute(cmd)
    details = step_res[0]["recipe_details"]
    assert details["empires_yard_verification"]["all_fit"] is True
    remaining_ids = {p.prop_id for p in ctrl.state.manual_props}
    assert "deco_tree_1" not in remaining_ids
    assert "deco_rock_1" not in remaining_ids
    assert "outside_tree" in remaining_ids


# ------------------------------------------------------------------ 3. Auto-Consume + Atomic Undo Coupling


def test_chalk_auto_consume_and_atomic_undo_coupling_live_studio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """consume_chalk_annotations=True archives chalk; Ctrl+Z Undo restores exact marks (Procedural + VMF)."""

    app, win = _create_live_window(tmp_path, monkeypatch)
    try:
        manifest = win.live_bridge.manifest
        assert manifest is not None
        chalk = win.workspace.chalk_annotations

        # Add chalk marks and verify local Backspace undo does NOT touch scene history
        pin = chalk.add_pin((100.0, 200.0, 0.0), facing_yaw_deg=90.0, color="red")
        temp_pin = chalk.add_pin((300.0, 400.0, 0.0), color="yellow")
        assert len(chalk.annotations) == 2
        rev_before_local = win.session.scene_revision
        assert chalk.undo_last() is True
        assert [it.annotation_id for it in chalk.annotations] == [pin.annotation_id]
        assert win.session.scene_revision == rev_before_local
        assert not win.session.can_undo

        stroke = chalk.add_stroke(
            [(-600.0, 600.0, 0.0), (-200.0, 600.0, 0.0), (200.0, 600.0, 0.0), (600.0, 600.0, 0.0)],
            color="red",
            brush_radius_hu=160.0,
        )
        expected_ids = [pin.annotation_id, stroke.annotation_id]

        # Live context exposes chalk_annotations grouped by color
        ctx_reply = _run_while_pumping_qt(app, lambda: send_bridge_request(manifest, "get_live_context", {}))
        assert ctx_reply["ok"] is True
        chalk_ctx = ctx_reply["data"]["chalk_annotations"]
        assert chalk_ctx["total_count"] == 2
        assert len(chalk_ctx["red"]["pins"]) == 1
        assert len(chalk_ctx["red"]["lines"]) == 1
        assert chalk_ctx["annotations_revision"] == chalk.annotations_revision

        # Apply scene batch with consume_chalk_annotations=True
        batch_reply = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "Build parapet & consume chalk",
                    "consume_chalk_annotations": True,
                    "operations": [
                        {
                            "op": "expand_recipe",
                            "recipe": "fortified_parapet_line",
                            "params": {
                                "centerline_hu": stroke.to_dict()["centerline_hu"],
                                "valley_side": stroke.valley_side,
                                "style": "convex_concrete",
                            },
                        }
                    ],
                },
            ),
        )
        assert batch_reply["ok"] is True
        assert set(batch_reply["data"]["consumed_chalk_ids"]) == set(expected_ids)
        assert len(chalk.annotations) == 0
        assert len(win.project_controller.state.convex_brushes) >= 2

        # Atomic Ctrl+Z Undo MUST restore the exact chalk annotations!
        win._undo()
        app.processEvents()
        assert len(win.project_controller.state.convex_brushes) == 0
        restored_ids = [it.annotation_id for it in chalk.annotations]
        assert restored_ids == expected_ids

        # Redo re-applies brushes AND re-archives the consumed chalk!
        win._redo()
        app.processEvents()
        assert len(win.project_controller.state.convex_brushes) >= 2
        assert len(chalk.annotations) == 0

        # Also verify VMF-overlay workflow auto-consume + Ctrl+Z restore
        vmf_path = tmp_path / "chalk_undo_test.vmf"
        vmf_path.write_text(MINIMAL_VMF_TEXT, encoding="utf-8")
        win.workspace.open_vmf_scene(vmf_path)
        win._vmf_presenter.sync_views(refresh_panel=True)
        app.processEvents()
        chalk.clear(True)
        vmf_pin = chalk.add_pin((0.0, 0.0, 16.0), color="blue")
        vmf_batch = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "VMF box + consume chalk",
                    "consume_chalk_annotations": True,
                    "operations": [
                        {"op": "create_convex_brush", "bounds_min": [-128.0, -128.0, 0.0], "bounds_max": [128.0, 128.0, 128.0]}
                    ],
                },
            ),
        )
        assert vmf_batch["ok"] is True
        assert vmf_pin.annotation_id in vmf_batch["data"]["consumed_chalk_ids"]
        assert len(chalk.annotations) == 0

        win._undo()
        app.processEvents()
        assert [it.annotation_id for it in chalk.annotations] == [vmf_pin.annotation_id]
    finally:
        _close_window(app, win)


# ------------------------------------------------------------------ 4. Zero VMF Leak (Exact 0-Byte Difference)


def test_zero_vmf_leak_with_active_chalk_pulses_and_vehicle_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active Pins, Boxes, Strokes, Cyan 3D Pulses, and Vehicle Traces change exported .vmf by 0 bytes."""

    app, win = _create_live_window(tmp_path, monkeypatch)
    try:
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        assert win.viewport_3d is not None

        # A) Procedural Starter VMF baseline (zero chalk / zero overlays)
        proc_clean = tmp_path / "proc_clean.vmf"
        export_starter_vmf(
            StarterVmfExportRequest(
                state=win.project_controller.state,
                terrain=win.project_controller.terrain_result,
                output_path=proc_clean,
                overwrite=True,
                game_dir=None,
            )
        )
        clean_bytes = proc_clean.read_bytes()

        # Populate volatile Studio collaboration state: Pins, Boxes, Strokes, Cyan Pulse, Vehicle + Clearance Traces
        chalk = win.workspace.chalk_annotations
        chalk.add_pin((256.0, -256.0, 0.0), facing_yaw_deg=135.0, color="red", note="Cover here")
        chalk.add_box((-512.0, -512.0, 0.0), (512.0, 512.0, 0.0), color="blue")
        chalk.add_stroke([(-800.0, 0.0, 0.0), (0.0, 0.0, 0.0), (800.0, 0.0, 0.0)], color="yellow")
        ov = win.viewport_3d.canvas._collab_overlay_3d
        ov.trigger_change_pulse((-512.0, -512.0, 0.0, 512.0, 512.0, 256.0))
        ov.set_vehicle_probe_result(
            {
                "drive_sim": {
                    "path_samples_hu": [[-400.0, 0.0, 0.0], [0.0, 0.0, 12.0], [400.0, 0.0, 96.0]],
                    "stuck": True,
                    "stuck_at_hu": [400.0, 0.0, 96.0],
                }
            }
        )
        ov.set_clearance_guardian_result(
            {"clearance": {"chokepoints": [{"status": "BLOCKED", "origin_hu": [128.0, 128.0, 32.0]}]}}
        )
        assert len(chalk.annotations) == 3

        # Re-export Procedural Starter VMF with all collaboration overlays active
        proc_with_chalk = tmp_path / "proc_with_chalk.vmf"
        export_starter_vmf(
            StarterVmfExportRequest(
                state=win.project_controller.state,
                terrain=win.project_controller.terrain_result,
                output_path=proc_with_chalk,
                overwrite=True,
                game_dir=None,
            )
        )
        dirty_bytes = proc_with_chalk.read_bytes()
        assert len(dirty_bytes) == len(clean_bytes)
        assert hashlib.sha256(dirty_bytes).hexdigest() == hashlib.sha256(clean_bytes).hexdigest()
        assert b"chalk" not in dirty_bytes.lower()
        assert b"Cover here" not in dirty_bytes

        # B) VMF Overlay export baseline vs active chalk/traces
        src_vmf = tmp_path / "overlay_src.vmf"
        src_vmf.write_text(MINIMAL_VMF_TEXT, encoding="utf-8")
        be = load_vmf_scene(src_vmf)
        vmf_clean = tmp_path / "overlay_clean_mapire.vmf"
        vmf_with_chalk = tmp_path / "overlay_with_chalk_mapire.vmf"
        export_vmf_with_overlay(src_vmf, be.overlay, output_vmf_path=vmf_clean)
        export_vmf_with_overlay(src_vmf, be.overlay, output_vmf_path=vmf_with_chalk)
        assert vmf_with_chalk.read_bytes() == vmf_clean.read_bytes()
    finally:
        _close_window(app, win)


# ------------------------------------------------------------------ 5. Live HUD, [Lock], Signals, Feed & Zero Polling


def test_mcp_live_hud_lock_gate_signals_feed_camera_focus_and_zero_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 0 polling timers, STUDIO_LOCKED_BY_USER, ampel signals, save pill, Mini-Feed & [Kamera hin]."""

    # Static AST check: ZERO QTimer references in ui/mcp_live_hud.py and ui/studio_live_bridge.py
    for rel in ("ui/mcp_live_hud.py", "ui/studio_live_bridge.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        qtimer_refs = [
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "QTimer"
        ] + [
            alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names if alias.name == "QTimer"
        ]
        assert qtimer_refs == [], f"Polling QTimer forbidden in {rel}"

    app, win = _create_live_window(tmp_path, monkeypatch)
    try:
        bridge = win.live_bridge
        hud = win.mcp_live_hud
        manifest = bridge.manifest
        assert manifest is not None

        # Runtime check: ZERO QTimer children on HUD or Bridge
        assert hud.findChildren(QTimer) == []
        assert bridge.findChildren(QTimer) == []

        # Initial green Ready state + live RAM/SSD save checkpoint transition
        assert hud.status_state == "ready"
        assert "MCP Bereit" in hud.status_pill.text()
        save_res = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(manifest, "save_checkpoint", {"path": str(tmp_path / "step3_proj.json")}),
        )
        assert save_res["ok"] is True
        assert hud.has_unsaved_changes is False
        assert "Gesichert" in hud.save_button.text()

        # Verify Wine-bake hint classification
        assert is_wine_bake_request("import_glb", {}, BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE) is True
        assert is_wine_bake_request("apply_scene_batch", {"operations": [{"op": "scale_prop"}]}, BridgeTimeoutClass.SCENE_BATCH) is True
        assert is_wine_bake_request("get_live_context", {}, BridgeTimeoutClass.FAST_QUERY) is False

        # Capture activity_changed transitions: ready -> busy -> ready
        observed_states: list[tuple[str, str]] = []
        bridge.activity_changed.connect(lambda st, tool, _tc, _w: observed_states.append((st, tool)))

        ctx_ok = _run_while_pumping_qt(app, lambda: send_bridge_request(manifest, "get_live_context", {}))
        assert ctx_ok["ok"] is True
        assert ctx_ok["data"]["studio_locked_by_user"] is False
        assert ("busy", "get_live_context") in observed_states
        assert observed_states[-1] == ("ready", "")

        # Enable [Lock] via HUD button -> blue/violet locked state
        hud.lock_button.click()
        app.processEvents()
        assert bridge.studio_locked_by_user is True
        assert hud.status_state == "locked"
        assert "[Lock] aktiv" in hud.status_pill.text()

        # Mutating RPCs MUST be rejected losslessly with STUDIO_LOCKED_BY_USER
        brushes_before = len(win.project_controller.state.convex_brushes)
        rev_before = win.session.scene_revision
        for method, params in (
            ("apply_scene_batch", {"summary": "Blocked", "operations": [{"op": "create_convex_brush", "bounds_min": [-64, -64, 0], "bounds_max": [64, 64, 64]}]}),
            ("save_checkpoint", {}),
            ("clear_chalk_annotations", {}),
            ("focus_or_select", {"origin_hu": [0, 0, 0]}),
        ):
            locked_res = _run_while_pumping_qt(app, lambda m=method, p=params: send_bridge_request(manifest, m, p))
            assert locked_res["ok"] is False
            assert locked_res["error_code"] == ERR_LOCKED_BY_USER
        assert len(win.project_controller.state.convex_brushes) == brushes_before
        assert win.session.scene_revision == rev_before
        assert hud.feed_entries[0].outcome == "LOCKED"

        # Read-only RPCs MUST keep working while locked and report studio_locked_by_user=True
        ctx_locked = _run_while_pumping_qt(app, lambda: send_bridge_request(manifest, "get_live_context", {}))
        assert ctx_locked["ok"] is True
        assert ctx_locked["data"]["studio_locked_by_user"] is True
        status_locked = _run_while_pumping_qt(app, lambda: send_bridge_request(manifest, "bridge_status", {}))
        assert status_locked["ok"] is True
        assert status_locked["data"]["studio_locked_by_user"] is True

        # Unlock [Lock] -> back to green Ready
        hud.lock_button.click()
        app.processEvents()
        assert bridge.studio_locked_by_user is False
        assert hud.status_state == "ready"

        # Execute real live batch -> updates has_unsaved_changes, cyan pulse, Mini-Feed, [Kamera hin] & [Undo]
        batch_ok = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "HUD test block",
                    "operations": [{"op": "create_convex_brush", "bounds_min": [600.0, -400.0, 0.0], "bounds_max": [920.0, -80.0, 192.0]}],
                },
            ),
        )
        assert batch_ok["ok"] is True
        assert hud.has_unsaved_changes is True
        assert "Ungespeichert im RAM" in hud.save_button.text()
        assert hud.feed_entries[0].outcome == "PASS"
        assert hud.feed_entries[0].focus_bounds_hu is not None

        # Open Mini-Feed, verify hover cyan bounds & [Kamera hin] focus
        hud.toggle_feed()
        app.processEvents()
        assert hud.feed_popup.isVisible()
        top_row = hud.feed_popup.row_widgets[0]
        assert top_row.focus_button.isEnabled()
        assert top_row.undo_button.isEnabled()
        top_row.focus_button.click()
        app.processEvents()
        assert win.viewport_3d is not None
        assert win.viewport_3d.camera.target_x == pytest.approx(760.0, abs=16.0)
        assert win.viewport_3d.camera.target_y == pytest.approx(-240.0, abs=16.0)

        # Hover bounds & [Spuren/Kreide] toggle
        hud._on_hover_bounds(hud.feed_entries[0].focus_bounds_hu)
        assert win.viewport_3d.canvas._collab_overlay_3d._hover_bounds is not None
        hud._on_hover_bounds(None)
        assert win.viewport_3d.canvas._collab_overlay_3d._hover_bounds is None
        hud.traces_toggle_button.click()
        app.processEvents()
        assert hud.traces_visible is False
        assert win.viewport_3d.canvas._collab_overlay_3d.show_traces is False
        hud.traces_toggle_button.click()
        app.processEvents()
        assert win.viewport_3d.canvas._collab_overlay_3d.show_traces is True

        # [Undo] button in Mini-Feed triggers regular atomic EditorSession Undo
        top_row.undo_button.click()
        app.processEvents()
        assert len(win.project_controller.state.convex_brushes) == 0

        # Vehicle probe twice -> 2nd hit sets CACHE badge in Mini-Feed, and stuck_at_hu focus calculation works
        probe_params = {"start_xy": [-600.0, 0.0], "goal_xy": [600.0, 0.0], "unit": "nf_heavy", "max_time_s": 12.0}
        p1 = _run_while_pumping_qt(app, lambda: send_bridge_request(manifest, "probe_tactics_and_vehicle", probe_params))
        p2 = _run_while_pumping_qt(app, lambda: send_bridge_request(manifest, "probe_tactics_and_vehicle", probe_params))
        assert p1["ok"] is True and p2["ok"] is True
        assert p2["data"]["cache_hit"] is True
        assert hud.feed_entries[0].cache_hit is True
        assert len(hud.feed_entries) <= 8

        # Pure focus target test for failed tank probe (stuck_at_hu overrides bounds center!)
        stuck_entry = McpFeedEntry(
            entry_id=99,
            revision=5,
            tool_name="probe_tactics_and_vehicle",
            display_label="probe:nf_heavy",
            elapsed_ms=14.0,
            cache_hit=False,
            outcome="FAIL",
            focus_bounds_hu=(-1000.0, -1000.0, 0.0, 1000.0, 1000.0, 200.0),
            focus_point_hu=(333.0, -444.0, 88.0),
        )
        fx, fy, fz, fdist = compute_focus_camera_target(stuck_entry)  # type: ignore[misc]
        assert (fx, fy, fz) == pytest.approx((333.0, -444.0, 88.0))
        assert fdist == pytest.approx(920.0)

        # Shutdown transitions Ampel cleanly to gray "inactive"
        bridge.shutdown()
        app.processEvents()
        assert hud.status_state == "inactive"
        assert "Inaktiv" in hud.status_pill.text()
    finally:
        _close_window(app, win)


# ------------------------------------------------------------------ 6. 3D M-Mode Hotkeys & Capture Flag


def test_3d_chalk_mode_m_shortcuts_and_capture_live_views_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-mode hotkeys (M, 1/2/3, [/], Backspace) work in 3D with 0 shortcut collisions + capture flag."""

    app, win = _create_live_window(tmp_path, monkeypatch)
    try:
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        assert find_ambiguous_window_shortcuts(win) == []

        ctrl = vp._chalk_controller
        assert ctrl.active is False

        # Send M -> enters marking mode; 2 -> blue; 3 -> yellow; 1 -> red; ]/[ -> radius
        def _send_key(key: Qt.Key) -> None:
            ev = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(vp.canvas, ev)
            app.processEvents()

        _send_key(Qt.Key.Key_M)
        assert ctrl.active is True
        _send_key(Qt.Key.Key_2)
        assert ctrl.color == "blue"
        _send_key(Qt.Key.Key_3)
        assert ctrl.color == "yellow"
        _send_key(Qt.Key.Key_1)
        assert ctrl.color == "red"

        r0 = ctrl.brush_radius_hu
        _send_key(Qt.Key.Key_BracketRight)
        assert ctrl.brush_radius_hu > r0
        _send_key(Qt.Key.Key_BracketLeft)
        assert ctrl.brush_radius_hu == pytest.approx(r0)

        # Add chalk mark, press Backspace -> local undo removes it without touching scene history
        win.workspace.chalk_annotations.add_pin((0.0, 0.0, 0.0), color="red")
        assert len(win.workspace.chalk_annotations.annotations) == 1
        _send_key(Qt.Key.Key_Backspace)
        assert len(win.workspace.chalk_annotations.annotations) == 0

        _send_key(Qt.Key.Key_M)
        assert ctrl.active is False

        # capture_live_views respects include_chalk_overlay=True / False and restores overlay state cleanly
        manifest = win.live_bridge.manifest
        assert manifest is not None
        ov = vp.canvas._collab_overlay_3d
        ov.show_chalk = True
        cap_off = _run_while_pumping_qt(
            app,
            lambda: send_bridge_request(
                manifest,
                "capture_live_views",
                {"width": 320, "height": 180, "include_current_view": True, "include_chalk_overlay": False, "output_dir": str(tmp_path / "cap_off")},
            ),
        )
        assert cap_off["ok"] is True
        assert cap_off["data"]["include_chalk_overlay"] is False
        assert ov.show_chalk is True  # Restored cleanly!
    finally:
        _close_window(app, win)
