"""Tests for AP 11 — 3D StudioMDL Prop Placement Ghost Preview & Async GPU Prefetch Cache.

Covers:
1. Shared AP 10d / AP 11 3D ghost/gizmo layer (`ui/ghost_gizmo_3d.py` + `GLPropCache` staging):
   exact `Preview = Export` prop model, skin, catalog Z-offset, and terrain slope grounding
   resolution across `kind_id`, `variant`, explicit `model_path`, `yaw_degrees`, `z_offset_hu`,
   `PropCategoryModels`, and all symmetry modes (`OFF`, `180°`, `Mirror X`, `Mirror Y`, `4-Way`).
2. Immediate 3D Wireframe-BBox fallback when `game_dir` is unset or while the background
   `VpkModelPreviewWorker` is still decoding the StudioMDL asset (no flat green brush ring).
3. Deterministic off-main-thread prefetch via `VpkGhostModelPrefetcher` + `VpkModelPreviewWorker`
   (`threading.Event` barriers, zero `time.sleep` flakiness): strict 0 synchronous VPK/MDL disk I/O
   in `mouseMoveEvent` / hover updates, automatic transition from Wireframe-BBox to StudioMDL ghost
   on completion, and matrix-only updates (zero wireframe/VBO rebuilds) once cached.
4. Shared prop drag ghost preview in `EditorTool.SELECT` and clean thread teardown on close.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    GridSampling,
    HeightField,
    ManualProp,
    Point2D,
    ProjectState,
    PropCategoryModels,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
    symmetric_transforms,
)
from source.skybox_assets import gui_starter_profile
from source.mdl_read import ModelMaterial, ModelSubmesh, ParsedModel
from source.preview_assets import resolve_prop_instances
from ui.ghost_gizmo_3d import (
    GhostInstance3D,
    PROP_FALLBACK_BOX_DIMS_HU,
    build_obb_wireframe_mesh,
    build_prop_placement_ghosts,
    group_ghosts_for_render,
    prop_ghost_box_dims,
)
from ui.gl_scene_3d import GLPropCache
from ui.map_layers import MapOverlayFlags
from ui.project_controller import ProjectController
from ui.prop_brush_tool import PropToolMode
from ui.tools import EditorTool, Selection
from ui.viewport_3d import TerrainViewport3D
from ui.vpk_asset_worker import (
    VpkGhostModelPrefetcher,
    resolve_prop_ghost_grounding,
    resolve_prop_ghost_spec,
)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _sloped_heightfield(size: int = 33, width_hu: float = 8192.0, height_hu: float = 8192.0) -> HeightField:
    xs = np.linspace(-width_hu * 0.5, width_hu * 0.5, size, dtype=np.float32)
    ys = np.linspace(-height_hu * 0.5, height_hu * 0.5, size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    # Smooth sloped hill + gentle wave so every symmetric quadrant has distinct ground height & slope.
    zz = (240.0 + 0.08 * xx - 0.05 * yy + 60.0 * np.sin(xx / 1400.0) * np.cos(yy / 1400.0)).astype(np.float32)
    return HeightField(values=zz, world_width_hu=width_hu, world_height_hu=height_hu)


def _test_state(*, style: TerrainStyle = TerrainStyle.CANYON, symmetry_mode: SymmetryMode = SymmetryMode.POINT_180) -> ProjectState:
    base = ProjectState(
        map_name="ap11_prop_ghost_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=17,
        be_base=Base(Faction.BE, -2400.0, 0.0),
        nf_base=Base(Faction.NF, 2400.0, 0.0),
        symmetry_mode=symmetry_mode,
        terrain_settings=TerrainSettings(
            style=style,
            terrain_height_hu=640.0,
            cover_density=0.2,
            field_tree_amount=0.2,
        ),
    )
    terrain = generate_terrain(base, sampling=GridSampling(33, 33))
    return replace(base, terrain_result=terrain)


def _synthetic_parsed_model(
    model_path: str,
    *,
    bounds_min: tuple[float, float, float] = (-64.0, -48.0, 0.0),
    bounds_max: tuple[float, float, float] = (64.0, 48.0, 320.0),
) -> ParsedModel:
    verts = np.array(
        [
            [bounds_min[0], bounds_min[1], bounds_min[2], 0.0, 0.0, 1.0, 0.0, 0.0],
            [bounds_max[0], bounds_min[1], bounds_min[2], 0.0, 0.0, 1.0, 1.0, 0.0],
            [0.0, bounds_max[1], bounds_max[2], 0.0, 0.0, 1.0, 0.5, 1.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2], dtype=np.uint32)
    mat = ModelMaterial(name="test_mat", rgba=None)
    sub = ModelSubmesh(vertices=verts, indices=indices, material_name="test_mat", material=mat)
    return ParsedModel(
        model_path=model_path.replace("\\", "/").lstrip("/").lower(),
        submeshes=(sub,),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
    )


def _pump_until(app: QApplication, predicate, *, timeout_s: float = 4.0) -> bool:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. Pure Ghost Pose, Grounding Parity (`Preview = Export`), Bounds & Grouping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "symmetry_mode,expected_count",
    [
        (SymmetryMode.OFF, 1),
        (SymmetryMode.POINT_180, 2),
        (SymmetryMode.MIRROR_X, 2),
        (SymmetryMode.MIRROR_Y, 2),
        (SymmetryMode.QUAD_XY, 4),
    ],
)
def test_prop_placement_ghosts_match_export_grounding_and_symmetry(
    symmetry_mode: SymmetryMode, expected_count: int
) -> None:
    """Ghost poses match `resolve_prop_instances` (Preview = Export) across all symmetry modes."""

    field = _sloped_heightfield()
    state = replace(
        _test_state(style=TerrainStyle.CANYON, symmetry_mode=symmetry_mode),
        prop_category_models=PropCategoryModels(
            rock_large=("models/canyonrocks/rockcliff_cluster02a.mdl",),
        ),
    )
    profile = gui_starter_profile(state)

    spec = resolve_prop_ghost_spec(state, "rock_large", variant=0, model_path=None)
    assert spec.model_path == "models/canyonrocks/rockcliff_cluster02a.mdl"
    # Audited canyon rockcliff skin rule: never skin 0!
    assert spec.skin == 2

    target = Point2D(-1280.0, 768.0)
    yaw_deg = 35.0
    z_off = 14.0

    def _ground(x: float, y: float, yaw: float) -> tuple[float, float, float, float]:
        return resolve_prop_ghost_grounding(
            field, "rock_large", 0, yaw, z_off, spec.entry_z_offset_hu, spec.footprint_radius_hu, x, y
        )

    ghosts = build_prop_placement_ghosts(
        spec.model_path,
        target,
        yaw_deg,
        z_off,
        field,
        symmetry_mode=symmetry_mode,
        skin=spec.skin,
        grounding_fn=_ground,
    )
    assert len(ghosts) == expected_count
    assert ghosts[0].is_symmetry_mirror is False
    assert all(g.is_symmetry_mirror is True for g in ghosts[1:])

    # Compare every single ghost against real ManualProp -> resolve_prop_instances() export truth!
    manual_props = [
        ManualProp("p0", "rock_large", target.x, target.y, yaw_degrees=yaw_deg, variant=0, z_offset_hu=z_off)
    ]
    for idx, (mp, myaw) in enumerate(symmetric_transforms(target, yaw_deg, symmetry_mode), start=1):
        manual_props.append(
            ManualProp(f"p{idx}", "rock_large", mp.x, mp.y, yaw_degrees=myaw, variant=0, z_offset_hu=z_off)
        )
    resolved_export = resolve_prop_instances(state, field, profile, tuple(manual_props))
    assert len(resolved_export) == len(ghosts)

    for ghost, exp in zip(ghosts, resolved_export, strict=True):
        assert ghost.model_path == exp.model_path
        assert ghost.skin == exp.skin
        assert ghost.x == pytest.approx(exp.x)
        assert ghost.y == pytest.approx(exp.y)
        assert ghost.z == pytest.approx(exp.z, abs=1e-3)
        assert ghost.yaw_degrees % 360.0 == pytest.approx(exp.yaw_degrees % 360.0, abs=1e-3)
        assert ghost.pitch_degrees == pytest.approx(exp.pitch_degrees, abs=1e-3)
        assert ghost.roll_degrees == pytest.approx(exp.roll_degrees, abs=1e-3)

    # Render grouping separates primary & symmetry-mirror tints/alphas into at most 2 lightweight batches.
    batches = group_ghosts_for_render(ghosts)
    if expected_count == 1:
        assert len(batches) == 1
        assert batches[0][0] == pytest.approx(0.56)
    else:
        assert len(batches) == 2
        assert batches[0][0] == pytest.approx(0.56)
        assert batches[1][0] == pytest.approx(0.45)
        assert len(batches[1][2][spec.model_path]) == expected_count - 1


def test_prop_ghost_box_dims_and_gl_prop_cache_zero_io_staging() -> None:
    """Model bounds drive wireframe dimensions when available; GLPropCache stages RAM models without disk I/O."""

    # Fallback dims per kind when bounds are not yet loaded
    hl_tree, hw_tree, h_tree = prop_ghost_box_dims("tree", None)
    assert (hl_tree * 2.0, hw_tree * 2.0, h_tree) == PROP_FALLBACK_BOX_DIMS_HU["tree"]
    hl_bush, hw_bush, h_bush = prop_ghost_box_dims("bush", None)
    assert h_tree > h_bush

    # Real MDL bounds override fallback dimensions
    hl, hw, h = prop_ghost_box_dims("tree", ((-100.0, -80.0, -10.0), (140.0, 80.0, 390.0)))
    assert hl == pytest.approx(120.0)
    assert hw == pytest.approx(80.0)
    assert h == pytest.approx(400.0)

    # GLPropCache zero-disk-I/O staging & bounds lookup
    cache = GLPropCache()
    mpath = "models/custom/rappe/props_foliage/trees/rappe_fir01.mdl"
    assert not cache.has_model(mpath, skin=0)
    assert cache.get_cached_bounds(mpath, skin=0) is None

    parsed = _synthetic_parsed_model(mpath, bounds_min=(-70.0, -60.0, 0.0), bounds_max=(70.0, 60.0, 340.0))
    cache.stage_parsed_model(mpath, parsed, skin=0)
    assert cache.has_model(mpath, skin=0) is True
    assert cache.get_cached_bounds(mpath, skin=0) == ((-70.0, -60.0, 0.0), (70.0, 60.0, 340.0))

    # Staging a failed decode (`None`) does NOT mark model ready
    cache.stage_parsed_model("models/missing.mdl", None, skin=0)
    assert cache.has_model("models/missing.mdl", skin=0) is False

    # Clearing staged entries resets staged readiness cleanly
    cache.clear_staged()
    assert cache.has_model(mpath, skin=0) is False


# ---------------------------------------------------------------------------
# 2. 3D Viewport Integration: No-game_dir Wireframe Fallback & Zero-I/O Move
# ---------------------------------------------------------------------------


def test_prop_place_without_game_dir_uses_wireframe_bbox_and_zero_disk_io(monkeypatch) -> None:
    """Without `game_dir`, Prop Place renders immediate 3D wireframe BBox + symmetry ghosts with 0 VPK I/O."""

    app = _app()
    state = _test_state(symmetry_mode=SymmetryMode.POINT_180)
    ctrl = ProjectController(state)
    vp = TerrainViewport3D(ctrl)
    vp.resize(960, 640)
    vp.canvas.set_game_dir(None)
    vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
    vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
    app.processEvents()

    # Guard: neither main thread nor worker may touch game_model_library when game_dir is None!
    def _forbid_vpk(*_args, **_kwargs):
        raise AssertionError("game_model_library must never be called when game_dir is None!")

    monkeypatch.setattr("ui.vpk_asset_worker.game_model_library", _forbid_vpk)
    monkeypatch.setattr("ui.viewport_3d.game_model_library", _forbid_vpk)

    try:
        vp.set_tool(EditorTool.PROP)
        vp.tool_options_bar.set_prop_values("tree", 1, 45.0, 12.0)
        vp._on_terrain_hovered(Point2D(-1024.0, 512.0), None)
        app.processEvents()

        ghosts = vp._ghost_gizmo_3d.active_ghosts
        assert len(ghosts) == 2
        assert ghosts[0].is_symmetry_mirror is False
        assert ghosts[1].is_symmetry_mirror is True
        assert ghosts[0].model_path is not None and ghosts[0].model_path.endswith(".mdl")
        assert ghosts[0].yaw_degrees == pytest.approx(45.0)
        assert ghosts[1].yaw_degrees == pytest.approx(225.0)

        # Wireframe BBox fallback is emitted immediately (exact match to build_obb_wireframe_mesh, NOT a brush ring!)
        overlay = vp.canvas._pending_colored.get("tool_overlay")
        expected_wire = build_obb_wireframe_mesh(ghosts, line_thickness_hu=7.0)
        assert overlay is not None
        assert overlay.vertex_count == expected_wire.vertex_count
        assert overlay.vertex_count > 0

        # Explicit picker model_path + Z offset immediately updates ghost descriptors with 0 disk I/O
        vp.tool_options_bar.set_prop_model_path("models/common/props_foliage/lake/rocklarge_a.mdl", kind_id="rock_large")
        vp._on_terrain_hovered(Point2D(-512.0, 256.0), None)
        app.processEvents()
        ghosts2 = vp._ghost_gizmo_3d.active_ghosts
        assert len(ghosts2) == 2
        assert ghosts2[0].model_path == "models/common/props_foliage/lake/rocklarge_a.mdl"
        assert ghosts2[1].model_path == "models/common/props_foliage/lake/rocklarge_a.mdl"

        # Switching to PropToolMode.SPRAY clears StudioMDL ghosts cleanly
        vp.tool_options_bar._set_prop_tool_mode(PropToolMode.SPRAY)
        vp._on_terrain_hovered(Point2D(-512.0, 256.0), None)
        assert vp._ghost_gizmo_3d.active_ghosts == ()
    finally:
        vp.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# 3. Deterministic Off-Main-Thread Async Prefetch, Transition & Matrix-Only Move
# ---------------------------------------------------------------------------


def test_prop_place_async_prefetch_wireframe_then_matrix_only_updates(monkeypatch, tmp_path: Path) -> None:
    """Async VpkModelPreviewWorker loads off main thread: wireframe while loading -> matrix-only once cached."""

    app = _app()
    main_tid = threading.get_ident()
    fake_game = tmp_path / "empires"
    fake_game.mkdir()

    entered_load = threading.Event()
    release_load = threading.Event()
    load_calls: list[tuple[int, str, int]] = []

    class _FakeModelLib:
        scope_id = ""

        def load_model(self, model_path: str, *, skin: int = 0) -> ParsedModel:
            load_calls.append((threading.get_ident(), model_path, int(skin)))
            entered_load.set()
            assert release_load.wait(timeout=4.0), "Async model prefetch barrier timed out"
            return _synthetic_parsed_model(
                model_path,
                bounds_min=(-85.0, -75.0, 0.0),
                bounds_max=(85.0, 75.0, 360.0),
            )

    fake_lib = _FakeModelLib()
    monkeypatch.setattr("ui.vpk_asset_worker.game_model_library", lambda _gd, **_kw: fake_lib)
    # Main-thread viewport_3d.game_model_library MUST NEVER be called during hover/move!
    monkeypatch.setattr(
        "ui.viewport_3d.game_model_library",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Synchronous main-thread VPK I/O forbidden!")),
    )

    state = _test_state(symmetry_mode=SymmetryMode.POINT_180)
    ctrl = ProjectController(state)
    vp = TerrainViewport3D(ctrl)
    vp.resize(960, 640)
    vp.canvas.set_game_dir(fake_game)
    vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
    vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
    app.processEvents()

    try:
        # 1) Activate Prop Place -> kicks off async background prefetch on a worker QThread
        vp.set_tool(EditorTool.PROP)
        vp.tool_options_bar.set_prop_values("tree", 0, 20.0, 0.0)
        assert entered_load.wait(timeout=4.0), "Expected background VpkModelPreviewWorker to start"
        assert len(load_calls) == 1
        assert load_calls[0][0] != main_tid, "StudioMDL decode MUST run off the Qt main thread!"

        # 2) While background decode is still blocked, moving the mouse shows immediate Wireframe-BBox
        #    and triggers ZERO synchronous disk I/O and ZERO duplicate workers!
        vp._on_terrain_hovered(Point2D(-1000.0, 400.0), None)
        vp._on_terrain_hovered(Point2D(-900.0, 450.0), None)
        vp._on_terrain_hovered(Point2D(-800.0, 500.0), None)
        app.processEvents()

        assert len(load_calls) == 1  # No duplicate prefetch spawned for the same model!
        assert len(vp._ghost_gizmo_3d.active_ghosts) == 2
        overlay_loading = vp.canvas._pending_colored.get("tool_overlay")
        assert overlay_loading is not None and overlay_loading.vertex_count > 0

        # 3) Release worker barrier -> ParsedModel stages into GLPropCache and Wireframe-BBox clears automatically!
        release_load.set()
        expected_model = vp._ghost_gizmo_3d.active_ghosts[0].model_path
        expected_skin = vp._ghost_gizmo_3d.active_ghosts[0].skin
        assert _pump_until(
            app,
            lambda: vp.canvas.has_cached_prop_model(expected_model, expected_skin),
        )
        assert vp.canvas.cached_prop_model_bounds(expected_model, expected_skin) == (
            (-85.0, -75.0, 0.0),
            (85.0, 75.0, 360.0),
        )
        # Overlay was cleared to 0 vertices (no wireframe BBox once StudioMDL mesh is ready!)
        cleared = vp.canvas._pending_colored.get("tool_overlay")
        assert cleared is None or cleared.vertex_count == 0

        # 4) Simulate flushed empty tool_overlay, then move mouse repeatedly:
        #    MUST be matrix-only updates (active_ghosts updated, _pending_colored NOT dirtied, 0 extra disk loads)!
        vp.canvas._pending_colored.pop("tool_overlay", None)
        for pt in (Point2D(-640.0, 256.0), Point2D(-384.0, 128.0), Point2D(-128.0, 64.0)):
            vp._on_terrain_hovered(pt, None)
        app.processEvents()

        assert "tool_overlay" not in vp.canvas._pending_colored, "Loaded StudioMDL ghost must only update matrices, never rebuild wireframe/ring VBOs!"
        assert len(load_calls) == 1, "Cached model must never re-read VPKs on mouse move!"
        ghosts_after = vp._ghost_gizmo_3d.active_ghosts
        assert len(ghosts_after) == 2
        assert ghosts_after[0].x == pytest.approx(-128.0)
        assert ghosts_after[0].y == pytest.approx(64.0)
        assert ghosts_after[1].x == pytest.approx(128.0)
        assert ghosts_after[1].y == pytest.approx(-64.0)
        assert ghosts_after[0].half_length_hu == pytest.approx(85.0)
        assert ghosts_after[0].half_width_hu == pytest.approx(75.0)
        assert ghosts_after[0].height_hu == pytest.approx(360.0)

        # 5) Dragging an existing placed prop in SELECT mode also shares the cached StudioMDL ghost layer!
        vp._place_manual_prop_3d(Point2D(-512.0, 256.0))
        placed = ctrl.state.manual_props[0]
        vp.set_tool(EditorTool.SELECT)
        vp._on_terrain_pressed(Point2D(placed.x, placed.y), Qt.KeyboardModifier.NoModifier, Selection.prop(placed.prop_id))
        vp._on_terrain_dragged(Point2D(placed.x + 256.0, placed.y + 128.0))
        app.processEvents()

        # Selection ring was cleared to 0 vertices in favor of the cached StudioMDL drag ghost
        drag_cleared = vp.canvas._pending_colored.get("tool_overlay")
        assert drag_cleared is None or drag_cleared.vertex_count == 0
        # Subsequent drag frames are strictly matrix-only (zero overlay VBO rebuilds)
        vp.canvas._pending_colored.pop("tool_overlay", None)
        vp._on_terrain_dragged(Point2D(placed.x + 384.0, placed.y + 192.0))
        app.processEvents()

        assert len(vp._ghost_gizmo_3d.active_ghosts) == 1
        assert vp._ghost_gizmo_3d.active_ghosts[0].model_path == expected_model
        assert vp._ghost_gizmo_3d.active_ghosts[0].x == pytest.approx(placed.x + 384.0)
        assert "tool_overlay" not in vp.canvas._pending_colored
        assert len(load_calls) == 1
    finally:
        release_load.set()
        vp.close()
        app.processEvents()


def test_vpk_ghost_model_prefetcher_coalesces_latest_and_shuts_down_cleanly(monkeypatch, tmp_path: Path) -> None:
    """Rapid model switching coalesces queued requests (latest wins) and shutdown cancels cleanly."""

    app = _app()
    fake_game = tmp_path / "empires"
    fake_game.mkdir()

    first_entered = threading.Event()
    release_first = threading.Event()
    decoded: list[str] = []

    class _SlowLib:
        def load_model(self, model_path: str, *, skin: int = 0) -> ParsedModel:
            decoded.append(model_path)
            if model_path.endswith("first.mdl"):
                first_entered.set()
                release_first.wait(timeout=4.0)
            return _synthetic_parsed_model(model_path)

    monkeypatch.setattr("ui.vpk_asset_worker.game_model_library", lambda _gd, **_kw: _SlowLib())

    prefetcher = VpkGhostModelPrefetcher()
    ready_events: list[tuple[str, int, bool]] = []
    prefetcher.model_ready.connect(lambda mp, sk, pm: ready_events.append((mp, sk, pm is not None)))

    try:
        assert prefetcher.request_prefetch(fake_game, "models/props/first.mdl", 0) is True
        assert first_entered.wait(timeout=4.0)
        # Queue second then immediately supersede with third before first finishes
        assert prefetcher.request_prefetch(fake_game, "models/props/second.mdl", 0) is True
        assert prefetcher.request_prefetch(fake_game, "models/props/third.mdl", 0) is True
        release_first.set()

        assert _pump_until(app, lambda: any(mp.endswith("third.mdl") for mp, _, _ in ready_events))
        # Superseded middle request ("second.mdl") was never decoded!
        assert not any(p.endswith("second.mdl") for p in decoded)
        known, parsed = prefetcher.cached_entry(fake_game, "models/props/third.mdl", 0)
        assert known is True and parsed is not None
        # Subsequent request for already-cached model returns False (no new worker)
        assert prefetcher.request_prefetch(fake_game, "models/props/third.mdl", 0) is False
    finally:
        release_first.set()
        prefetcher.shutdown()
        app.processEvents()
