"""Regression tests for centralized ``SurfaceHit`` side-ID resolution across core & 3D UI.

Guards against ``TypeError`` / negative-sentinel leaks whenever a 3D surface hit
carries ``source_id=None`` (e.g., ``ConvexBrush``, ``.mprefab`` collision hull,
or procedural/displacement triangle without a VMF ``side_id``) or ``source_id=-1``,
while preserving exact behavior for valid non-negative VMF ``side_id >= 0``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtWidgets import QApplication

from core import ProjectState, make_box_brush
from core.agent_brush_entity_batch import enrich_vmf_crosshair_hit_with_base_solid
from core.agent_context import compute_crosshair_hit
from core.scene.interfaces import SceneObject, SurfaceHit
from core.scene.vmf_materials import pick_face_from_backend, pick_face_from_surface_hit
from core.scene.vmf_prefabs import project_decal_onto_surface
from core.scene.vmf_reground import capture_reground_targets
from core.scene.vmf_world_brush_thaw import (
    resolve_base_solid_by_raycast,
    resolve_base_solid_for_side_id,
)
from source.vmf_scene import load_vmf_scene
import ui.vmf_picking_3d as picking_mod
import ui.vmf_viewport_3d_controller as ctrl_mod
from ui.brush_entity_studio_ops import update_hovered_base_solid_3d
from ui.project_controller import ProjectController
from ui.tools import EditorTool
from ui.viewport_3d import TerrainViewport3D
from ui.vmf_picking_3d import pick_vmf_side_id_at_cursor_3d
from ui.vmf_sculpt_tools_3d import handle_vmf_canvas_press_3d
from ui.vmf_viewport_3d_controller import handle_vmf_canvas_hover_move_3d


STOCK_CONCRETE = "COMMON/CONCRETE/CONCRETEWALL03"


def _ensure_qapp() -> QApplication:
    inst = QApplication.instance()
    return inst if isinstance(inst, QApplication) else QApplication([])


def _hit(
    source_id: int | None,
    *,
    x: float = 10.0,
    y: float = 20.0,
    z: float = 30.0,
    surface_kind: str = "world_brush",
) -> SurfaceHit:
    return SurfaceHit(
        x=x,
        y=y,
        z=z,
        normal=(0.0, 0.0, 1.0),
        slope_degrees=0.0,
        surface_kind=surface_kind,  # type: ignore[arg-type]
        source_id=source_id,
        distance_hu=128.0,
    )


def _write_minimal_vmf(path: Path) -> Path:
    text = """versioninfo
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
\t"skyname" "empsky_day1"
\tsolid
\t{
\t\t"id" "10"
\t\tside
\t\t{
\t\t\t"id" "100"
\t\t\t"plane" "(-512 512 0) (512 512 0) (512 -512 0)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "101"
\t\t\t"plane" "(-512 -512 -32) (512 -512 -32) (512 512 -32)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "102"
\t\t\t"plane" "(-512 512 0) (-512 -512 0) (-512 -512 -32)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "103"
\t\t\t"plane" "(512 512 -32) (512 -512 -32) (512 -512 0)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "104"
\t\t\t"plane" "(512 512 0) (-512 512 0) (-512 512 -32)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "105"
\t\t\t"plane" "(512 -512 -32) (-512 -512 -32) (-512 -512 0)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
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
\t"id" "200"
\t"classname" "emp_info_player_imp"
\t"origin" "0 0 32"
}
"""
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Central SurfaceHit side-ID helper contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_sid", "expected"),
    [
        (None, None),
        (-1, None),
        (-1_000_000, None),
        (0, 0),
        (42, 42),
        (np.int32(-1), None),
        (np.int32(0), 0),
        (np.int32(105), 105),
    ],
)
def test_surface_hit_valid_side_id_contract(raw_sid: int | None, expected: int | None) -> None:
    hit = _hit(raw_sid)
    assert hit.valid_side_id == expected
    assert SurfaceHit.resolve_valid_side_id(hit) == expected
    assert SurfaceHit.normalize_side_id(raw_sid) == expected
    if expected is not None:
        assert type(hit.valid_side_id) is int


def test_surface_hit_resolve_valid_side_id_handles_none_bool_and_duck_typed_hits() -> None:
    assert SurfaceHit.resolve_valid_side_id(None) is None
    assert SurfaceHit.normalize_side_id(True) is None
    assert SurfaceHit.normalize_side_id(False) is None
    assert SurfaceHit.resolve_valid_side_id(SimpleNamespace()) is None
    assert SurfaceHit.resolve_valid_side_id(SimpleNamespace(source_id=None)) is None
    assert SurfaceHit.resolve_valid_side_id(SimpleNamespace(source_id=-1)) is None
    assert SurfaceHit.resolve_valid_side_id(SimpleNamespace(source_id=0)) == 0
    assert SurfaceHit.resolve_valid_side_id(SimpleNamespace(source_id=42)) == 42


# ---------------------------------------------------------------------------
# 2. 3D Hover Controller (handle_vmf_canvas_hover_move_3d)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("surface_hit", "expected_side_id", "expect_xyz"),
    [
        (_hit(None, x=12.0, y=34.0, z=56.0), None, (12.0, 34.0, 56.0)),
        (_hit(-1, x=14.0, y=36.0, z=58.0, surface_kind="displacement"), None, (14.0, 36.0, 58.0)),
        (_hit(0, x=16.0, y=38.0, z=60.0), 0, (16.0, 38.0, 60.0)),
        (_hit(100, x=18.0, y=40.0, z=62.0), 100, (18.0, 40.0, 62.0)),
        (None, None, None),
    ],
)
def test_handle_vmf_canvas_hover_move_3d_side_id_cases(
    monkeypatch: pytest.MonkeyPatch,
    surface_hit: SurfaceHit | None,
    expected_side_id: int | None,
    expect_xyz: tuple[float, float, float] | None,
) -> None:
    """Hovering over ConvexBrush/displacement hits (source_id=None/-1) never raises TypeError."""
    _ensure_qapp()
    vp = TerrainViewport3D(
        ProjectController(ProjectState(map_name="hover_sid", map_width_hu=4096.0, map_height_hu=4096.0, seed=1))
    )
    try:
        canvas = vp.canvas
        canvas._edit_tool = EditorTool.SELECT
        canvas._scene_backend = SimpleNamespace(
            capabilities=SimpleNamespace(supports_procedural_generation=False, supports_entity_kv_edit=True),
        )
        canvas._transform_gizmo_3d = SimpleNamespace(handle_hover=lambda _c, _p: False)
        canvas._vmf_cordon_overlay = SimpleNamespace(handle_hover_3d=lambda _c, _p: False)
        canvas._selection_3d.last_hover_side_id = 999
        canvas._selection_3d.last_hover_world_xyz = None

        monkeypatch.setattr(ctrl_mod, "ray_world_from_canvas", lambda _c, _p: ((0.0, 0.0, 400.0), (0.0, 0.0, -1.0)))
        monkeypatch.setattr(ctrl_mod, "pick_vmf_surface_hit_3d", lambda _c, _p, ray=None: surface_hit)
        monkeypatch.setattr(ctrl_mod, "pick_vmf_object_3d", lambda _c, _p, ray=None: None)
        monkeypatch.setattr(
            ctrl_mod, "pick_vmf_non_entity_3d", lambda _c, _p, surface_hit_xyz=None, ray=None: None
        )

        handled = handle_vmf_canvas_hover_move_3d(canvas, QPointF(120.0, 140.0))
        assert handled is True
        assert canvas._selection_3d.last_hover_side_id == expected_side_id
        assert canvas._selection_3d.last_hover_world_xyz == expect_xyz
    finally:
        canvas._scene_backend = None
        vp.close()


def test_handle_vmf_canvas_hover_move_3d_real_vmf_convex_brush_bvh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end BVH hover over a real VMF + ConvexBrush resolves None on brush and side_id on base solid."""
    _ensure_qapp()
    vmf_path = _write_minimal_vmf(tmp_path / "hover_real_bvh.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    brush = make_box_brush("br_hover", (-128, -128, 0), (128, 128, 128), material=STOCK_CONCRETE)
    backend.apply_overlay(replace(backend.overlay, convex_brushes=(brush,)))

    vp = TerrainViewport3D(
        ProjectController(ProjectState(map_name="hover_real", map_width_hu=4096.0, map_height_hu=4096.0, seed=1))
    )
    try:
        canvas = vp.canvas
        canvas._edit_tool = EditorTool.SELECT
        canvas._scene_backend = backend
        canvas._transform_gizmo_3d = SimpleNamespace(handle_hover=lambda _c, _p: False)
        canvas._vmf_cordon_overlay = SimpleNamespace(handle_hover_3d=lambda _c, _p: False)

        # Ray straight down onto ConvexBrush top at (0, 0, 128) -> real BVH hit has source_id=None
        monkeypatch.setattr(ctrl_mod, "ray_world_from_canvas", lambda _c, _p: ((0.0, 0.0, 400.0), (0.0, 0.0, -1.0)))
        assert handle_vmf_canvas_hover_move_3d(canvas, QPointF(100.0, 100.0)) is True
        assert canvas._selection_3d.last_hover_side_id is None
        assert canvas._selection_3d.last_hover_world_xyz is not None
        assert abs(canvas._selection_3d.last_hover_world_xyz[2] - 128.0) <= 1.0

        # Ray straight down onto exposed base worldspawn floor at (300, 300, 0) -> side_id=100
        monkeypatch.setattr(
            ctrl_mod, "ray_world_from_canvas", lambda _c, _p: ((300.0, 300.0, 400.0), (0.0, 0.0, -1.0))
        )
        assert handle_vmf_canvas_hover_move_3d(canvas, QPointF(140.0, 140.0)) is True
        assert canvas._selection_3d.last_hover_side_id == 100
    finally:
        canvas._scene_backend = None
        vp.close()


# ---------------------------------------------------------------------------
# 3. 3D Cursor Side-ID Picking (pick_vmf_side_id_at_cursor_3d)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cursor_inside", "surface_hit", "last_hover_sid", "expected"),
    [
        (True, _hit(None), 77, None),
        (True, _hit(-1), 77, None),
        (True, _hit(0), 77, 0),
        (True, _hit(100), 77, 100),
        (True, None, 77, 77),
        (True, None, -1, None),
        (False, _hit(100), 55, 55),
        (False, _hit(100), -5, None),
    ],
)
def test_pick_vmf_side_id_at_cursor_3d_handles_none_negative_and_valid(
    monkeypatch: pytest.MonkeyPatch,
    cursor_inside: bool,
    surface_hit: SurfaceHit | None,
    last_hover_sid: int | None,
    expected: int | None,
) -> None:
    _ensure_qapp()
    local_pt = QPoint(50, 50) if cursor_inside else QPoint(-10, -10)
    canvas = SimpleNamespace(
        mapFromGlobal=lambda _pt: local_pt,
        rect=lambda: QRect(0, 0, 200, 200),
        _selection_3d=SimpleNamespace(last_hover_side_id=last_hover_sid),
    )
    monkeypatch.setattr(picking_mod, "pick_vmf_surface_hit_3d", lambda _c, _p: surface_hit)

    assert pick_vmf_side_id_at_cursor_3d(canvas) == expected


# ---------------------------------------------------------------------------
# 4. Brush Tool Base-Solid Hover (update_hovered_base_solid_3d)
# ---------------------------------------------------------------------------


def test_update_hovered_base_solid_3d_handles_none_negative_and_valid(tmp_path: Path) -> None:
    vmf_path = _write_minimal_vmf(tmp_path / "hover_base_solid.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    current_hit: dict[str, SurfaceHit | None] = {"hit": _hit(100)}
    updates = 0

    def _update() -> None:
        nonlocal updates
        updates += 1

    canvas = SimpleNamespace(
        _scene_backend=backend,
        _hovered_base_solid_id=None,
        _hovered_base_solid_sealer=None,
        _pick_vmf_surface_hit=lambda _pos: current_hit["hit"],
        update=_update,
    )

    # Valid base VMF side_id=100 resolves solid #10
    update_hovered_base_solid_3d(canvas, QPointF(10.0, 10.0))
    assert canvas._hovered_base_solid_id == 10
    assert updates == 1

    # Moving onto ConvexBrush (source_id=None) clears hover cleanly without TypeError
    current_hit["hit"] = _hit(None)
    update_hovered_base_solid_3d(canvas, QPointF(20.0, 20.0))
    assert canvas._hovered_base_solid_id is None
    assert updates == 2

    # Negative source_id=-1 stays None cleanly without redraw churn
    current_hit["hit"] = _hit(-1)
    update_hovered_base_solid_3d(canvas, QPointF(30.0, 30.0))
    assert canvas._hovered_base_solid_id is None
    assert updates == 2


# ---------------------------------------------------------------------------
# 5. Face Eyedropper / Paint Press (handle_vmf_canvas_press_3d)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hit_obj", "expected_emitted"),
    [
        (_hit(None, x=1.0, y=2.0, z=3.0), []),
        (_hit(-1, x=1.0, y=2.0, z=3.0), []),
        (_hit(0, x=4.0, y=5.0, z=6.0), [(0, 4.0, 5.0, 6.0, "world_brush")]),
        (_hit(100, x=7.0, y=8.0, z=9.0), [(100, 7.0, 8.0, 9.0, "world_brush")]),
    ],
)
def test_handle_vmf_canvas_press_3d_face_pick_filters_invalid_side_ids(
    monkeypatch: pytest.MonkeyPatch,
    hit_obj: SurfaceHit,
    expected_emitted: list[tuple[int, float, float, float, str]],
) -> None:
    import ui.viewport_3d_brush_ops as brush_ops_mod

    monkeypatch.setattr(brush_ops_mod, "try_handle_brush_face_pick_3d", lambda _c, _p, _m: False)

    emitted: list[tuple[int, float, float, float, str]] = []
    canvas = SimpleNamespace(
        _scene_backend=SimpleNamespace(
            capabilities=SimpleNamespace(
                supports_procedural_generation=False,
                supports_displacement_deltas=False,
                supports_entity_kv_edit=False,
                supports_overlay_zones=False,
                supports_prefabs=False,
                supports_brush_groups=False,
            )
        ),
        _edit_tool=EditorTool.SELECT,
        _vmf_face_pick_active=True,
        _vmf_io_pick_active=False,
        _pick_vmf_surface_hit=lambda _pos: hit_obj,
        _pick_vmf_object=lambda _pos: None,
        _selection_3d=SimpleNamespace(
            drag_vmf_ref=None,
            drag_vmf_press_pos=None,
            drag_vmf_engaged=False,
            drag_vmf_last_xyz=None,
            vmf_ref_selected=SimpleNamespace(emit=lambda *a: None),
        ),
        vmf_face_picked=SimpleNamespace(emit=lambda *args: emitted.append(args)),
        vmf_object_selected=SimpleNamespace(emit=lambda *a: None),
    )
    event = SimpleNamespace(position=lambda: QPointF(25.0, 25.0))
    # Avoid falling into non-entity selection machinery when face pick skips invalid hits
    monkeypatch.setattr("ui.vmf_sculpt_tools_3d.pick_vmf_non_entity_3d", lambda _c, _p: None)

    handle_vmf_canvas_press_3d(canvas, event, Qt.KeyboardModifier.NoModifier, TerrainViewport3D)
    assert emitted == expected_emitted


# ---------------------------------------------------------------------------
# 6. Core Thaw Raycast, Face Material Pick, Crosshair, Reground, Decal
# ---------------------------------------------------------------------------


def test_resolve_base_solid_by_raycast_and_for_side_id_handle_none_and_negative(tmp_path: Path) -> None:
    vmf_path = _write_minimal_vmf(tmp_path / "thaw_none_sid.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    brush = make_box_brush("br_top", (-128, -128, 0), (128, 128, 128), material=STOCK_CONCRETE)
    backend.apply_overlay(replace(backend.overlay, convex_brushes=(brush,)))

    assert resolve_base_solid_for_side_id(backend, None) is None
    assert resolve_base_solid_for_side_id(backend, -1) is None
    assert resolve_base_solid_for_side_id(backend, 100) is not None

    # Real BVH raycast hits ConvexBrush (source_id=None) -> returns None cleanly, no TypeError
    assert resolve_base_solid_by_raycast(backend, (0.0, 0.0, 400.0), (0.0, 0.0, -1.0)) is None

    # Real BVH raycast hits exposed base worldspawn floor (side_id=100) -> resolves solid #10
    resolved = resolve_base_solid_by_raycast(backend, (300.0, 300.0, 400.0), (0.0, 0.0, -1.0))
    assert resolved is not None
    snap, surf_hit = resolved
    assert snap.solid_id == 10
    assert surf_hit.valid_side_id == 100

    # Direct negative source_id=-1 hit also returns None
    fake_backend = SimpleNamespace(
        surface=SimpleNamespace(raycast=lambda *a, **kw: _hit(-1)),
        base_data=backend.base_data,
        overlay=backend.overlay,
    )
    assert resolve_base_solid_by_raycast(fake_backend, (0.0, 0.0, 400.0), (0.0, 0.0, -1.0)) is None


def test_pick_face_from_surface_hit_and_crosshair_handle_none_negative_and_valid(tmp_path: Path) -> None:
    vmf_path = _write_minimal_vmf(tmp_path / "face_pick_sid.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    assert pick_face_from_surface_hit(backend, None) is None
    assert pick_face_from_surface_hit(backend, _hit(None)) is None
    assert pick_face_from_surface_hit(backend, _hit(-1)) is None
    info = pick_face_from_surface_hit(backend, _hit(100))
    assert info is not None
    assert info.side_id == 100

    assert pick_face_from_backend(backend, side_id=None, hit_xyz=(0.0, 0.0, 0.0)) is None
    assert pick_face_from_backend(backend, side_id=-1, hit_xyz=(0.0, 0.0, 0.0)) is None

    # Crosshair enrichment with None / -1 / valid side_id
    assert "base_solid_id" not in enrich_vmf_crosshair_hit_with_base_solid(backend, None, {"hit": True})
    assert "base_solid_id" not in enrich_vmf_crosshair_hit_with_base_solid(backend, -1, {"hit": True})
    enriched = enrich_vmf_crosshair_hit_with_base_solid(backend, 100, {"hit": True})
    assert enriched["base_solid_id"] == 10

    # compute_crosshair_hit normalizes negative source_id=-1 to None in payload
    fake_be = SimpleNamespace(
        surface=SimpleNamespace(raycast=lambda *a, **kw: _hit(-1)),
        base_data=backend.base_data,
        overlay=backend.overlay,
    )
    payload = compute_crosshair_hit(
        eye_hu=(0.0, 0.0, 400.0),
        forward=(0.0, 0.0, -1.0),
        bounds_xy=(-512.0, -512.0, 512.0, 512.0),
        vmf_backend=fake_be,
    )
    assert payload["hit"] is True
    assert payload["source_id"] is None
    assert "base_solid_id" not in payload


def test_reground_and_decal_projection_normalize_invalid_source_ids(tmp_path: Path) -> None:
    vmf_path = _write_minimal_vmf(tmp_path / "reground_decal_sid.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Reground with displacement hits carrying source_id=None and source_id=-1 never stores negative side IDs
    prop_obj = SceneObject(
        object_id="vmf:901",
        kind="prop",
        classname="prop_static",
        origin=(0.0, 0.0, 10.0),
        hammer_id=901,
    )
    for raw_sid in (None, -1, 0, 100):
        fake_be = SimpleNamespace(
            surface=SimpleNamespace(
                sample_ground=lambda _x, _y, ref_z=None, _sid=raw_sid: _hit(
                    _sid, x=0.0, y=0.0, z=0.0, surface_kind="displacement"
                )
            ),
            objects=SimpleNamespace(active_objects=lambda: (prop_obj,)),
        )
        targets = capture_reground_targets(
            fake_be,  # type: ignore[arg-type]
            (-100.0, -100.0, 100.0, 100.0),
            modified_side_ids=frozenset(),
        )
        assert len(targets) == 1
        expected_sid = SurfaceHit.normalize_side_id(raw_sid)
        assert targets[0].source_side_id == expected_sid

    # Decal projection onto a ConvexBrush (source_id=None) produces clean non-negative side_ids
    brush = make_box_brush("br_decal", (-128, -128, 0), (128, 128, 128), material=STOCK_CONCRETE)
    backend.apply_overlay(replace(backend.overlay, convex_brushes=(brush,)))
    proj = project_decal_onto_surface(backend, 0.0, 0.0, z=128.0)
    assert all(sid > 0 for sid in proj.side_ids)
    assert abs(proj.origin[2] - 128.0) <= 1.0
