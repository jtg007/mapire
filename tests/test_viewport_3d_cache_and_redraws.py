"""Regression tests for Etappe 2.0: no-op hover redraw guards & revision-based GLPropInstanceCache."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from core import ProjectState
from source.preview_assets import PropInstance
import ui.gl_prop_instance_cache as prop_cache_mod
from ui.gl_scene_3d import GLPropInstanceCache
from ui.mesh_3d import ColoredMesh
from ui.project_controller import ProjectController
from ui.tools import EditorTool
from ui.viewport_3d import TerrainViewport3D
from ui.vmf_viewport_3d_controller import handle_vmf_canvas_hover_move_3d


def _app() -> QApplication:
    inst = QApplication.instance()
    return inst if isinstance(inst, QApplication) else QApplication([])


def _prop(model: str, x: float, y: float = 0.0, z: float = 0.0, skin: int = 0) -> PropInstance:
    return PropInstance(
        model_path=model,
        x=x,
        y=y,
        z=z,
        yaw_degrees=0.0,
        scale=1.0,
        kind_id="prop_static",
        footprint_radius_hu=48.0,
        skin=skin,
    )


class _FakeQOpenGLBuffer:
    """Minimal stand-in for QOpenGLBuffer recording allocate/write/destroy counts."""

    class Type:
        VertexBuffer = 1

    class UsagePattern:
        StaticDraw = 1

    def __init__(self, _buf_type: int) -> None:
        self.created = False
        self.destroyed = 0
        self.allocates: list[int] = []
        self.writes: list[int] = []

    def setUsagePattern(self, _pat: int) -> None:
        pass

    def create(self) -> bool:
        self.created = True
        return True

    def isCreated(self) -> bool:
        return self.created and self.destroyed == 0

    def bind(self) -> bool:
        return True

    def release(self) -> None:
        pass

    def allocate(self, _data: object, nbytes: int) -> None:
        self.allocates.append(int(nbytes))

    def write(self, _offset: int, _data: object, nbytes: int) -> None:
        self.writes.append(int(nbytes))

    def destroy(self) -> None:
        self.destroyed += 1
        self.created = False


def test_overlay_mesh_setters_skip_redraw_when_already_empty(monkeypatch) -> None:
    """set_tool_overlay_mesh(None) / tactical / playtest vehicle must not call update() when empty."""
    _app()
    vp = TerrainViewport3D(
        ProjectController(ProjectState(map_name="redraw_test", map_width_hu=8192.0, map_height_hu=8192.0, seed=1))
    )
    try:
        update_calls = 0

        def _spy_update() -> None:
            nonlocal update_calls
            update_calls += 1

        monkeypatch.setattr(vp.canvas, "update", _spy_update)

        # Already empty: repeated None and 0-vertex meshes must trigger ZERO redraws.
        empty_mesh = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        for _ in range(5):
            vp.canvas.set_tool_overlay_mesh(None)
            vp.canvas.set_tool_overlay_mesh(empty_mesh)
            vp.canvas.set_tactical_overlay_mesh(None)
            vp.canvas.set_tactical_overlay_mesh(empty_mesh)
            vp.canvas.set_playtest_vehicle_mesh(None, None)
            vp.canvas.set_playtest_vehicle_mesh(empty_mesh, {})
        assert update_calls == 0

        # Uploading a real mesh triggers 1 redraw; clearing it triggers 1 redraw; clearing again triggers 0.
        tri = ColoredMesh(np.zeros((3, 9), dtype=np.float32), 3)
        vp.canvas.set_tool_overlay_mesh(tri)
        assert update_calls == 1
        vp.canvas.set_tool_overlay_mesh(None)
        assert update_calls == 2
        vp.canvas.set_tool_overlay_mesh(None)
        assert update_calls == 2

        # Simulate GPU flush of a non-empty VBO, then clearing once triggers 1 redraw, then 0.
        vp.canvas._pending_colored.pop("tool_overlay", None)
        vp.canvas._layer_vbos["tool_overlay"] = (None, 12)  # type: ignore[assignment]
        vp.canvas.set_tool_overlay_mesh(None)
        assert update_calls == 3
        vp.canvas.set_tool_overlay_mesh(None)
        assert update_calls == 3
    finally:
        vp.close()


def test_vmf_hover_in_select_mode_triggers_zero_empty_redraws(monkeypatch) -> None:
    """Moving the mouse over a VMF canvas in SELECT/DELETE mode without state change triggers 0 redraws."""
    _app()
    vp = TerrainViewport3D(
        ProjectController(ProjectState(map_name="redraw_test", map_width_hu=8192.0, map_height_hu=8192.0, seed=1))
    )
    try:
        canvas = vp.canvas
        canvas._edit_tool = EditorTool.SELECT
        canvas._scene_backend = SimpleNamespace(
            capabilities=SimpleNamespace(supports_procedural_generation=False, supports_entity_kv_edit=True),
        )
        canvas._transform_gizmo_3d = SimpleNamespace(handle_hover=lambda _c, _p: False)
        canvas._vmf_cordon_overlay = SimpleNamespace(handle_hover_3d=lambda _c, _p: False)

        import ui.vmf_viewport_3d_controller as ctrl_mod

        monkeypatch.setattr(ctrl_mod, "ray_world_from_canvas", lambda _c, _p: ((0.0, 0.0, 500.0), (0.0, 0.0, -1.0)))
        monkeypatch.setattr(
            ctrl_mod,
            "pick_vmf_surface_hit_3d",
            lambda _c, _p, ray=None: SimpleNamespace(x=10.0, y=20.0, z=0.0, source_id=42),
        )
        monkeypatch.setattr(ctrl_mod, "pick_vmf_object_3d", lambda _c, _p, ray=None: None)
        monkeypatch.setattr(
            ctrl_mod, "pick_vmf_non_entity_3d", lambda _c, _p, surface_hit_xyz=None, ray=None: None
        )

        update_calls = 0
        monkeypatch.setattr(canvas, "update", lambda: (_ for _ in ()).throw(AssertionError("unexpected redraw")) if False else None)

        def _count_update() -> None:
            nonlocal update_calls
            update_calls += 1

        monkeypatch.setattr(canvas, "update", _count_update)

        for step in range(20):
            handled = handle_vmf_canvas_hover_move_3d(canvas, QPointF(100.0 + step * 3.0, 120.0))
            assert handled is True
        assert update_calls == 0

        canvas._edit_tool = EditorTool.DELETE
        for step in range(10):
            handled = handle_vmf_canvas_hover_move_3d(canvas, QPointF(200.0 + step * 2.0, 150.0))
            assert handled is True
        assert update_calls == 0
        assert canvas.cursor().shape() == Qt.CursorShape.ArrowCursor
    finally:
        canvas._scene_backend = None
        vp.close()


def test_prop_instance_cache_revision_avoids_full_rebuild_on_single_prop_drag(monkeypatch) -> None:
    """Dragging 1 VMF prop with a newly constructed dict must NOT invalidate the other N-1 models."""
    monkeypatch.setattr(prop_cache_mod, "QOpenGLBuffer", _FakeQOpenGLBuffer)
    monkeypatch.setattr(prop_cache_mod.QOpenGLContext, "currentContext", staticmethod(lambda: object()))

    pack_calls: list[str] = []
    real_pack = prop_cache_mod.pack_prop_instance_buffer

    def _spy_pack(instances):
        pack_calls.append(getattr(instances[0], "model_path", ""))
        return real_pack(instances)

    monkeypatch.setattr(prop_cache_mod, "pack_prop_instance_buffer", _spy_pack)

    cache = GLPropInstanceCache()
    base_groups = {
        f"models/props/m{i:02d}.mdl": [_prop(f"models/props/m{i:02d}.mdl", x=float(j * 64)) for j in range(5)]
        for i in range(10)
    }

    # Initial sync & upload of all 10 models.
    synced = cache.sync_slot("props", base_groups)
    vbos_initial: dict[str, _FakeQOpenGLBuffer] = {}
    for mp, insts in synced.items():
        res = cache.get_or_upload("props", mp, 0, insts)
        assert res is not None
        vbos_initial[mp] = res[0]  # type: ignore[assignment]
        assert res[1] == 5
    assert len(pack_calls) == 10
    assert all(len(v.allocates) == 1 and len(v.writes) == 0 for v in vbos_initial.values())

    # Simulate VMF drag tick: brand-new dict object, ONLY middle instance #2 of m03 moved!
    pack_calls.clear()
    drag_groups = {mp: list(insts) for mp, insts in base_groups.items()}
    assert drag_groups is not base_groups
    drag_groups["models/props/m03.mdl"][2] = replace(drag_groups["models/props/m03.mdl"][2], x=999.0)

    synced2 = cache.sync_slot("props", drag_groups)
    for mp, insts in synced2.items():
        res = cache.get_or_upload("props", mp, 0, insts)
        assert res is not None
        assert res[0] is vbos_initial[mp]

    # Exactly 1 model repacked and updated in-place via write(); 9 models had 100% cache hit!
    assert pack_calls == ["models/props/m03.mdl"]
    assert len(vbos_initial["models/props/m03.mdl"].allocates) == 1
    assert len(vbos_initial["models/props/m03.mdl"].writes) == 1
    for i in range(10):
        mp = f"models/props/m{i:02d}.mdl"
        if mp == "models/props/m03.mdl":
            continue
        assert len(vbos_initial[mp].allocates) == 1
        assert len(vbos_initial[mp].writes) == 0

    # Removing a model retires only that model's VBO.
    reduced = {mp: insts for mp, insts in drag_groups.items() if mp != "models/props/m07.mdl"}
    cache.sync_slot("props", reduced)
    assert vbos_initial["models/props/m07.mdl"].destroyed == 1
    assert vbos_initial["models/props/m03.mdl"].destroyed == 0
