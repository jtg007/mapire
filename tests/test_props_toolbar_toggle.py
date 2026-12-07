"""Tests for the 2D/3D Props visibility toggle in the main toolbar and overlays popovers."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QToolBar

from core import HeightField, Point2D, ProjectState, TerrainMetadata, TerrainResult
from core.scene.interfaces import SceneBounds, SceneObject
from ui.branding import ui_icon
from ui.main_window import MainWindow
from ui.map_layers import MapOverlayFlags
from ui.project_controller import ProjectController
from ui.tools import Selection


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_props_icon_renders(qapp: QApplication) -> None:
    del qapp
    icon = ui_icon("props", 16)
    pix = icon.pixmap(16, 16)
    assert not pix.isNull()
    assert pix.width() > 0


def test_props_toolbar_2d_3d_sync_and_ingame_restore(qapp: QApplication) -> None:
    del qapp
    window = MainWindow(
        ProjectController(ProjectState(map_name="props_test", map_width_hu=16384.0, map_height_hu=16384.0)),
        settings=None,
    )
    try:
        assert window.map_editor.overlay_flags == MapOverlayFlags()
        assert window.map_editor.overlay_flags.props is True

        # Props action is checkable (checked by default) in the View menu & Overlays popovers, NOT on the top toolbar
        props_action = window._actions["props"]
        assert props_action.isCheckable()
        assert props_action.isChecked()
        toolbars = window.findChildren(QToolBar)
        assert all(props_action not in tb.actions() for tb in toolbars)

        # Toggle OFF via toolbar -> updates 2D overlay flags & 2D popover
        props_action.setChecked(False)
        assert window.map_editor.overlay_flags.props is False
        assert not window.map_editor.layers_bar.layer_buttons["props"].isChecked()

        # Open 3D viewport -> inherits props=False from 2D
        vp = window._ensure_viewport_3d()
        vp.set_overlay_flags(window.map_editor.overlay_flags)
        assert not vp.toggle_buttons["props"].isChecked()
        assert vp.canvas.show_props is False

        # Entering In-Game mode in 3D enables props; leaving restores props=False
        vp.set_in_game_mode(True)
        assert vp.canvas.show_props is True
        assert vp.toggle_buttons["props"].isChecked()
        assert props_action.isChecked()
        vp.set_in_game_mode(False)
        assert vp.canvas.show_props is False
        assert not vp.toggle_buttons["props"].isChecked()
        assert not props_action.isChecked()
        assert window.map_editor.overlay_flags.props is False

        # Toggle ON from 3D Overlays popover -> syncs back to toolbar & 2D
        vp.toggle_buttons["props"].setChecked(True)
        assert props_action.isChecked()
        assert window.map_editor.overlay_flags.props is True
        assert window.map_editor.layers_bar.layer_buttons["props"].isChecked()
        assert vp.canvas.show_props is True

        # Toggle OFF from 2D Overlays popover -> syncs to toolbar & 3D
        window.map_editor.layers_bar.layer_buttons["props"].setChecked(False)
        assert not props_action.isChecked()
        assert not vp.toggle_buttons["props"].isChecked()
        assert vp.canvas.show_props is False
    finally:
        window.close()


def test_props_2d_hide_clears_selection_blocks_picking_and_re_enables_on_place(qapp: QApplication) -> None:
    del qapp
    controller = ProjectController(ProjectState(map_name="props_2d", map_width_hu=16384.0, map_height_hu=16384.0))
    prop = controller.add_manual_prop("tree", 0.0, 0.0, yaw_degrees=30.0)
    window = MainWindow(controller, settings=None)
    try:
        editor = window.map_editor
        editor.resize(640, 480)
        editor.fit_map()
        sc = editor.transform.world_to_screen(Point2D(prop.x, prop.y))

        # Visible: prop can be picked and selected
        assert editor._prop_selection_at(sc) == Selection.prop(prop.prop_id)
        editor._set_selection(Selection.prop(prop.prop_id))
        assert editor.selection == Selection.prop(prop.prop_id)

        # Hide via toolbar: selection clears and picking returns None
        window._actions["props"].setChecked(False)
        assert editor.selection is None
        assert editor._prop_selection_at(sc) is None
        assert not editor.grab().isNull()

        # Placing a manual prop while hidden automatically re-enables props
        editor._place_manual_prop(Point2D(512.0, 512.0))
        assert editor.overlay_flags.props is True
        assert window._actions["props"].isChecked()
        assert editor.selection is not None
    finally:
        window._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        window.close()


def test_props_toggle_swaps_2d_terrain_appearance_rgb(qapp: QApplication) -> None:
    del qapp
    hf = HeightField(
        values=np.zeros((17, 17), dtype=np.float32),
        world_width_hu=8192.0,
        world_height_hu=8192.0,
    )
    base_state = ProjectState(map_name="props_app", map_width_hu=8192.0, map_height_hu=8192.0)
    terrain = TerrainResult(
        heightfield=hf,
        style=base_state.terrain_settings.style,
        metadata=TerrainMetadata(min_height_hu=0.0, max_height_hu=0.0),
    )
    controller = ProjectController(
        ProjectState(
            map_name="props_app",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            terrain_settings=base_state.terrain_settings,
            terrain_result=terrain,
        )
    )
    window = MainWindow(controller, settings=None, game_dir=None)
    try:
        rgb_with = np.full((16, 16, 3), 200, dtype=np.uint8)
        rgb_without = np.full((16, 16, 3), 40, dtype=np.uint8)
        qimg_with = QImage(
            rgb_with.data, 16, 16, rgb_with.strides[0], QImage.Format.Format_RGB888
        ).convertToFormat(QImage.Format.Format_RGB32)

        window.session.bind_appearance_cache(
            rgb_2d=rgb_with,
            rgb_3d=rgb_without,
            terrain=terrain,
            longest_side_px=16,
        )
        window.map_editor.stage_appearance_qimage(rgb_with, qimg_with)
        window._apply_2d_appearance_for_props(force=True)

        assert window.map_editor.appearance_qimage is not None
        assert window.map_editor.appearance_qimage.pixelColor(8, 8).red() == 200

        # Turning props OFF swaps immediately to rgb_without_props
        window._actions["props"].setChecked(False)
        assert window.map_editor.appearance_qimage is not None
        assert window.map_editor.appearance_qimage.pixelColor(8, 8).red() == 40

        # Turning props back ON swaps back to rgb_with
        window._actions["props"].setChecked(True)
        assert window.map_editor.appearance_qimage is not None
        assert window.map_editor.appearance_qimage.pixelColor(8, 8).red() == 200
    finally:
        window.close()


def test_props_toggle_hides_vmf_2d_props_and_passes_flag_to_topdown(qapp: QApplication) -> None:
    del qapp

    prop_obj = SceneObject(
        object_id="ent:10",
        kind="prop",
        classname="prop_static",
        origin=(0.0, 0.0, 0.0),
        angles=(0.0, 0.0, 0.0),
        model="models/props_foliage/tree_deciduous_01a.mdl",
        bounds_min=(-64.0, -64.0, 0.0),
        bounds_max=(64.0, 64.0, 128.0),
    )
    res_obj = SceneObject(
        object_id="ent:11",
        kind="resource",
        classname="emp_resource_point",
        origin=(1024.0, 0.0, 0.0),
        angles=(0.0, 0.0, 0.0),
    )

    class _StubObjects:
        overlay_revision = 1

        def active_objects(self):
            return (prop_obj, res_obj)

        def query_radius(self, x: float, y: float, r: float):
            del x, y, r
            return (prop_obj, res_obj)

    class _StubSurface:
        bounds = SceneBounds(-4096.0, 4096.0, -4096.0, 4096.0, -512.0, 1024.0)
        terrain_revision = 1

    class _StubBackend:
        surface = _StubSurface()
        objects = _StubObjects()
        displacement_revision = 1

    recorded: list[bool] = []

    class _StubRenderer:
        last_used_gpu = True

        def render(self, backend, package=None, *, show_props: bool = True) -> QImage:
            del backend, package
            recorded.append(bool(show_props))
            img = QImage(32, 32, QImage.Format.Format_RGB32)
            img.fill(0xFF203040)
            return img

        def cleanup(self) -> None:
            pass

    window = MainWindow(
        ProjectController(ProjectState(map_name="props_vmf", map_width_hu=8192.0, map_height_hu=8192.0)),
        settings=None,
    )
    try:
        editor = window.map_editor
        editor.resize(640, 480)
        editor.transform.set_viewport_size(640, 480)
        editor.fit_map()
        editor._scene_backend = _StubBackend()  # type: ignore[assignment]
        editor._scene_topdown_renderer = _StubRenderer()  # type: ignore[assignment]

        sc_prop = editor.transform.world_to_screen(Point2D(0.0, 0.0))
        sc_res = editor.transform.world_to_screen(Point2D(1024.0, 0.0))

        # Props ON: topdown called with show_props=True, both prop and resource pickable
        editor._ensure_scene_bg_pixmap(editor._scene_backend)
        assert recorded == [True]
        assert editor._pick_vmf_object_2d(sc_prop) == "ent:10"
        assert editor._pick_vmf_object_2d(sc_res) == "ent:11"

        # Props OFF: topdown re-renders with show_props=False, prop skipped in picking, resource still pickable
        window._actions["props"].setChecked(False)
        editor._ensure_scene_bg_pixmap(editor._scene_backend)
        assert recorded == [True, False]
        assert editor._pick_vmf_object_2d(sc_prop) is None
        assert editor._pick_vmf_object_2d(sc_res) == "ent:11"
    finally:
        window.close()
