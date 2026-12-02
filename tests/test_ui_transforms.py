from __future__ import annotations

from dataclasses import replace

from core import Point2D
from tests.fixtures.project import phase1_project
from ui import ProjectController, ScreenPoint, WorldScreenTransform


def test_ui_015_pan_and_zoom_do_not_change_project_state() -> None:
    controller = ProjectController(phase1_project())
    before = controller.state
    transform = WorldScreenTransform(8192, 4096, 800, 500)

    transform.pan(40, -20)
    transform.zoom_at(1.5, 400, 250)
    transform.fit_map()

    assert controller.state == before


def test_ui_016_world_screen_roundtrip_is_within_tolerance() -> None:
    transform = WorldScreenTransform(8192, 4096, 800, 500)
    source = Point2D(1234.5, -678.25)

    screen = transform.world_to_screen(source)
    restored = transform.screen_to_world(screen)

    assert abs(restored.x - source.x) < 1e-9
    assert abs(restored.y - source.y) < 1e-9


def test_ui_017_rectangular_map_preserves_x_y_scaling_and_resize() -> None:
    transform = WorldScreenTransform(1200, 600, 900, 300)
    left, top, right, bottom = transform.map_rect_screen()

    assert right - left == 600
    assert bottom - top == 300
    assert transform.screen_to_world(ScreenPoint(left, top)) == Point2D(-600, 300)

    transform.set_viewport_size(600, 600)
    left, top, right, bottom = transform.map_rect_screen()
    assert right - left == 600
    assert bottom - top == 300
