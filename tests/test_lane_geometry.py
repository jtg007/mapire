"""Focused tests for pure map-editor lane gesture geometry."""

import math

import pytest

from core.layout import Point2D
from core.lane_geometry import (
    bend_influence_span,
    bend_lane,
    evaluate_catmull_rom,
    extract_control_points,
    insert_control_point,
    simplify_route,
    smooth_stroke,
    span_midpoints,
)
import ui.lane_geometry as ui_lane_geometry


def test_smooth_stroke_handles_empty_single_and_duplicate_points():
    point = Point2D(3, 4)
    assert smooth_stroke((), 20) == ()
    assert smooth_stroke((point,), 20) == (point,)
    assert smooth_stroke((point, point, Point2D(3.00000001, 4)), 20) == (point,)


def test_smooth_stroke_simplifies_noise_but_preserves_endpoints():
    points = (
        Point2D(0, 0), Point2D(20, 1), Point2D(40, -1), Point2D(60, 1),
        Point2D(80, 0), Point2D(100, 0),
    )
    result = smooth_stroke(points, 4)
    assert result[0] == points[0]
    assert result[-1] == points[-1]
    assert len(result) < len(points)


def test_smooth_stroke_rounds_corner_locally_without_overshoot():
    points = (Point2D(0, 0), Point2D(100, 0), Point2D(100, 100))
    result = smooth_stroke(points, 20)
    assert result[0] == points[0]
    assert result[-1] == points[-1]
    assert len(result) > 3
    assert all(0 <= p.x <= 100 and 0 <= p.y <= 100 for p in result)
    assert all(a != b for a, b in zip(result, result[1:]))


def test_bend_lane_moves_projected_grab_with_cosine_taper_and_fixed_ends():
    points = (Point2D(0, 0), Point2D(1000, 0), Point2D(2000, 0))
    result = bend_lane(points, 0, Point2D(500, 60), Point2D(0, 100), 200)
    assert result[0] == points[0]
    assert result[-1] == points[-1]
    # The projected grab point is represented exactly and reaches full delta.
    assert Point2D(500, 100) in result
    assert Point2D(1000, 0) in result  # outside the influence radius
    assert all(a != b for a, b in zip(result, result[1:]))


def test_bend_lane_samples_long_segment_and_keeps_remote_vertices_exact():
    points = (Point2D(0, 0), Point2D(1000, 0), Point2D(2000, 0), Point2D(3000, 0))
    result = bend_lane(points, 1, Point2D(1500, 0), Point2D(0, 80), 500)
    assert result[0] == points[0]
    assert result[-1] == points[-1]
    assert points[1] in result  # the influence falls to zero at this vertex
    assert points[3] in result  # untouched distant topology remains exact
    assert len(result) > len(points)
    assert max(p.y for p in result) == 80


def test_bend_lane_zero_delta_invalid_segment_and_near_duplicate_path_are_safe():
    points = (Point2D(0, 0), Point2D(0.00000001, 0), Point2D(100, 0))
    assert bend_lane(points, 0, Point2D(0, 0), Point2D(0, 0), 50) == points
    assert bend_lane(points, 99, Point2D(0, 0), Point2D(0, 50), 50) == points
    result = bend_lane(points, 1, Point2D(50, 0), Point2D(0, 20), 30)
    assert result[0] == points[0]
    assert result[-1] == points[-1]
    assert all(a != b for a, b in zip(result, result[1:]))


def test_evaluate_catmull_rom_keeps_straight_minimal_and_curves_smoothly():
    straight = (Point2D(-1000, 0), Point2D(0, 0), Point2D(1000, 0))
    assert evaluate_catmull_rom(straight) == straight

    arch = (Point2D(-2000, 0), Point2D(0, 800), Point2D(2000, 0))
    curve = evaluate_catmull_rom(arch, step_hu=256.0)
    assert curve[0] == arch[0]
    assert curve[-1] == arch[-1]
    assert arch[1] in curve
    assert len(curve) > 5
    # Monotonic in X, bounded cleanly with no overshoot below y=0.
    assert all(a.x < b.x for a, b in zip(curve, curve[1:]))
    assert min(p.y for p in curve) >= -1e-6
    assert max(p.y for p in curve) == pytest.approx(800.0)


def test_extract_control_points_reduces_dense_polyline_to_sparse_handles():
    # 60-point S-curve (like a repeatedly bent route).
    dense = tuple(
        Point2D(x * 120.0, math.sin(x / 59.0 * 2.0 * math.pi) * 900.0)
        for x in range(60)
    )
    controls = extract_control_points(dense, tolerance_hu=160.0, max_interior=8, min_spacing_hu=320.0)
    assert controls[0] == dense[0]
    assert controls[-1] == dense[-1]
    assert 3 <= len(controls) <= 10
    assert all(math.hypot(b.x - a.x, b.y - a.y) >= 319.9 for a, b in zip(controls, controls[1:]))


def test_bend_lane_does_not_accumulate_vertices_across_repeated_bends():
    points = (Point2D(-3000, 0), Point2D(3000, 0))
    for _step in range(10):
        mid_seg = len(points) // 2
        grab = points[mid_seg]
        points = bend_lane(points, max(0, mid_seg - 1), grab, Point2D(20.0, 90.0), 1500.0)
    assert points[0] == Point2D(-3000, 0)
    assert points[-1] == Point2D(3000, 0)
    assert len(points) <= 30


def test_simplify_route_smooths_jagged_spikes_into_clean_curve():
    jagged = (
        Point2D(0, 0),
        Point2D(600, 10),
        Point2D(650, -280),  # sharp spike
        Point2D(700, 20),
        Point2D(1400, 500),
        Point2D(2400, 500),
        Point2D(3600, 0),
    )
    smoothed, controls = simplify_route(jagged, width_hu=640.0)
    assert smoothed[0] == jagged[0] and smoothed[-1] == jagged[-1]
    assert controls[0] == jagged[0] and controls[-1] == jagged[-1]
    assert len(controls) <= 5
    assert all(a != b for a, b in zip(smoothed, smoothed[1:]))


def test_insert_control_point_span_midpoints_and_bend_influence_span():
    controls = (Point2D(-2000, 0), Point2D(0, 800), Point2D(2000, 0))
    mids = span_midpoints(controls)
    assert len(mids) == 2
    assert mids[0][0] == 1 and mids[0][1].x < 0 and mids[0][1].y > 0
    assert mids[1][0] == 2 and mids[1][1].x > 0 and mids[1][1].y > 0

    inserted, idx = insert_control_point(controls, Point2D(1000, 500))
    assert idx == 2
    assert len(inserted) == 4 and inserted[2] == Point2D(1000, 500)

    span = bend_influence_span((Point2D(0, 0), Point2D(3000, 0)), 0, Point2D(1500, 0), 500.0)
    assert span[0] == Point2D(1000, 0)
    assert span[-1] == Point2D(2000, 0)


def test_ui_lane_geometry_reexports_core_helpers():
    assert ui_lane_geometry.bend_lane is bend_lane
    assert ui_lane_geometry.bend_influence_span is bend_influence_span
    assert ui_lane_geometry.evaluate_catmull_rom is evaluate_catmull_rom
    assert ui_lane_geometry.extract_control_points is extract_control_points
    assert ui_lane_geometry.insert_control_point is insert_control_point
    assert ui_lane_geometry.simplify_route is simplify_route
    assert ui_lane_geometry.smooth_stroke is smooth_stroke
    assert ui_lane_geometry.span_midpoints is span_midpoints
