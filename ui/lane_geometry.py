"""Compatibility re-exports for pure lane gesture geometry moved to :mod:`core.lane_geometry`."""

from __future__ import annotations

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

__all__ = [
    "bend_influence_span",
    "bend_lane",
    "evaluate_catmull_rom",
    "extract_control_points",
    "insert_control_point",
    "simplify_route",
    "smooth_stroke",
    "span_midpoints",
]
