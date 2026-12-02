"""Deterministic, headless World-HU minimap rendering."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..errors import MinimapRenderError
from ..layout import Faction, Point2D, Route, RouteType
from ..project_state import ProjectState
from ..terrain.heightfield import HeightField
from ..terrain.results import TerrainResult
from ..validation import ensure_valid
from .results import MinimapMetadata, MinimapResult
from .settings import MinimapSettings
from .transform import MinimapTransform


# Fixed visual policy, deliberately not exposed as gameplay or Source settings.
PADDING_COLOR = (20, 24, 28)
MAIN_ROUTE_COLOR = (238, 238, 238)
SIDE_ROUTE_COLOR = (171, 171, 171)
JUNCTION_COLOR = (255, 214, 72)
RESOURCE_COLOR = (78, 207, 142)
BE_BASE_COLOR = (235, 153, 58)
NF_BASE_COLOR = (83, 142, 232)
MARKER_RADIUS_PX = 3
MIN_ROUTE_WIDTH_PX = 1
LAYER_ORDER = ("padding", "terrain", "routes", "junctions", "resources", "bases")
_EPSILON = 1.0e-9


def _resolve_heightfield(state: ProjectState, terrain_result: TerrainResult | HeightField) -> HeightField:
    # Preserve StateValidationError so callers receive individual state paths.
    ensure_valid(state)
    if isinstance(terrain_result, HeightField):
        field = terrain_result
    elif isinstance(terrain_result, TerrainResult):
        field = terrain_result.heightfield
    else:
        raise MinimapRenderError("invalid_terrain_result", "expected a TerrainResult or HeightField", "terrain_result")
    if not isinstance(field, HeightField):
        raise MinimapRenderError("invalid_heightfield", "TerrainResult must contain a HeightField", "terrain_result.heightfield")
    if not math.isclose(field.world_width_hu, state.map_width_hu, rel_tol=0.0, abs_tol=_EPSILON):
        raise MinimapRenderError(
            "dimension_mismatch",
            "HeightField world width does not match ProjectState.map_width_hu",
            "terrain_result.heightfield.world_width_hu",
        )
    if not math.isclose(field.world_height_hu, state.map_height_hu, rel_tol=0.0, abs_tol=_EPSILON):
        raise MinimapRenderError(
            "dimension_mismatch",
            "HeightField world height does not match ProjectState.map_height_hu",
            "terrain_result.heightfield.world_height_hu",
        )
    return field


def _bilinear_terrain_image(field: HeightField, transform: MinimapTransform) -> tuple[np.ndarray, float, float, bool]:
    """Resample the absolute field only for visual display, without mutation."""

    output_height = transform.output_height_px
    output_width = transform.output_width_px
    canvas = np.empty((output_height, output_width, 3), dtype=np.uint8)
    canvas[:, :] = PADDING_COLOR

    pixel_x = np.arange(output_width, dtype=np.float64)
    pixel_y = np.arange(output_height, dtype=np.float64)
    in_x = (pixel_x >= transform.viewport.left_px - _EPSILON) & (pixel_x <= transform.viewport.right_px + _EPSILON)
    in_y = (pixel_y >= transform.viewport.top_px - _EPSILON) & (pixel_y <= transform.viewport.bottom_px + _EPSILON)
    in_map = in_y[:, None] & in_x[None, :]

    world_x = (pixel_x - transform.viewport.left_px) / transform.pixels_per_hu - field.world_width_hu / 2.0
    world_y = field.world_height_hu / 2.0 - (pixel_y - transform.viewport.top_px) / transform.pixels_per_hu
    grid_x = np.clip(
        (world_x + field.world_width_hu / 2.0) / field.world_width_hu * (field.grid_width - 1),
        0.0,
        field.grid_width - 1.0,
    )
    grid_y = np.clip(
        (world_y + field.world_height_hu / 2.0) / field.world_height_hu * (field.grid_height - 1),
        0.0,
        field.grid_height - 1.0,
    )
    x0 = np.minimum(np.floor(grid_x).astype(np.intp), field.grid_width - 2)
    y0 = np.minimum(np.floor(grid_y).astype(np.intp), field.grid_height - 2)
    tx = grid_x - x0
    ty = grid_y - y0
    values = field.values
    top = values[y0[:, None], x0[None, :]] * (1.0 - tx[None, :]) + values[y0[:, None], x0[None, :] + 1] * tx[None, :]
    bottom = values[y0[:, None] + 1, x0[None, :]] * (1.0 - tx[None, :]) + values[y0[:, None] + 1, x0[None, :] + 1] * tx[None, :]
    sampled = top * (1.0 - ty[:, None]) + bottom * ty[:, None]

    minimum = float(np.min(field.values))
    maximum = float(np.max(field.values))
    flat = math.isclose(minimum, maximum, rel_tol=0.0, abs_tol=0.0)
    if flat:
        intensity = np.full(sampled.shape, 128, dtype=np.uint8)
    else:
        normalized = np.clip((sampled - minimum) / (maximum - minimum), 0.0, 1.0)
        intensity = np.rint(normalized * 255.0).astype(np.uint8)
    terrain_rgb = np.repeat(intensity[:, :, None], 3, axis=2)
    canvas[in_map] = terrain_rgb[in_map]
    return canvas, minimum, maximum, flat


def _pixel_tuple(transform: MinimapTransform, point: Point2D) -> tuple[float, float]:
    pixel = transform.world_to_pixel(point.x, point.y)
    return pixel.x, pixel.y


def _route_width_px(route: Route, transform: MinimapTransform) -> int:
    """Convert the stored total World-HU width to a visible raster width."""

    return max(MIN_ROUTE_WIDTH_PX, int(round(route.width_hu * transform.pixels_per_hu)))


def _draw_routes(draw: ImageDraw.ImageDraw, state: ProjectState, transform: MinimapTransform) -> tuple[str, ...]:
    ordered = tuple(sorted(state.routes, key=lambda route: route.route_id))
    for route in ordered:
        color = MAIN_ROUTE_COLOR if route.route_type is RouteType.MAIN else SIDE_ROUTE_COLOR
        draw.line(
            [_pixel_tuple(transform, point) for point in route.points],
            fill=color,
            width=_route_width_px(route, transform),
            joint="curve",
        )
    return tuple(route.route_id for route in ordered)


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    transform: MinimapTransform,
    point: Point2D,
    color: tuple[int, int, int],
) -> None:
    x_px, y_px = _pixel_tuple(transform, point)
    draw.ellipse(
        (
            x_px - MARKER_RADIUS_PX,
            y_px - MARKER_RADIUS_PX,
            x_px + MARKER_RADIUS_PX,
            y_px + MARKER_RADIUS_PX,
        ),
        fill=color,
    )


def _draw_junctions(draw: ImageDraw.ImageDraw, state: ProjectState, transform: MinimapTransform) -> None:
    for junction in sorted(state.junctions, key=lambda item: item.junction_id):
        _draw_marker(draw, transform, Point2D(junction.x, junction.y), JUNCTION_COLOR)


def _draw_resources(draw: ImageDraw.ImageDraw, state: ProjectState, transform: MinimapTransform) -> None:
    for resource in sorted(state.resources, key=lambda item: item.resource_id):
        _draw_marker(draw, transform, Point2D(resource.x, resource.y), RESOURCE_COLOR)


def _draw_bases(draw: ImageDraw.ImageDraw, state: ProjectState, transform: MinimapTransform) -> None:
    bases = tuple(base for base in (state.be_base, state.nf_base) if base is not None)
    for base in sorted(bases, key=lambda item: item.faction.value):
        color = BE_BASE_COLOR if base.faction is Faction.BE else NF_BASE_COLOR
        _draw_marker(draw, transform, Point2D(base.x, base.y), color)


def render_minimap(
    state: ProjectState,
    terrain_result: TerrainResult | HeightField,
    settings: MinimapSettings | None = None,
) -> MinimapResult:
    """Render one deterministic RGB minimap from the V2 world-space truth."""

    resolved_settings = settings if settings is not None else MinimapSettings()
    if not isinstance(resolved_settings, MinimapSettings):
        raise MinimapRenderError("invalid_settings", "expected MinimapSettings", "settings")
    field = _resolve_heightfield(state, terrain_result)
    transform = MinimapTransform.for_map(state.map_width_hu, state.map_height_hu, resolved_settings)
    terrain_image, minimum, maximum, flat = _bilinear_terrain_image(field, transform)
    image = Image.fromarray(terrain_image, mode="RGB")
    draw = ImageDraw.Draw(image)
    route_order = _draw_routes(draw, state, transform)
    _draw_junctions(draw, state, transform)
    _draw_resources(draw, state, transform)
    _draw_bases(draw, state, transform)
    return MinimapResult(
        image=np.asarray(image),
        transform=transform,
        metadata=MinimapMetadata(
            terrain_min_height_hu=minimum,
            terrain_max_height_hu=maximum,
            terrain_is_flat=flat,
            layer_order=LAYER_ORDER,
            route_render_order=route_order,
        ),
    )


class MinimapRenderer:
    """Reusable facade that keeps future preview and PNG output on one path."""

    def __init__(self, settings: MinimapSettings | None = None):
        if settings is not None and not isinstance(settings, MinimapSettings):
            raise MinimapRenderError("invalid_settings", "expected MinimapSettings", "settings")
        self._settings = settings

    def render(
        self,
        state: ProjectState,
        terrain_result: TerrainResult | HeightField,
        settings: MinimapSettings | None = None,
    ) -> MinimapResult:
        if settings is not None and self._settings is not None:
            raise MinimapRenderError("conflicting_settings", "settings were supplied twice", "settings")
        return render_minimap(state, terrain_result, settings if settings is not None else self._settings)


__all__ = [
    "BE_BASE_COLOR",
    "JUNCTION_COLOR",
    "LAYER_ORDER",
    "MAIN_ROUTE_COLOR",
    "MIN_ROUTE_WIDTH_PX",
    "NF_BASE_COLOR",
    "PADDING_COLOR",
    "RESOURCE_COLOR",
    "SIDE_ROUTE_COLOR",
    "MinimapRenderer",
    "render_minimap",
]
