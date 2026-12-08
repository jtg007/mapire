"""Qt-free helpers for the walkability preview (D-103).

Everything here is pure numpy/core: overlay pixels, the click-to-override
rule, the preview's fit/hit-test geometry and the analysis summary line.  The
widgets in ``terrain_panel`` only draw these results and forward clicks.
"""

from __future__ import annotations

import math

import numpy as np

from core import HeightField, WalkabilityResult
from .tools import EditorTool

Override = tuple[float, float, bool]

# Overlay colours (RGB) and alpha values.  Hatching is a diagonal stripe
# pattern in grid space so unwalkable zones stay distinguishable without
# relying on colour alone.
UNWALKABLE_RGB = (230, 40, 40)
WALKABLE_RGB = (40, 110, 240)
UNWALKABLE_ALPHA = 70
UNWALKABLE_HATCH_ALPHA = 170
WALKABLE_ALPHA = 72
HATCH_PERIOD = 8
HATCH_WIDTH = 2


def walkability_overlay_options(
    overlay_flag_enabled: bool,
    current_tool: EditorTool,
    walkability_brush_mode: str = "block",
    *,
    is_vmf_mode: bool = False,
    in_game_mode: bool = False,
) -> tuple[bool, bool]:
    """Return ``(show_overlay, include_auto_walkable)`` for 2D/3D viewport rendering.

    The walkability overlay activates automatically while ``EditorTool.WALKABILITY_ZONE``
    is selected on procedural terrain without mutating the persistent ``Overlays`` flag,
    so switching to any other tool immediately hides it unless the user manually enabled
    ``Overlays → Walkability Zones``.  Auto-detected walkable basins stay clear unless the
    user is specifically in ``toggle`` sub-mode.
    """

    in_zone_tool = (current_tool is EditorTool.WALKABILITY_ZONE) and not is_vmf_mode
    show_overlay = (not in_game_mode) and (bool(overlay_flag_enabled) or in_zone_tool)
    include_auto_walkable = in_zone_tool and (str(walkability_brush_mode) == "toggle")
    return show_overlay, include_auto_walkable


def walkability_overlay_rgba(
    walkability: WalkabilityResult,
    *,
    include_auto_walkable: bool = True,
) -> np.ndarray:
    """Return an ``(rows, columns, 4)`` uint8 RGBA overlay on the grid.

    Play area (label -1) is fully transparent.  Unwalkable zones get a red
    tint with diagonal hatching; walkable non-play zones get a subtle blue tint
    when ``include_auto_walkable`` is True (e.g. Toggle mode or mini preview) or
    when the zone was explicitly reopened via a user ``override``.
    """

    labels = np.asarray(walkability.zone_labels)
    rows, columns = labels.shape
    rgba = np.zeros((rows, columns, 4), dtype=np.uint8)
    inside = labels >= 0
    if not inside.any():
        return rgba
    walkable_by_zone = np.array([zone.walkable for zone in walkability.zones], dtype=bool)
    show_walkable_by_zone = np.array(
        [
            zone.walkable and (include_auto_walkable or zone.source == "override")
            for zone in walkability.zones
        ],
        dtype=bool,
    )
    zone_walkable = np.zeros((rows, columns), dtype=bool)
    zone_walkable[inside] = walkable_by_zone[labels[inside]]
    show_walkable = np.zeros((rows, columns), dtype=bool)
    show_walkable[inside] = show_walkable_by_zone[labels[inside]]

    unwalkable = inside & ~zone_walkable
    rgba[show_walkable, :3] = WALKABLE_RGB
    rgba[show_walkable, 3] = WALKABLE_ALPHA

    rgba[unwalkable, :3] = UNWALKABLE_RGB
    rgba[unwalkable, 3] = UNWALKABLE_ALPHA
    yy, xx = np.indices((rows, columns))
    hatch = unwalkable & (((xx + yy) % HATCH_PERIOD) < HATCH_WIDTH)
    rgba[hatch, 3] = UNWALKABLE_HATCH_ALPHA
    return rgba


def heightfield_walkability_rgba(
    heightfield: HeightField,
    max_slope_degrees: float = 35.0,
    *,
    include_playable_tint: bool = False,
) -> np.ndarray:
    """Display-only geometric walkability fallback (row 0 = south) when saved terrain lacks plateau labels."""

    values = np.asarray(heightfield.values, dtype=np.float64)
    rows, columns = values.shape
    dx = heightfield.world_width_hu / max(columns - 1, 1)
    dy = heightfield.world_height_hu / max(rows - 1, 1)
    gy, gx = np.gradient(values, dy, dx)
    slopes = np.degrees(np.arctan(np.hypot(gx, gy)))
    rgba = np.zeros((rows, columns, 4), dtype=np.uint8)
    blocked = slopes > float(max_slope_degrees)
    if include_playable_tint:
        rgba[~blocked] = (68, 198, 120, 48)
    rgba[blocked] = (224, 58, 64, 92)
    yy, xx = np.indices((rows, columns))
    hatch = blocked & (((xx + yy) % HATCH_PERIOD) < HATCH_WIDTH)
    rgba[hatch, 3] = UNWALKABLE_HATCH_ALPHA
    return rgba


def _vertex_of(heightfield: HeightField, x: float, y: float) -> tuple[int, int]:
    """Same vertex rule as ``core.terrain.walkability._world_to_vertex``."""

    grid_x, grid_y = heightfield.world_to_grid(x, y)
    columns = heightfield.grid_width
    rows = heightfield.grid_height
    return (
        min(max(int(round(grid_x)), 0), columns - 1),
        min(max(int(round(grid_y)), 0), rows - 1),
    )


def zone_override_after_click(
    overrides: tuple[Override, ...],
    walkability: WalkabilityResult,
    heightfield: HeightField,
    grid_x: int,
    grid_y: int,
) -> tuple[Override, ...] | None:
    """New override tuple after clicking grid vertex ``(grid_x, grid_y)``.

    Existing overrides whose point lies in the clicked zone are removed, then
    ``(click_x, click_y, not zone.walkable)`` is appended.  Returns ``None``
    when the click is on the play area (or outside the grid), which can never
    be made unwalkable.
    """

    rows, columns = walkability.zone_labels.shape
    if not (0 <= grid_x < columns and 0 <= grid_y < rows):
        return None
    zone = walkability.zone_at(grid_x, grid_y)
    if zone is None:
        return None
    zone_id = zone.zone_id
    kept: list[Override] = []
    for x, y, walkable in overrides:
        vx, vy = _vertex_of(heightfield, x, y)
        if int(walkability.zone_labels[vy, vx]) != zone_id:
            kept.append((x, y, walkable))
    click_x, click_y = heightfield.grid_to_world(grid_x, grid_y)
    kept.append((float(click_x), float(click_y), not zone.walkable))
    return tuple(kept)


def fit_rect(container_width: int, container_height: int, grid_width: int, grid_height: int) -> tuple[int, int, int, int]:
    """Aspect-fit ``grid`` into the container; returns ``(x, y, width, height)``."""

    scale = min(container_width / grid_width, container_height / grid_height)
    width = max(1, int(math.floor(grid_width * scale)))
    height = max(1, int(math.floor(grid_height * scale)))
    return (container_width - width) // 2, (container_height - height) // 2, width, height


def grid_point_at(
    container_width: int,
    container_height: int,
    grid_width: int,
    grid_height: int,
    px: float,
    py: float,
) -> tuple[int, int] | None:
    """Grid vertex under widget pixel ``(px, py)``, or ``None`` outside the fitted grid."""

    x, y, width, height = fit_rect(container_width, container_height, grid_width, grid_height)
    if not (x <= px < x + width and y <= py < y + height):
        return None
    grid_x = min(grid_width - 1, int((px - x) * grid_width / width))
    grid_y = min(grid_height - 1, int((py - y) * grid_height / height))
    return grid_x, grid_y


def walkability_summary_line(walkability: WalkabilityResult) -> str:
    """One analysis line: zone count, unwalkable split by source, raise statistics."""

    zones = walkability.zones
    unwalkable = [zone for zone in zones if not zone.walkable]
    auto = sum(1 for zone in unwalkable if zone.source == "auto")
    override = sum(1 for zone in unwalkable if zone.source == "override")
    brush = sum(1 for zone in unwalkable if zone.source == "brush")
    raised = sum(zone.raised_vertices for zone in zones)
    max_raise = max((zone.max_raise_hu for zone in zones), default=0.0)
    split = f"{auto} auto / {override} override" + (f" / {brush} painted" if brush else "")
    return (
        f"Walkability: {len(zones)} zones, {len(unwalkable)} unwalkable "
        f"({split}), raised vertices {raised}, "
        f"max raise {max_raise:.2f} HU"
    )


__all__ = [
    "fit_rect",
    "grid_point_at",
    "heightfield_walkability_rgba",
    "walkability_overlay_options",
    "walkability_overlay_rgba",
    "walkability_summary_line",
    "zone_override_after_click",
]
