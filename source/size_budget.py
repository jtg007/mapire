"""Deterministic geometric budgets for the V2 Source export path.

This module reuses only the small, numeric part of the V1 sizing logic.  It
reports geometry counts from the V2 ProjectState; compile time, memory use,
VVIS/VRAD cost, and runtime playability are deliberately not inferred.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from core.project_state import ProjectState
from core.validation import ensure_valid

from .displacement.sampler import SUPPORTED_DISPLACEMENT_POWERS, sample_dimension_for_power
from .errors import SourceExportError


@dataclass(frozen=True)
class MapSizeBudgetProfile:
    """Named Source sampling choices used for one budget calculation."""

    name: str = "source_default"
    tile_target_width_hu: float = 1024.0
    power: int = 2
    minimum_tiles_x: int = 1
    minimum_tiles_y: int = 1
    terrain_sides_per_solid: int = 6

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SourceExportError("invalid_budget_profile", "name must be a non-empty string", "profile.name")
        if isinstance(self.tile_target_width_hu, bool):
            raise SourceExportError("invalid_tile_target", "must be finite and > 0", "profile.tile_target_width_hu")
        try:
            target = float(self.tile_target_width_hu)
        except (TypeError, ValueError) as error:
            raise SourceExportError("invalid_tile_target", "must be finite and > 0", "profile.tile_target_width_hu") from error
        if not math.isfinite(target) or target <= 0.0:
            raise SourceExportError("invalid_tile_target", "must be finite and > 0", "profile.tile_target_width_hu")
        if isinstance(self.power, bool) or not isinstance(self.power, int) or self.power not in SUPPORTED_DISPLACEMENT_POWERS:
            raise SourceExportError(
                "unsupported_displacement_power",
                f"supported powers are {SUPPORTED_DISPLACEMENT_POWERS}",
                "profile.power",
            )
        for name in ("minimum_tiles_x", "minimum_tiles_y", "terrain_sides_per_solid"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SourceExportError("invalid_budget_profile", "must be a positive integer", f"profile.{name}")


# D-098 hypothesis: SDK 2013 limits a displacement lightmap to 125 luxels
# per axis (MAX_DISP_LIGHTMAP_DIM_WITHOUT_BORDER).  At the writer's
# lightmapscale 16 a displacement tile must therefore stay <= 2000 HU.  Not
# verified for Empires; VRAD on a generated map is the check.
DISPLACEMENT_LIGHTMAP_MAX_LUXELS = 125
DEFAULT_LIGHTMAP_SCALE = 16
LIGHTMAP_SAFE_MAX_TILE_HU = float(DISPLACEMENT_LIGHTMAP_MAX_LUXELS * DEFAULT_LIGHTMAP_SCALE)

MEDIUM_CLASSIC_PROFILE = MapSizeBudgetProfile(
    name="medium_classic_power2_1024",
    tile_target_width_hu=1024.0,
    power=2,
)


@dataclass(frozen=True)
class MapSizeBudget:
    """Computed geometry counts for one immutable ProjectState/profile pair."""

    profile_name: str
    map_width_hu: float
    map_height_hu: float
    tile_target_width_hu: float
    tile_width_hu: float
    tile_height_hu: float
    power: int
    sample_dimension: int
    tiles_x: int
    tiles_y: int
    vertex_columns: int
    vertex_rows: int
    shared_vertex_count: int
    vertices_per_displacement: int
    displacement_count: int
    displacement_value_count: int
    terrain_solid_count: int
    terrain_side_count: int
    # Core raster (columns, rows) the tile counts were aligned to, or None.
    # When set, every core raster node is also an export vertex (D-096).
    aligned_core_grid: tuple[int, int] | None = None
    # Optional custom BSP pakfile byte budget (e.g. Cycles alpine_moon_env + .mprefab pack).
    custom_pack_bytes: int = 0
    custom_pack_file_count: int = 0
    custom_pack_id: str | None = None

    @property
    def expected_solids(self) -> int:
        """Compatibility wording for callers reporting the terrain budget."""

        return self.terrain_solid_count

    @property
    def total_vertex_count(self) -> int:
        """Number of unique samples after adjacent tile edges are shared."""

        return self.shared_vertex_count


def _dimension(value: object, path: str) -> float:
    if isinstance(value, bool):
        raise SourceExportError("invalid_map_dimension", "must be finite and > 0", path)
    try:
        converted = float(value)
    except (TypeError, ValueError) as error:
        raise SourceExportError("invalid_map_dimension", "must be finite and > 0", path) from error
    if not math.isfinite(converted) or converted <= 0.0:
        raise SourceExportError("invalid_map_dimension", "must be finite and > 0", path)
    return converted


def _aligned_tile_count(minimum_tiles: int, core_nodes: int, segments_per_tile: int) -> int:
    """Smallest tile count >= ``minimum_tiles`` whose export grid contains the core grid.

    Export vertex ``i`` lies at ``i / (tiles * segments)`` of the map extent
    and core node ``j`` at ``j / (core_nodes - 1)``.  Every core node is an
    export vertex exactly when ``tiles * segments`` is a multiple of
    ``core_nodes - 1``.
    """

    intervals = core_nodes - 1
    step = intervals // math.gcd(intervals, segments_per_tile)
    return max(step, math.ceil(minimum_tiles / step) * step)


def calculate_map_size_budget(
    project_state: ProjectState,
    profile: MapSizeBudgetProfile = MapSizeBudgetProfile(),
    *,
    core_grid: tuple[int, int] | None = None,
) -> MapSizeBudget:
    """Calculate geometry counts without changing state or making performance claims.

    Ceiling division ensures a non-divisible map is fully covered.  The actual
    tile dimensions are returned so callers do not confuse a target width with
    a measured tile width.

    ``core_grid`` (core raster columns, rows) additionally rounds each tile
    count up to the next value whose export vertex grid contains every core
    raster node, so the exported surface passes exactly through the analysed
    core heights.  The profile target width then acts as a maximum.
    """

    if not isinstance(project_state, ProjectState):
        raise SourceExportError("invalid_project_state", "expected a ProjectState", "project_state")
    ensure_valid(project_state)
    width = _dimension(project_state.map_width_hu, "project_state.map_width_hu")
    height = _dimension(project_state.map_height_hu, "project_state.map_height_hu")
    target = float(profile.tile_target_width_hu)
    tiles_x = max(profile.minimum_tiles_x, math.ceil(width / target))
    tiles_y = max(profile.minimum_tiles_y, math.ceil(height / target))
    sample_dimension = sample_dimension_for_power(profile.power)
    segments_per_tile = sample_dimension - 1
    if core_grid is not None:
        if (
            len(core_grid) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 2 for value in core_grid)
        ):
            raise SourceExportError("invalid_core_grid", "must be two integers >= 2", "core_grid")
        tiles_x = _aligned_tile_count(tiles_x, core_grid[0], segments_per_tile)
        tiles_y = _aligned_tile_count(tiles_y, core_grid[1], segments_per_tile)
    vertex_columns = tiles_x * segments_per_tile + 1
    vertex_rows = tiles_y * segments_per_tile + 1
    displacement_count = tiles_x * tiles_y
    vertices_per_displacement = sample_dimension * sample_dimension
    custom_pack_bytes = 0
    custom_pack_file_count = 0
    custom_pack_id: str | None = None
    from .alpine_env_pack import estimate_alpine_custom_pack_budget

    alpine_pack = estimate_alpine_custom_pack_budget(project_state)
    if alpine_pack is not None and alpine_pack.available:
        custom_pack_bytes = int(alpine_pack.total_bytes)
        custom_pack_file_count = int(alpine_pack.file_count)
        custom_pack_id = alpine_pack.pack_id
    return MapSizeBudget(
        profile_name=profile.name,
        map_width_hu=width,
        map_height_hu=height,
        tile_target_width_hu=target,
        tile_width_hu=width / tiles_x,
        tile_height_hu=height / tiles_y,
        power=profile.power,
        sample_dimension=sample_dimension,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        vertex_columns=vertex_columns,
        vertex_rows=vertex_rows,
        shared_vertex_count=vertex_columns * vertex_rows,
        vertices_per_displacement=vertices_per_displacement,
        displacement_count=displacement_count,
        displacement_value_count=displacement_count * vertices_per_displacement,
        terrain_solid_count=displacement_count,
        terrain_side_count=displacement_count * profile.terrain_sides_per_solid,
        aligned_core_grid=tuple(core_grid) if core_grid is not None else None,
        custom_pack_bytes=custom_pack_bytes,
        custom_pack_file_count=custom_pack_file_count,
        custom_pack_id=custom_pack_id,
    )


def generated_displacement_budget() -> int:
    """Displacements the generator may use; the rest is reserved for mappers."""

    from .bsp_budget import DEFAULT_MAP_LIMIT_PROFILE

    profile = DEFAULT_MAP_LIMIT_PROFILE
    return int(profile.limits["dispinfo"] * profile.generated_share_max)


def calculate_aligned_map_size_budget(
    project_state: ProjectState,
    profile: MapSizeBudgetProfile,
    core_grid: tuple[int, int],
    powers: tuple[int, ...] = (2, 3, 4),
    *,
    max_displacements: int | None = None,
) -> MapSizeBudget:
    """Choose the core-grid-aligned power/tile layout for one map (D-098).

    Every candidate power is aligned with :func:`calculate_map_size_budget`.
    Among candidates within ``max_displacements`` (default: the generator's
    share of the dispinfo limit) the fewest exported vertices win -- vertices
    beyond the core raster add triangles but no terrain information -- and
    ties go to fewer displacements.  If no candidate fits, the one with the
    fewest displacements is returned and the caller must report it.
    """

    if not powers:
        raise SourceExportError("invalid_power_candidates", "at least one power is required", "powers")
    limit = generated_displacement_budget() if max_displacements is None else int(max_displacements)
    candidates = [
        calculate_map_size_budget(project_state, replace(profile, power=power), core_grid=core_grid)
        for power in sorted(set(powers))
    ]
    fitting = [budget for budget in candidates if budget.displacement_count <= limit]
    if fitting:
        return min(fitting, key=lambda b: (b.shared_vertex_count, b.displacement_count, b.power))
    return min(candidates, key=lambda b: (b.displacement_count, b.shared_vertex_count, b.power))


__all__ = [
    "calculate_aligned_map_size_budget",
    "generated_displacement_budget",
    "LIGHTMAP_SAFE_MAX_TILE_HU",
    "MEDIUM_CLASSIC_PROFILE",
    "MapSizeBudget",
    "MapSizeBudgetProfile",
    "calculate_map_size_budget",
]
