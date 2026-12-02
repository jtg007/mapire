"""GFID-001: road fidelity between the shaped HeightField and the VMF export.

Test landscape (deterministic, synthetic):
- map 2048 x 2048 HU, core grid 65 x 65 (32 HU spacing both axes),
- base relief ``h(x, y) = 0.25 * y + 60 * sin(x / 300)`` (relief ~632 HU,
  max road-shaping delta ~35.3 HU),
- straight route (-700, 0) -> (700, 0), width 256 HU (``Route.width_hu``),
- ``RoadProfile(shoulder_width_hu=128, profile_sigma_hu=64)``,
- mask support: 387 core cells + 258 shoulder cells (straight route).

Export configurations (same core/road parameters, only tiling differs):
- coarse: budget profile (tile target 1024 HU, power 2) -> 2 x 2 tiles,
  256 HU export spacing,
- fine: budget profile (tile target 512 HU, power 2) -> 4 x 4 tiles,
  128 HU export spacing.

Method: the shaped HeightField (after ``apply_road``) is the reference.
``source.displacement.fidelity.compare_points_to_export`` measures explicit
world points against the reconstructed VMF surface (assumed diagonal
``sw_ne``, documented in the fidelity module — not a VBSP collision
proof).  Points are classified by ``road_mask`` semantics using the same
world coordinates: core nodes by their exact mask cell, export support
points and cell centers by the nearest core cell (documented proxy).
Deviations are therefore shaping-preserving export losses, never the
intended shaping itself.

The raw-``HeightField`` export path is the explicit caller-owned input of
``build_vmf_document``; using it does not exercise the full ProjectState
commit workflow.  One test additionally commits the shaped field through
``ReplaceTerrain`` and exports the committed snapshot.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    HeightField,
    ProjectState,
    ReplaceTerrain,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
)
from core.layout import Point2D, Route, RouteType
from core.terrain.road import RoadProfile, apply_road, longitudinal_profile, road_mask
from source import SourceExportError, SourceExportSettings, build_vmf_document, export_vmf_text, write_vmf_file
from source.displacement import compare_points_to_export, sample_heightfield
from source.displacement.fidelity import PointDeviation
from source.size_budget import MapSizeBudgetProfile, calculate_map_size_budget

MAP_WIDTH_HU = 2048.0
MAP_HEIGHT_HU = 2048.0
CORE_GRID = 65
ROAD_WIDTH_HU = 256.0
SHOULDER_HU = 128.0
PROFILE_SIGMA_HU = 64.0
# Flat-width threshold: 4 HU is ~11 % of the max shaping delta (35.3 HU)
# and equals ~16 HU of lateral travel on the 0.25 background slope.
FLAT_EPS_HU = 4.0
SECTIONS_X0 = (-400.0, 0.0, 400.0)


def _base_values(grid: int) -> np.ndarray:
    xs = np.linspace(-MAP_WIDTH_HU / 2.0, MAP_WIDTH_HU / 2.0, grid)
    ys = np.linspace(-MAP_HEIGHT_HU / 2.0, MAP_HEIGHT_HU / 2.0, grid)
    return np.array(
        [[0.25 * y + 60.0 * math.sin(x / 300.0) for x in xs] for y in ys],
        dtype=np.float64,
    )


def _base_field(grid: int = CORE_GRID) -> HeightField:
    return HeightField(_base_values(grid), MAP_WIDTH_HU, MAP_HEIGHT_HU)


def _straight_route() -> Route:
    return Route(
        route_id="gfid001_straight",
        route_type=RouteType.MAIN,
        points=(Point2D(-700.0, 0.0), Point2D(700.0, 0.0)),
        width_hu=ROAD_WIDTH_HU,
    )


def _kinked_route() -> Route:
    return Route(
        route_id="gfid001_kinked",
        route_type=RouteType.MAIN,
        points=(Point2D(-700.0, -200.0), Point2D(0.0, 0.0), Point2D(700.0, -200.0)),
        width_hu=ROAD_WIDTH_HU,
    )


def _profile() -> RoadProfile:
    return RoadProfile(shoulder_width_hu=SHOULDER_HU, profile_sigma_hu=PROFILE_SIGMA_HU)


def _state() -> ProjectState:
    return ProjectState(
        map_name="gfid001_road",
        map_width_hu=MAP_WIDTH_HU,
        map_height_hu=MAP_HEIGHT_HU,
        seed=11,
        be_base=Base(Faction.BE, -MAP_WIDTH_HU / 4.0, -MAP_HEIGHT_HU / 4.0),
        nf_base=Base(Faction.NF, MAP_WIDTH_HU / 4.0, MAP_HEIGHT_HU / 4.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )


def _budgeted_settings(state: ProjectState, field: HeightField, profile: MapSizeBudgetProfile) -> SourceExportSettings:
    budget = calculate_map_size_budget(state, profile)
    relief = float(field.values.max() - field.values.min())
    return SourceExportSettings(
        power=budget.power,
        tiles_x=budget.tiles_x,
        tiles_y=budget.tiles_y,
        base_brush_depth_hu=max(1.0, relief + 1.0),
        material="dev/dev_measuregeneric01",
    )


COARSE_PROFILE = MapSizeBudgetProfile(name="gfid001_coarse", tile_target_width_hu=1024.0, power=2)
FINE_PROFILE = MapSizeBudgetProfile(name="gfid001_fine", tile_target_width_hu=512.0, power=2)


def _shaped_straight() -> tuple[HeightField, Route, np.ndarray]:
    field = _base_field()
    route = _straight_route()
    shaped = apply_road(field, route, _profile())
    return shaped, route, road_mask(shaped, route, _profile())


def _measurement_points(
    field: HeightField, mask: np.ndarray, *, tiles_x: int, tiles_y: int, power: int
) -> tuple[tuple[tuple[float, float], str], ...]:
    """Collect core nodes, export support points and export cell centers.

    The region tag is the ``road_mask`` classification at the same world
    coordinates: exact mask cell for core nodes, nearest core cell for
    off-grid export points.
    """

    rows, columns = mask.shape

    def classify(x: float, y: float, cell: tuple[int, int] | None) -> str:
        if cell is None:
            grid_x, grid_y = field.world_to_grid(x, y)
            row = int(round(min(max(grid_y, 0.0), rows - 1)))
            column = int(round(min(max(grid_x, 0.0), columns - 1)))
        else:
            row, column = cell
        value = float(mask[row, column])
        if value == 1.0:
            return "core"
        if value > 0.0:
            return "shoulder"
        return "outside"

    tagged: list[tuple[tuple[float, float], str]] = []
    for row in range(rows):
        for column in range(columns):
            x, y = field.grid_to_world(float(column), float(row))
            tagged.append(((x, y), classify(x, y, (row, column))))
    for tile in sample_heightfield(field, tiles_x=tiles_x, tiles_y=tiles_y, power=power):
        dimension = tile.sample_dimension
        for row in range(dimension):
            for column in range(dimension):
                x, y = tile.world_coordinate(row, column)
                tagged.append(((x, y), classify(x, y, None)))
        for row in range(dimension - 1):
            for column in range(dimension - 1):
                x0, y0 = tile.world_coordinate(row, column)
                x1, y1 = tile.world_coordinate(row + 1, column + 1)
                tagged.append((((x0 + x1) / 2.0, (y0 + y1) / 2.0), classify((x0 + x1) / 2.0, (y0 + y1) / 2.0, None)))
    return tuple(tagged)


def _region_stats(
    deviations: tuple[PointDeviation, ...], tags: tuple[str, ...]
) -> dict[str, tuple[int, float, float, tuple[float, float]]]:
    """Return per-region ``(count, max, mean, worst_position)``."""

    grouped: dict[str, list[PointDeviation]] = {"core": [], "shoulder": [], "outside": []}
    for deviation, tag in zip(deviations, tags, strict=True):
        grouped[tag].append(deviation)
    summary: dict[str, tuple[int, float, float, tuple[float, float]]] = {}
    for region, items in grouped.items():
        assert items, f"region {region} must contain evaluation points"
        worst = max(items, key=lambda item: item.abs_dev_hu)
        summary[region] = (
            len(items),
            worst.abs_dev_hu,
            float(sum(item.abs_dev_hu for item in items) / len(items)),
            (worst.x_hu, worst.y_hu),
        )
    return summary


def _measure(field: HeightField, mask: np.ndarray, profile: MapSizeBudgetProfile) -> tuple[dict, object]:
    state = _state()
    settings = _budgeted_settings(state, field, profile)
    document = build_vmf_document(state, field, settings)
    tagged = _measurement_points(field, mask, tiles_x=settings.tiles_x, tiles_y=settings.tiles_y, power=settings.power)
    points = tuple(point for point, _ in tagged)
    tags = tuple(tag for _, tag in tagged)
    deviations = compare_points_to_export(field, document, points)
    return _region_stats(deviations, tags), document


def test_gfid001_road_heightfield_exports_through_existing_pipeline() -> None:
    shaped, route, _ = _shaped_straight()
    assert float(np.abs(shaped.values - _base_field().values).max()) > 30.0
    state = _state()
    coarse_settings = _budgeted_settings(state, shaped, COARSE_PROFILE)
    fine_settings = _budgeted_settings(state, shaped, FINE_PROFILE)
    assert (coarse_settings.tiles_x, coarse_settings.tiles_y, coarse_settings.power) == (2, 2, 2)
    assert (fine_settings.tiles_x, fine_settings.tiles_y, fine_settings.power) == (4, 4, 2)

    coarse_document = build_vmf_document(state, shaped, coarse_settings)
    fine_document = build_vmf_document(state, shaped, fine_settings)
    assert len(coarse_document.world.solids) == 4
    assert len(fine_document.world.solids) == 16
    # Deterministic translation: identical inputs yield identical VMF text.
    assert export_vmf_text(state, shaped, fine_settings) == export_vmf_text(state, shaped, fine_settings)

    # Committed-snapshot path: the shaped field travels through ReplaceTerrain
    # (D-077 freshness respected) and exports the identical geometry.
    terrain = TerrainResult(
        heightfield=shaped,
        style=state.terrain_settings.style,
        metadata=TerrainMetadata(min_height_hu=float(shaped.values.min()), max_height_hu=float(shaped.values.max())),
    )
    committed = ReplaceTerrain(terrain).apply(state)
    assert export_vmf_text(committed, terrain, fine_settings) == export_vmf_text(state, shaped, fine_settings)


def test_gfid001_region_fidelity_coarse_vs_fine() -> None:
    shaped, _, mask = _shaped_straight()
    coarse, _ = _measure(shaped, mask, COARSE_PROFILE)
    fine, _ = _measure(shaped, mask, FINE_PROFILE)
    # The measurement discriminates the deliberately coarse export.
    assert coarse["core"][1] > fine["core"][1]
    assert coarse["shoulder"][1] > fine["shoulder"][1]
    # Outside deviations stay below the shaped-region deviations: a good
    # global mean must not hide a bad road region.
    for stats in (coarse, fine):
        assert stats["outside"][2] < stats["core"][2]
        assert stats["outside"][2] < stats["shoulder"][2]
    # Deterministic measurement: a second run yields identical statistics.
    repeat, _ = _measure(shaped, mask, FINE_PROFILE)
    assert repeat == fine


def test_gfid001_flat_width_preserved_by_fine_export() -> None:
    """Cross-section flat width: surface within FLAT_EPS_HU of road height.

    The road height per section comes from the smoothed longitudinal
    profile, not from mask parameters.  Tolerance (half a fine export
    cell, 64 HU) is grounded in export resolution; the coarse collapse
    assertion must hold with a wide margin.
    """

    shaped, route, _ = _shaped_straight()
    stations, heights = longitudinal_profile(_base_field(), route, _profile())

    def flat_width(sampler, x0: float) -> float:
        road_height = float(np.interp(x0 + 700.0, stations, heights))
        inside = [
            y
            for y in np.linspace(-512.0, 512.0, 1025)
            if abs(float(sampler(x0, float(y))) - road_height) < FLAT_EPS_HU
        ]
        assert inside
        return float(max(inside) - min(inside))

    state = _state()
    coarse_document = build_vmf_document(state, shaped, _budgeted_settings(state, shaped, COARSE_PROFILE))
    fine_document = build_vmf_document(state, shaped, _budgeted_settings(state, shaped, FINE_PROFILE))
    from source.displacement.fidelity import ASSUMED_DIAGONAL, _export_height, _solid_grids

    coarse_grids = _solid_grids(coarse_document)
    fine_grids = _solid_grids(fine_document)
    for x0 in SECTIONS_X0:
        field_width = flat_width(shaped.sample_world, x0)
        fine_width = flat_width(
            lambda x, y: _export_height(fine_grids, x, y, diagonal=ASSUMED_DIAGONAL), x0
        )
        coarse_width = flat_width(
            lambda x, y: _export_height(coarse_grids, x, y, diagonal=ASSUMED_DIAGONAL), x0
        )
        assert abs(fine_width - field_width) <= 64.0
        assert coarse_width < 0.5 * field_width


def test_gfid001_kinked_route_region_fidelity() -> None:
    field = _base_field()
    route = _kinked_route()
    shaped = apply_road(field, route, _profile())
    mask = road_mask(shaped, route, _profile())
    coarse, _ = _measure(shaped, mask, COARSE_PROFILE)
    fine, _ = _measure(shaped, mask, FINE_PROFILE)
    assert coarse["core"][1] > fine["core"][1]
    assert coarse["shoulder"][1] > fine["shoulder"][1]
    for stats in (coarse, fine):
        assert stats["outside"][2] < stats["shoulder"][2]
    repeat, _ = _measure(shaped, mask, FINE_PROFILE)
    assert repeat == fine


def test_gfid001_shared_tile_edges_consistent() -> None:
    shaped, _, _ = _shaped_straight()
    state = _state()
    settings = _budgeted_settings(state, shaped, FINE_PROFILE)
    tiles = sample_heightfield(shaped, tiles_x=settings.tiles_x, tiles_y=settings.tiles_y, power=settings.power)
    by_index = {(tile.tile_x, tile.tile_y): tile for tile in tiles}
    assert len(by_index) == settings.tiles_x * settings.tiles_y
    for tile_x in range(settings.tiles_x - 1):
        for tile_y in range(settings.tiles_y):
            left = by_index[(tile_x, tile_y)]
            right = by_index[(tile_x + 1, tile_y)]
            assert np.array_equal(left.absolute_z_hu[:, -1], right.absolute_z_hu[:, 0])
    for tile_x in range(settings.tiles_x):
        for tile_y in range(settings.tiles_y - 1):
            lower = by_index[(tile_x, tile_y)]
            upper = by_index[(tile_x, tile_y + 1)]
            assert np.array_equal(lower.absolute_z_hu[-1, :], upper.absolute_z_hu[0, :])
    document = build_vmf_document(state, shaped, settings)
    shared = (float(tiles[0].max_x_hu), float(tiles[0].max_y_hu))
    deviations = compare_points_to_export(shaped, document, (shared,))
    assert math.isfinite(deviations[0].abs_dev_hu)


def test_gfid001_offset_core_grid_reports_fidelity() -> None:
    """61 x 61 core nodes fall between the fine export support points.

    Only structural properties are asserted (finite, non-empty, repeatable);
    the measured values document whether denser export sampling reproduces
    interpolated core information.
    """

    field = _base_field(grid=61)
    route = _straight_route()
    shaped = apply_road(field, route, _profile())
    mask = road_mask(shaped, route, _profile())
    stats, _ = _measure(shaped, mask, FINE_PROFILE)
    for region in ("core", "shoulder", "outside"):
        count, maximum, mean, _ = stats[region]
        assert count > 0
        assert math.isfinite(maximum) and math.isfinite(mean)
    repeat, _ = _measure(shaped, mask, FINE_PROFILE)
    assert repeat == stats


def test_gfid001_compare_points_rejects_empty_and_non_finite_input() -> None:
    shaped, _, _ = _shaped_straight()
    state = _state()
    document = build_vmf_document(state, shaped, _budgeted_settings(state, shaped, FINE_PROFILE))
    with pytest.raises(SourceExportError, match="no_evaluation_points"):
        compare_points_to_export(shaped, document, [])
    with pytest.raises(SourceExportError, match="non_finite_point"):
        compare_points_to_export(shaped, document, [(float("nan"), 0.0)])


def test_gfid001_vmf_artifacts_written(tmp_path) -> None:
    shaped, _, _ = _shaped_straight()
    state = _state()
    for profile, name, expected_solids in (
        (COARSE_PROFILE, "gfid001_road_coarse.vmf", 4),
        (FINE_PROFILE, "gfid001_road_fine.vmf", 16),
    ):
        settings = _budgeted_settings(state, shaped, profile)
        text = export_vmf_text(state, shaped, settings)
        target = write_vmf_file(build_vmf_document(state, shaped, settings), tmp_path / name)
        assert target.read_text(encoding="utf-8") == text
        assert text.count('"power" "2"') == expected_solids
        assert "dispinfo" in text
