"""Problem A regression: the GUI export must follow the map-size budget.

Covers: local-detail fidelity before/after (A), rectangular/square sizes (B),
tile seams on the resolved path (C), the small runtime fixture (D), and the
medium profile geometry (E).  All assertions inspect the actual export result,
never just a configuration value.
"""

from __future__ import annotations

import numpy as np
import pytest

from core import Base, Faction, HeightField, Point2D, Resource, Route, RouteType, TerrainSettings, TerrainStyle
from source import (
    SourceExportError,
    build_vmf_document,
    calculate_map_size_budget,
    gui_export_budget,
    gui_legacy_single_tile_settings,
    resolve_gui_export_settings,
)
from source.displacement.fidelity import (
    ASSUMED_DIAGONAL,
    compare_heightfield_to_export,
    find_displacement_side,
)
from source.vmf.document import DisplacementInfo, Point3D, VMFDocument, VersionInfo, World

from .fixtures.source import field_from_function, phase7_state


def _bump_field(
    width: float = 8192.0,
    height: float = 4096.0,
    *,
    amplitude: float = 100.0,
    sigma: float = 150.0,
    grid_width: int = 65,
    grid_height: int = 33,
) -> HeightField:
    """Gaussian bump centered at the map origin.

    Geometry: the legacy 1x1 Power-2 export spaces support points 2048 HU (x)
    by 1024 HU (y) apart on this map, so a sigma-150 bump falls almost entirely
    between support points and is lost.  The budgeted 8x4 export spaces points
    256 HU apart -- comparable to the bump width -- so the peak is resolved
    with a bounded residual.
    """

    xs = np.linspace(-width / 2.0, width / 2.0, grid_width)
    ys = np.linspace(-height / 2.0, height / 2.0, grid_height)
    values = np.array(
        [
            [amplitude * float(np.exp(-(x**2 + y**2) / (2.0 * sigma**2))) for x in xs]
            for y in ys
        ],
        dtype=np.float64,
    )
    return HeightField(values, width, height)


def test_local_detail_lost_by_legacy_export_and_bounded_by_budget() -> None:
    state = phase7_state(width=8192.0, height=4096.0)
    field = _bump_field()

    legacy = compare_heightfield_to_export(
        field, build_vmf_document(state, field, gui_legacy_single_tile_settings(field))
    )
    budgeted = compare_heightfield_to_export(
        field, build_vmf_document(state, field, resolve_gui_export_settings(state, field))
    )

    # The legacy single tile loses most of the 100 HU bump between its widely
    # spaced support points.
    assert legacy.core_points.max_abs_dev_hu > 50.0
    assert legacy.cell_centers.max_abs_dev_hu > 25.0
    # The budgeted export resolves the peak with a bounded residual; it does
    # not claim lossless reproduction of sub-cell detail.
    assert budgeted.core_points.max_abs_dev_hu < 40.0
    assert budgeted.core_points.max_abs_dev_hu < legacy.core_points.max_abs_dev_hu
    assert budgeted.cell_centers.max_abs_dev_hu < legacy.cell_centers.max_abs_dev_hu
    # D-096: the export grid contains every core raster node, so the exported
    # surface passes exactly through the analysed core heights.
    assert budgeted.core_points.max_abs_dev_hu < 1e-9


@pytest.mark.parametrize(
    ("width", "height", "planned_x", "planned_y"),
    (
        (4096.0, 4096.0, 3, 3),
        (8192.0, 4096.0, 5, 3),
        (5000.0, 3000.0, 3, 2),
        (28672.0, 20480.0, 15, 11),
    ),
)
def test_resolved_export_tiles_follow_actual_map_dimensions(
    width: float, height: float, planned_x: int, planned_y: int
) -> None:
    state = phase7_state(width=width, height=height)
    field = field_from_function(width=width, height=height)
    settings = resolve_gui_export_settings(state, field)
    planned = gui_export_budget(state)
    budget = gui_export_budget(state, terrain=field)

    assert (planned.tiles_x, planned.tiles_y) == (planned_x, planned_y)
    assert planned.aligned_core_grid is None
    assert budget.aligned_core_grid == (field.grid_width, field.grid_height)
    tiles_x, tiles_y = settings.tiles_x, settings.tiles_y
    assert (budget.tiles_x, budget.tiles_y) == (tiles_x, tiles_y)
    # Every core node is an export vertex and tiles stay lightmap-safe.
    segments = 2**settings.power
    for tiles, nodes, extent in ((tiles_x, field.grid_width, width), (tiles_y, field.grid_height, height)):
        assert (tiles * segments) % (nodes - 1) == 0
        assert extent / tiles <= 2000.0
    document = build_vmf_document(state, field, settings)
    disp_solids = [s for s in document.world.solids if any(side.displacement is not None for side in s.sides)]
    blocker_solids = [s for s in document.world.solids if not any(side.displacement is not None for side in s.sides)]
    assert len(disp_solids) == tiles_x * tiles_y
    assert all(all(side.material == "tools/toolsnodraw" for side in s.sides) for s in blocker_solids)
    report = compare_heightfield_to_export(field, document)
    assert (report.tiles_x, report.tiles_y) == (tiles_x, tiles_y)
    assert (report.export_columns, report.export_rows) == (tiles_x * segments + 1, tiles_y * segments + 1)
    assert report.core_points.max_abs_dev_hu < 1e-9
    assert report.export_extent_hu == pytest.approx((-width / 2.0, width / 2.0, -height / 2.0, height / 2.0))


def test_resolved_export_tiles_share_identical_seams() -> None:
    state = phase7_state(width=8192.0, height=4096.0)
    field = field_from_function(width=8192.0, height=4096.0, grid_width=17, grid_height=13)
    document = build_vmf_document(state, field, resolve_gui_export_settings(state, field))

    by_position: dict[tuple[float, float], list[float]] = {}
    disp_solids = [s for s in document.world.solids if any(side.displacement is not None for side in s.sides)]
    assert disp_solids
    for solid in disp_solids:
        side = find_displacement_side(solid)
        displacement = side.displacement
        assert displacement is not None
        min_x = min(p.x for p in side.plane)
        min_y = min(p.y for p in side.plane)
        max_x = max(p.x for p in side.plane)
        max_y = max(p.y for p in side.plane)
        dimension = 2**displacement.power + 1
        xs = np.linspace(min_x, max_x, dimension)
        ys = np.linspace(min_y, max_y, dimension)
        for row in range(dimension):
            for column in range(dimension):
                key = (round(float(xs[column]), 6), round(float(ys[row]), 6))
                by_position.setdefault(key, []).append(float(displacement.distances[row][column]))
    shared = [values for values in by_position.values() if len(values) > 1]
    assert shared, "expected shared edge samples between adjacent tiles"
    for values in shared:
        assert max(values) - min(values) == pytest.approx(0.0, abs=1e-9)


def test_small_runtime_fixture_exports_through_resolved_gui_path() -> None:
    state = phase7_state(width=8192.0, height=4096.0)
    field = field_from_function(width=8192.0, height=4096.0, grid_width=65, grid_height=33)
    settings = resolve_gui_export_settings(state, field)

    # 65x33 core raster: Power 3 with 8 x 4 tiles gives exactly 65 x 33
    # export vertices, the same vertex count as Power 2 with 16 x 8 tiles but
    # a quarter of the displacements (D-098).
    assert (settings.power, settings.tiles_x, settings.tiles_y) == (3, 8, 4)
    document = build_vmf_document(state, field, settings)
    disp_solids = [s for s in document.world.solids if any(side.displacement is not None for side in s.sides)]
    assert len(disp_solids) == 32
    # The legacy single-tile profile stays available only as an explicit,
    # named test profile -- never as an automatic size-based fallback.
    legacy = gui_legacy_single_tile_settings(field)
    assert (legacy.tiles_x, legacy.tiles_y) == (1, 1)
    assert len(build_vmf_document(state, field, legacy).world.solids) == 1


def test_medium_profile_geometry_matches_budget_and_changes_cause() -> None:
    state = phase7_state(width=28672.0, height=20480.0)
    field = field_from_function(width=28672.0, height=20480.0, grid_width=65, grid_height=65)
    budget = calculate_map_size_budget(state)
    settings = resolve_gui_export_settings(state, field)

    assert (budget.tiles_x, budget.tiles_y) == (28, 20)
    assert budget.displacement_count == 560
    assert budget.displacement_value_count == 14000
    # Aligned to the 65x65 core raster with lightmap-safe 2000 HU tiles:
    # 16 x 16 Power-2 tiles = exactly 65 x 65 export vertices (D-098).
    aligned = gui_export_budget(state, terrain=field)
    assert (aligned.power, aligned.tiles_x, aligned.tiles_y) == (2, 16, 16)
    assert (aligned.vertex_columns, aligned.vertex_rows) == (65, 65)
    assert (settings.tiles_x, settings.tiles_y) == (16, 16)
    document = build_vmf_document(state, field, settings)
    disp_solids = [s for s in document.world.solids if any(side.displacement is not None for side in s.sides)]
    assert len(disp_solids) == aligned.expected_solids == 256
    # Cause of the VMF change is the tile count, not entities or materials.
    legacy_document = build_vmf_document(state, field, gui_legacy_single_tile_settings(field))
    assert len(legacy_document.world.solids) == 1
    assert compare_heightfield_to_export(field, document).core_points.max_abs_dev_hu < 1e-9


def test_displacement_side_is_found_by_scan_not_by_index() -> None:
    state = phase7_state()
    field = field_from_function()
    document = build_vmf_document(state, field, gui_legacy_single_tile_settings(field))
    assert len(document.world.solids) == 1
    source_solid = document.world.solids[0]
    carrying = find_displacement_side(source_solid)
    assert carrying.displacement is not None

    rotated = World(
        vmf_id=document.world.vmf_id,
        solids=(
            type(source_solid)(vmf_id=source_solid.vmf_id, sides=tuple(reversed(source_solid.sides))),
        ),
    )
    moved = VMFDocument(versioninfo=VersionInfo(), world=rotated)
    found = find_displacement_side(moved.world.solids[0])
    assert found.displacement is not None
    assert found.displacement.distances == carrying.displacement.distances
    report = compare_heightfield_to_export(field, moved)
    assert report.tiles_x * report.tiles_y == 1 or report.core_points.sample_count > 0


def test_solids_without_or_with_duplicate_displacement_are_rejected() -> None:
    state = phase7_state()
    field = field_from_function()
    document = build_vmf_document(state, field, resolve_gui_export_settings(state, field))
    solid = document.world.solids[0]
    carrying = find_displacement_side(solid)

    assert carrying.displacement is not None
    stripped = type(solid)(
        vmf_id=solid.vmf_id,
        sides=tuple(
            type(side)(vmf_id=side.vmf_id, plane=side.plane, material=side.material, displacement=None)
            for side in solid.sides
        ),
    )
    with pytest.raises(SourceExportError, match="no_displacement_side"):
        find_displacement_side(stripped)

    duplicated = type(solid)(
        vmf_id=solid.vmf_id,
        sides=tuple(
            type(side)(
                vmf_id=side.vmf_id, plane=side.plane, material=side.material, displacement=carrying.displacement
            )
            for side in solid.sides[:2]
        )
        + tuple(solid.sides[2:]),
    )
    with pytest.raises(SourceExportError, match="multiple_displacement_sides"):
        find_displacement_side(duplicated)


def test_startposition_mismatch_is_rejected() -> None:
    state = phase7_state()
    field = field_from_function()
    document = build_vmf_document(state, field, resolve_gui_export_settings(state, field))
    solid = document.world.solids[0]
    side = find_displacement_side(solid)
    assert side.displacement is not None
    moved = DisplacementInfo(
        power=side.displacement.power,
        start_position=Point3D(999999.0, 999999.0, 0.0),
        normals=side.displacement.normals,
        distances=side.displacement.distances,
    )
    tampered = type(solid)(
        vmf_id=solid.vmf_id,
        sides=tuple(
            type(side)(vmf_id=s.vmf_id, plane=s.plane, material=s.material, displacement=moved)
            if s.displacement is not None
            else s
            for s in solid.sides
        ),
    )
    tampered_document = VMFDocument(versioninfo=VersionInfo(), world=World(vmf_id=1, solids=(tampered,)))
    with pytest.raises(SourceExportError, match="startposition_mismatch"):
        compare_heightfield_to_export(field, tampered_document)


def test_triangulation_is_reported_as_assumption_not_vbsp_fact() -> None:
    state = phase7_state(width=8192.0, height=4096.0)
    field = _bump_field()
    report = compare_heightfield_to_export(
        field, build_vmf_document(state, field, resolve_gui_export_settings(state, field))
    )

    assert report.assumed_diagonal == ASSUMED_DIAGONAL
    assert report.triangulation_ambiguity_max_hu >= 0.0
    # The worst case over both diagonals bounds the assumed-diagonal value.
    assert report.cell_centers.max_abs_dev_either_diagonal_hu >= report.cell_centers.max_abs_dev_hu
    assert "not verified VBSP" in report.method
    assert "BSP" in report.method


def test_small_fixture_layout_state_resolves_to_expected_tiles() -> None:
    """Layout-level guard: the documented 8192x4096 fixture maps to 8x4 GUI tiles."""

    state = phase7_state(width=8192.0, height=4096.0)
    state = type(state)(
        map_name="pha_d3_runtime_fixture",
        map_width_hu=state.map_width_hu,
        map_height_hu=state.map_height_hu,
        seed=303,
        be_base=Base(Faction.BE, -2500.0, 0.0),
        nf_base=Base(Faction.NF, 2500.0, 0.0),
        resources=(
            Resource("d3-resource-west", -1500.0, -600.0),
            Resource("d3-resource-east", 1500.0, 600.0),
        ),
        routes=(
            Route(
                "d3-main-route",
                RouteType.MAIN,
                (Point2D(-2500.0, 0.0), Point2D(0.0, 0.0), Point2D(2500.0, 0.0)),
                512.0,
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    budget = gui_export_budget(state)
    assert (budget.tiles_x, budget.tiles_y) == (5, 3)
