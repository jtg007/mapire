"""Domain tests for automatic Source VIS optimization (buried nodraw blockers & func_viscluster)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from core import (
    Base,
    Faction,
    HeightField,
    ProjectState,
    ReplaceTerrain,
    Resource,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
    load_project,
)
from source import (
    EmpiresStarterProfile,
    VisOptimizationSettings,
    build_empires_starter_document,
    build_vis_optimization,
    extract_displacement_tile_grid,
    plan_vis_optimization,
)
from source.vis_optimization import VIS_BLOCKER_MATERIAL, VIS_CLUSTER_MATERIAL
from source.vmf import VMFWriter
from source.vmf.ids import DeterministicIdAllocator
from source.vmf_import import parse_vmf_text
from source.world_hull import SOURCE_MAX_COORD_HU


def _canyon_state() -> tuple[ProjectState, TerrainResult]:
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state)
    return ReplaceTerrain(terrain).apply(state), terrain


def _flat_state(size_hu: float = 8192.0) -> tuple[ProjectState, TerrainResult]:
    state = ProjectState(
        map_name="flat_vis_test",
        map_width_hu=size_hu,
        map_height_hu=size_hu,
        seed=42,
        be_base=Base(Faction.BE, -size_hu * 0.3, 0.0),
        nf_base=Base(Faction.NF, size_hu * 0.3, 0.0),
        resources=(Resource("res-mid", 0.0, 0.0),),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    heights = np.zeros((17, 17), dtype=np.float64)
    field = HeightField(heights, size_hu, size_hu)
    terrain = TerrainResult(field, TerrainStyle.FLAT, TerrainMetadata(0.0, 0.0))
    return ReplaceTerrain(terrain).apply(state), terrain


def test_vis_001_canyon_generates_buried_blockers_and_safe_visclusters() -> None:
    state, terrain = _canyon_state()
    result = build_empires_starter_document(state, terrain, EmpiresStarterProfile())
    assert result.success and result.document is not None
    plan = result.vis_optimization_plan
    assert plan is not None
    assert len(plan.blockers) > 0, "canyon ridges must produce buried toolsnodraw VIS blockers"
    assert len(plan.visclusters) > 0, "open canyon valley must produce func_viscluster volumes"
    assert plan.min_blocker_clearance_hu is not None
    assert plan.min_blocker_clearance_hu >= 128.0 - 1e-6

    doc = result.document
    grid = extract_displacement_tile_grid(doc.world.solids)
    assert grid is not None

    # Every buried blocker must sit strictly below every covered tile's minimum displacement vertex
    # and stay strictly inside Source's ±16352 HU safe bounds.
    covered_blocker_tiles: set[tuple[int, int]] = set()
    for spec in plan.blockers:
        south, north, west, east = spec.rectangle
        tile_min = float(grid.tile_min_z[south:north, west:east].min())
        assert spec.max_z_hu <= tile_min - 128.0 + 1e-6
        assert spec.max_z_hu > spec.min_z_hu
        assert -SOURCE_MAX_COORD_HU <= spec.min_x_hu < spec.max_x_hu <= SOURCE_MAX_COORD_HU
        assert -SOURCE_MAX_COORD_HU <= spec.min_y_hu < spec.max_y_hu <= SOURCE_MAX_COORD_HU
        for r in range(south, north):
            for c in range(west, east):
                assert (r, c) not in covered_blocker_tiles, "blocker rectangles must not overlap"
                covered_blocker_tiles.add((r, c))

    # Every func_viscluster must sit strictly above its underlying terrain and never touch a blocker tile.
    for spec in plan.visclusters:
        south, north, west, east = spec.rectangle
        tile_max = float(grid.tile_max_z[south:north, west:east].max())
        assert spec.min_z_hu >= tile_max + 128.0 - 1e-6
        assert spec.max_z_hu - spec.min_z_hu >= 256.0
        for r in range(south, north):
            for c in range(west, east):
                assert (r, c) not in covered_blocker_tiles, "viscluster must never overlap a blocker tile"

    vis_entities = [e for e in doc.entities if e.classname == "func_viscluster"]
    assert len(vis_entities) == len(plan.visclusters)
    for ent in vis_entities:
        assert len(ent.solids) == 1
        assert all(side.material == VIS_CLUSTER_MATERIAL for side in ent.solids[0].sides)

    vis_group_id = next(g.id for g in doc.visgroups if g.name == "VIS-Optimization")
    blocker_solids = [s for s in doc.world.solids if s.visgroup_id == vis_group_id]
    assert len(blocker_solids) == len(plan.blockers)
    for solid in blocker_solids:
        assert all(side.material == VIS_BLOCKER_MATERIAL for side in solid.sides)


def test_vis_002_deterministic_and_vmf_roundtrip_parses_brush_entities() -> None:
    state, terrain = _canyon_state()
    first = build_empires_starter_document(state, terrain, EmpiresStarterProfile())
    second = build_empires_starter_document(state, terrain, EmpiresStarterProfile())
    assert first.success and second.success
    text_a = VMFWriter().to_text(first.require_document())
    text_b = VMFWriter().to_text(second.require_document())
    assert text_a == text_b

    parsed = parse_vmf_text(text_a)
    parsed_visclusters = [
        block
        for block in parsed.blocks
        if block.name == "entity"
        and any(prop.key == "classname" and prop.value == "func_viscluster" for prop in block.properties)
    ]
    assert len(parsed_visclusters) == len(first.vis_optimization_plan.visclusters)
    assert all(sum(1 for child in block.blocks if child.name == "solid") == 1 for block in parsed_visclusters)


def test_vis_003_flat_terrain_skips_blockers_and_can_disable_vis_optimization() -> None:
    state, terrain = _flat_state(size_hu=8192.0)
    enabled = build_empires_starter_document(state, terrain, EmpiresStarterProfile(enable_vis_optimization=True))
    assert enabled.success and enabled.vis_optimization_plan is not None
    assert len(enabled.vis_optimization_plan.blockers) == 0
    assert len(enabled.vis_optimization_plan.visclusters) > 0

    disabled = build_empires_starter_document(state, terrain, EmpiresStarterProfile(enable_vis_optimization=False))
    assert disabled.success
    assert disabled.vis_optimization_plan is None
    assert not any(e.classname == "func_viscluster" for e in disabled.require_document().entities)


def test_vis_004_interior_only_and_water_and_structure_clearance_guards() -> None:
    state, terrain = _canyon_state()
    doc = build_empires_starter_document(
        state, terrain, EmpiresStarterProfile(enable_vis_optimization=False)
    ).require_document()
    terrain_solids = tuple(s for s in doc.world.solids if any(side.displacement is not None for side in s.sides))

    interior_plan = plan_vis_optimization(
        terrain_solids,
        terrain.heightfield,
        settings=VisOptimizationSettings(blocker_interior_only=True),
        water_level_hu=400.0,
        structure_max_z_hu=900.0,
    )
    grid = extract_displacement_tile_grid(terrain_solids)
    assert grid is not None
    for spec in interior_plan.blockers:
        south, north, west, east = spec.rectangle
        assert south > 0 and west > 0 and north < grid.rows and east < grid.cols
        assert float(grid.tile_min_z[south:north, west:east].min()) >= 400.0 + 64.0 - 1e-6
    for spec in interior_plan.visclusters:
        assert spec.min_z_hu >= 900.0 + 128.0 - 1e-6

    built = build_vis_optimization(
        terrain_solids,
        terrain.heightfield,
        ids=DeterministicIdAllocator(first_id=50000),
        settings=VisOptimizationSettings(blocker_interior_only=True),
        structure_max_z_hu=900.0,
    )
    assert built.blocker_count == len(built.plan.blockers)
    assert built.viscluster_count == len(built.plan.visclusters)


def test_vis_005_water_cell_blocker_clamp_and_local_structure_viscluster_clearance() -> None:
    import math

    state, terrain = _canyon_state()
    doc = build_empires_starter_document(
        state, terrain, EmpiresStarterProfile(enable_vis_optimization=False)
    ).require_document()
    terrain_solids = tuple(s for s in doc.world.solids if any(side.displacement is not None for side in s.sides))

    # 1) Buried nodraw vis-blocker overlapping a CONTENTS_WATER 4096x4096 cell stays strictly above water_level_hu + 16
    water_z = 260.0
    plan_w = plan_vis_optimization(
        terrain_solids,
        terrain.heightfield,
        water_level_hu=water_z,
    )
    hf = terrain.heightfield
    for b in plan_w.blockers:
        # Check if any 4096x4096 water cell overlapping this blocker actually has terrain below water_z
        cx0 = math.floor(b.min_x_hu / 4096.0) * 4096.0
        cx1 = math.ceil(b.max_x_hu / 4096.0) * 4096.0
        cy0 = math.floor(b.min_y_hu / 4096.0) * 4096.0
        cy1 = math.ceil(b.max_y_hu / 4096.0) * 4096.0
        xs = np.linspace(-hf.world_width_hu * 0.5, hf.world_width_hu * 0.5, hf.grid_width)
        ys = np.linspace(hf.world_height_hu * 0.5, -hf.world_height_hu * 0.5, hf.grid_height)
        xmask = (xs >= cx0) & (xs <= cx1)
        ymask = (ys >= cy0) & (ys <= cy1)
        if np.any(xmask) and np.any(ymask):
            sub = hf.values[np.ix_(ymask, xmask)]
            if float(sub.min()) < water_z:
                assert b.min_z_hu >= water_z + 16.0 - 1e-6

    # 2) High mountain bunker in one corner does NOT raise an unrelated low-valley viscluster
    plan_local = plan_vis_optimization(
        terrain_solids,
        terrain.heightfield,
        structure_bounds=((5000.0, 5000.0, 5400.0, 5400.0, 3200.0),),
    )
    unrelated_vcs = [
        vc for vc in plan_local.visclusters
        if vc.max_x_hu <= 5000.0 or vc.max_y_hu <= 5000.0
    ]
    assert unrelated_vcs
    assert any(vc.min_z_hu < 3200.0 for vc in unrelated_vcs)
