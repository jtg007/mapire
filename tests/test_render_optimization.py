"""Domain tests for Stage 2 GPU, water, Empires-safe 4-tier prop fading, adaptive lightmapscale & detail culling."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    GridSampling,
    HeightField,
    Point2D,
    ProjectState,
    ReplaceTerrain,
    Route,
    RouteEndpoint,
    RouteType,
    StructureKind,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    create_structure,
    generate_terrain,
)
from core.props import PropPlacement
from source.cliff_overlays import build_cliff_overlays
from source.compiler.detail_vbsp import compute_detail_density_scale, estimate_vmf_detail_props, is_nodetail_material
from source.displacement.builder import (
    OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE,
    PLAYABLE_LIGHTMAP_SCALE,
    STEEP_CLIFF_LIGHTMAP_SCALE,
)
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.environment_dressing import FALLEN_LOG_MODEL, WOOD_FENCE_MODEL, build_woodland_and_roadside_accents
from source.prop_catalog import (
    SOLID_NONE,
    SOLID_VPHYSICS,
    build_prop_entities,
    resolve_prop_fade_distances,
)
from source.shoreline_overlays import build_shoreline_wave_overlays
from source.structures_vmf import NODRAW_MATERIAL, build_structures_vmf
from source.terrain_materials import (
    SEAMLESS_CLIFF_GRASS_MATERIAL,
    custom_terrain_vmt_text,
    install_custom_terrain_materials,
    resolve_nodetail_terrain_material,
)
from source.vmf.ids import DeterministicIdAllocator
from source.vmf.writer import VMFWriter
from source.water import (
    DEFAULT_CHEAP_WATER_END_HU,
    DEFAULT_CHEAP_WATER_START_HU,
    build_water_geometry,
    collect_reflective_water_elevations,
    resolve_multi_elevation_water_materials,
)
from source.water_cubemap import (
    build_cheap_skybox_water_vmt_text,
    is_cheap_water_vmt,
    skybox_water_material_name_for,
)


def _canyon_state(width: float = 16384.0, height: float = 12288.0) -> tuple[ProjectState, TerrainResult]:
    be = Base(Faction.BE, -width * 0.34, 0.0)
    nf = Base(Faction.NF, width * 0.34, 0.0)
    route = Route(
        "main",
        RouteType.MAIN,
        (Point2D(be.x, be.y), Point2D(0.0, 0.0), Point2D(nf.x, nf.y)),
        1024.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )
    state = ProjectState(
        map_name="render_opt_canyon",
        map_width_hu=width,
        map_height_hu=height,
        seed=77,
        be_base=be,
        nf_base=nf,
        routes=(route,),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=2200.0,
            route_path_width_hu=512.0,
        ),
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    return ReplaceTerrain(terrain).apply(state), terrain


def _coast_state() -> tuple[ProjectState, TerrainResult]:
    base_state, _ = _canyon_state(16384.0, 12288.0)
    coast = replace(
        base_state,
        map_name="render_opt_coast",
        terrain_result=None,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.COAST,
            terrain_height_hu=1400.0,
            route_path_width_hu=512.0,
        ),
    )
    terrain = generate_terrain(coast, sampling=GridSampling(65, 49))
    return ReplaceTerrain(terrain).apply(coast), terrain


def test_water_cheap_skybox_vmt_lod_and_single_reflective_elevation(tmp_path: Path) -> None:
    # 1. Cheap skybox water VMT enforces $forcecheap 1 and has zero RT reflection/refraction passes.
    mat_name = skybox_water_material_name_for("common/nature/water/emp_water_tropical", "174 202 230")
    vmt_text = build_cheap_skybox_water_vmt_text("common/nature/water/emp_water_tropical", "174 202 230")
    assert mat_name == "terrain_generator/water_skybox_tropical_aecae6"
    assert is_cheap_water_vmt(vmt_text)
    assert '"$forcecheap" "1"' in vmt_text
    assert "_rt_WaterReflection" not in vmt_text
    assert "_rt_WaterRefraction" not in vmt_text

    # Stateless install from VMF text alone reconstructs cheap VMT + cubemap VTF.
    install_custom_terrain_materials(tmp_path, f'"material" "{mat_name}"')
    assert (tmp_path / "materials" / f"{mat_name}.vmt").is_file()
    assert (tmp_path / "materials" / "terrain_generator" / "water_cubemap_aecae6.vtf").is_file()

    # 2. Coast starter export uses Empires LOD (1200/2400), cheap 3D skybox water, and <= 1 reflective elevation.
    state, terrain = _coast_state()
    assert terrain.water_level_hu is not None
    doc = build_empires_starter_document(
        state,
        terrain,
        EmpiresStarterProfile(enable_3d_skybox=True, prop_density=0.5),
    ).require_document()
    lod_ents = [e for e in doc.entities if e.classname == "water_lod_control"]
    assert len(lod_ents) == 1
    lod_kv = dict(lod_ents[0].properties)
    assert float(lod_kv["cheapwaterstartdistance"]) == DEFAULT_CHEAP_WATER_START_HU == 1200.0
    assert float(lod_kv["cheapwaterenddistance"]) == DEFAULT_CHEAP_WATER_END_HU == 2400.0

    # 3D skybox water uses cheap skybox VMT, never reflective water.
    sky_vg = next(g.id for g in doc.visgroups if "skybox" in g.name.lower())
    sky_water_mats = [
        side.material
        for solid in doc.world.solids
        if solid.visgroup_id == sky_vg
        for side in solid.sides
        if "water" in side.material.lower()
    ]
    assert sky_water_mats
    for mat in sky_water_mats:
        assert "water_skybox_" in mat.lower()
        sky_vmt = custom_terrain_vmt_text(mat)
        assert sky_vmt is not None and is_cheap_water_vmt(sky_vmt)

    # Across the entire map (world + 3D skybox), at most ONE water elevation uses reflective water.
    reflective_z = collect_reflective_water_elevations(doc.world.solids)
    assert len(reflective_z) <= 1

    # 3. Multi-elevation guard forces any secondary water plane onto cheap water.
    resolved = resolve_multi_elevation_water_materials(
        ((0.0, "nature/water/water_oceana"), (384.0, "nature/water/water_oceana")),
        fog_color="174 202 230",
        primary_elevation_hu=0.0,
    )
    assert resolved[0][1] == "nature/water/water_oceana"
    assert "water_skybox_" in resolved[1][1]
    assert is_cheap_water_vmt(custom_terrain_vmt_text(resolved[1][1]) or "")

    water_geo = build_water_geometry(
        terrain.heightfield,
        float(terrain.water_level_hu),
        ids=DeterministicIdAllocator(first_id=10),
        secondary_water_planes=((-1024.0, 1024.0, -1024.0, 1024.0, 200.0, 420.0),),
        fog_color="174 202 230",
    )
    assert len(collect_reflective_water_elevations(water_geo.water_solids)) == 1


def test_empires_safe_4_tier_prop_fading_and_solid_zero_hygiene() -> None:
    # Tier 1: bushes -> solid 0, disableshadows 1, 2500-3500 HU
    assert resolve_prop_fade_distances("bush", fog_end_hu=24000.0, fog_max_density=0.82) == (2500.0, 3500.0)
    # Tier 2: pure micro-deco -> 4500-6500 HU
    assert resolve_prop_fade_distances("micro_deco", fog_end_hu=24000.0, fog_max_density=0.82) == (4500.0, 6500.0)
    # Tier 3: gameplay cover -> 7500-10000 HU coupled to fog_end_hu; trees staggered toward fog_end_hu
    c_min, c_max = resolve_prop_fade_distances("cover_prop", fog_end_hu=20000.0, fog_max_density=0.82)
    assert 7500.0 <= c_min < c_max <= 10000.0
    ts_min, ts_max = resolve_prop_fade_distances("tree_small", fog_end_hu=24000.0, fog_max_density=0.82)
    t_min, t_max = resolve_prop_fade_distances("tree", fog_end_hu=24000.0, fog_max_density=0.82)
    assert c_max <= ts_min < ts_max <= t_max
    # Tier 4: cliff silhouettes NEVER fade before semi-transparent fog (< 0.99), ONLY beyond opaque fog (>= 0.99)
    assert resolve_prop_fade_distances("cliff_rock", fog_end_hu=22000.0, fog_max_density=0.82) == (-1.0, 0.0)
    assert resolve_prop_fade_distances("cliff_rock", fog_end_hu=22000.0, fog_max_density=0.98) == (-1.0, 0.0)
    cl_min, cl_max = resolve_prop_fade_distances("cliff_rock", fog_end_hu=22000.0, fog_max_density=0.99)
    assert cl_min > 22000.0 and cl_max > cl_min

    # End-to-end build_prop_entities check on all 4 tiers + unreachable outer-rim crest solid=0.
    field = HeightField(np.zeros((17, 17), dtype=np.float64), 8192.0, 8192.0)
    placements = (
        PropPlacement("bush", 0, 0.0, 0.0, 0.0, "floor"),
        PropPlacement("rock_medium", 0, 512.0, 0.0, 0.0, "foot"),
        PropPlacement("tree", 0, 1024.0, 0.0, 0.0, "cover"),
        PropPlacement("tree", 1, 3500.0, 3500.0, 0.0, "crest"),
        PropPlacement("cliff_rock", 0, -1024.0, 0.0, 0.0, "cliff"),
    )
    ents_semi = [
        dict(e.properties)
        for e in build_prop_entities(
            placements, field, DeterministicIdAllocator(first_id=1), fog_end_hu=20000.0, fog_max_density=0.85
        )
        if e.classname == "prop_static"
    ]
    bush, med_rock, play_tree, crest_tree, cliff = ents_semi
    # Tier 1 bush
    assert bush["solid"] == SOLID_NONE
    assert bush["disableshadows"] == "1"
    assert bush["disableselfshadowing"] == "1" and bush["ignorenormals"] == "1"
    assert float(bush["fademindist"]) == 2500.0 and float(bush["fademaxdist"]) == 3500.0
    # Tier 3 gameplay cover
    assert med_rock["solid"] == SOLID_VPHYSICS
    assert 7500.0 <= float(med_rock["fademindist"]) < float(med_rock["fademaxdist"]) <= 10000.0
    assert play_tree["solid"] == SOLID_VPHYSICS
    # Unreachable outer-rim crest vista prop -> solid 0!
    assert crest_tree["solid"] == SOLID_NONE
    # Tier 4 cliff rock with semi-transparent fog -> fademindist = -1!
    assert cliff["fademindist"] == "-1"

    # Tier 4 cliff rock with opaque fog (>= 0.99) -> fades strictly beyond fog_end_hu!
    ents_opaque = [
        dict(e.properties)
        for e in build_prop_entities(
            (placements[-1],), field, DeterministicIdAllocator(first_id=100), fog_end_hu=20000.0, fog_max_density=1.0
        )
        if e.classname == "prop_static"
    ]
    assert float(ents_opaque[0]["fademindist"]) > 20000.0
    assert float(ents_opaque[0]["fademaxdist"]) > float(ents_opaque[0]["fademindist"])


def test_overlays_and_woodland_accents_follow_tier2_and_tier3_fading() -> None:
    state, terrain = _canyon_state()
    doc = build_empires_starter_document(
        state, terrain, EmpiresStarterProfile(prop_density=0.8)
    ).require_document()
    terrain_solids = tuple(s for s in doc.world.solids if any(side.displacement is not None for side in s.sides))

    cliffs = build_cliff_overlays(
        state, terrain.heightfield, terrain_solids, DeterministicIdAllocator(first_id=1000), ecology="temperate_canyon"
    )
    assert cliffs
    for ov in cliffs:
        kv = dict(ov.properties)
        assert 4500.0 <= float(kv["fademindist"]) < float(kv["fademaxdist"]) <= 6500.0

    coast_state, coast_terrain = _coast_state()
    coast_doc = build_empires_starter_document(
        coast_state, coast_terrain, EmpiresStarterProfile(prop_density=0.0)
    ).require_document()
    coast_solids = tuple(s for s in coast_doc.world.solids if any(side.displacement is not None for side in s.sides))
    waves = build_shoreline_wave_overlays(
        coast_terrain.heightfield, float(coast_terrain.water_level_hu), coast_solids, DeterministicIdAllocator(first_id=2000)
    )
    assert waves
    for w in waves:
        kv = dict(w.properties)
        assert 4500.0 <= float(kv["fademindist"]) < float(kv["fademaxdist"]) <= 6500.0

    # Woodland accents: wooden fence = Tier 2 (solid 0, disableshadows 1, 4500-6500); fallen log = Tier 3 (solid 6, 7500-10000).
    from core.props import all_prop_placements

    props = all_prop_placements(state, terrain.heightfield)
    accents = build_woodland_and_roadside_accents(
        state, terrain.heightfield, props, DeterministicIdAllocator(first_id=3000), fog_end_hu=22000.0
    )
    accent_props = [dict(e.properties) for e in accents if e.classname == "prop_static"]
    for p in accent_props:
        if p["model"] == WOOD_FENCE_MODEL:
            assert p["solid"] == "0"
            assert p.get("disableshadows") == "1"
            assert float(p["fademindist"]) == 4500.0 and float(p["fademaxdist"]) == 6500.0
        elif p["model"] == FALLEN_LOG_MODEL:
            assert p["solid"] == "6"
            assert 7500.0 <= float(p["fademindist"]) < float(p["fademaxdist"]) <= 10000.0


def test_adaptive_lightmapscale_nodetail_outer_rim_and_preserved_collision() -> None:
    state, terrain = _canyon_state()
    doc = build_empires_starter_document(
        state, terrain, EmpiresStarterProfile(enable_3d_skybox=False, prop_density=0.0)
    ).require_document()
    disp_sides = [side for solid in doc.world.solids for side in solid.sides if side.displacement is not None]
    assert disp_sides

    # Hard Source/Empires rule: projectile/ray collision flags MUST stay 0 on ALL playable terrain displacements!
    assert all(side.displacement.flags == 0 for side in disp_sides)

    # Adaptive lightmapscale assigns 16 to playable areas, 32 to steep interior cliffs, 64 to outer-rim mountains.
    scales = {side.lightmapscale for side in disp_sides}
    assert PLAYABLE_LIGHTMAP_SCALE in scales
    assert OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE in scales
    assert scales <= {PLAYABLE_LIGHTMAP_SCALE, STEEP_CLIFF_LIGHTMAP_SCALE, OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE}

    # Unreachable outer-rim mountain tiles use %detailtype-free _nodetail twins, excluded by detail_vbsp estimator.
    nodetail_sides = [s for s in disp_sides if is_nodetail_material(s.material)]
    assert nodetail_sides, "expected unreachable outer-rim mountain tiles to use _nodetail material"
    for side in nodetail_sides:
        assert side.lightmapscale == OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE
        vmt = custom_terrain_vmt_text(side.material)
        assert vmt is not None and "%detailtype" not in vmt.lower()

    # Estimator counts 0 detail sprites for _nodetail twin vs positive count for normal seamless material.
    twin = resolve_nodetail_terrain_material(SEAMLESS_CLIFF_GRASS_MATERIAL)
    assert twin == f"{SEAMLESS_CLIFF_GRASS_MATERIAL}_nodetail"
    row = "0 0 0 0 0"
    alphas = "\n".join(f'\t\t\t\t"row{i}" "{row}"' for i in range(5))
    def _one_tile(mat: str) -> str:
        return (
            'world\n{\n\tside\n\t{\n\t\t"id" "1"\n'
            '\t\t"plane" "(0 2048 0) (2048 2048 0) (2048 0 0)"\n'
            f'\t\t"material" "{mat}"\n'
            '\t\tdispinfo\n\t\t{\n\t\t\t"power" "2"\n\t\t\t"flags" "0"\n'
            f"\t\t\talphas\n\t\t\t{{\n{alphas}\n\t\t\t}}\n\t\t}}\n\t}}\n}}\n"
        )
    assert estimate_vmf_detail_props(_one_tile(SEAMLESS_CLIFF_GRASS_MATERIAL)) > 100.0
    assert estimate_vmf_detail_props(_one_tile(twin)) == 0.0
    assert compute_detail_density_scale(_one_tile(twin)) == 1.0

    # Deep seabed tiles on Coast maps also get lightmapscale 64.
    coast_state, coast_terrain = _coast_state()
    coast_doc = build_empires_starter_document(
        coast_state, coast_terrain, EmpiresStarterProfile(enable_3d_skybox=False, prop_density=0.0)
    ).require_document()
    coast_disp_sides = [side for solid in coast_doc.world.solids for side in solid.sides if side.displacement is not None]
    assert OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE in {s.lightmapscale for s in coast_disp_sides}


def test_buried_structure_undersides_use_nodraw_while_bridge_deck_underside_stays_textured() -> None:
    xs = np.linspace(-4096.0, 4096.0, 65)
    ys = np.linspace(-4096.0, 4096.0, 65)
    xx, yy = np.meshgrid(xs, ys)
    heights = 120.0 - 280.0 * np.exp(-((xx / 420.0) ** 2))
    field = HeightField(heights.astype(np.float64), 8192.0, 8192.0)

    bridge = create_structure("s-bridge", StructureKind.BRIDGE, 0.0, 0.0, yaw_degrees=0.0)
    bunker = create_structure("s-bunker", StructureKind.BUNKER, -1400.0, 600.0, yaw_degrees=30.0, faction=Faction.BE)
    wall = create_structure("s-wall", StructureKind.RETAINING_WALL, 1400.0, -600.0, yaw_degrees=120.0)

    res = build_structures_vmf(
        (bridge, bunker, wall),
        field,
        ids=DeterministicIdAllocator(first_id=100),
        water_level_hu=-80.0,
        fog_end_hu=20000.0,
    )
    detail_ents = [e for e in res.entities if e.classname == "func_detail"]
    assert len(detail_ents) == 3

    # Every structure has buried foundations/piers whose bottom face (sides[1]) is tools/toolsnodraw.
    nodraw_bottoms = [
        solid
        for ent in detail_ents
        for solid in ent.solids
        if solid.sides[1].material == NODRAW_MATERIAL
    ]
    textured_bottoms = [
        solid
        for ent in detail_ents
        for solid in ent.solids
        if solid.sides[1].material != NODRAW_MATERIAL
    ]
    assert len(nodraw_bottoms) >= 6, "expected buried bridge piers, bunker foundation, and wall footings to nodraw undersides"
    assert len(textured_bottoms) >= 2, "expected elevated bridge deck and bunker roof undersides to stay textured"

    # Structure cover props emit Tier 3 Empires-safe fade (7500-10000 HU).
    struct_props = [dict(e.properties) for e in res.entities if e.classname == "prop_static"]
    assert struct_props
    for p in struct_props:
        assert p["solid"] == "6"
        assert 7500.0 <= float(p["fademindist"]) < float(p["fademaxdist"]) <= 10000.0


def test_rotated_slope_uv_wide_displacement_bumps_lightmapscale_within_vbsp_126_limit() -> None:
    """Wide sloped tiles (1536-2000 HU) with diagonal slope_texture_axes must never exceed VBSP's 126-luxel cap."""

    from source.displacement.builder import (
        VBSP_MAX_DISP_LIGHTMAP_DIM,
        build_terrain_solid,
        ensure_vbsp_safe_lightmap_scale,
    )
    from source.displacement.sampler import DisplacementTile

    def _diag_tile(width_hu: float) -> DisplacementTile:
        xs = np.linspace(-4608.0, -4608.0 + width_hu, 9)
        ys = np.linspace(-4608.0, -4608.0 + width_hu, 9)
        xx, yy = np.meshgrid(xs, ys)
        # Diagonal cliff slope (~45 deg azimuth, slope > 0.28 so slope_texture_axes rotates U/V)
        zz = 0.55 * (xx - xs[0]) + 0.45 * (yy - ys[0])
        return DisplacementTile(
            tile_x=0,
            tile_y=0,
            power=3,
            min_x_hu=float(xs[0]),
            max_x_hu=float(xs[-1]),
            min_y_hu=float(ys[0]),
            max_y_hu=float(ys[-1]),
            absolute_z_hu=zz,
        )

    # Normal <= 1024 HU sloped tile keeps crisp playable lightmapscale=16.
    normal_solid = build_terrain_solid(
        _diag_tile(1024.0),
        ids=DeterministicIdAllocator(first_id=1),
        material=SEAMLESS_CLIFF_GRASS_MATERIAL,
        compensate_slope_texture=True,
        lightmapscale=PLAYABLE_LIGHTMAP_SCALE,
    )
    assert normal_solid.sides[0].lightmapscale == PLAYABLE_LIGHTMAP_SCALE

    # 1536 HU and 2000 HU diagonal sloped tiles would exceed 126 luxels at lm=16 -> bumped cleanly to 32.
    for wide_hu in (1536.0, 2000.0):
        tile = _diag_tile(wide_hu)
        solid = build_terrain_solid(
            tile,
            ids=DeterministicIdAllocator(first_id=100),
            material=SEAMLESS_CLIFF_GRASS_MATERIAL,
            compensate_slope_texture=True,
            lightmapscale=PLAYABLE_LIGHTMAP_SCALE,
        )
        top = solid.sides[0]
        assert top.lightmapscale == STEEP_CLIFF_LIGHTMAP_SCALE == 32
        assert (
            ensure_vbsp_safe_lightmap_scale(
                tile, top.uaxis, top.vaxis, top.lightmapscale, max_lightmap_dim=VBSP_MAX_DISP_LIGHTMAP_DIM
            )
            == top.lightmapscale
        )
