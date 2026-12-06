"""Domain tests for consistent Export Z-Offset and (0, 0, 0) ammo-box origin clearance warning."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import (
    Base,
    BorderStyle,
    Faction,
    GridSampling,
    HeightField,
    Junction,
    Point2D,
    ProjectState,
    ReplaceTerrain,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    StructureKind,
    StructurePrefab,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
    load_project,
    validate_project_warnings,
)
from core.validation import validate_origin_clearance
from source import (
    DEFAULT_EMPIRES_STARTER_PROFILE,
    DEV_TERRAIN_MATERIAL,
    EmpiresStarterProfile,
    SourceExportError,
    SourceExportSettings,
    build_empires_starter_document,
    build_vmf_document,
    resolve_gui_export_settings,
)
from source.displacement import compare_heightfield_to_export
from source.skybox_3d import build_skybox_3d
from source.vmf.ids import DeterministicIdAllocator
from source.water import build_water_geometry
from source.world_hull import SOURCE_MAX_COORD_HU, build_world_hull


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"


def _prop_map(entity) -> dict[str, str]:
    return dict(entity.properties)


def _parse_vec3(text: str) -> tuple[float, float, float]:
    parts = text.split()
    assert len(parts) == 3, f"expected 3 coordinates, got {text!r}"
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _solid_z_range(solid) -> tuple[float, float]:
    zs = [float(p.z) for side in solid.sides for p in side.plane]
    return (min(zs), max(zs))


def _flat_project(
    *,
    size_hu: float = 8192.0,
    elevation_hu: float = 0.0,
    z_offset_hu: float = 1024.0,
) -> tuple[ProjectState, TerrainResult]:
    heights = np.full((33, 33), float(elevation_hu), dtype=np.float64)
    field = HeightField(heights, size_hu, size_hu)
    terrain = TerrainResult(field, TerrainStyle.FLAT, TerrainMetadata(float(elevation_hu), float(elevation_hu)))
    state = ProjectState(
        map_name="z_offset_flat",
        map_width_hu=size_hu,
        map_height_hu=size_hu,
        seed=17,
        be_base=Base(Faction.BE, -2400.0, 0.0),
        nf_base=Base(Faction.NF, 2400.0, 0.0),
        resources=(Resource("res-mid", 0.0, 0.0),),
        routes=(
            Route(
                "r-main",
                RouteType.MAIN,
                (Point2D(-2400.0, 0.0), Point2D(2400.0, 0.0)),
                512.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
        export_z_offset_hu=float(z_offset_hu),
    )
    return ReplaceTerrain(terrain).apply(state), terrain


def _canyon_with_structure() -> tuple[ProjectState, TerrainResult]:
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    bunker = StructurePrefab(
        structure_id="bunker-1",
        kind=StructureKind.BUNKER,
        x=0.0,
        y=0.0,
        yaw_degrees=0.0,
        length_hu=384.0,
        width_hu=320.0,
        height_hu=160.0,
        faction=Faction.BE,
    )
    committed = replace(
        state,
        terrain_result=terrain,
        structures=(bunker,),
        terrain_settings=replace(state.terrain_settings, route_track_width_hu=256.0),
    )
    return committed, terrain


def _coast_state() -> tuple[ProjectState, TerrainResult]:
    state = load_project(EXAMPLE)
    coast = replace(
        state,
        terrain_settings=replace(state.terrain_settings, style=TerrainStyle.COAST, terrain_height_hu=1152.0),
    )
    terrain = generate_terrain(coast, sampling=GridSampling(65, 49))
    return replace(coast, terrain_result=terrain), terrain


def test_direct_source_export_settings_defaults_zero_while_gui_settings_read_state() -> None:
    direct = SourceExportSettings(
        power=2,
        tiles_x=2,
        tiles_y=2,
        base_brush_depth_hu=16.0,
        material=DEV_TERRAIN_MATERIAL,
    )
    assert direct.z_offset_hu == 0.0
    assert direct.enable_vis_blockers is False

    state, terrain = _flat_project(z_offset_hu=1024.0)
    resolved_default = resolve_gui_export_settings(state, terrain)
    assert resolved_default.z_offset_hu == pytest.approx(1024.0)

    for custom in (0.0, 2048.0, -512.0):
        resolved = resolve_gui_export_settings(replace(state, export_z_offset_hu=custom), terrain)
        assert resolved.z_offset_hu == pytest.approx(custom)


@pytest.mark.parametrize("z_offset", (0.0, 1024.0, 2048.0, -512.0))
def test_regular_vmf_export_shifts_start_position_and_preserves_distances_and_fidelity(
    z_offset: float,
) -> None:
    xs = np.linspace(-2048.0, 2048.0, 33)
    ys = np.linspace(-2048.0, 2048.0, 33)
    xx, yy = np.meshgrid(xs, ys)
    heights = 120.0 + 90.0 * np.sin(xx / 600.0) * np.cos(yy / 600.0)
    field = HeightField(heights, 4096.0, 4096.0)
    terrain = TerrainResult(field, TerrainStyle.FLAT, TerrainMetadata(float(heights.min()), float(heights.max())))
    state = ReplaceTerrain(terrain).apply(
        ProjectState(
            map_name="regular_z_off",
            map_width_hu=4096.0,
            map_height_hu=4096.0,
            seed=3,
            export_z_offset_hu=z_offset,
        )
    )
    settings = resolve_gui_export_settings(state, terrain)
    assert settings.z_offset_hu == pytest.approx(z_offset)
    doc = build_vmf_document(state, terrain, settings)
    assert len(doc.world.solids) == settings.tiles_x * settings.tiles_y

    for solid in doc.world.solids:
        disp_side = next(side for side in solid.sides if side.displacement is not None)
        disp = disp_side.displacement
        assert disp is not None
        assert disp.start_position.z == pytest.approx(z_offset)
        min_z, max_z = _solid_z_range(solid)
        assert max_z == pytest.approx(z_offset)
        assert min_z == pytest.approx(z_offset - settings.base_brush_depth_hu)
        # Reconstructed Source world Z = start_position.z + distance matches shifted heightfield.
        dist_arr = np.asarray(disp.distances, dtype=np.float64)
        world_z = disp.start_position.z + dist_arr
        assert float(world_z.min()) >= float(heights.min()) + z_offset - 1e-3
        assert float(world_z.max()) <= float(heights.max()) + z_offset + 1e-3

    # Heightfield fidelity comparison remains exact when start_position.z carries z_offset_hu.
    fidelity = compare_heightfield_to_export(field, doc)
    assert fidelity.core_points.max_abs_dev_hu < 1e-6


def test_empires_starter_dry_canyon_shifts_all_geometry_and_entities_consistently() -> None:
    state, terrain = _canyon_with_structure()
    profile_base = replace(
        DEFAULT_EMPIRES_STARTER_PROFILE,
        prop_density=0.4,
        spawn_count_per_faction=2,
        enable_3d_skybox=True,
        enable_vis_optimization=True,
    )
    res0 = build_empires_starter_document(state, terrain, replace(profile_base, z_offset_hu=0.0))
    res1 = build_empires_starter_document(state, terrain, replace(profile_base, z_offset_hu=1024.0))
    res2 = build_empires_starter_document(state, terrain, replace(profile_base, z_offset_hu=2048.0))
    assert res0.success and res1.success and res2.success
    assert res0.z_offset_hu == pytest.approx(0.0)
    assert res1.z_offset_hu == pytest.approx(1024.0)
    assert res2.z_offset_hu == pytest.approx(2048.0)

    doc0 = res0.require_document()
    for z_off, res in ((1024.0, res1), (2048.0, res2)):
        doc = res.require_document()
        assert len(doc.world.solids) == len(doc0.world.solids)
        assert len(doc.entities) == len(doc0.entities)

        sky_group_id = next(g.id for g in doc.visgroups if g.name == "3D-Skybox")
        hull_group_id = next(g.id for g in doc.visgroups if g.name == "World-Hull")

        # Main world hull Z range (for leak-free containment check)
        hull_solids = [s for s in doc.world.solids if s.visgroup_id == hull_group_id]
        hull_min_z = min(_solid_z_range(s)[0] for s in hull_solids)
        hull_max_z = max(_solid_z_range(s)[1] for s in hull_solids)

        # Skybox camera positions for 1:16 alignment verification
        sky_cam0 = next(e for e in doc0.entities if e.classname == "sky_camera")
        sky_cam = next(e for e in doc.entities if e.classname == "sky_camera")
        sky_z0 = _parse_vec3(_prop_map(sky_cam0)["origin"])[2]
        sky_z = _parse_vec3(_prop_map(sky_cam)["origin"])[2]

        # Hard Source Engine Rules: sky_camera carries undivided world fog distances, farz >= 49152
        fog_ent = next(e for e in doc.entities if e.classname == "env_fog_controller")
        fog_props = _prop_map(fog_ent)
        sky_props = _prop_map(sky_cam)
        assert fog_props["fogenable"] == "1"
        assert fog_props["spawnflags"] == "1"
        assert float(fog_props["farz"]) >= 49152.0
        assert float(sky_props["fogstart"]) == pytest.approx(float(fog_props["fogstart"]))
        assert float(sky_props["fogend"]) == pytest.approx(float(fog_props["fogend"]))

        # Check every world solid (displacements, world hull, vista clips, VIS blockers, 3D skybox)
        for s0, s1 in zip(doc0.world.solids, doc.world.solids, strict=True):
            lo0, hi0 = _solid_z_range(s0)
            lo1, hi1 = _solid_z_range(s1)
            assert -SOURCE_MAX_COORD_HU <= lo1 <= hi1 <= SOURCE_MAX_COORD_HU
            if s1.visgroup_id == sky_group_id:
                disp0 = next((side.displacement for side in s0.sides if side.displacement is not None), None)
                disp1 = next((side.displacement for side in s1.sides if side.displacement is not None), None)
                if disp0 is not None and disp1 is not None:
                    # 1:16 skybox apparent world Z = (start_z + dist - sky_cam_z) * 16 == original + z_off
                    np.testing.assert_allclose(disp1.distances, disp0.distances, atol=1e-6)
                    app0 = (disp0.start_position.z - sky_z0) * 16.0
                    app1 = (disp1.start_position.z - sky_z) * 16.0
                    assert app1 - app0 == pytest.approx(z_off, abs=1e-3)
            else:
                assert lo1 - lo0 == pytest.approx(z_off, abs=1e-3)
                assert hi1 - hi0 == pytest.approx(z_off, abs=1e-3)
                disp0 = next((side.displacement for side in s0.sides if side.displacement is not None), None)
                disp1 = next((side.displacement for side in s1.sides if side.displacement is not None), None)
                if disp0 is not None and disp1 is not None:
                    assert disp1.start_position.z - disp0.start_position.z == pytest.approx(z_off, abs=1e-6)
                    np.testing.assert_allclose(disp1.distances, disp0.distances, atol=1e-6)

        # Check every entity (brush entities + point entities + overlays + props + structures)
        for e0, e1 in zip(doc0.entities, doc.entities, strict=True):
            assert e0.classname == e1.classname
            if e1.solids:
                assert len(e1.solids) == len(e0.solids)
                for b0, b1 in zip(e0.solids, e1.solids, strict=True):
                    lo0, hi0 = _solid_z_range(b0)
                    lo1, hi1 = _solid_z_range(b1)
                    assert lo1 - lo0 == pytest.approx(z_off, abs=1e-3)
                    assert hi1 - hi0 == pytest.approx(z_off, abs=1e-3)
                continue

            p0, p1 = _prop_map(e0), _prop_map(e1)
            if e1.visgroup_id == sky_group_id:
                if e1.classname == "sky_camera":
                    continue
                if "origin" in p0 and "origin" in p1:
                    oz0 = _parse_vec3(p0["origin"])[2]
                    oz1 = _parse_vec3(p1["origin"])[2]
                    assert ((oz1 - sky_z) - (oz0 - sky_z0)) * 16.0 == pytest.approx(z_off, abs=1e-2)
                continue

            if "origin" in p0 and "origin" in p1:
                x0, y0, oz0 = _parse_vec3(p0["origin"])
                x1, y1, oz1 = _parse_vec3(p1["origin"])
                assert x1 == pytest.approx(x0, abs=1e-4)
                assert y1 == pytest.approx(y0, abs=1e-4)
                assert oz1 - oz0 == pytest.approx(z_off, abs=1e-3)
                # Every non-skybox entity stays strictly inside the sealed main hull (zero leaks).
                assert hull_min_z < oz1 < hull_max_z, f"{e1.classname} origin Z={oz1} leaked outside hull [{hull_min_z}, {hull_max_z}]"
            if e1.classname == "info_overlay":
                bx0, by0, bz0 = _parse_vec3(p0["BasisOrigin"])
                bx1, by1, bz1 = _parse_vec3(p1["BasisOrigin"])
                assert bx1 == pytest.approx(bx0, abs=1e-4)
                assert by1 == pytest.approx(by0, abs=1e-4)
                assert bz1 - bz0 == pytest.approx(z_off, abs=1e-3)
                for k in ("uv0", "uv1", "uv2", "uv3"):
                    assert _parse_vec3(p1[k])[2] == pytest.approx(0.0)


def test_empires_starter_water_coast_shifts_water_and_overlays_consistently() -> None:
    state, terrain = _coast_state()
    assert terrain.water_level_hu is not None
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=0.35, enable_3d_skybox=True)
    res0 = build_empires_starter_document(state, terrain, replace(profile, z_offset_hu=0.0))
    res1 = build_empires_starter_document(state, terrain, replace(profile, z_offset_hu=1024.0))
    assert res0.success and res1.success

    doc0, doc1 = res0.require_document(), res1.require_document()
    water_gid = next(g.id for g in doc1.visgroups if g.name == "Water")
    water_solids_0 = [s for s in doc0.world.solids if s.visgroup_id == water_gid]
    water_solids_1 = [s for s in doc1.world.solids if s.visgroup_id == water_gid]
    assert water_solids_0 and len(water_solids_0) == len(water_solids_1)
    for w0, w1 in zip(water_solids_0, water_solids_1, strict=True):
        lo0, hi0 = _solid_z_range(w0)
        lo1, hi1 = _solid_z_range(w1)
        assert hi0 == pytest.approx(float(terrain.water_level_hu), abs=1e-3)
        assert hi1 == pytest.approx(float(terrain.water_level_hu) + 1024.0, abs=1e-3)
        assert lo1 - lo0 == pytest.approx(1024.0, abs=1e-3)

    lod0 = next(e for e in doc0.entities if e.classname == "water_lod_control")
    lod1 = next(e for e in doc1.entities if e.classname == "water_lod_control")
    assert _parse_vec3(_prop_map(lod1)["origin"])[2] - _parse_vec3(_prop_map(lod0)["origin"])[2] == pytest.approx(1024.0)

    sky_gid = next(g.id for g in doc1.visgroups if g.name == "3D-Skybox")
    sky_cam0 = next(e for e in doc0.entities if e.classname == "sky_camera")
    sky_cam1 = next(e for e in doc1.entities if e.classname == "sky_camera")
    sky_z0 = _parse_vec3(_prop_map(sky_cam0)["origin"])[2]
    sky_z1 = _parse_vec3(_prop_map(sky_cam1)["origin"])[2]

    overlays0 = [e for e in doc0.entities if e.classname == "info_overlay"]
    overlays1 = [e for e in doc1.entities if e.classname == "info_overlay"]
    assert len(overlays0) == len(overlays1) and len(overlays0) > 0
    world_overlay_count = 0
    sky_overlay_count = 0
    for o0, o1 in zip(overlays0, overlays1, strict=True):
        dz_origin = _parse_vec3(_prop_map(o1)["origin"])[2] - _parse_vec3(_prop_map(o0)["origin"])[2]
        dz_basis = _parse_vec3(_prop_map(o1)["BasisOrigin"])[2] - _parse_vec3(_prop_map(o0)["BasisOrigin"])[2]
        if o1.visgroup_id == sky_gid:
            # 3D-skybox fade overlays live in 1:16 skybox coordinates relative to sky_camera.
            sky_overlay_count += 1
            assert ((_parse_vec3(_prop_map(o1)["origin"])[2] - sky_z1) - (_parse_vec3(_prop_map(o0)["origin"])[2] - sky_z0)) * 16.0 == pytest.approx(1024.0, abs=1e-2)
        else:
            world_overlay_count += 1
            assert dz_origin == pytest.approx(1024.0)
            assert dz_basis == pytest.approx(1024.0)
    assert world_overlay_count > 0
    assert sky_overlay_count > 0


@pytest.mark.parametrize("z_offset", (-4096.0, -12000.0))
def test_negative_z_offset_keeps_skybox_chamber_valid_and_disjoint(z_offset: float) -> None:
    state, terrain = _flat_project(size_hu=8192.0, elevation_hu=0.0, z_offset_hu=z_offset)
    res = build_empires_starter_document(
        state,
        terrain,
        replace(DEFAULT_EMPIRES_STARTER_PROFILE, enable_3d_skybox=True),
    )
    assert res.success
    doc = res.require_document()
    sky_gid = next(g.id for g in doc.visgroups if g.name == "3D-Skybox")
    hull_gid = next(g.id for g in doc.visgroups if g.name == "World-Hull")

    sky_solids = [s for s in doc.world.solids if s.visgroup_id == sky_gid]
    hull_solids = [s for s in doc.world.solids if s.visgroup_id == hull_gid]
    assert sky_solids and hull_solids

    sky_lo = min(_solid_z_range(s)[0] for s in sky_solids)
    sky_hi = max(_solid_z_range(s)[1] for s in sky_solids)
    hull_lo = min(_solid_z_range(s)[0] for s in hull_solids)
    hull_hi = max(_solid_z_range(s)[1] for s in hull_solids)

    assert -SOURCE_MAX_COORD_HU <= sky_lo < sky_hi <= SOURCE_MAX_COORD_HU
    assert -SOURCE_MAX_COORD_HU <= hull_lo < hull_hi <= SOURCE_MAX_COORD_HU
    assert sky_hi <= hull_lo or sky_lo >= hull_hi, "3D skybox chamber must stay disjoint from main world hull"

    sky_cam = next(e for e in doc.entities if e.classname == "sky_camera")
    sky_cam_z = _parse_vec3(_prop_map(sky_cam)["origin"])[2]
    assert sky_lo < sky_cam_z < sky_hi, "sky_camera must sit strictly inside the sealed skybox chamber"


def test_out_of_bounds_z_offset_rejected_with_source_export_error() -> None:
    state, terrain = _flat_project(size_hu=8192.0, elevation_hu=512.0, z_offset_hu=16000.0)
    field = terrain.heightfield

    # 1. Regular VMF export rejects shifted terrain > +16352 HU
    with pytest.raises(SourceExportError) as exc_vmf:
        build_vmf_document(
            state,
            terrain,
            SourceExportSettings(
                power=2,
                tiles_x=4,
                tiles_y=4,
                base_brush_depth_hu=16.0,
                material=DEV_TERRAIN_MATERIAL,
                z_offset_hu=16000.0,
            ),
        )
    assert exc_vmf.value.code == "z_offset_out_of_bounds"

    # 2. World hull rejects shifted terrain leaving insufficient hull clearance
    with pytest.raises(SourceExportError) as exc_hull:
        build_world_hull(
            field,
            BorderStyle.ROCK_EDGE,
            first_id=1,
            visgroup_id=5,
            tiles_x=4,
            tiles_y=4,
            z_offset_hu=16000.0,
        )
    assert exc_hull.value.code == "z_offset_out_of_bounds"

    # 3. Water geometry rejects water plane pushed beyond ±16352 HU
    with pytest.raises(SourceExportError) as exc_water:
        build_water_geometry(
            field,
            600.0,
            ids=DeterministicIdAllocator(first_id=100),
            z_offset_hu=16000.0,
        )
    assert exc_water.value.code == "z_offset_out_of_bounds"

    # 4. 3D skybox rejects shifted terrain exceeding VBSP coordinate limits
    with pytest.raises(SourceExportError) as exc_sky:
        build_skybox_3d(
            field,
            seed=1,
            ids=DeterministicIdAllocator(first_id=200),
            material=DEV_TERRAIN_MATERIAL,
            visgroup_id=7,
            fog_enabled=True,
            fog_color="180 200 220",
            fog_start_hu=4000.0,
            fog_end_hu=24000.0,
            z_offset_hu=16000.0,
        )
    assert exc_sky.value.code == "z_offset_out_of_bounds"

    # 5. Full Empires starter export rejects extreme positive & negative Z offsets
    for bad_z in (16000.0, -16300.0):
        with pytest.raises(SourceExportError) as exc_starter:
            build_empires_starter_document(
                replace(state, export_z_offset_hu=bad_z),
                terrain,
                DEFAULT_EMPIRES_STARTER_PROFILE,
            )
        assert exc_starter.value.code == "z_offset_out_of_bounds"


def test_origin_ammo_box_hazard_warning_on_terrain_and_layout() -> None:
    # 1. Default export_z_offset_hu=1024.0 clears warning on standard terrain at Z=0
    safe_state, terrain = _flat_project(elevation_hu=0.0, z_offset_hu=1024.0)
    assert validate_origin_clearance(safe_state) == ()
    assert not any(w.code == "origin_ammo_box_hazard" for w in validate_project_warnings(safe_state))

    # 2. export_z_offset_hu=0.0 triggers non-blocking warning with code="origin_ammo_box_hazard"
    hazard_state = replace(safe_state, export_z_offset_hu=0.0)
    issues = validate_origin_clearance(hazard_state)
    assert len(issues) == 1
    assert issues[0].code == "origin_ammo_box_hazard"
    assert issues[0].severity == "warning"
    assert any(w.code == "origin_ammo_box_hazard" for w in validate_project_warnings(hazard_state))

    # 3. Negative offset cancelling elevated terrain back onto Z=0 triggers warning
    elevated_state, _elev_terrain = _flat_project(elevation_hu=512.0, z_offset_hu=-512.0)
    elev_issues = validate_origin_clearance(elevated_state)
    assert len(elev_issues) == 1 and elev_issues[0].code == "origin_ammo_box_hazard"
    assert validate_origin_clearance(replace(elevated_state, export_z_offset_hu=1024.0)) == ()

    # 4. Uncommitted layout (terrain_result=None) checks routes, bases, resources, junctions near (0, 0, 0)
    route_only = ProjectState(
        map_name="uncommitted_origin",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        be_base=Base(Faction.BE, -3000.0, 0.0),
        nf_base=Base(Faction.NF, 3000.0, 0.0),
        junctions=(Junction("j-center", 0.0, 0.0, base_height=0.0),),
        routes=(
            Route(
                "r-center",
                RouteType.MAIN,
                (Point2D(-3000.0, 0.0), Point2D(3000.0, 0.0)),
                512.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        export_z_offset_hu=0.0,
    )
    uncommitted_issues = validate_origin_clearance(route_only)
    assert len(uncommitted_issues) == 1 and uncommitted_issues[0].code == "origin_ammo_box_hazard"
    assert validate_origin_clearance(replace(route_only, export_z_offset_hu=1024.0)) == ()

    # 5. Starter export surfaces origin_ammo_box_hazard warning when z_offset_hu=0.0, clears at 1024.0
    built_hazard = build_empires_starter_document(
        safe_state, terrain, replace(DEFAULT_EMPIRES_STARTER_PROFILE, z_offset_hu=0.0)
    )
    built_safe = build_empires_starter_document(
        safe_state, terrain, replace(DEFAULT_EMPIRES_STARTER_PROFILE, z_offset_hu=1024.0)
    )
    assert any("origin_ammo_box_hazard" in w for w in built_hazard.warnings)
    assert not any("origin_ammo_box_hazard" in w for w in built_safe.warnings)
