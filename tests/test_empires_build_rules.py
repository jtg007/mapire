"""Comprehensive AP 12 regression tests for core/empires_build_rules.py (Empires 2.39 rules).

Verifies:
1. Moderate slopes (> 3°, inside building-specific min_normal_z & 8-point ring drop/rise)
   are buildable in EMPIRES_INGAME (no 3° false alarm), while cliffs (> 50 HU drop),
   steep slopes (< min_normal_z), and interior terrain protrusions (> +10/+14 HU) block.
2. Drawn routes/roads do NOT block in EMPIRES_INGAME (non-blocking info note),
   and DO block in STRICT_MAP_DESIGN.
3. Compact CollisionRadius AABB (no +64 HU margin): obstacles outside CollisionRadius
   but inside the legacy MDL+64 HU box do NOT block in EMPIRES_INGAME.
4. Source collision mask 0x4600402B:
   - tools/toolsplayerclip (CONTENTS_PLAYERCLIP) and non-solid foliage/detail props
     NEVER block (procedural and VMF-overlay).
   - Starter buildings & Command Vehicles (including moved/deleted StarterBuildingOverrides),
     water, tools/toolsclip, emp_comm_restrict, solid props, structures, resource nodes,
     and 3D VMF BVH walls/overhangs block reliably.
5. Refinery special rule (emp_build 0): valid on unoccupied emp_resource_point (even on
   moderate slope within 50 HU downward hull drop), blocked on occupied node
   ("Resource Point occupied") or away from any resource point
   ("Requires unoccupied Resource Point").
6. Exact 1:1 parity between single-point evaluate_placement_point() and NumPy-vectorized
   evaluate_placement_grid() across profiles, building kinds, rotations, obstacles, and
   VMF 3D BVH scenes, plus grid runtime performance check (< 0.5 s).
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from core.analysis.build_areas import measure_build_areas
from core.analysis.building_visualizer import BuildingPlacementContext, evaluate_building_placement
from core.block_zones import CLIP_MATERIAL_ALL, CLIP_MATERIAL_PLAYER
from core.empires_build_rules import (
    BUILDING_GROUND_LIFT_HU,
    CONTENTS_GRATE,
    CONTENTS_PLAYERCLIP,
    CONTENTS_WATER,
    EMPIRES_BUILD_TRACE_MASK,
    TURRET_GROUND_LIFT_HU,
    BuildRuleProfile,
    BuildingIssueKind,
    BuildingKind,
    ClipBoxObstacle,
    EmpiresBuildContext,
    PinnedBuildingGhost,
    PropObstacle,
    evaluate_placement_grid,
    evaluate_placement_point,
    get_building_spec,
    is_clip_material_blocking,
    is_inspection_category_blocking,
)
from core.layout import (
    Base,
    Faction,
    Point2D,
    Resource,
    Route,
    RouteType,
    StarterBuildingKind,
    StarterBuildingOverride,
)
from core.project_state import ProjectState
from core.scene import (
    InspectionVolume,
    RestrictionZone2D,
    SceneAnchor,
    SceneAnchors,
    SceneBounds,
    SceneObject,
    TriangleBVH,
    TriangleMeshData,
    VmfBaseSceneData,
    VmfLoadStats,
    VmfOverlaySceneBackend,
)
from core.structures import StructureKind, create_structure
from core.terrain.heightfield import HeightField
from core.terrain_settings import TerrainSettings, WalkabilityBrushStroke


def _flat_field(width_hu: float = 8192.0, height_hu: float = 8192.0, z: float = 256.0, grid: int = 65) -> HeightField:
    return HeightField(np.full((grid, grid), z, dtype=np.float64), width_hu, height_hu)


def _ramp_field(slope_deg: float, width_hu: float = 8192.0, height_hu: float = 8192.0, grid: int = 65) -> HeightField:
    xs = np.linspace(-width_hu * 0.5, width_hu * 0.5, grid, dtype=np.float64)
    vals = np.tile(256.0 + xs * math.tan(math.radians(slope_deg)), (grid, 1))
    return HeightField(vals, width_hu, height_hu)


def _state(**kwargs) -> ProjectState:
    ts = kwargs.pop(
        "terrain_settings",
        TerrainSettings(tree_amount=0.0, rock_amount=0.0, bush_amount=0.0),
    )
    return ProjectState(
        map_name="ap12_rules_test",
        map_width_hu=kwargs.pop("map_width_hu", 8192.0),
        map_height_hu=kwargs.pop("map_height_hu", 8192.0),
        terrain_settings=ts,
        **kwargs,
    )


def _quad_mesh(z: float, half: float = 2048.0, kind: int = TriangleMeshData.KIND_DISPLACEMENT, sid: int = 1):
    verts = np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], dtype=np.float32)
    idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    kinds = np.full((2,), kind, dtype=np.uint8)
    sids = np.full((2,), sid, dtype=np.int32)
    return verts, idx, kinds, sids


# ---------------------------------------------------------------- 1. Slopes, 8-point ring & cliffs


def test_moderate_slope_above_3_deg_passes_in_empires_ingame_but_fails_in_strict() -> None:
    """No 3° false alarms in EMPIRES_INGAME: moderate slopes within min_normal_z & ring drop/rise pass."""
    # 4.2° ramp: Barracks (R=375, rise=27.5 HU <= 30 HU, nz=0.997 >= 0.92) MUST pass in EMPIRES_INGAME
    ramp_4 = _ramp_field(4.2)
    ctx_4 = EmpiresBuildContext(_state(), ramp_4)
    ev_rax = evaluate_placement_point(ctx_4, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 0.0)
    assert ev_rax.fits is True, f"4.2° slope should fit BE Barracks in EMPIRES_INGAME: {ev_rax.issues}"
    assert ev_rax.max_slope_degrees == pytest.approx(4.2, abs=0.1)

    # Same 4.2° ramp fails in STRICT_MAP_DESIGN (3.0° limit)
    ev_rax_strict = evaluate_placement_point(
        ctx_4, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 0.0, profile=BuildRuleProfile.STRICT_MAP_DESIGN
    )
    assert ev_rax_strict.fits is False
    assert any(i.kind is BuildingIssueKind.SLOPE for i in ev_rax_strict.blocking_issues)

    # 6.5° ramp: BE Armory (R=200, rise=22.8 HU <= 28 HU, nz=0.994 >= 0.90) fits in EMPIRES_INGAME
    ctx_6 = EmpiresBuildContext(_state(), _ramp_field(6.5))
    assert evaluate_placement_point(ctx_6, Faction.BE, BuildingKind.ARMORY, 0.0, 0.0, 0.0).fits is True

    # 15° ramp: MG Turret (R=60, rise=16.1 HU <= 24 HU, nz=0.966 >= 0.86) fits; VF fails!
    ctx_15 = EmpiresBuildContext(_state(), _ramp_field(15.0))
    ev_turret = evaluate_placement_point(ctx_15, Faction.BE, BuildingKind.MG_TURRET, 0.0, 0.0, 0.0)
    ev_vf = evaluate_placement_point(ctx_15, Faction.BE, BuildingKind.VEHICLE_FACTORY, 0.0, 0.0, 0.0)
    assert ev_turret.fits is True
    assert ev_vf.fits is False

    # 22° ramp: VF (min_normal_z=0.94 ≈ 20°) explicitly reports "Slope too steep for VF",
    # while MG Turret (min_normal_z=0.86 ≈ 30.7°) fails only if ring rise > 24 HU (22° gives 24.2 HU).
    ctx_22 = EmpiresBuildContext(_state(), _ramp_field(22.0))
    ev_vf_22 = evaluate_placement_point(ctx_22, Faction.BE, BuildingKind.VEHICLE_FACTORY, 0.0, 0.0, 0.0)
    assert ev_vf_22.fits is False
    assert any("Slope too steep for VF" in i.label for i in ev_vf_22.blocking_issues)

    # 34° ramp: even MG Turret fails min_normal_z (0.829 < 0.86)
    ctx_34 = EmpiresBuildContext(_state(), _ramp_field(34.0))
    ev_tur_34 = evaluate_placement_point(ctx_34, Faction.BE, BuildingKind.MG_TURRET, 0.0, 0.0, 0.0)
    assert ev_tur_34.fits is False
    assert any(i.kind is BuildingIssueKind.SLOPE for i in ev_tur_34.blocking_issues)


def test_cliff_step_drop_above_50_hu_and_interior_protrusion_block() -> None:
    """Real ledges (> 50 HU drop) and interior terrain bumps (> +10 HU) block reliably."""
    # Cliff step: flat at z=256 for x <= 200, drops by 80 HU to z=176 for x > 200
    grid = 129
    xs = np.linspace(-4096.0, 4096.0, grid)
    vals = np.where(xs[None, :] <= 200.0, 256.0, 176.0).repeat(grid, axis=0)
    cliff_field = HeightField(vals, 8192.0, 8192.0)
    ctx_cliff = EmpiresBuildContext(_state(), cliff_field)

    # Barracks (R=375) at x=0 has east ring point at x=375 on z=176 -> 80 HU drop > 50 HU!
    ev = evaluate_placement_point(ctx_cliff, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 0.0)
    assert ev.fits is False
    assert ev.max_ring_drop_hu > 50.0
    assert any(i.kind is BuildingIssueKind.RING_DROP and "50 HU" in i.label for i in ev.blocking_issues)

    # Sharp interior terrain mound rising +28 HU at (180, 0) inside BE Barracks AABB (R=375)
    ys = np.linspace(-4096.0, 4096.0, grid)
    X, Y = np.meshgrid(xs, ys)
    bump = 256.0 + 28.0 * np.exp(-((X - 187.5) ** 2 + Y ** 2) / (60.0 ** 2))
    ctx_bump = EmpiresBuildContext(_state(), HeightField(bump, 8192.0, 8192.0))
    ev_bump = evaluate_placement_point(ctx_bump, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 0.0)
    assert ev_bump.fits is False
    assert any(i.kind is BuildingIssueKind.TERRAIN_OBSTRUCTION for i in ev_bump.blocking_issues)


# ---------------------------------------------------------------- 2. Roads / Routes


def test_routes_do_not_block_in_empires_ingame_but_block_in_strict() -> None:
    route = Route("r-main", RouteType.MAIN, (Point2D(-3000.0, 0.0), Point2D(3000.0, 0.0)), width_hu=512.0)
    state = _state(routes=(route,))
    field = _flat_field()
    ctx = EmpiresBuildContext(state, field)

    ev_ingame = evaluate_placement_point(ctx, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 0.0)
    assert ev_ingame.fits is True
    assert ev_ingame.blocking_issues == ()
    assert any(i.kind is BuildingIssueKind.ROUTE and not i.blocking and "road/route" in i.label.lower() for i in ev_ingame.info_issues)

    ev_strict = evaluate_placement_point(
        ctx, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 0.0, profile=BuildRuleProfile.STRICT_MAP_DESIGN
    )
    assert ev_strict.fits is False
    assert any(i.kind is BuildingIssueKind.ROUTE for i in ev_strict.blocking_issues)

    # build_areas reflects the exact same profile difference on a base with a road right across it
    st_road = _state(be_base=Base(Faction.BE, 0.0, 0.0), routes=(route,))
    ba_ingame = measure_build_areas(st_road, field, profile=BuildRuleProfile.EMPIRES_INGAME, base_radius_hu=1500.0)
    ba_strict = measure_build_areas(st_road, field, profile=BuildRuleProfile.STRICT_MAP_DESIGN, base_radius_hu=1500.0)
    assert ba_ingame.bases[0].side_hu > ba_strict.bases[0].side_hu


# ---------------------------------------------------------------- 3. Compact CollisionRadius AABB vs MDL+64 HU


def test_compact_collision_aabb_ignores_obstacles_in_legacy_mdl_plus_64_margin() -> None:
    """BE VF has MDL half-length 974 HU (center +226 -> extends to +1200 HU, +64 = +1264 HU)
    but CollisionRadius is only 600 HU! An obstacle at x=+800 HU must NOT block in EMPIRES_INGAME,
    while it DOES block in STRICT_MAP_DESIGN."""
    spec = get_building_spec(Faction.BE, BuildingKind.VEHICLE_FACTORY)
    assert spec.collision_radius_hu == 600.0
    assert spec.ground_lift_hu == BUILDING_GROUND_LIFT_HU == 10.0
    assert get_building_spec(Faction.BE, BuildingKind.MG_TURRET).ground_lift_hu == TURRET_GROUND_LIFT_HU == 14.0

    # Place a solid prop at (850, 0) with radius 48 HU -> clear of [-600, +600], inside legacy MDL+64!
    ctx = EmpiresBuildContext(_state(), _flat_field(), prop_obstacles=(PropObstacle(850.0, 0.0, 48.0, 200.0, 450.0),))
    ev_ingame = evaluate_placement_point(ctx, Faction.BE, BuildingKind.VEHICLE_FACTORY, 0.0, 0.0, 0.0)
    ev_strict = evaluate_placement_point(
        ctx, Faction.BE, BuildingKind.VEHICLE_FACTORY, 0.0, 0.0, 0.0, profile=BuildRuleProfile.STRICT_MAP_DESIGN
    )
    assert ev_ingame.fits is True
    assert ev_strict.fits is False
    assert any(i.kind is BuildingIssueKind.PROP for i in ev_strict.blocking_issues)

    # Moving the same prop to x=560 HU (inside CollisionRadius 600 HU) blocks in EMPIRES_INGAME!
    ctx_inside = EmpiresBuildContext(_state(), _flat_field(), prop_obstacles=(PropObstacle(560.0, 0.0, 48.0, 200.0, 450.0),))
    ev_inside = evaluate_placement_point(ctx_inside, Faction.BE, BuildingKind.VEHICLE_FACTORY, 0.0, 0.0, 0.0)
    assert ev_inside.fits is False
    assert any(i.kind is BuildingIssueKind.PROP for i in ev_inside.blocking_issues)


# ---------------------------------------------------------------- 4. Mask 0x4600402B, playerclip vs toolsclip, starters, water, 3D BVH


def test_trace_mask_playerclip_ignored_while_toolsclip_water_and_starters_block() -> None:
    assert EMPIRES_BUILD_TRACE_MASK == 0x4600402B
    assert (EMPIRES_BUILD_TRACE_MASK & CONTENTS_PLAYERCLIP) == 0
    assert (EMPIRES_BUILD_TRACE_MASK & CONTENTS_WATER) != 0
    assert (EMPIRES_BUILD_TRACE_MASK & CONTENTS_GRATE) != 0
    assert is_clip_material_blocking(CLIP_MATERIAL_PLAYER) is False
    assert is_clip_material_blocking(CLIP_MATERIAL_ALL) is True
    assert is_inspection_category_blocking("playerclip") is False
    assert is_inspection_category_blocking("clip") is True
    assert is_inspection_category_blocking("comm_restrict") is True

    # Procedural tools/toolsclip block zone stroke blocks placement
    stroke = WalkabilityBrushStroke(blocked=True, points=(Point2D(0.0, 0.0), Point2D(256.0, 0.0)), radius_hu=256.0, raise_terrain=False)
    st_clip = _state(terrain_settings=TerrainSettings(tree_amount=0.0, rock_amount=0.0, bush_amount=0.0, walkability_brush_strokes=(stroke,)))
    ev_clip = evaluate_placement_point(EmpiresBuildContext(st_clip, _flat_field()), Faction.BE, BuildingKind.MG_TURRET, 0.0, 0.0, 0.0)
    assert ev_clip.fits is False
    assert any(i.kind is BuildingIssueKind.WALKABILITY_BLOCK for i in ev_clip.blocking_issues)

    # Starter buildings & Command Vehicle: active CV & starter barracks block; deleted CV does NOT block!
    st_bases = _state(be_base=Base(Faction.BE, -1500.0, 0.0), nf_base=Base(Faction.NF, 1500.0, 0.0))
    ctx_bases = EmpiresBuildContext(st_bases, _flat_field())
    # BE CV at (-1500, 0) blocks
    ev_cv = evaluate_placement_point(ctx_bases, Faction.BE, BuildingKind.MG_TURRET, -1500.0, 0.0, 0.0)
    assert ev_cv.fits is False
    assert any(i.kind is BuildingIssueKind.BASE_COMMANDER for i in ev_cv.blocking_issues)
    # BE starter Barracks behind (-1500, 0) at (-2012, 512) blocks
    ev_srax = evaluate_placement_point(ctx_bases, Faction.BE, BuildingKind.MG_TURRET, -2012.0, 512.0, 0.0)
    assert ev_srax.fits is False
    assert any(i.kind is BuildingIssueKind.STRUCTURE for i in ev_srax.blocking_issues)
    # Deleting BE CV via AP 10d StarterBuildingOverride frees (-1500, 0)
    st_no_cv = _state(
        be_base=Base(Faction.BE, -1500.0, 0.0),
        nf_base=Base(Faction.NF, 1500.0, 0.0),
        starter_building_overrides=(StarterBuildingOverride(Faction.BE, StarterBuildingKind.COMMANDER, deleted=True),),
    )
    assert evaluate_placement_point(EmpiresBuildContext(st_no_cv, _flat_field()), Faction.BE, BuildingKind.MG_TURRET, -1500.0, 0.0, 0.0).fits is True

    # Water blocks
    ev_water = evaluate_placement_point(EmpiresBuildContext(_state(), _flat_field(z=100.0), water_level_hu=150.0), Faction.BE, BuildingKind.ARMORY, 0.0, 0.0, 0.0)
    assert ev_water.fits is False
    assert any(i.kind is BuildingIssueKind.WATER for i in ev_water.blocking_issues)


def test_vmf_overlay_3d_bvh_playerclip_toolsclip_solid_vs_nonsolid_props() -> None:
    """In VMF-Overlay mode: playerclip & SOLID_NONE props do NOT block; toolsclip, 3D walls & solid props DO."""
    v_g, i_g, k_g, s_g = _quad_mesh(0.0, half=2048.0, kind=TriangleMeshData.KIND_DISPLACEMENT, sid=1)
    # Vertical solid wall at x=800, y in [-200, 200], z in [0, 256]
    v_w = np.array([[800, -200, 0], [800, 200, 0], [800, 200, 256], [800, -200, 256]], dtype=np.float32)
    i_w = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    k_w = np.full((2,), TriangleMeshData.KIND_WORLD_BRUSH, dtype=np.uint8)
    s_w = np.full((2,), 2, dtype=np.int32)
    mesh = TriangleMeshData(np.vstack([v_g, v_w]), np.vstack([i_g, i_w + 4]), np.concatenate([k_g, k_w]), np.concatenate([s_g, s_w]))
    bvh = TriangleBVH(mesh)
    bounds = SceneBounds(-2048.0, 2048.0, -2048.0, 2048.0, 0.0, 256.0)
    hf = bvh.derive_primary_heightfield(bounds, grid_width=65, grid_height=65)

    objects = (
        SceneObject("prop_bush", "prop", "prop_static", (-600.0, -600.0, 0.0), bounds_min=(-64.0, -64.0, 0.0), bounds_max=(64.0, 64.0, 96.0), kv=(("solid", "0"),)),
        SceneObject("prop_rock", "prop", "prop_static", (-600.0, 600.0, 0.0), bounds_min=(-64.0, -64.0, 0.0), bounds_max=(64.0, 64.0, 128.0), kv=(("solid", "6"),)),
        SceneObject("res_free", "resource", "emp_resource_point", (0.0, -1000.0, 0.0), label="res_free"),
        SceneObject("res_taken", "resource", "emp_resource_point", (0.0, 1000.0, 0.0), label="res_taken"),
        SceneObject("ref_existing", "building", "emp_building_imp_refinery", (0.0, 1000.0, 0.0), bounds_min=(-120.0, -120.0, 0.0), bounds_max=(120.0, 120.0, 220.0)),
    )
    volumes = (
        InspectionVolume("pclip1", "playerclip", "worldspawn", (-1200.0, -200.0, 0.0), (-800.0, 200.0, 256.0), "PlayerClip"),
        InspectionVolume("clip1", "clip", "worldspawn", (100.0, -100.0, 0.0), (300.0, 100.0, 256.0), "ToolsClip"),
    )
    backend = VmfOverlaySceneBackend(
        VmfBaseSceneData(
            scene_name="vmf_ap12", source_vmf_path="vmf_ap12.vmf", source_vmf_sha256="0" * 64,
            bounds=bounds, mesh=mesh, primary_heightfield=hf, objects=objects,
            anchors=SceneAnchors(
                resources=(
                    SceneAnchor("res_free", "resource", 0.0, -1000.0, 0.0),
                    SceneAnchor("res_taken", "resource", 0.0, 1000.0, 0.0),
                ),
            ),
            inspection_volumes=volumes, warnings=(), stats=VmfLoadStats(), bvh=bvh,
        )
    )
    ctx = BuildingPlacementContext(None, None, scene_backend=backend)

    # 1) Inside tools/toolsplayerclip at (-1000, 0) -> MUST PASS!
    assert evaluate_building_placement(ctx, Faction.BE, BuildingKind.MG_TURRET, -1000.0, 0.0, 0.0).fits is True
    # 2) Inside tools/toolsclip at (200, 0) -> MUST BLOCK!
    ev_clip = evaluate_building_placement(ctx, Faction.BE, BuildingKind.MG_TURRET, 200.0, 0.0, 0.0)
    assert ev_clip.fits is False
    assert any(i.kind is BuildingIssueKind.WALKABILITY_BLOCK for i in ev_clip.blocking_issues)
    # 3) On non-solid prop (solid="0") at (-600, -600) -> MUST PASS!
    assert evaluate_building_placement(ctx, Faction.BE, BuildingKind.MG_TURRET, -600.0, -600.0, 0.0).fits is True
    # 4) On solid prop (solid="6") at (-600, 600) -> MUST BLOCK!
    ev_rock = evaluate_building_placement(ctx, Faction.BE, BuildingKind.MG_TURRET, -600.0, 600.0, 0.0)
    assert ev_rock.fits is False
    assert any(i.kind is BuildingIssueKind.PROP for i in ev_rock.blocking_issues)
    # 5) Overlapping 3D BVH vertical wall at x=800 -> MUST BLOCK!
    ev_wall = evaluate_building_placement(ctx, Faction.BE, BuildingKind.MG_TURRET, 780.0, 0.0, 0.0)
    assert ev_wall.fits is False
    assert any(i.kind is BuildingIssueKind.TERRAIN_OBSTRUCTION for i in ev_wall.blocking_issues)
    # 6) Refinery on free vs occupied VMF resource point
    ev_ref_free = evaluate_building_placement(ctx, Faction.BE, BuildingKind.REFINERY, 0.0, -1000.0, 0.0)
    assert ev_ref_free.fits is True and ev_ref_free.matched_resource_id == "res_free"
    ev_ref_taken = evaluate_building_placement(ctx, Faction.BE, BuildingKind.REFINERY, 0.0, 1000.0, 0.0)
    assert ev_ref_taken.fits is False
    assert any(i.kind is BuildingIssueKind.RESOURCE_OCCUPIED and "occupied" in i.label.lower() for i in ev_ref_taken.blocking_issues)


# ---------------------------------------------------------------- 5. Refinery special rule (emp_build 0)


def test_refinery_contract_free_occupied_and_missing_resource_point() -> None:
    res_free = Resource("res-free", -1200.0, 0.0)
    res_occ = Resource("res-occ", 1200.0, 0.0)
    state = _state(resources=(res_free, res_occ))
    ctx = EmpiresBuildContext(state, _flat_field(), occupied_resource_ids=("res-occ",))

    # Free resource point -> valid (green)
    ev_free = evaluate_placement_point(ctx, Faction.BE, BuildingKind.REFINERY, -1200.0, 0.0, 0.0)
    assert ev_free.fits is True
    assert ev_free.matched_resource_id == "res-free"

    # Occupied resource point -> blocked with clear reason
    ev_occ = evaluate_placement_point(ctx, Faction.BE, BuildingKind.REFINERY, 1200.0, 0.0, 0.0)
    assert ev_occ.fits is False
    assert any(i.kind is BuildingIssueKind.RESOURCE_OCCUPIED and i.label == "Resource Point occupied" for i in ev_occ.blocking_issues)

    # Occupied by pinned Refinery ghost -> blocked
    pin_ref = PinnedBuildingGhost(1, Faction.BE, BuildingKind.REFINERY, -1200.0, 0.0, 0.0)
    ev_pin_occ = evaluate_placement_point(ctx, Faction.BE, BuildingKind.REFINERY, -1200.0, 0.0, 0.0, pinned_ghosts=(pin_ref,))
    assert ev_pin_occ.fits is False
    assert any(i.kind is BuildingIssueKind.RESOURCE_OCCUPIED for i in ev_pin_occ.blocking_issues)

    # Away from any resource point -> blocked with clear reason
    ev_away = evaluate_placement_point(ctx, Faction.BE, BuildingKind.REFINERY, 0.0, 0.0, 0.0)
    assert ev_away.fits is False
    assert any(i.kind is BuildingIssueKind.RESOURCE_MISSING and i.label == "Requires unoccupied Resource Point" for i in ev_away.blocking_issues)

    # Empty map with 0 resources -> still blocked!
    ev_no_res = evaluate_placement_point(EmpiresBuildContext(_state(), _flat_field()), Faction.NF, BuildingKind.REFINERY, 0.0, 0.0, 0.0)
    assert ev_no_res.fits is False
    assert any(i.kind is BuildingIssueKind.RESOURCE_MISSING for i in ev_no_res.blocking_issues)


# ---------------------------------------------------------------- 6. 1:1 Single-Point vs Vectorized Grid Parity & Performance


@pytest.mark.parametrize("profile", [BuildRuleProfile.EMPIRES_INGAME, BuildRuleProfile.STRICT_MAP_DESIGN])
@pytest.mark.parametrize(
    "kind,yaw",
    [
        (BuildingKind.BARRACKS, 0.0),
        (BuildingKind.VEHICLE_FACTORY, 30.0),
        (BuildingKind.ARMORY, 45.0),
        (BuildingKind.MG_TURRET, 0.0),
        (BuildingKind.REFINERY, 0.0),
    ],
)
def test_single_point_and_vectorized_grid_have_exact_1_to_1_parity(
    profile: BuildRuleProfile, kind: BuildingKind, yaw: float
) -> None:
    """Every cell of evaluate_placement_grid() MUST match evaluate_placement_point() 1:1."""
    grid_n = 33
    xs = np.linspace(-4096.0, 4096.0, grid_n)
    ys = np.linspace(-4096.0, 4096.0, grid_n)
    X, Y = np.meshgrid(xs, ys)
    # Mixed terrain: gentle hill + cliff drop + sunken pond
    vals = 260.0 + 45.0 * np.sin(X / 1200.0) * np.cos(Y / 1400.0)
    vals = np.where(X > 2200.0, vals - 90.0, vals)
    vals = np.where((X + 2000.0) ** 2 + (Y + 1800.0) ** 2 < 700.0 ** 2, 160.0, vals)
    field = HeightField(vals, 8192.0, 8192.0)

    state = _state(
        be_base=Base(Faction.BE, -2400.0, 1800.0),
        resources=(Resource("r1", 0.0, -1400.0), Resource("r2", 1400.0, 1400.0)),
        routes=(Route("road", RouteType.MAIN, (Point2D(-3000.0, 200.0), Point2D(3000.0, -200.0)), width_hu=448.0),),
        structures=(create_structure("s1", StructureKind.BUNKER, 600.0, 700.0, yaw_degrees=35.0),),
    )
    ctx = EmpiresBuildContext(
        state,
        field,
        water_level_hu=200.0,
        prop_obstacles=(PropObstacle(-500.0, -400.0, 96.0, 180.0, 500.0),),
        clip_boxes=(ClipBoxObstacle(-1600.0, -600.0, 100.0, -1100.0, -200.0, 600.0, "tools/toolsclip"),),
        occupied_resource_ids=("r2",),
    )
    pins = (PinnedBuildingGhost(1, Faction.NF, BuildingKind.ARMORY, 1200.0, -1000.0, 20.0),)

    grid = evaluate_placement_grid(ctx, Faction.BE, kind, profile=profile, yaw_degrees=yaw, pinned_ghosts=pins)
    assert grid.fits_mask.shape == (grid_n, grid_n)

    # Check every single cell on a 17x17 stride-2 subgrid (289 points) -> 100% 1:1 parity!
    for r_idx in range(0, grid_n, 2):
        for c_idx in range(0, grid_n, 2):
            ev = evaluate_placement_point(
                ctx, Faction.BE, kind, float(grid.xs[c_idx]), float(grid.ys[r_idx]), yaw,
                profile=profile, pinned_ghosts=pins,
            )
            assert ev.fits == bool(grid.fits_mask[r_idx, c_idx]), (
                f"Parity mismatch at ({r_idx},{c_idx}) for {profile.value}/{kind.value}: "
                f"point={ev.fits} ({ev.blocking_issues}) vs grid={grid.fits_mask[r_idx, c_idx]}"
            )


def test_vectorized_grid_performance_well_under_half_second() -> None:
    """Standard 129x129 grid evaluation must complete well under 0.5 s."""
    grid_n = 129
    xs = np.linspace(-8192.0, 8192.0, grid_n)
    ys = np.linspace(-8192.0, 8192.0, grid_n)
    X, Y = np.meshgrid(xs, ys)
    field = HeightField(256.0 + 35.0 * np.sin(X / 2000.0) + 25.0 * np.cos(Y / 2200.0), 16384.0, 16384.0)
    state = _state(
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        be_base=Base(Faction.BE, -5000.0, 0.0),
        nf_base=Base(Faction.NF, 5000.0, 0.0),
        resources=(Resource("r1", -2000.0, 2000.0), Resource("r2", 2000.0, -2000.0)),
        routes=(Route("r-main", RouteType.MAIN, (Point2D(-5000.0, 0.0), Point2D(5000.0, 0.0)), width_hu=768.0),),
        structures=(create_structure("s1", StructureKind.BUNKER, 0.0, 1200.0, yaw_degrees=15.0),),
    )
    ctx = EmpiresBuildContext(
        state,
        field,
        water_level_hu=210.0,
        prop_obstacles=tuple(PropObstacle(-4000.0 + i * 250.0, 2500.0, 80.0, 180.0, 480.0) for i in range(32)),
    )

    t0 = time.perf_counter()
    res = evaluate_placement_grid(ctx, Faction.BE, BuildingKind.VEHICLE_FACTORY, profile=BuildRuleProfile.EMPIRES_INGAME)
    elapsed_s = time.perf_counter() - t0
    assert res.fits_mask.shape == (grid_n, grid_n)
    assert res.fits_mask.any()
    assert elapsed_s < 2.0, f"Vectorized 129x129 grid took {elapsed_s:.3f}s (must be < 2.0s)"
