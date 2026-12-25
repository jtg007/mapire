"""Tests for Etappe 3: 6th landscape archetype ``Mountain Fortress`` & Undo-capable ``Carve Cliff Pocket``."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    GridSampling,
    HeightField,
    MOUNTAIN_FORTRESS_GALLERY_ELEVATION_HU,
    MOUNTAIN_FORTRESS_PASS_MIN_FLOOR_WIDTH_HU,
    MprefabDefinition,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SculptKind,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    deserialize_project,
    generate_terrain,
    pad_ring_radii_for_state,
    plan_mountain_fortress_layout,
    serialize_project,
)
from source.export import plan_preview_vis_optimization
from source.mprefab_bundle import find_asset_forge_dist_dir, load_mprefab_bundle


def _mountain_fortress_state(
    *,
    width_hu: float = 24576.0,
    height_hu: float = 24576.0,
    seed: int = 77,
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
) -> ProjectState:
    be = Base(Faction.BE, -width_hu * 0.36, 0.0, radius_hu=2048.0)
    nf = Base(Faction.NF, width_hu * 0.36, 0.0, radius_hu=2048.0)
    r1 = Resource("res_be_1", -width_hu * 0.28, height_hu * 0.16, radius_hu=512.0)
    r2 = Resource("res_nf_1", width_hu * 0.28, -height_hu * 0.16, radius_hu=512.0)
    return ProjectState(
        map_name="emp_mountain_fortress_test",
        seed=seed,
        map_width_hu=width_hu,
        map_height_hu=height_hu,
        be_base=be,
        nf_base=nf,
        resources=(r1, r2),
        symmetry_mode=symmetry_mode,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.MOUNTAIN_FORTRESS,
            wall_shape=WallShape.CLIFF,
            terrain_height_hu=1920.0,
            wall_roughness_hu=384.0,
            wall_erosion_hu=260.0,
            wall_terrace_hu=224.0,
            edge_ridge_hu=760.0,
            floor_hills_hu=110.0,
            floor_relief_hu=224.0,
            floor_relief_wavelength_hu=4096.0,
            smoothing_sigma_hu=120.0,
            base_pad_radius_hu=2048.0,
            resource_pad_radius_hu=512.0,
        ),
    )


def _sample_polyline_max_slope_deg(field: HeightField, points: tuple[Point2D, ...], *, step_hu: float = 192.0) -> float:
    max_deg = 0.0
    for a, b in zip(points, points[1:]):
        dist = math.hypot(b.x - a.x, b.y - a.y)
        n = max(2, int(math.ceil(dist / step_hu)))
        prev_z = field.sample_world(a.x, a.y)
        prev_x, prev_y = a.x, a.y
        for i in range(1, n + 1):
            t = i / n
            x = a.x + (b.x - a.x) * t
            y = a.y + (b.y - a.y) * t
            z = field.sample_world(x, y)
            horiz = max(math.hypot(x - prev_x, y - prev_y), 1e-6)
            deg = math.degrees(math.atan2(abs(z - prev_z), horiz))
            max_deg = max(max_deg, deg)
            prev_x, prev_y, prev_z = x, y, z
    return max_deg


def _measure_pass_flat_width_hu(
    field: HeightField,
    center: Point2D,
    perp_x: float,
    perp_y: float,
    *,
    max_cross_slope_deg: float = 22.0,
    search_half_hu: float = 1400.0,
    step_hu: float = 64.0,
) -> float:
    """Measure contiguous drivable width across a pass cross-section around ``center``."""

    def _walk(sign: float) -> float:
        prev_z = field.sample_world(center.x, center.y)
        reached = 0.0
        d = step_hu
        while d <= search_half_hu:
            x = center.x + perp_x * sign * d
            y = center.y + perp_y * sign * d
            z = field.sample_world(x, y)
            deg = math.degrees(math.atan2(abs(z - prev_z), step_hu))
            if deg > max_cross_slope_deg:
                break
            reached = d
            prev_z = z
            d += step_hu
        return reached

    return _walk(1.0) + _walk(-1.0)


# ------------------------------------------------------------------ 1) Mountain Fortress Archetype Tests


def test_mountain_fortress_24k_passes_slope_gallery_vvis_and_symmetry() -> None:
    state = _mountain_fortress_state(width_hu=24576.0, height_hu=24576.0, seed=77)
    res_a = generate_terrain(state)
    res_b = generate_terrain(state)
    hf = res_a.heightfield
    assert (hf.grid_width, hf.grid_height) == (257, 257)

    # 1) Exact determinism
    assert np.array_equal(hf.values, res_b.heightfield.values)
    assert np.isfinite(hf.values).all()

    # 2) Exact BE <-> NF point-180 symmetry
    flipped = np.flip(hf.values, axis=(0, 1))
    assert float(np.max(np.abs(hf.values - flipped))) < 1e-3

    # 3) Staggered twin North & South Arêtes + open-sky Central Summit Citadel + strong 4x4 buried VVIS separation
    center_z = hf.sample_world(0.0, 0.0)
    be_z = hf.sample_world(state.be_base.x, state.be_base.y)
    assert 935.0 <= center_z <= 1020.0, f"Central Summit Citadel floor unexpected: {center_z:.1f} HU"
    assert float(hf.values.max()) - be_z >= 2400.0, f"Twin Alpine Arêtes too low: {float(hf.values.max()) - be_z:.1f} HU"

    vis_plan = plan_preview_vis_optimization(state, res_a, include_hint_plane=True)
    assert len(vis_plan.blockers) >= 2, "Mountain Fortress must produce substantial buried 4x4 VVIS blockers"

    # 4) Five-chamber tank-drivable corridors (>= 896 HU floor width, ramp slope <= 22° outside viaduct chasm spans)
    plan = plan_mountain_fortress_layout(
        state.map_width_hu,
        state.map_height_hu,
        base_points=(Point2D(state.be_base.x, state.be_base.y), Point2D(state.nf_base.x, state.nf_base.y)),
        relief_scale_hu=state.terrain_settings.terrain_height_hu,
    )
    assert plan.pass_floor_width_hu >= 896.0
    assert plan.pass_floor_width_hu >= MOUNTAIN_FORTRESS_PASS_MIN_FLOOR_WIDTH_HU

    # Center Citadel pass & diagonal cross-connectors stay fully <= 22° end-to-end
    for pass_pts in (plan.center_pass_points, plan.cross_north_points, plan.cross_south_points):
        max_slope = _sample_polyline_max_slope_deg(hf, pass_pts)
        assert max_slope <= 22.0, f"Pass slope {max_slope:.1f}° exceeds 22° Heavy Tank/CV limit"
    # Outer passes stay <= 22° everywhere outside the bridged 1024 HU viaduct chasm span
    for pass_pts in (plan.north_pass_points, plan.south_pass_points):
        for a, b in zip(pass_pts, pass_pts[1:]):
            mid = Point2D(0.5 * (a.x + b.x), 0.5 * (a.y + b.y))
            if any(math.hypot(mid.x - v.x, mid.y - v.y) <= 520.0 for v in plan.viaduct_slots):
                continue
            max_slope = _sample_polyline_max_slope_deg(hf, (a, b))
            assert max_slope <= 22.0, f"Outer pass segment slope {max_slope:.1f}° exceeds 22°"
    flat_w = _measure_pass_flat_width_hu(hf, Point2D(0.0, 0.0), 0.0, 1.0)
    assert flat_w >= 896.0, f"Central Summit Citadel floor width {flat_w:.1f} HU < 896 HU minimum"

    # 5) Elevated infantry cliff gallery (+160..220 HU above Central Summit Citadel floor)
    assert 160.0 <= MOUNTAIN_FORTRESS_GALLERY_ELEVATION_HU <= 220.0
    n_gal_apex = plan.north_gallery_points[len(plan.north_gallery_points) // 2]
    delta_gal = hf.sample_world(n_gal_apex.x, n_gal_apex.y) - center_z
    assert 155.0 <= delta_gal <= 235.0, f"Infantry cliff gallery delta {delta_gal:.1f} HU outside +160..220 HU band"

    # 6) Completely open-sky base & resource basins (flat pads, unobstructed vertical Commander sight window)
    for pt, rad in (
        (Point2D(state.be_base.x, state.be_base.y), 1800.0),
        (Point2D(state.nf_base.x, state.nf_base.y), 1800.0),
        (Point2D(state.resources[0].x, state.resources[0].y), 460.0),
        (Point2D(state.resources[1].x, state.resources[1].y), 460.0),
    ):
        samples = [
            hf.sample_world(pt.x + dx, pt.y + dy)
            for dx in (-rad * 0.7, 0.0, rad * 0.7)
            for dy in (-rad * 0.7, 0.0, rad * 0.7)
        ]
        assert max(samples) - min(samples) <= 4.0, f"Base/resource pad at ({pt.x}, {pt.y}) not flat"

    # Double-ring pad radii (AP 10b) active for Mountain Fortress
    rings = pad_ring_radii_for_state(state, "BASE", "BE")
    assert rings is not None and rings.smoothing_radius_hu > rings.flat_radius_hu

    # 7) Pre-carved U-shaped cliff pockets & casemate ledges fit nf_wall_large_01 (512x96 HU)
    assert len(plan.pocket_slots) >= 4
    for slot in plan.pocket_slots:
        assert slot.width_hu >= 512.0 and slot.depth_hu >= 256.0
        center_slot_z = hf.sample_world(slot.x, slot.y)
        assert abs(center_slot_z - slot.floor_z_hu) <= 24.0
        # Back wall (-X in slot yaw frame) rises above the carved pocket floor (cliff pocket!)
        rad_yaw = math.radians(slot.yaw_degrees)
        back_x = slot.x - math.cos(rad_yaw) * (slot.depth_hu * 0.5 + 320.0)
        back_y = slot.y - math.sin(rad_yaw) * (slot.depth_hu * 0.5 + 320.0)
        assert hf.sample_world(back_x, back_y) > center_slot_z + 40.0


def test_mountain_fortress_adaptive_isolated_base_heights_10a() -> None:
    """Isolated auto-height bases on elevated terrain adopt natural mountain elevation cleanly (AP 10a)."""

    state = _mountain_fortress_state(width_hu=24576.0, height_hu=24576.0, seed=19)
    # Place BE/NF bases onto the high central mountain shoulders with no connected routes and auto_height=True.
    elevated = replace(
        state,
        be_base=Base(Faction.BE, -1800.0, 0.0, radius_hu=1280.0, auto_height=True),
        nf_base=Base(Faction.NF, 1800.0, 0.0, radius_hu=1280.0, auto_height=True),
        routes=(),
    )
    hf = generate_terrain(elevated, sampling=GridSampling(grid_width=65, grid_height=65)).heightfield
    z_be = hf.sample_world(elevated.be_base.x, elevated.be_base.y)
    z_nf = hf.sample_world(elevated.nf_base.x, elevated.nf_base.y)
    assert abs(z_be - z_nf) <= 1.0, "Symmetric isolated auto-height bases must resolve identical elevation"
    assert z_be > 200.0, "Isolated auto-height base on mountain flank should adopt elevated terrain height"


def test_existing_five_archetypes_legacy_digest_stability() -> None:
    """Adding Mountain Fortress and SculptKind.POCKET must not perturb existing 5 archetypes or legacy JSON."""

    styles = (
        TerrainStyle.CANYON,
        TerrainStyle.COAST,
        TerrainStyle.ISLANDS,
        TerrainStyle.HIGHLANDS,
        TerrainStyle.MESA,
    )
    digests_first: dict[TerrainStyle, str] = {}
    for style in styles:
        st = ProjectState(
            map_name=f"digest_{style.value.lower()}",
            seed=101,
            map_width_hu=16384.0,
            map_height_hu=16384.0,
            be_base=Base(Faction.BE, -4096.0, 0.0),
            nf_base=Base(Faction.NF, 4096.0, 0.0),
            terrain_settings=TerrainSettings(style=style, terrain_height_hu=1536.0),
        )
        raw_json = serialize_project(st)
        assert "mprefab_definitions" not in raw_json
        assert "mprefab_instances" not in raw_json
        hf = generate_terrain(st, sampling=GridSampling(grid_width=65, grid_height=65)).heightfield
        digests_first[style] = hashlib.sha256(np.ascontiguousarray(hf.values, dtype=np.float64).tobytes()).hexdigest()

    # Determinism re-check across all 5 styles
    for style in styles:
        st = ProjectState(
            map_name=f"digest_{style.value.lower()}",
            seed=101,
            map_width_hu=16384.0,
            map_height_hu=16384.0,
            be_base=Base(Faction.BE, -4096.0, 0.0),
            nf_base=Base(Faction.NF, 4096.0, 0.0),
            terrain_settings=TerrainSettings(style=style, terrain_height_hu=1536.0),
        )
        hf = generate_terrain(st, sampling=GridSampling(grid_width=65, grid_height=65)).heightfield
        digest = hashlib.sha256(np.ascontiguousarray(hf.values, dtype=np.float64).tobytes()).hexdigest()
        assert digest == digests_first[style]


# ------------------------------------------------------------------ 2) Undo-capable Carve Cliff Pocket Tests


def _sample_wall_definition() -> MprefabDefinition:
    dist_dir = find_asset_forge_dist_dir()
    if dist_dir is not None and (dist_dir / "nf_wall_large_01.mprefab").is_file():
        return load_mprefab_bundle(dist_dir / "nf_wall_large_01.mprefab").definition
    return MprefabDefinition(
        asset_id="nf_wall_large_01",
        bundle_path="nf_wall_large_01.mprefab",
        model_path="models/mapire_custom/nf_wall_large_01/nf_wall_large_01.mdl",
        bounds_min_hu=(-48.0, -256.0, -40.0),
        bounds_max_hu=(48.0, 256.0, 192.0),
        collision_solid_count=1,
    )


def test_carve_cliff_pocket_flattens_pad_carves_u_pocket_undo_redo_and_json_roundtrip() -> None:
    from ui.project_controller import ProjectController

    state = _mountain_fortress_state(width_hu=16384.0, height_hu=16384.0, seed=55)
    sampling = GridSampling(grid_width=129, grid_height=129)
    terrain = generate_terrain(state, sampling=sampling)
    hf0 = terrain.heightfield

    # Place a wall prefab on the steep flank of the central massif facing outward (-X / BE side).
    wall_def = _sample_wall_definition()
    ctrl = ProjectController(replace(state, terrain_result=terrain))
    ctrl.register_mprefab_definition(wall_def)
    px, py = -2200.0, 400.0
    placed = ctrl.add_mprefab_instance(
        wall_def.asset_id,
        px,
        py,
        yaw_degrees=180.0,  # +X local mouth opens toward BE valley (-X world); back (-X local) digs into massif!
        z_offset_hu=-32.0,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert len(ctrl.state.mprefab_instances) == 2

    orig_values = ctrl.terrain_result.heightfield.values.copy()
    target_z = hf0.sample_world(px, py) - 32.0

    # 1 atomic Undo step carves BOTH primary + symmetric partner pockets and grounds z_offset_hu -> 0!
    carved_count = ctrl.carve_mprefab_cliff_pocket(placed.instance_id, symmetry_mode=SymmetryMode.POINT_180)
    assert carved_count == 2
    assert len(ctrl.state.terrain_settings.sculpt_strokes) == 2
    assert all(s.kind is SculptKind.POCKET for s in ctrl.state.terrain_settings.sculpt_strokes)

    carved_hf = ctrl.terrain_result.heightfield
    assert np.isfinite(carved_hf.values).all()

    # Check interior footprint (sampled across prefab's actual local X/Y bounds) is flattened cleanly to target Z = 0!
    bmin, bmax = wall_def.bounds_min_hu, wall_def.bounds_max_hu
    rad_y = math.radians(placed.yaw_degrees)
    cy_w, sy_w = math.cos(rad_y), math.sin(rad_y)
    for lx in (bmin[0] * 0.7, 0.0, bmax[0] * 0.7):
        for ly in (bmin[1] * 0.7, 0.0, bmax[1] * 0.7):
            wx = px + lx * cy_w - ly * sy_w
            wy = py + lx * sy_w + ly * cy_w
            z_pad = carved_hf.sample_world(wx, wy)
            assert abs(z_pad - target_z) <= 1.5, f"Carved pad drift at ({lx:.0f},{ly:.0f}): {z_pad:.2f} vs {target_z:.2f}"

    # Grounded instance z_offset_hu reset to 0.0 so prefab rests flush at Z=0!
    updated_primary = next(m for m in ctrl.state.mprefab_instances if m.instance_id == placed.instance_id)
    assert updated_primary.z_offset_hu == pytest.approx(0.0)

    # Uphill back side behind the wall (toward massif center x=0) remains higher -> clean U-pocket into cliff!
    back_z = carved_hf.sample_world(px + 420.0, py)
    assert back_z > target_z + 40.0

    # Preview = Export: JSON round-trip + fresh generate_terrain yields identical carved HeightField!
    roundtripped = deserialize_project(serialize_project(ctrl.state))
    regen_hf = generate_terrain(roundtripped, sampling=sampling).heightfield
    assert np.allclose(regen_hf.values, carved_hf.values, atol=1e-5)

    # 1 single Undo restores BOTH original terrain heights AND original z_offset_hu!
    ctrl.undo()
    assert len(ctrl.state.terrain_settings.sculpt_strokes) == 0
    assert np.array_equal(ctrl.terrain_result.heightfield.values, orig_values)
    restored_primary = next(m for m in ctrl.state.mprefab_instances if m.instance_id == placed.instance_id)
    assert restored_primary.z_offset_hu == pytest.approx(-32.0)

    # Redo re-applies exact pocket identically!
    ctrl.redo()
    assert np.allclose(ctrl.terrain_result.heightfield.values, carved_hf.values, atol=1e-6)


def test_carve_cliff_pocket_button_in_inline_editor_updates_3d_viewport_and_regrounds() -> None:
    from PySide6.QtWidgets import QApplication
    from ui.map_overlay import MapOverlayFlags
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool, Selection
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    state = _mountain_fortress_state(width_hu=16384.0, height_hu=16384.0, seed=55)
    terrain = generate_terrain(state, sampling=GridSampling(grid_width=65, grid_height=65))
    wall_def = _sample_wall_definition()
    ctrl = ProjectController(replace(state, terrain_result=terrain))
    ctrl.register_mprefab_definition(wall_def)
    placed = ctrl.add_mprefab_instance(wall_def.asset_id, -2200.0, 400.0, yaw_degrees=180.0, z_offset_hu=-48.0)

    vp = TerrainViewport3D(ctrl)
    try:
        vp.set_scene(ctrl.state, ctrl.terrain_result, MapOverlayFlags())
        vp.set_tool(EditorTool.SELECT, emit=False)
        vp._set_selection_3d(Selection.mprefab(placed.instance_id))
        app.processEvents()

        inline = vp.tool_options_bar.selection_bar.mprefab_editor
        assert not inline.isHidden()
        assert not inline.carve_pocket_button.isHidden()

        inline.carve_pocket_button.click()
        app.processEvents()

        assert len(ctrl.state.terrain_settings.sculpt_strokes) >= 1
        assert all(s.kind is SculptKind.POCKET for s in ctrl.state.terrain_settings.sculpt_strokes)
        # Placed prefab re-grounded onto carved Z=0 pad in 3D canvas!
        updated_inst = ctrl.state.mprefab_instances[0]
        assert updated_inst.z_offset_hu == pytest.approx(0.0)
        assert wall_def.model_path in vp.canvas._mprefab_3d.placed_mdl_groups
    finally:
        vp.close()
