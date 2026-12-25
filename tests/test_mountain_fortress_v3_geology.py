"""Native geology, anti-box organic variance, and bare-terrain VMF tests for 4-tier ``Mountain Fortress`` (v3)."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from core import (
    HeightField,
    Point2D,
    SymmetryMode,
    deserialize_project,
    ensure_valid,
    generate_terrain,
    serialize_project,
)
from core.terrain.mountain_fortress_v3_layout import (
    FOUR_TIER_ABYSS_KILL_VMF_Z_HU,
    FOUR_TIER_BASE_Z_HU,
    FOUR_TIER_GLACIER_Z_HU,
    FOUR_TIER_HIGH_PASS_Z_HU,
    FOUR_TIER_MID_PASS_Z_HU,
    FOUR_TIER_MID_SHOULDER_Z_HU,
    FOUR_TIER_SUMMIT_Z_HU,
    MOUNTAIN_FORTRESS_PROFILE_DEFAULT,
    MOUNTAIN_FORTRESS_PROFILE_FOUR_TIER,
    build_four_tier_mountain_fortress_state,
    four_tier_road_gorge_distance,
    plan_four_tier_alpine_layout,
)
from core.agent_guardians import run_studio_guardians_for_vmf
from source.alpine_env_pack import ALPINE_MOON_GLACIER_ICE_MATERIAL
from source.empires_starter import build_empires_starter_document
from source.export import write_vmf_file
from source.skybox_assets import gui_starter_profile
from tools.mcp_warm_session import WarmMapireSession
from ui.workspace_coordinator import WorkspaceCoordinator


def _sample_polyline_max_slope_deg(
    field: HeightField,
    points: tuple[Point2D, ...],
    gorges,
    *,
    step_hu: float = 160.0,
) -> float:
    max_slope = 0.0
    for a, b in zip(points, points[1:]):
        seg_len = math.hypot(b.x - a.x, b.y - a.y)
        steps = max(2, int(math.ceil(seg_len / step_hu)))
        prev_xy: tuple[float, float] | None = None
        prev_z: float | None = None
        for idx in range(steps + 1):
            t = idx / steps
            x = a.x + (b.x - a.x) * t
            y = a.y + (b.y - a.y) * t
            g_dist = float(
                four_tier_road_gorge_distance(
                    np.array([x], dtype=np.float64),
                    np.array([y], dtype=np.float64),
                    gorges,
                )[0]
            )
            in_gorge = g_dist < max((g.half_width_hu for g in gorges), default=420.0) * 1.35
            if in_gorge:
                prev_xy = None
                prev_z = None
                continue
            z = float(field.sample_world(x, y))
            if prev_xy is not None and prev_z is not None:
                ds = math.hypot(x - prev_xy[0], y - prev_xy[1])
                if ds > 1e-3:
                    slope = math.degrees(math.atan2(abs(z - prev_z), ds))
                    if slope > max_slope:
                        max_slope = slope
            prev_xy = (x, y)
            prev_z = z
    return max_slope


def _measure_displacement_seam_error(doc) -> tuple[int, float, dict[str, int], list[float]]:
    verts_by_xy: dict[tuple[float, float], list[float]] = {}
    mat_counts: dict[str, int] = {}
    steep_alphas: list[float] = []
    terrain_disp_count = 0

    for solid in doc.world.solids:
        for side in solid.sides:
            disp = side.displacement
            if disp is None:
                continue
            mat = side.material.lower()
            mat_counts[mat] = mat_counts.get(mat, 0) + 1
            if "skybox3d" in mat:
                continue
            terrain_disp_count += 1
            dim = (1 << int(disp.power)) + 1
            all_x = [pt.x for s in solid.sides for pt in s.plane]
            all_y = [pt.y for s in solid.sides for pt in s.plane]
            min_x, max_x = min(all_x), max(all_x)
            min_y, max_y = min(all_y), max(all_y)
            sx, sy, sz = disp.start_position.x, disp.start_position.y, disp.start_position.z
            dx_step = (max_x - min_x) / float(dim - 1)
            dy_step = (max_y - min_y) / float(dim - 1)
            z_grid = np.zeros((dim, dim), dtype=np.float64)
            a_grid = np.zeros((dim, dim), dtype=np.float64)
            flip_x = abs(sx - max_x) < abs(sx - min_x)
            flip_y = abs(sy - max_y) < abs(sy - min_y)
            for r in range(dim):
                for c in range(dim):
                    n = disp.normals[r][c]
                    d_val = float(disp.distances[r][c])
                    wx = (max_x - c * dx_step if flip_x else min_x + c * dx_step) + n.x * d_val
                    wy = (max_y - r * dy_step if flip_y else min_y + r * dy_step) + n.y * d_val
                    wz = sz + float(disp.elevation) + n.z * d_val
                    z_grid[r, c] = wz
                    a_grid[r, c] = float(disp.alphas[r][c]) if disp.alphas is not None else 0.0
                    if r in (0, dim - 1) or c in (0, dim - 1):
                        key = (round(wx, 1), round(wy, 1))
                        verts_by_xy.setdefault(key, []).append(wz)
            gy, gx = np.gradient(z_grid, dy_step, dx_step)
            slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
            steep_mask = slope_deg > 34.0
            if bool(steep_mask.any()):
                steep_alphas.extend(a_grid[steep_mask].tolist())

    max_seam = 0.0
    for zs in verts_by_xy.values():
        if len(zs) > 1:
            err = max(zs) - min(zs)
            if err > max_seam:
                max_seam = err
    return terrain_disp_count, max_seam, mat_counts, steep_alphas


@pytest.fixture(scope="module")
def four_tier_bundle(tmp_path_factory: pytest.TempPathFactory):
    state = ensure_valid(
        build_four_tier_mountain_fortress_state(
            seed=77,
            width_hu=24576.0,
            height_hu=24576.0,
            symmetry_mode=SymmetryMode.POINT_180,
            map_name="emp_mountain_fortress_v3_test",
            populate_structures=False,
        )
    )
    terrain = generate_terrain(state)
    committed = replace(state, terrain_result=terrain)
    profile = replace(gui_starter_profile(committed), populate_structures=False)
    build_res = build_empires_starter_document(committed, terrain, profile=profile)
    assert build_res.success and build_res.document is not None
    doc = build_res.document
    out_dir = tmp_path_factory.mktemp("mf_v3_bare")
    vmf_path = out_dir / "emp_mountain_fortress_v3_test.vmf"
    write_vmf_file(doc, vmf_path, overwrite=True)
    vmf_text = vmf_path.read_text(encoding="utf-8")
    plan = plan_four_tier_alpine_layout(
        committed.map_width_hu,
        committed.map_height_hu,
        base_points=(Point2D(committed.be_base.x, committed.be_base.y), Point2D(committed.nf_base.x, committed.nf_base.y)),
        relief_scale_hu=max(float(committed.terrain_settings.terrain_height_hu), 1536.0),
    )
    return {
        "state": committed,
        "terrain": terrain,
        "plan": plan,
        "doc": doc,
        "vmf_path": vmf_path,
        "vmf_text": vmf_text,
    }


def test_four_tier_symmetry_determinism_and_serialization(four_tier_bundle) -> None:
    state = four_tier_bundle["state"]
    field = four_tier_bundle["terrain"].heightfield
    vals = field.values

    # Exact 180-degree point symmetry
    sym_err = float(np.max(np.abs(vals - vals[::-1, ::-1])))
    assert sym_err < 1e-3, f"Expected exact 180° point symmetry, got max diff {sym_err:.6f} HU"

    # Strict determinism on repeated generation
    regen = generate_terrain(replace(state, terrain_result=None))
    h1 = hashlib.sha256(vals.tobytes()).hexdigest()
    h2 = hashlib.sha256(regen.heightfield.values.tobytes()).hexdigest()
    assert h1 == h2

    # Serialization round-trip preserves four_tier_alpine while default stays omitted
    raw_v3 = serialize_project(replace(state, terrain_result=None))
    parsed_v3 = json.loads(raw_v3)
    assert parsed_v3["terrain_settings"]["geology_profile"] == MOUNTAIN_FORTRESS_PROFILE_FOUR_TIER
    rt = deserialize_project(raw_v3)
    assert rt.terrain_settings.geology_profile == MOUNTAIN_FORTRESS_PROFILE_FOUR_TIER

    default_state = replace(
        state,
        terrain_result=None,
        terrain_settings=replace(state.terrain_settings, geology_profile=MOUNTAIN_FORTRESS_PROFILE_DEFAULT),
    )
    parsed_def = json.loads(serialize_project(default_state))
    assert "geology_profile" not in parsed_def["terrain_settings"]


def test_four_tier_elevation_levels_and_viaduct_gorges(four_tier_bundle) -> None:
    state = four_tier_bundle["state"]
    field = four_tier_bundle["terrain"].heightfield
    z_off = float(state.export_z_offset_hu)

    def vmf_z(x: float, y: float) -> float:
        return float(field.sample_world(x, y)) + z_off

    # Tier 0: Incised Glacier Canyon (SW & NE) ~1400 VMF Z
    for gx, gy in ((-4600.0, -4850.0), (4600.0, 4850.0)):
        assert abs(vmf_z(gx, gy) - (FOUR_TIER_GLACIER_Z_HU + z_off)) <= 60.0

    # Tier 1: Enclosed Glacial Cirques (West BE & East NF) ~1704 VMF Z
    for bx, by in ((state.be_base.x, state.be_base.y), (state.nf_base.x, state.nf_base.y)):
        assert abs(vmf_z(bx, by) - (FOUR_TIER_BASE_Z_HU + z_off)) <= 16.0

    # Tier 2: Stepped Mid-Pass Terrace (~2040) + Natural Rock Shoulders (~2168)
    for mx, my in ((-4350.0, 550.0), (4350.0, -550.0)):
        assert abs(vmf_z(mx, my) - (FOUR_TIER_MID_PASS_Z_HU + z_off)) <= 64.0
    for sx, sy in ((-3500.0, 2550.0), (3500.0, -2550.0)):
        assert abs(vmf_z(sx, sy) - (FOUR_TIER_MID_SHOULDER_Z_HU + z_off)) <= 64.0

    # Tier 3A: Exposed High-Pass Cornices (~2320) & deep viaduct gorges (< 1050 kill plane)
    for hx, hy in ((-4150.0, 6550.0), (4150.0, -6550.0), (-2850.0, 6920.0), (2850.0, -6920.0)):
        z_hp = vmf_z(hx, hy)
        assert abs(z_hp - (FOUR_TIER_HIGH_PASS_Z_HU + z_off)) <= 56.0
        # ~920 HU drop down to glacier canyon
        assert z_hp - vmf_z(-4600.0, -4850.0) >= 840.0

    for gorge in four_tier_bundle["plan"].viaduct_gorges:
        z_gorge = vmf_z(gorge.crossing_xy.x, gorge.crossing_xy.y)
        assert z_gorge < FOUR_TIER_ABYSS_KILL_VMF_Z_HU - 300.0, (
            f"Viaduct gorge {gorge.gorge_id} Z_VMF={z_gorge:.1f} must plunge below abyss kill Z=1050"
        )

    # Tier 3B: Central Summit Massif Plateau (0, 0) ~2480 VMF Z
    assert abs(vmf_z(0.0, 0.0) - (FOUR_TIER_SUMMIT_Z_HU + z_off)) <= 48.0


def test_enclosed_u_cirque_headwall_and_safe_peak_ceiling(four_tier_bundle) -> None:
    state = four_tier_bundle["state"]
    field = four_tier_bundle["terrain"].heightfield
    z_off = float(state.export_z_offset_hu)
    base_z = float(field.sample_world(state.be_base.x, state.be_base.y))

    # Every back-arc angle behind BE (130°..230°) and NF (-50°..+50°) must rise >= +750 HU above base
    for bx, by, deg_start, deg_end in (
        (state.be_base.x, state.be_base.y, 130, 230),
        (state.nf_base.x, state.nf_base.y, -50, 50),
    ):
        for deg in range(deg_start, deg_end + 1, 10):
            rad = math.radians(deg)
            ray_max = -1e9
            for r in np.linspace(2100.0, 4400.0, 18):
                px = bx + float(r) * math.cos(rad)
                py = by + float(r) * math.sin(rad)
                if field.min_x_hu + 64.0 <= px <= field.max_x_hu - 64.0 and field.min_y_hu + 64.0 <= py <= field.max_y_hu - 64.0:
                    ray_max = max(ray_max, float(field.sample_world(px, py)))
            relief = ray_max - base_z
            assert relief >= 750.0, f"U-cirque headwall at {deg}° only rises +{relief:.1f} HU (need >= +750 HU)"

    # Global peak stays well below Source VBSP safe ceiling
    max_vmf_z = float(field.values.max()) + z_off
    assert max_vmf_z <= 5120.0, f"Peaks too high for safe hull budget: {max_vmf_z:.1f} HU"


def test_all_pass_roads_under_14_deg_and_eight_natural_ridge_saddles(four_tier_bundle) -> None:
    field = four_tier_bundle["terrain"].heightfield
    plan = four_tier_bundle["plan"]

    assert len(plan.roads) == 7
    for road in plan.roads:
        slope = _sample_polyline_max_slope_deg(field, road.points_xy, plan.viaduct_gorges)
        assert slope <= 14.0, f"Road {road.road_id} exceeded 14.0° slope cap: {slope:.2f}°"

    assert len(plan.ridge_saddles) == 8
    for saddle in plan.ridge_saddles:
        assert 520.0 <= saddle.thickness_hu <= 640.0
        cx, cy = saddle.center_xy.x, saddle.center_xy.y
        pass_z = float(field.sample_world(cx, cy))
        # Unit vector along the natural mountain ridge crest flanking the saddle notch
        rx = saddle.ridge_p1_xy.x - saddle.ridge_p0_xy.x
        ry = saddle.ridge_p1_xy.y - saddle.ridge_p0_xy.y
        rlen = max(math.hypot(rx, ry), 1.0)
        ux, uy = rx / rlen, ry / rlen
        left_peak = max(float(field.sample_world(cx + ux * d, cy + uy * d)) for d in (700.0, 950.0, 1200.0))
        right_peak = max(float(field.sample_world(cx - ux * d, cy - uy * d)) for d in (700.0, 950.0, 1200.0))
        assert left_peak - pass_z >= 260.0, f"Saddle {saddle.saddle_id} left rock cheek too low: +{left_peak - pass_z:.1f}"
        assert right_peak - pass_z >= 260.0, f"Saddle {saddle.saddle_id} right rock cheek too low: +{right_peak - pass_z:.1f}"


def test_organic_non_rectangular_geology_anti_sdf_box_and_non_donut_summit(four_tier_bundle) -> None:
    field = four_tier_bundle["terrain"].heightfield
    vals = field.values
    dx = field.world_width_hu / float(vals.shape[1] - 1)
    dy = field.world_height_hu / float(vals.shape[0] - 1)
    gy, gx = np.gradient(vals, dy, dx)
    grad_mag = np.hypot(gx, gy)
    slope_deg = np.degrees(np.arctan(grad_mag))

    # 1. Non-rectangularity: wall normals must NOT cluster at 0°/90° axis-aligned box directions
    wall_mask = (slope_deg >= 22.0) & (vals > FOUR_TIER_GLACIER_Z_HU - 100.0)
    assert int(wall_mask.sum()) > 5000
    theta = np.arctan2(gy[wall_mask], gx[wall_mask])
    oblique_energy = float(np.mean(np.sin(2.0 * theta) ** 2))
    assert oblique_energy >= 0.42, (
        f"Suspicious axis-aligned box walls detected (oblique_energy={oblique_energy:.3f} < 0.42)"
    )

    # 2. Organic curvature roughness on ridges/walls (flat SDF planes have near-zero Laplacian variance)
    lap = (
        vals[:-2, 1:-1] + vals[2:, 1:-1] + vals[1:-1, :-2] + vals[1:-1, 2:]
        - 4.0 * vals[1:-1, 1:-1]
    )
    wall_lap_std = float(np.std(lap[wall_mask[1:-1, 1:-1]]))
    assert wall_lap_std >= 35.0, (
        f"Wall geometry too smooth/planar like SDF boxes (lap_std={wall_lap_std:.2f} HU < 35.0)"
    )

    # 3. Central summit massif (0, 0) must be a multi-peaked rocky massif, NOT a flat circular donut ring
    ring_zs = np.array(
        [
            float(field.sample_world(2100.0 * math.cos(math.radians(a)), 2100.0 * math.sin(math.radians(a))))
            for a in range(0, 360, 5)
        ],
        dtype=np.float64,
    )
    assert float(np.std(ring_zs)) >= 120.0, f"Central massif ring looks too circular/donut-like (std={np.std(ring_zs):.1f})"
    assert float(ring_zs.max() - ring_zs.min()) >= 400.0


def test_bare_terrain_vmf_seams_splatting_entities_and_guardians(four_tier_bundle) -> None:
    doc = four_tier_bundle["doc"]
    vmf_path = four_tier_bundle["vmf_path"]

    # 1. Exact 0.0 HU displacement seams + physical splatting (ice/rock, roads, steep rock)
    from source.alpine_env_pack import is_alpine_moon_env_available

    disp_count, max_seam, mat_counts, steep_alphas = _measure_displacement_seam_error(doc)
    assert disp_count == 1024
    assert max_seam <= 1e-3, f"Displacement seam crack detected: {max_seam:.4f} HU"
    if is_alpine_moon_env_available():
        assert mat_counts.get(ALPINE_MOON_GLACIER_ICE_MATERIAL.lower(), 0) >= 6, (
            f"Expected >= 6 glacier-ice tiles on Tier 0 floor, got {mat_counts}"
        )
        assert any("blend_alpine_snow_road_01" in m for m in mat_counts), f"Missing alpine road blend in {mat_counts}"
    else:
        assert any("blend_alpine_snow_rock_seamless" in m for m in mat_counts), f"Missing alpine rock blend in {mat_counts}"
        assert any("blend_alpine_snow_road_seamless" in m for m in mat_counts), f"Missing alpine road blend in {mat_counts}"
    assert steep_alphas and float(np.median(steep_alphas)) >= 200.0, (
        f"Steep walls >34° should expose alpine_slate_01 rock (median alpha={np.median(steep_alphas):.1f})"
    )

    # 2. Bare terrain entities: 0 buildings, 0 prop_static, 0 resource nodes, exact 2 spawns, abyss kill <= 1050
    by_class: dict[str, list] = {}
    for ent in doc.entities:
        by_class.setdefault(ent.classname.lower(), []).append(ent)

    assert "prop_static" not in by_class
    assert "emp_resource_point" not in by_class
    assert not any(cls.startswith(("emp_building_", "emp_imp_", "emp_nf_")) for cls in by_class)
    assert len(by_class.get("emp_info_params", [])) == 1
    assert len(by_class.get("emp_info_player_imp", [])) == 1
    assert len(by_class.get("emp_info_player_nf", [])) == 1

    # Abyss kill volume reaches Z_VMF = 1050.0
    hurts = by_class.get("trigger_hurt", [])
    assert len(hurts) == 1
    assert dict(hurts[0].properties).get("targetname") == "emp_mf_abyss_kill"
    hurt_zs = [pt.z for solid in hurts[0].solids for side in solid.sides for pt in side.plane]
    assert abs(max(hurt_zs) - FOUR_TIER_ABYSS_KILL_VMF_Z_HU) <= 1.0

    # Hard Source Engine Rules: env_fog_controller master + safe farz + 1:1 sky_camera fog
    fog = dict(by_class["env_fog_controller"][0].properties)
    sky_cam = dict(by_class["sky_camera"][0].properties)
    assert fog.get("fogenable") == "1"
    assert fog.get("spawnflags") == "1"
    assert float(fog.get("farz", "0")) >= 49152.0
    assert float(sky_cam.get("fogstart", "-1")) == float(fog.get("fogstart", "-2"))
    assert float(sky_cam.get("fogend", "-1")) == float(fog.get("fogend", "-2"))

    # 3. Studio Guardians: SEALED_OK, 0 void leaks, 0 areaportal leaks, 0 VIS splitters
    coord = WorkspaceCoordinator()
    backend = coord.vmf_editing.open_scene(vmf_path, build_preview_package=False).backend
    guardians = run_studio_guardians_for_vmf(backend)
    summary = guardians["summary"]
    assert summary["has_void_leak"] is False
    assert summary["areaportal_leak_count"] == 0
    assert summary["vis_splitter_count"] == 0
    assert summary["total_issues"] == 0


def test_warm_mcp_load_or_generate_four_tier_bare_terrain(tmp_path: Path) -> None:
    session = WarmMapireSession()
    out_vmf = tmp_path / "nested_v3" / "emp_mountain_fortress_v3.vmf"
    res = session.load_or_generate(
        archetype="mountain_fortress",
        seed=77,
        width_hu=24576.0,
        height_hu=24576.0,
        map_name="emp_mountain_fortress_v3",
        geology_profile="four_tier_alpine",
        populate_structures=False,
        bare_terrain=True,
        export_vmf_path=str(out_vmf),
    )
    assert res["ok"] is True
    assert res["mode"] == "generated_and_loaded"
    assert res["workflow"] == "vmf_overlay"
    assert res["geology_profile"] == "four_tier_alpine"
    assert res["populate_structures"] is False
    assert out_vmf.is_file()
    assert not out_vmf.with_suffix(".mapire.json").exists()
    scene = session.get_scene_and_pockets()
    assert scene["pockets"] == []
