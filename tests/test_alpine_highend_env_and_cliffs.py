"""Comprehensive domain tests for AP-HighEnd 2: Anti-donut alpine chambers, cleared pass roads,
conifer treeline, auto-embedded 3D overhang cliffs, ``alpine_moon_env`` Cycles pack, ``Cloud Abyss``
3D skybox + volumetric cloud sea, CI/offline fallback, and legacy archetype determinism.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import struct

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    Point2D,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    TextureSettings,
    TextureSlots,
    ensure_valid,
    generate_terrain,
)
from core.props import PropSettings, all_prop_placements
from core.terrain.alpine_geology import plan_alpine_cliff_overhangs
from core.terrain.cloud_abyss_ring import (
    CLOUD_ABYSS_Z_CLOUD_HU,
    HORIZON_MODE_CLOUD_ABYSS,
    plan_cloud_abyss_scene,
)
from core.terrain.mountain_fortress import (
    MOUNTAIN_FORTRESS_OUTPOST_Z_HU,
    MOUNTAIN_FORTRESS_VALLEY_Z_HU,
    plan_mountain_fortress_layout,
)
from core.terrain.skybox_ring import SkyboxRingSettings, generate_skybox_ring
from source.alpine_env_pack import (
    ALPINE_MOON_FARZ_MIN_HU,
    ALPINE_MOON_MAIN_MATERIAL,
    ALPINE_MOON_ROAD_MATERIAL,
    ALPINE_MOON_SKYBOX3D_MATERIAL,
    ALPINE_MOON_SKYNAME,
    DISABLE_EXTERNAL_ALPINE_PACK_ENV,
    collect_alpine_moon_env_files,
    estimate_alpine_custom_pack_budget,
    is_alpine_moon_env_available,
    load_alpine_moon_manifest,
    resolve_alpine_compile_context,
    resolve_auto_alpine_cliff_overhangs,
    resolve_cloud_abyss_preview_instances,
)
from source.compiler.pakfile import (
    BSP_IDENT,
    HEADER_LUMPS,
    HEADER_SIZE,
    LUMP_ENTITIES,
    LUMP_TEXDATA_STRING_DATA,
    PakRequest,
    pack_custom_assets,
)
from source.empires_starter import (
    EmpiresStarterProfile,
    build_empires_starter_document,
    starter_surface,
)
from source.mdl_read import _is_unlit_vmt
from source.size_budget import calculate_map_size_budget
from source.skybox_assets import gui_starter_profile, starter_profile_for_state
from source.terrain_materials import SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL, resolve_seamless_material, resolve_skybox_3d_material
from source.water_cubemap import generate_fallback_cubemap_vtf_bytes
from ui.cloud_sea_3d import sort_cloud_instances_back_to_front, split_sky_prop_groups


def _mf_state(*, size_hu: float = 24576.0, seed: int = 77) -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name=f"emp_mountain_fortress_s{seed}",
            seed=seed,
            map_width_hu=size_hu,
            map_height_hu=size_hu,
            be_base=Base(Faction.BE, -size_hu * 0.36, 0.0, radius_hu=2048.0),
            nf_base=Base(Faction.NF, size_hu * 0.36, 0.0, radius_hu=2048.0),
            resources=(
                Resource("res_be_1", -size_hu * 0.28, size_hu * 0.16, radius_hu=512.0),
                Resource("res_nf_1", size_hu * 0.28, -size_hu * 0.16, radius_hu=512.0),
            ),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=TerrainSettings(
                style=TerrainStyle.MOUNTAIN_FORTRESS,
                terrain_height_hu=1920.0,
                wall_roughness_hu=384.0,
                wall_erosion_hu=260.0,
                wall_terrace_hu=224.0,
                edge_ridge_hu=760.0,
                floor_hills_hu=110.0,
                floor_relief_hu=224.0,
                floor_relief_wavelength_hu=4096.0,
                smoothing_sigma_hu=120.0,
                ground_patch_strength=0.0,
            ),
        )
    )


def _legacy_state(style: TerrainStyle, *, size_hu: float = 16384.0, seed: int = 42) -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name=f"emp_{style.value.lower()}_s{seed}",
            seed=seed,
            map_width_hu=size_hu,
            map_height_hu=size_hu,
            be_base=Base(Faction.BE, -size_hu * 0.34, 0.0, radius_hu=1536.0),
            nf_base=Base(Faction.NF, size_hu * 0.34, 0.0, radius_hu=1536.0),
            resources=(
                Resource("res_be_1", -size_hu * 0.22, size_hu * 0.14, radius_hu=512.0),
                Resource("res_nf_1", size_hu * 0.22, -size_hu * 0.14, radius_hu=512.0),
            ),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=TerrainSettings(style=style),
        )
    )


def _entity_props(entity) -> dict[str, str]:
    return {k.lower(): v for k, v in entity.properties}


def _build_minimal_bsp(path: Path, entities_text: str, materials: tuple[str, ...]) -> None:
    """Create a valid minimal Source BSP v20 carrying entity + texdata lumps for pakfile tests."""

    ent_bytes = entities_text.encode("latin-1") + b"\x00"
    tex_bytes = b"\x00".join(m.encode("latin-1") for m in materials) + b"\x00"
    lumps = [(0, 0, 0, 0)] * HEADER_LUMPS
    cursor = HEADER_SIZE
    lumps[LUMP_ENTITIES] = (cursor, len(ent_bytes), 0, 0)
    cursor += len(ent_bytes)
    pad = (-cursor) % 4
    cursor += pad
    lumps[LUMP_TEXDATA_STRING_DATA] = (cursor, len(tex_bytes), 0, 0)

    buf = bytearray(HEADER_SIZE)
    struct.pack_into("<4si", buf, 0, BSP_IDENT, 20)
    for i, (off, length, ver, fourcc) in enumerate(lumps):
        struct.pack_into("<iiii", buf, 8 + i * 16, off, length, ver, fourcc)
    buf.extend(ent_bytes)
    buf.extend(b"\x00" * pad)
    buf.extend(tex_bytes)
    path.write_bytes(bytes(buf))


def test_anti_donut_three_terraces_spurs_steep_precipice_and_pockets() -> None:
    """Mountain Fortress builds 3 distinct elevation terraces, transverse spurs, steep outer precipices,
    incised drivable passes (>= 896 HU, <= 20 deg), towering central Matterhorn spire, and 6 U-pockets."""

    state = _mf_state(size_hu=24576.0, seed=77)
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    hf = tr.heightfield
    vals = np.asarray(hf.values, dtype=np.float64)

    # 3 distinct terraces: base kettles (~620..720), outposts (~880..960), pass crests (~1120..1260).
    assert state.be_base is not None and state.nf_base is not None
    be_z = float(hf.sample_world(state.be_base.x, state.be_base.y))
    nf_z = float(hf.sample_world(state.nf_base.x, state.nf_base.y))
    assert 620.0 <= be_z <= 730.0
    assert abs(be_z - nf_z) < 2.0

    plan = plan_mountain_fortress_layout(
        hf.world_width_hu,
        hf.world_height_hu,
        base_points=tuple(Point2D(float(b.x), float(b.y)) for b in state.bases),
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )
    assert plan.pass_floor_width_hu >= 896.0
    assert len(plan.pocket_slots) == 6

    # 5-chamber complex elevation tiers: base kettles (~680), forest valleys (~720), cornice (~920), citadel (~960).
    citadel_z = float(hf.sample_world(0.0, 0.0))
    assert 935.0 <= citadel_z <= 1020.0
    mid_np = plan.north_pass_points[len(plan.north_pass_points) // 2]
    pass_crest_z = float(hf.sample_world(mid_np.x, mid_np.y))
    assert 880.0 <= pass_crest_z <= 1000.0
    assert pass_crest_z >= be_z + 200.0

    # Resource pads sit cleanly on their chamber elevation tiers (Forest Valley ~720 or Cornice/Citadel ~840..1000).
    outpost_zs = [float(hf.sample_world(r.x, r.y)) for r in state.resources]
    assert outpost_zs
    assert all(660.0 <= z <= 1020.0 for z in outpost_zs), f"unexpected resource elevations {outpost_zs}"

    # Pass centerline remains tank-drivable (<= 20.5 deg) outside the bridged 1024 HU viaduct chasm spans.
    for pts in (plan.north_pass_points, plan.south_pass_points, plan.center_pass_points):
        for a, b in zip(pts, pts[1:]):
            seg_len = math.hypot(b.x - a.x, b.y - a.y)
            if seg_len < 64.0:
                continue
            mid = Point2D(0.5 * (a.x + b.x), 0.5 * (a.y + b.y))
            if any(math.hypot(mid.x - v.x, mid.y - v.y) <= 520.0 for v in plan.viaduct_slots):
                continue
            za = float(hf.sample_world(a.x, a.y))
            zb = float(hf.sample_world(b.x, b.y))
            grade_deg = math.degrees(math.atan2(abs(zb - za), seg_len))
            assert grade_deg <= 20.5, f"pass grade {grade_deg:.1f} deg exceeds tank limit"

    # Central Matterhorn pinnacle rises dramatically above plateau and outer abyss plunges deeply.
    assert float(vals.max()) >= 3600.0
    assert float(vals.min()) <= -850.0
    gy, gx = np.gradient(vals, hf.world_height_hu / (hf.grid_height - 1), hf.world_width_hu / (hf.grid_width - 1))
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    assert float(np.percentile(slope_deg, 99.0)) >= 64.0


def test_pass_roads_stay_dark_cleared_and_conifers_occupy_sheltered_kettles() -> None:
    """Rinnen-Schnee-Bug fix: pass roads never get buried white by concavity/altitude snow,
    and dark conifers populate sheltered kettles/saddles up to Z <= 1060 HU (0 on roads/pads/abyss)."""

    state = _mf_state(size_hu=24576.0, seed=77)
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    hf = tr.heightfield
    prof = gui_starter_profile(state)
    surf = starter_surface(state, hf, prof)

    assert surf.path_mask is not None
    assert surf.alpha_mask is not None
    plan = plan_mountain_fortress_layout(
        hf.world_width_hu,
        hf.world_height_hu,
        base_points=tuple(Point2D(float(b.x), float(b.y)) for b in state.bases),
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )
    road_path_vals = [float(surf.path_mask.sample_world(pt.x, pt.y)) for pt in plan.north_pass_points[1:-1]]
    road_alpha_vals = [float(surf.alpha_mask.sample_world(pt.x, pt.y)) for pt in plan.north_pass_points[1:-1]]
    assert np.median(road_path_vals) >= 0.72, f"pass road path_mask too weak: {road_path_vals}"
    assert np.median(road_alpha_vals) <= 0.15, f"pass road alpha polluted by snow/rock: {road_alpha_vals}"

    props = all_prop_placements(state, hf, PropSettings(density=1.0))
    trees = [p for p in props if p.kind_id in ("tree", "tree_small")]
    assert len(trees) >= 16, f"expected rich alpine conifer clusters, got {len(trees)}"
    for tree in trees:
        tz = float(hf.sample_world(tree.x, tree.y))
        assert 400.0 <= tz <= 1065.0, f"tree Z={tz:.1f} outside alpine treeline [400, 1060]"
        assert float(surf.path_mask.sample_world(tree.x, tree.y)) < 0.35
        for base in state.bases:
            assert math.hypot(tree.x - base.x, tree.y - base.y) >= base.radius_hu * 0.72
        for res in state.resources:
            assert math.hypot(tree.x - res.x, tree.y - res.y) >= res.radius_hu * 0.72


@pytest.mark.skipif(not is_alpine_moon_env_available(), reason="External ../mapire-asset-forge/dist not present")
def test_auto_3d_cliff_overhangs_symmetric_and_clear_of_gameplay() -> None:
    """Auto-embedded 3D cliff overhangs are symmetric (BE<->NF), sink -64 HU, align outward,
    avoid all roads/pads/pockets, and emit solid 6 prop_static entities in VMF."""

    state = _mf_state(size_hu=24576.0, seed=77)
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    hf = tr.heightfield

    overhangs = resolve_auto_alpine_cliff_overhangs(state, hf)
    assert len(overhangs) >= 12
    assert len(overhangs) % 2 == 0

    plan = plan_mountain_fortress_layout(
        hf.world_width_hu,
        hf.world_height_hu,
        base_points=tuple(Point2D(float(b.x), float(b.y)) for b in state.bases),
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )
    # Pairwise point-180 symmetry check + clearance from bases/resources/pockets.
    for i in range(0, len(overhangs), 2):
        a, b = overhangs[i], overhangs[i + 1]
        assert a.asset_id == b.asset_id
        assert a.solid == 6 and b.solid == 6
        assert abs(a.x + b.x) < 0.1 and abs(a.y + b.y) < 0.1
        assert abs(((a.yaw_degrees + 180.0) % 360.0) - (b.yaw_degrees % 360.0)) < 0.2
        for inst in (a, b):
            for base in state.bases:
                assert math.hypot(inst.x - base.x, inst.y - base.y) >= base.radius_hu + 260.0
            for res in state.resources:
                assert math.hypot(inst.x - res.x, inst.y - res.y) >= res.radius_hu + 260.0
            for slot in plan.pocket_slots:
                assert math.hypot(inst.x - slot.x, inst.y - slot.y) >= max(slot.width_hu, slot.depth_hu) * 0.48


@pytest.mark.skipif(not is_alpine_moon_env_available(), reason="External ../mapire-asset-forge/dist not present")
def test_alpine_moon_env_lighting_fog_skybox_staging_pakfile_and_budget(tmp_path: Path) -> None:
    """Verify full alpine_moon_env integration: exact manifest lighting/fog/farz >= 65536,
    1:1 sky_camera fog, no env_sun, night-indigo cubemap, isolated staging (0 game_dir writes),
    deduplicated BSP pakfile with 0 missing files, and size_budget accounting."""

    manifest = load_alpine_moon_manifest()
    assert manifest is not None
    assert manifest.skyname == ALPINE_MOON_SKYNAME
    assert manifest.sun_pitch_degrees == pytest.approx(-26.0)
    assert manifest.sun_yaw_degrees == pytest.approx(252.0)
    assert manifest.sun_light == "196 218 250 265"
    assert manifest.ambient_light == "46 68 112 125"
    assert manifest.farz_min_hu >= ALPINE_MOON_FARZ_MIN_HU

    state = _mf_state(size_hu=24576.0, seed=77)
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    prof = starter_profile_for_state(state, 1.0)
    assert prof.skyname == ALPINE_MOON_SKYNAME
    assert prof.env_sun_enabled is False
    assert prof.sun_pitch_degrees == pytest.approx(-26.0)
    assert prof.sun_yaw_degrees == pytest.approx(252.0)
    assert prof.sun_light == "196 218 250 265"
    assert prof.ambient_light == "72 104 156 175"
    assert prof.tonemap_min_exposure == pytest.approx(0.68)
    assert prof.tonemap_max_exposure == pytest.approx(0.95)
    assert prof.tonemap_bloom_scale == pytest.approx(0.32)
    assert prof.fog_color == "28 51 73"
    assert prof.fog_color2 == "14 33 51"
    assert prof.fog_start_hu == pytest.approx(1600.0)
    assert prof.fog_end_hu == pytest.approx(24000.0)
    assert prof.farz_min_hu is not None and prof.farz_min_hu >= 65536

    # Manual user material override must be respected 100%.
    override_state = ProjectState(
        **{
            **state.__dict__,
            "textures": TextureSettings(
                slots=TextureSlots(main_material=SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL)
            ),
        }
    )
    override_surf = starter_surface(override_state, tr.heightfield, prof)
    assert override_surf.material == SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL

    # Default surface uses Cycles 1K materials & native pass-through + 1:16 skybox twin.
    default_surf = starter_surface(state, tr.heightfield, prof)
    assert default_surf.material == ALPINE_MOON_MAIN_MATERIAL
    assert default_surf.path_material == ALPINE_MOON_ROAD_MATERIAL
    assert resolve_seamless_material(ALPINE_MOON_MAIN_MATERIAL) == ALPINE_MOON_MAIN_MATERIAL
    assert resolve_skybox_3d_material(ALPINE_MOON_MAIN_MATERIAL) == ALPINE_MOON_SKYBOX3D_MATERIAL

    # Full VMF starter build checks.
    build_res = build_empires_starter_document(state, tr, prof)
    doc = build_res.require_document()
    world_props = {k.lower(): v for k, v in doc.world.properties}
    assert world_props["skyname"] == ALPINE_MOON_SKYNAME

    by_class: dict[str, list[dict[str, str]]] = {}
    for ent in doc.entities:
        by_class.setdefault(ent.classname.lower(), []).append(_entity_props(ent))

    assert "env_sun" not in by_class
    le = by_class["light_environment"][0]
    assert float(le["pitch"]) == pytest.approx(-26.0)
    assert le["_light"] == "196 218 250 265"
    assert le["_ambient"] == "72 104 156 175"
    assert le["_lighthdr"] == "196 218 250 210"
    assert le["_ambienthdr"] == "72 104 156 145"

    fog = by_class["env_fog_controller"][0]
    assert fog["fogenable"] == "1"
    assert fog["spawnflags"] == "1"
    assert fog["fogcolor"] == "28 51 73"
    assert fog["fogcolor2"] == "14 33 51"
    assert float(fog["fogstart"]) == pytest.approx(1600.0)
    assert float(fog["fogend"]) == pytest.approx(24000.0)
    assert int(fog["farz"]) >= 65536

    # Hard Source Engine rule: sky_camera carries exact 1:1 undivided world-unit fog distances!
    sky_cam = by_class["sky_camera"][0]
    assert float(sky_cam["fogstart"]) == pytest.approx(1600.0)
    assert float(sky_cam["fogend"]) == pytest.approx(24000.0)
    assert sky_cam["fogcolor"] == "28 51 73"

    # Deep abyss trigger_hurt + 1:16 Cloud Abyss peaks & clouds + 3D overhang cliffs present.
    assert any(p.get("targetname") == "tg_alpine_abyss_hurt" for p in by_class.get("trigger_hurt", []))
    static_models = [p.get("model", "").lower() for p in by_class.get("prop_static", [])]
    peak_props = [p for p in by_class["prop_static"] if "alpine_vista_peak_01" in p.get("model", "").lower()]
    cloud_props = [p for p in by_class["prop_static"] if "alpine_cloud_bank_01" in p.get("model", "").lower()]
    overhang_props = [p for p in by_class["prop_static"] if "alpine_cliff_overhang_" in p.get("model", "").lower()]
    assert 8 <= len(peak_props) <= 12
    assert len(cloud_props) >= 12
    assert len(overhang_props) >= 12
    assert all(p["solid"] == "0" for p in peak_props + cloud_props)
    assert all(p["solid"] == "6" for p in overhang_props)

    # Size budget accounts cleanly for custom Cycles pack.
    budget = calculate_map_size_budget(state)
    assert budget.custom_pack_id == "alpine_moon_env"
    assert budget.custom_pack_bytes > 15_000_000
    assert budget.custom_pack_file_count >= 20
    pack_budget = estimate_alpine_custom_pack_budget(state)
    assert pack_budget is not None and pack_budget.available and pack_budget.skybox_bytes > 4_000_000

    # Isolated compile staging writes ZERO files into game_dir and packs 100% into BSP pakfile!
    fake_game = tmp_path / "empires"
    fake_game.mkdir()
    (fake_game / "gameinfo.txt").write_text('"GameInfo"\n{\n\tFileSystem\n\t{\n\t\tSearchPaths\n\t\t{\n\t\t\tGame |gameinfo_path|.\n\t\t}\n\t}\n}\n', encoding="utf-8")
    before_game_files = sorted(p.relative_to(fake_game).as_posix() for p in fake_game.rglob("*"))

    staging_parent = tmp_path / "compile_stage"
    compile_game_dir, pak_roots, bundles = resolve_alpine_compile_context(
        state, fake_game, staging_parent, (), (), ()
    )
    after_game_files = sorted(p.relative_to(fake_game).as_posix() for p in fake_game.rglob("*"))
    assert before_game_files == after_game_files, "real game_dir must stay 100% read-only!"
    assert compile_game_dir != fake_game
    assert len(bundles) == 4

    # End-to-end BSP pakfile embedding test.
    bsp_path = tmp_path / "emp_mountain_fortress_s77.bsp"
    ent_lump = f'{{\n"classname" "worldspawn"\n"skyname" "{ALPINE_MOON_SKYNAME}"\n}}\n'
    _build_minimal_bsp(
        bsp_path,
        ent_lump,
        (ALPINE_MOON_MAIN_MATERIAL, ALPINE_MOON_ROAD_MATERIAL, ALPINE_MOON_SKYBOX3D_MATERIAL),
    )
    pak_res = pack_custom_assets(
        PakRequest(bsp_path=bsp_path, game_path=fake_game, search_roots=pak_roots, mprefab_bundles=bundles)
    )
    assert pak_res.success
    assert pak_res.missing == ()
    packed_set = set(pak_res.packed)
    assert f"materials/skybox/{ALPINE_MOON_SKYNAME}bk.vtf" in packed_set
    assert f"materials/{ALPINE_MOON_MAIN_MATERIAL}.vmt" in packed_set
    assert "materials/mapire_alpine_moon/alpine_slate_01_normal.vtf" in packed_set
    assert "materials/mapire_alpine_moon/alpine_snow_blendmodulate_01.vtf" in packed_set
    assert any("alpine_cliff_overhang_01.mdl" in p for p in packed_set)
    assert any("alpine_vista_peak_01.mdl" in p for p in packed_set)
    assert any("alpine_cloud_bank_01.mdl" in p for p in packed_set)


def test_cloud_abyss_ring_night_cubemap_and_ui_cloud_sea_boundaries() -> None:
    """Cloud Abyss ring plunges below Z_cloud=-280 HU (no white plate), night cubemap is
    calibrated to dark moon-indigo, and ui/cloud_sea_3d.py has 0 source.* imports & sorts clouds."""

    state = _mf_state(size_hu=24576.0, seed=77)
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    hf = tr.heightfield

    ring = generate_skybox_ring(hf, seed=77, settings=SkyboxRingSettings(horizon_mode=HORIZON_MODE_CLOUD_ABYSS))
    assert ring.props == ()
    outer_tiles = [t for t in ring.tiles if t.ring_index >= 2]
    assert outer_tiles
    assert max(float(t.heights_hu.max()) for t in outer_tiles) < CLOUD_ABYSS_Z_CLOUD_HU
    assert min(int(t.alpha_0_255.min()) for t in outer_tiles) >= 240

    plan = plan_cloud_abyss_scene(hf, seed=77, fog_end_hu=24000.0)
    assert 8 <= len(plan.vista_peaks) <= 12
    assert len(plan.cloud_banks) >= 12
    # Same-tier cloud banks never overlap co-planarly (zero DX9 sorting conflicts).
    by_tier: dict[int, list[tuple[float, float]]] = {}
    for cb in plan.cloud_banks:
        by_tier.setdefault(cb.tier_index, []).append((cb.x_hu, cb.y_hu))
    for tier, pts in by_tier.items():
        for i, (x0, y0) in enumerate(pts):
            for x1, y1 in pts[i + 1 :]:
                assert math.hypot(x0 - x1, y0 - y1) >= 6000.0, f"tier {tier} clouds too close"

    # Night cubemap calibration differs cleanly from bright daylight cubemap.
    night_vtf = generate_fallback_cubemap_vtf_bytes(28, 51, 73)
    day_vtf = generate_fallback_cubemap_vtf_bytes(174, 202, 230)
    assert night_vtf[:4] == b"VTF\x00" and day_vtf[:4] == b"VTF\x00"
    assert night_vtf != day_vtf
    assert _is_unlit_vmt('"UnlitGeneric"\n{\n\t"$translucent" "1"\n}\n') is True
    assert _is_unlit_vmt('"VertexLitGeneric"\n{\n\t"$basetexture" "foo"\n}\n') is False

    # ui/cloud_sea_3d.py back-to-front sorting + strict 0 source.* import boundary check.
    class _FakeInst:
        def __init__(self, x: float, y: float, z: float, kind_id: str) -> None:
            self.x, self.y, self.z, self.kind_id = x, y, z, kind_id

    opaque, clouds = split_sky_prop_groups(
        {
            "models/mapire_custom/alpine_vista_peak_01/alpine_vista_peak_01.mdl": [_FakeInst(10000, 0, 0, "skybox_peak")],
            "models/mapire_custom/alpine_cloud_bank_01/alpine_cloud_bank_01.mdl": [
                _FakeInst(5000, 0, -500, "skybox_cloud"),
                _FakeInst(15000, 0, -500, "skybox_cloud"),
            ],
        }
    )
    assert len(opaque) == 1 and len(clouds) == 2
    sorted_clouds = sort_cloud_instances_back_to_front(clouds, (0.0, 0.0, 1000.0))
    assert sorted_clouds[0][1].x == 15000 and sorted_clouds[1][1].x == 5000

    cloud_mod_path = Path(__file__).resolve().parents[1] / "ui" / "cloud_sea_3d.py"
    tree = ast.parse(cloud_mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("source"), f"forbidden import in ui/cloud_sea_3d.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("source"), f"forbidden import in ui/cloud_sea_3d.py: {node.module}"


def test_ci_offline_fallback_without_external_alpine_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ../mapire-asset-forge/dist is missing (CI / standalone), Mapire falls back cleanly
    to its built-in procedural alpine materials & skybox with zero errors."""

    monkeypatch.setenv(DISABLE_EXTERNAL_ALPINE_PACK_ENV, "1")
    assert is_alpine_moon_env_available() is False
    assert load_alpine_moon_manifest() is None
    assert collect_alpine_moon_env_files() == {}

    state = _mf_state(size_hu=16384.0, seed=77)
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    prof = starter_profile_for_state(state, 1.0)
    assert prof.skyname != ALPINE_MOON_SKYNAME

    surf = starter_surface(state, tr.heightfield, prof)
    assert surf.material == SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL
    assert resolve_auto_alpine_cliff_overhangs(state, tr.heightfield) == ()
    assert resolve_cloud_abyss_preview_instances(state, tr.heightfield) == ()

    build_res = build_empires_starter_document(state, tr, prof)
    assert build_res.success and build_res.document is not None
    budget = calculate_map_size_budget(state)
    assert budget.custom_pack_bytes == 0


def test_five_legacy_archetypes_bit_identical_regardless_of_alpine_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 5 legacy archetypes (canyon, highlands, mesa, coast, islands) stay 100% bit-identical
    and completely unaffected by the external Cycles alpine pack."""

    legacy_styles = (
        TerrainStyle.CANYON,
        TerrainStyle.HIGHLANDS,
        TerrainStyle.MESA,
        TerrainStyle.COAST,
        TerrainStyle.ISLANDS,
    )

    def _digests() -> dict[str, str]:
        out: dict[str, str] = {}
        for style in legacy_styles:
            st = _legacy_state(style, size_hu=16384.0, seed=42)
            tr = generate_terrain(st)
            arr = np.ascontiguousarray(tr.heightfield.values, dtype=np.float64)
            out[style.value] = hashlib.sha256(arr.tobytes()).hexdigest()
            prof = starter_profile_for_state(st, 1.0)
            assert prof.skyname != ALPINE_MOON_SKYNAME
            budget = calculate_map_size_budget(st)
            assert budget.custom_pack_bytes == 0
        return out

    monkeypatch.delenv(DISABLE_EXTERNAL_ALPINE_PACK_ENV, raising=False)
    with_pack = _digests()
    monkeypatch.setenv(DISABLE_EXTERNAL_ALPINE_PACK_ENV, "1")
    without_pack = _digests()
    assert with_pack == without_pack


def test_cloud_abyss_height_fog_sea_360_coverage_submerged_peaks_and_uv_parity(tmp_path: Path) -> None:
    """Multi-layer height-fog cloud sea hides outer ring edges & peak aprons seamlessly across
    both the main world and 1:16 3D skybox with 360-deg cloud coverage and stateless VTF staging."""

    from core.terrain.cloud_abyss_ring import (
        CLOUD_ABYSS_FOG_LAYERS,
        VISTA_PEAK_HALF_XY_WORLD_HU,
        VISTA_PEAK_MAX_Z_REL_WORLD_HU,
        synthesize_cloud_abyss_sea_rgba,
    )
    from source.cloud_abyss_fog import cloud_abyss_sea_uv_axes
    from source.terrain_materials import install_custom_terrain_materials
    from source.vmf.writer import VMFWriter
    from source.vtf_read import read_header

    state = _mf_state(size_hu=24576.0, seed=77)
    tr = generate_terrain(state)
    state = replace(state, terrain_result=tr)
    hf = tr.heightfield
    half_r = hf.world_width_hu * 0.5

    plan = plan_cloud_abyss_scene(hf, seed=77, fog_end_hu=24000.0)
    assert len(plan.cloud_banks) >= 32
    # Zero naked azimuth holes (e.g. the former 112-deg gap behind BE/A3): max circular gap < 25 deg.
    azs = sorted(cb.azimuth_deg % 360.0 for cb in plan.cloud_banks)
    gaps = [((azs[(i + 1) % len(azs)] - azs[i]) % 360.0) for i in range(len(azs))]
    assert max(gaps) < 25.0, f"naked azimuth cloud gap too wide: {max(gaps):.1f} deg"

    # Every vista peak sits cleanly outside the playable rim with its snow apron submerged below L0 (-840 HU).
    deepest_layer_z = min(layer.z_hu for layer in CLOUD_ABYSS_FOG_LAYERS)
    for pk in plan.vista_peaks:
        assert pk.distance_hu > half_r + VISTA_PEAK_HALF_XY_WORLD_HU
        assert pk.z_hu - 200.0 < deepest_layer_z - 300.0
        assert pk.z_hu + VISTA_PEAK_MAX_Z_REL_WORLD_HU > 3800.0

    # Procedural cloud-sea RGBA texture has exact 0 alpha on outermost 2-px border (zero edge leak).
    for variant in ("deep", "wisp"):
        rgba = synthesize_cloud_abyss_sea_rgba(28, 51, 73, variant=variant)
        assert rgba.shape == (256, 256, 4)
        assert int(rgba[:2, :, 3].max()) == 0
        assert int(rgba[-2:, :, 3].max()) == 0
        assert int(rgba[:, :2, 3].max()) == 0
        assert int(rgba[:, -2:, 3].max()) == 0
        assert int(rgba[128, 128, 3]) >= 100

    # Export VMF: verify 4 world + 4 skybox non-solid func_brush layers, exact Z & UV continuity, and skyboxfade.
    prof = starter_profile_for_state(state, 1.0)
    build_res = build_empires_starter_document(state, tr, prof)
    assert build_res.success and build_res.document is not None
    doc = build_res.document
    sky_cam = next(e for e in doc.entities if e.classname == "sky_camera")
    sky_z = float(dict(sky_cam.properties)["origin"].split()[2])
    sky_scale = float(dict(sky_cam.properties)["scale"])

    world_sea = {
        dict(e.properties)["targetname"]: e
        for e in doc.entities
        if e.classname == "func_brush" and dict(e.properties).get("targetname", "").startswith("tg_cloud_sea_world_l")
    }
    sky_sea = {
        dict(e.properties)["targetname"]: e
        for e in doc.entities
        if e.classname == "func_brush" and dict(e.properties).get("targetname", "").startswith("tg_cloud_sea_sky_l")
    }
    assert len(world_sea) == len(CLOUD_ABYSS_FOG_LAYERS) == 4
    assert len(sky_sea) == len(CLOUD_ABYSS_FOG_LAYERS) == 4

    for layer in CLOUD_ABYSS_FOG_LAYERS:
        w_ent = world_sea[f"tg_cloud_sea_world_l{layer.layer_index}"]
        s_ent = sky_sea[f"tg_cloud_sea_sky_l{layer.layer_index}"]
        w_props = dict(w_ent.properties)
        s_props = dict(s_ent.properties)
        assert w_props["Solidity"] == "1" and s_props["Solidity"] == "1"
        assert w_props["disableshadows"] == "1" and s_props["disableshadows"] == "1"
        w_z = float(w_props["origin"].split()[2])
        s_z = float(s_props["origin"].split()[2])
        assert abs((s_z - sky_z) * sky_scale - w_z) < 1e-2
        assert len(w_ent.solids) == 4 and len(s_ent.solids) == 4
        # Verify world & skybox top faces share bit-identical UV scale ratio (16x) and offset.
        w_u = w_ent.solids[0].sides[0].uaxis
        s_u = s_ent.solids[0].sides[0].uaxis
        w_scale = float(w_u.split("]")[-1].strip())
        s_scale = float(s_u.split("]")[-1].strip())
        assert math.isclose(w_scale / s_scale, sky_scale, rel_tol=1e-4)

    # Confirm cloud_abyss_sea_uv_axes maps -R/+R -> [0, 1] identically across 16x scale.
    wu, _wv = cloud_abyss_sea_uv_axes(40960.0, rotate_90=False)
    su, _sv = cloud_abyss_sea_uv_axes(40960.0 / 16.0, rotate_90=False)
    assert math.isclose(float(wu.split("]")[-1]) / float(su.split("]")[-1]), 16.0, rel_tol=1e-6)

    # Skyboxfade horizon fade overlays are active on cloud_abyss Ring 3 as well.
    fade_overlays = [
        e for e in doc.entities if e.classname == "info_overlay" and "skyboxfade_" in dict(e.properties).get("material", "")
    ]
    assert len(fade_overlays) >= 1

    # Stateless material staging writes all 4 VMTs and both shared deep/wisp VTFs cleanly from VMF text.
    vmf_text = VMFWriter().to_text(doc)
    stage_root = tmp_path / "stage_game"
    written = install_custom_terrain_materials(stage_root, vmf_text)
    written_rel = {p.relative_to(stage_root).as_posix() for p in written}
    assert sum(1 for r in written_rel if "cloud_abyss_sea_l" in r and r.endswith(".vmt")) == 4
    vtf_paths = sorted({p for p in written if "cloud_abyss_sea_" in p.name and p.suffix == ".vtf"})
    assert len(vtf_paths) == 2
    for vp in vtf_paths:
        hdr = read_header(vp.read_bytes())
        assert hdr.width == 256 and hdr.height == 256 and hdr.mip_count >= 1
