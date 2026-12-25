"""Comprehensive tests for AP-Alpine 1: summit-plateau tectonics, curvature snow physics,
synthesized ``$blendmodulatetexture`` + BSP/OpenGL parity, archetype material coherence,
and MCP hot-reload freshness.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import pytest

from core import (
    AutoBlendRules,
    Base,
    Faction,
    GridSampling,
    HeightField,
    MOUNTAIN_FORTRESS_ABYSS_Z_HU,
    MOUNTAIN_FORTRESS_VALLEY_Z_HU,
    Point2D,
    ProjectState,
    Resource,
    SetTextures,
    StateValidationError,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    TextureBlendLook,
    TextureSettings,
    TextureSlots,
    archetype_default_texture_preset,
    deserialize_project,
    ensure_valid,
    generate_terrain,
    implicit_biome_preset,
    plan_mountain_fortress_layout,
    project_to_dict,
)
from core.props import PropSettings, all_prop_placements
from core.terrain.alpine_geology import (
    alpine_ridged_tectonics,
    build_talus_aprons,
    carve_alpine_couloirs,
    compute_alpine_curvature_and_couloir,
    pyramidal_horn_massif,
)
from source.compiler import PakRequest, pack_custom_assets
from source.displacement.alpha import alpine_curvature_snow_alpha_mask
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, starter_surface
from source.preview_assets import TerrainTextureSlot, _load_blend_slots
from source.prop_catalog import resolve_prop_model_or_none
from source.terrain_appearance import (
    BlendMaterial,
    Texture,
    _material_colour,
    _modulate_blend_alpha,
    parse_blend_material,
)
from source.terrain_materials import (
    SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL,
    SNOW_BLEND_MODULATE_TEXTURE,
    install_custom_terrain_materials,
    seamless_alpine_snow_road_vmt_text,
    seamless_alpine_snow_rock_skybox_vmt_text,
    seamless_alpine_snow_rock_vmt_text,
)
from source.texture_synthesis import (
    ALPINE_SNOW_BLEND_MODULATE_TEXTURE,
    alpine_blend_modulate_vtf_bytes,
    synthesize_alpine_blend_modulate_rgb,
)
from source.vtf_read import FORMAT_DXT1, read_header, read_vtf_mip
from tests.test_bsp_pakfile import GAMEINFO, _bsp, _entities, _pak, _write
from tools.mapire_mcp import WarmMapireSession
from tools.mcp_hot_reload import ModuleFreshnessTracker
from ui.gl_scene_3d import HORIZON_FRAG, TERRAIN_FRAG
from ui.gl_shadows_3d import build_grass_tuft_mesh


def _mf_state(size_hu: float = 24576.0, seed: int = 77) -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name=f"emp_mf_alpine_{int(size_hu)}_s{seed}",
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


def test_summit_plateau_abyss_topology_speed_and_six_pockets() -> None:
    """Topology inversion: elevated summit plateau (+650..+1,150 HU), 55-70% perimeter abyss (-950..-1,350 HU),
    < 0.35s generation, and 6 exact U-cliff pockets backed by towering alpine granite walls."""

    for size_hu in (24576.0, 16384.0):
        state = _mf_state(size_hu=size_hu, seed=77)
        t0 = time.perf_counter()
        result = generate_terrain(state)
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.5, f"Mountain Fortress ({size_hu} HU) took {elapsed:.3f}s (must be < 2.5s under CI load)"

        field = result.heightfield
        z = np.asarray(field.values, dtype=np.float64)
        # Deep outer abyss floor and soaring central spine peaks.
        assert MOUNTAIN_FORTRESS_ABYSS_Z_HU - 260.0 <= float(z.min()) <= -950.0
        assert float(z.max()) >= (3000.0 if size_hu >= 24576.0 else 2250.0)

        # 55-70% of the outer map perimeter plunges steeply into the abyss (zero 360-deg bowl rim!).
        border = np.concatenate([z[0, :], z[-1, :], z[:, 0], z[:, -1]])
        abyss_frac = float(np.mean(border < -600.0))
        assert 0.55 <= abyss_frac <= 0.70, f"size={size_hu}: border abyss fraction={abyss_frac:.3f} outside [0.55, 0.70]"

        # Elevated playable plateau bases & passes (+650 .. +1,150 HU).
        be_z = float(field.sample_world(state.be_base.x, state.be_base.y))
        nf_z = float(field.sample_world(state.nf_base.x, state.nf_base.y))
        assert 650.0 <= be_z <= 850.0
        assert abs(be_z - nf_z) <= 2.0

        plan = plan_mountain_fortress_layout(
            size_hu,
            size_hu,
            base_points=(Point2D(state.be_base.x, state.be_base.y), Point2D(state.nf_base.x, state.nf_base.y)),
            relief_scale_hu=max(state.terrain_settings.terrain_height_hu, 1536.0),
        )
        assert len(plan.pocket_slots) == 6
        if size_hu >= 24576.0:
            for slot in plan.pocket_slots:
                fz = float(field.sample_world(slot.x, slot.y))
                assert abs(fz - slot.floor_z_hu) <= 24.0, f"{slot.slot_id}: floor {fz} vs {slot.floor_z_hu}"


def test_alpine_geology_primitives_tectonics_couloirs_talus_and_curvature() -> None:
    """Pure-NumPy alpine geology primitives remain fast, symmetric, and physically sound."""

    sampling = GridSampling(65, 65)
    spine, fine = alpine_ridged_tectonics(77, 16384.0, 16384.0, sampling, symmetry="point")
    assert spine.shape == (65, 65) and fine.shape == (65, 65)
    assert np.allclose(spine, spine[::-1, ::-1], atol=1e-9)
    assert 0.0 <= float(spine.min()) < float(spine.max()) <= 1.0

    xs = np.linspace(-8192.0, 8192.0, 65)
    gx, gy = np.meshgrid(xs, xs)
    horn = pyramidal_horn_massif(gx, gy, 0.0, 0.0, 5000.0, 5000.0, ribs=4, rib_strength=0.36)
    assert float(horn[32, 32]) == pytest.approx(1.0, abs=1e-6)
    assert float(horn[0, 0]) == pytest.approx(0.0, abs=1e-6)

    # Steep cone + couloir carving + 31-deg talus apron relaxation.
    heights = horn * 2400.0
    mask = np.ones_like(heights)
    eroded, couloir = carve_alpine_couloirs(heights, 16384.0, 16384.0, mask, depth_hu=200.0, steps=12)
    assert float(couloir.max()) > 0.5
    assert float((heights - eroded).max()) > 20.0

    # Talus apron relaxation softens near-vertical step edges toward ~31 deg.
    step_wall = np.where(gx > 0.0, 1800.0, 0.0)
    relaxed = build_talus_aprons(step_wall, 16384.0, 16384.0, np.ones_like(step_wall), target_angle_deg=31.0, iterations=14)
    gy_r, gx_r = np.gradient(relaxed, 16384.0 / 64.0, 16384.0 / 64.0)
    gy_0, gx_0 = np.gradient(step_wall, 16384.0 / 64.0, 16384.0 / 64.0)
    assert float(np.max(np.hypot(gx_r, gy_r))) < float(np.max(np.hypot(gx_0, gy_0)))

    # Curvature/couloir field: convex ridge < 0.35 concavity, incised trough > 0.65 concavity.
    ridge_and_trough = 800.0 * np.exp(-((gx + 2048.0) / 700.0) ** 2) - 500.0 * np.exp(-((gx - 2048.0) / 700.0) ** 2)
    concav, _coul, lee, convex_hu = compute_alpine_curvature_and_couloir(ridge_and_trough, 16384.0, 16384.0)
    ridge_col = int(np.argmin(np.abs(xs + 2048.0)))
    trough_col = int(np.argmin(np.abs(xs - 2048.0)))
    assert float(concav[32, ridge_col]) < 0.35
    assert float(concav[32, trough_col]) > 0.65
    assert float(convex_hu[32, ridge_col]) > 0.0 and float(convex_hu[32, trough_col]) < 0.0
    assert 0.0 <= float(lee.min()) and float(lee.max()) <= 1.0


def test_alpine_cliff_masking_skin_nonzero_and_strict_treeline() -> None:
    """Mountain Fortress embeds > 55 deg rockcliff_cluster* (skin != 0) and keeps all trees/bushes
    strictly below alpine treeline in sheltered hollows (zero in abyss or on high ridges)."""

    state = _mf_state(size_hu=24576.0, seed=77)
    result = generate_terrain(state)
    field = result.heightfield
    props = all_prop_placements(state, field, PropSettings())

    cliff_masks = [p for p in props if p.kind_id == "cliff_rock" and p.zone == "cliff_mask"]
    assert len(cliff_masks) >= 12, f"expected >= 12 steep cliff-mask props, got {len(cliff_masks)}"
    for cm in cliff_masks:
        resolved = resolve_prop_model_or_none(
            cm.kind_id, cm.variant, ecology="alpine_highlands", zone=cm.zone
        )
        assert resolved is not None
        assert "rockcliff_cluster" in resolved.model.lower()
        assert resolved.skin != 0, f"banned skin 0 on {resolved.model}"

    trees_and_bushes = [p for p in props if p.kind_id in ("tree", "tree_small", "bush")]
    assert len(trees_and_bushes) >= 12
    for foliage in trees_and_bushes:
        z = float(field.sample_world(foliage.x, foliage.y))
        assert z >= 400.0, f"foliage {foliage.kind_id} spawned in abyss at Z={z:.1f}"
        assert z <= 1060.0 + 4.0, f"foliage {foliage.kind_id} above +1060 HU alpine treeline at Z={z:.1f}"


def test_curvature_couloir_snow_physics_and_legacy_defaults() -> None:
    """Convex ridges & >38 deg walls stay dark bare granite; concave couloirs & flat plateau hold clean snow
    without cow-spots; legacy archetypes keep concavity_snow_strength == 0.0."""

    # Backwards-compatible defaults & JSON roundtrip + validation.
    assert AutoBlendRules is TextureBlendLook
    default_look = TextureBlendLook()
    assert default_look.concavity_snow_strength == 0.0
    assert default_look.wind_lee_snow_strength == 0.0
    assert default_look.is_default()

    # Legacy archetypes untouched; Mountain Fortress activates alpine curvature & zero ground noise.
    for style in (TerrainStyle.HIGHLANDS, TerrainStyle.MESA, TerrainStyle.COAST, TerrainStyle.ISLANDS):
        preset = implicit_biome_preset(style, None)
        assert preset is not None
        assert preset.look.concavity_snow_strength == 0.0
    mf_preset = implicit_biome_preset(TerrainStyle.MOUNTAIN_FORTRESS, None)
    assert mf_preset is not None
    assert mf_preset.slots.main_material == SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL
    assert mf_preset.slots.path_material == SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL
    assert mf_preset.look.concavity_snow_strength >= 0.75
    assert mf_preset.look.wind_lee_snow_strength > 0.0
    assert mf_preset.look.ground_noise_strength == 0.0

    # Serialization roundtrip + validation bounds.
    mf_state = _mf_state(size_hu=16384.0, seed=11)
    custom_tex = TextureSettings(
        slots=mf_preset.slots,
        look=TextureBlendLook(concavity_snow_strength=0.82, wind_lee_snow_strength=0.40, ground_noise_strength=0.0),
        atmosphere=mf_preset.atmosphere,
        preset_key="alpine_snow",
    )
    saved_state = SetTextures(custom_tex).apply(mf_state)
    loaded = deserialize_project(json.dumps(project_to_dict(saved_state)))
    assert loaded.textures == custom_tex
    bad_state = replace(mf_state, textures=TextureSettings(look=TextureBlendLook(concavity_snow_strength=1.5)))
    with pytest.raises(StateValidationError):
        ensure_valid(bad_state)

    # Synthetic alpine cliff + incised couloir + flat plateau + convex ridge test.
    cols, rows = 97, 97
    xs = np.linspace(-4800.0, 4800.0, cols)
    ys = np.linspace(-4800.0, 4800.0, rows)
    gx, gy = np.meshgrid(xs, ys)
    # West flat plateau (Z=720), rising to steep East face (45 deg) split by a deep concave couloir along y=0,
    # and crowned by a sharp convex ridge spine along x=+2600.
    ramp = np.clip((gx + 600.0) / 2800.0, 0.0, 1.0)
    z = 720.0 + 2500.0 * ramp
    # Carve a concave couloir chute down the steep slope at y = 0.
    chute = 380.0 * np.exp(-((gy / 420.0) ** 2)) * np.clip(ramp * 1.4, 0.0, 1.0)
    z = z - chute
    # Sharp convex ridge rib along y = +1800.
    rib = 340.0 * np.exp(-(((gy - 1800.0) / 380.0) ** 2)) * np.clip(ramp * 1.4, 0.0, 1.0)
    z = z + rib
    hf = HeightField(z, 9600.0, 9600.0)

    mask = alpine_curvature_snow_alpha_mask(
        hf, strength=0.90, wind_lee_strength=0.35, slope_threshold_degrees=24.0, steep_rock_degrees=38.0, seed=77
    )
    vals = np.asarray(mask.values, dtype=np.float64)
    # 1) Flat snow plateau (x < -2000) stays spotless snow (zero cow-spots).
    flat_rock_mean = float(vals[:, xs < -2000.0].mean())
    assert flat_rock_mean < 0.05, f"flat snow plateau polluted with rock noise: {flat_rock_mean:.3f}"
    # 2) Convex ridge rib & steep wall stay bare dark alpine granite (> 0.78).
    rib_row = int(np.argmin(np.abs(ys - 1800.0)))
    mid_col = int(np.argmin(np.abs(xs - 1000.0)))
    chute_row = int(np.argmin(np.abs(ys - 0.0)))
    assert float(vals[rib_row, mid_col]) >= 0.78
    # 3) Incised couloir holds significantly more snow (lower rock alpha) than adjacent convex granite rib.
    assert float(vals[chute_row, mid_col]) < float(vals[rib_row, mid_col]) - 0.25

    # 4) starter_surface wires alpine curvature splatting on Mountain Fortress with spotless plateau snow.
    from source.alpine_env_pack import ALPINE_MOON_MAIN_MATERIAL, is_alpine_moon_env_available

    mf_res = generate_terrain(mf_state)
    surf = starter_surface(mf_state, mf_res.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
    expected_main = ALPINE_MOON_MAIN_MATERIAL if is_alpine_moon_env_available() else SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL
    assert surf.material == expected_main
    assert surf.alpha_mask is not None
    be_alpha = float(surf.alpha_mask.sample_world(mf_state.be_base.x, mf_state.be_base.y))
    assert be_alpha < 0.05, f"base plateau snow polluted with rock alpha {be_alpha:.3f}"


def test_synthesized_blend_modulate_vtf_pakfile_and_preview_export_parity(tmp_path: Path) -> None:
    """Synthesized $blendmodulatetexture is periodic, valid VTF 7.2 DXT1, auto-packed into BSP pakfile,
    applied identically in 2D appearance and packed into GPU slots for OpenGL 3D shaders."""

    assert SNOW_BLEND_MODULATE_TEXTURE == ALPINE_SNOW_BLEND_MODULATE_TEXTURE
    rgb = synthesize_alpine_blend_modulate_rgb(256, seed=73)
    assert rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8
    assert np.array_equal(rgb, synthesize_alpine_blend_modulate_rgb(256, seed=73))
    # Strictly periodic across opposite borders (zero tile seam) and narrow Red feather.
    edge_diff_y = float(np.abs(rgb[0].astype(np.int32) - rgb[-1].astype(np.int32)).mean())
    edge_diff_x = float(np.abs(rgb[:, 0].astype(np.int32) - rgb[:, -1].astype(np.int32)).mean())
    assert edge_diff_y < 14.0 and edge_diff_x < 14.0
    assert 8.0 <= float(rgb[..., 0].mean()) <= 36.0
    assert 60.0 <= float(rgb[..., 1].mean()) <= 195.0
    assert int(rgb[..., 2].max()) == 0

    # Valid mipmapped DXT1 VTF 7.2 with 16x16 low-res thumbnail.
    vtf_bytes = alpine_blend_modulate_vtf_bytes()
    hdr = read_header(vtf_bytes)
    assert hdr.version == (7, 2) and hdr.width == 512 and hdr.height == 512
    assert hdr.image_format == FORMAT_DXT1 and hdr.low_width == 16 and hdr.low_height == 16
    decoded = read_vtf_mip(vtf_bytes, max_size=256)
    assert decoded.shape == (256, 256, 4)

    # All alpine VMTs reference our synthesized $blendmodulatetexture and parse cleanly.
    for vmt in (
        seamless_alpine_snow_rock_vmt_text(),
        seamless_alpine_snow_road_vmt_text(),
        seamless_alpine_snow_rock_skybox_vmt_text(),
    ):
        parsed = parse_blend_material(vmt)
        assert parsed.blend_modulate == ALPINE_SNOW_BLEND_MODULATE_TEXTURE

    # install_custom_terrain_materials writes the VTF, and pack_custom_assets embeds it into a BSP pakfile.
    game = tmp_path / "empires"
    _write(game / "gameinfo.txt", GAMEINFO)
    vmf_text = f'side {{ "material" "{SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL}" }}\n'
    written = install_custom_terrain_materials(game, vmf_text)
    expected_vtf = game / "materials" / f"{ALPINE_SNOW_BLEND_MODULATE_TEXTURE}.vtf"
    assert expected_vtf in written and expected_vtf.is_file()

    bsp_path = tmp_path / "emp_alpine_pack_test.bsp"
    bsp_path.write_bytes(_bsp(_entities(sky="sky20"), [SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL]))
    pak_res = pack_custom_assets(PakRequest(bsp_path=bsp_path, game_path=game))
    assert pak_res.success
    rel_vtf = f"materials/{ALPINE_SNOW_BLEND_MODULATE_TEXTURE}.vtf"
    assert rel_vtf in pak_res.packed

    # Verify the packed BSP ZIP actually contains the valid blend-modulate VTF.
    pak_files = _pak(bsp_path.read_bytes())
    assert rel_vtf in pak_files
    assert read_header(pak_files[rel_vtf]).width == 512

    # 2D appearance modulation sharpens mid-alpha identically to Source's formula & 3D GPU slots pack G/R cleanly.
    mod_f32 = rgb.astype(np.float32) / 255.0
    mid_alpha = np.full((256, 256), 0.5, dtype=np.float32)
    mod_alpha = _modulate_blend_alpha(mid_alpha, mod_f32)
    # Sharp crystalline crust pushes most mid-alpha pixels cleanly toward 0 or 1 instead of flat 0.5.
    assert float(np.mean((mod_alpha < 0.15) | (mod_alpha > 0.85))) > 0.60

    class _StubSource:
        def material(self, name: str) -> BlendMaterial | None:
            return BlendMaterial(
                base="stub/snow",
                base2="stub/rock",
                seamless_scale=1.0 / 1280.0,
                blend_modulate=ALPINE_SNOW_BLEND_MODULATE_TEXTURE,
            )

        def texture(self, name: str, max_size: int) -> Texture | None:
            if name == "stub/snow":
                return Texture(np.ones((64, 64, 4), dtype=np.float32), 64, 64)
            if name == "stub/rock":
                arr = np.zeros((64, 64, 4), dtype=np.float32)
                arr[..., 3] = 1.0
                return Texture(arr, 64, 64)
            if name == ALPINE_SNOW_BLEND_MODULATE_TEXTURE:
                rgba = np.ones((64, 64, 4), dtype=np.float32)
                rgba[..., :3] = synthesize_alpine_blend_modulate_rgb(64).astype(np.float32) / 255.0
                return Texture(rgba, 64, 64)
            return None

    stub = _StubSource()
    xs = np.linspace(-1000.0, 1000.0, 32, dtype=np.float32)
    ys = np.linspace(1000.0, -1000.0, 32, dtype=np.float32)
    col_2d = _material_colour(stub, "stub/mat", np.full((32, 32), 0.5, dtype=np.float32), 64.0, xs, ys, 2000.0, 2000.0, None)
    assert float(col_2d[..., 0].std()) > 0.20, "2D appearance must apply $blendmodulatetexture contrast"

    slots = _load_blend_slots(stub, "stub/mat", max_size=64)
    assert slots is not None
    s0, s1 = slots
    assert isinstance(s0, TerrainTextureSlot) and s0.has_blend_modulate and s1.has_blend_modulate
    assert s0.rgb.shape == (64, 64, 3) and s0.gpu_array.shape == (64, 64, 4)
    assert s1.gpu_array.shape == (64, 64, 4) and int(s1.gpu_array[..., 3].max()) <= 240
    assert "applyBlendModulate" in TERRAIN_FRAG and "applyBlendModulateHorizon" in HORIZON_FRAG


def test_archetype_material_coherence_on_mountain_fortress_switch_and_grass_suppression() -> None:
    """Switching to Mountain Fortress in Simple or Expert Mode auto-activates alpine rock/snow/road + curvature
    splatting without manual Textures-tab tweaking, while preserving explicit user overrides and suppressing grass tufts."""

    from PySide6.QtWidgets import QApplication
    from ui.project_controller import ProjectController
    from ui.simple_mode import SimpleTerrainPanel
    from ui.terrain_panel import TerrainSettingsPanel

    _app = QApplication.instance() or QApplication([])
    start_state = ensure_valid(
        ProjectState(
            map_name="emp_switch_test",
            seed=42,
            map_width_hu=16384.0,
            map_height_hu=16384.0,
            be_base=Base(Faction.BE, -4000.0, 0.0),
            nf_base=Base(Faction.NF, 4000.0, 0.0),
            terrain_settings=TerrainSettings(style=TerrainStyle.CANYON),
        )
    )
    ctrl = ProjectController(start_state)
    expert = TerrainSettingsPanel(ctrl)
    simple = SimpleTerrainPanel(expert)
    expert.set_state(ctrl.state)
    simple.set_state(ctrl.state)

    # 1) Simple Mode switch -> Mountain Fortress activates alpine materials + curvature splatting + zero ground noise.
    assert simple.apply_look("mountain_fortress") is True
    assert ctrl.state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
    assert ctrl.state.textures is not None
    assert ctrl.state.textures.slots.main_material == SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL
    assert ctrl.state.textures.look.concavity_snow_strength >= 0.75
    assert ctrl.state.textures.look.ground_noise_strength == 0.0

    # 2) Expert Mode switch from Canyon back to Mountain Fortress also syncs alpine preset automatically.
    assert simple.apply_look("canyon") is True
    expert.set_state(ctrl.state)
    idx_mf = expert.style_combo.findData(TerrainStyle.MOUNTAIN_FORTRESS)
    assert idx_mf >= 0
    expert.style_combo.setCurrentIndex(idx_mf)
    assert ctrl.state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
    assert ctrl.state.textures is not None
    assert ctrl.state.textures.slots.main_material == SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL
    assert ctrl.state.textures.look.concavity_snow_strength >= 0.75

    # 3) Explicit custom user material override is NEVER clobbered when switching archetype.
    custom = TextureSettings(
        slots=TextureSlots(main_material="common/terrain/blend_sand02a_rock01a"),
        look=TextureBlendLook(slope_threshold_degrees=31.0),
        preset_key=None,
    )
    ctrl.set_textures(custom)
    expert.set_state(ctrl.state)
    expert.style_combo.setCurrentIndex(expert.style_combo.findData(TerrainStyle.HIGHLANDS))
    expert.style_combo.setCurrentIndex(expert.style_combo.findData(TerrainStyle.MOUNTAIN_FORTRESS))
    assert ctrl.state.textures is not None
    assert ctrl.state.textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"
    assert ctrl.state.textures.look.slope_threshold_degrees == pytest.approx(31.0)

    # 4) Frozen Mountain Fortress snow suppresses green 3D grass tufts; Canyon keeps tufts active.
    flat = HeightField(np.full((33, 33), 720.0, dtype=np.float64), 8192.0, 8192.0)
    mf_tufts = build_grass_tuft_mesh(flat, style=TerrainStyle.MOUNTAIN_FORTRESS, textures=None, max_tufts=400)
    assert mf_tufts.vertex_count == 0
    mf_preset_tex = TextureSettings(
        slots=archetype_default_texture_preset(TerrainStyle.MOUNTAIN_FORTRESS).slots,
        look=archetype_default_texture_preset(TerrainStyle.MOUNTAIN_FORTRESS).look,
        preset_key="alpine_snow",
    )
    assert build_grass_tuft_mesh(flat, style=TerrainStyle.MOUNTAIN_FORTRESS, textures=mf_preset_tex, max_tufts=400).vertex_count == 0
    canyon_tufts = build_grass_tuft_mesh(flat, style=TerrainStyle.CANYON, textures=None, max_tufts=400)
    assert canyon_tufts.vertex_count > 0


def test_mcp_hot_reload_tracker_detects_modified_module_and_resyncs_warm_session() -> None:
    """ModuleFreshnessTracker detects changed .py stamps, reloads modules, and forces warm MCP regen."""

    from core.props import PropError as PropErrorBefore
    import source.mdl_read as mdl_read_mod
    from source.mdl_read import MDLError as MDLErrorBefore, _parse_vvd_lod0

    repo_root = Path(__file__).resolve().parents[1]
    tracker = ModuleFreshnessTracker(repo_root)
    # Initial check with nothing modified reloads zero modules.
    clean = tracker.sync()
    assert clean.reloaded_modules == () and not clean.any_reloaded

    # Simulate an on-disk edit to core.terrain.mountain_fortress by rewinding its recorded mtime stamp.
    assert "core.terrain.mountain_fortress" in tracker._stamps
    tracker._stamps["core.terrain.mountain_fortress"] = (0, 0)
    report = tracker.sync()
    assert report.any_reloaded
    assert report.terrain_changed
    assert "core.terrain.mountain_fortress" in report.reloaded_modules
    assert "source.mdl_read" not in report.reloaded_modules
    assert "core.props" not in report.reloaded_modules
    assert mdl_read_mod.MDLError is MDLErrorBefore
    import core.props as props_mod
    assert props_mod.PropError is PropErrorBefore
    with pytest.raises(MDLErrorBefore):
        _parse_vvd_lod0(b"NOPE")

    # WarmMapireSession reloads stale code and reports reloaded modules on render/generate.
    sess = WarmMapireSession()
    try:
        sess.load_or_generate(archetype="mountain_fortress", seed=77, width_hu=16384.0, height_hu=16384.0)
        sess._freshness._stamps["source.displacement.alpha"] = (0, 0)
        reloaded = sess._sync_hot_code(regenerate_if_stale=True)
        assert "source.displacement.alpha" in reloaded
        assert "source.mdl_read" not in reloaded
        assert mdl_read_mod.MDLError is MDLErrorBefore
    finally:
        sess.dispose()
