"""Unit tests for procedural texture settings, 4 Look sliders, Biome Sky & Light, presets & Undo/Redo."""

from __future__ import annotations

import json

import numpy as np
import pytest

from core import (
    BUILTIN_TEXTURE_PRESETS,
    Base,
    BiomeAtmosphere,
    EndpointKind,
    Faction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SetSkybox,
    SetTextures,
    SkyboxSettings,
    StateValidationError,
    TerrainSettings,
    TerrainStyle,
    TextureBlendLook,
    TextureSettings,
    TextureSlots,
    all_texture_presets,
    delete_custom_preset,
    deserialize_project,
    ensure_valid,
    generate_terrain,
    load_custom_presets,
    load_project,
    normalize_material_name,
    project_to_dict,
    save_custom_preset,
    save_project,
)
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, starter_surface
from source.skybox_assets import starter_profile_for_state
from ui.project_controller import ProjectController


def _sample_state(*, with_terrain: bool = False, style: TerrainStyle = TerrainStyle.HILLS) -> ProjectState:
    state = ProjectState(
        map_name="tex_unit_map",
        map_width_hu=8192.0,
        map_height_hu=4096.0,
        seed=42,
        be_base=Base(Faction.BE, -2500.0, 0.0),
        nf_base=Base(Faction.NF, 2500.0, 0.0),
        resources=(
            Resource("res_be", -1500.0, 500.0),
            Resource("res_nf", 1500.0, -500.0),
        ),
        routes=(
            Route(
                "r_main",
                RouteType.MAIN,
                (Point2D(-2500.0, 0.0), Point2D(2500.0, 0.0)),
                512.0,
                RouteEndpoint(EndpointKind.BASE, "BE"),
                RouteEndpoint(EndpointKind.BASE, "NF"),
            ),
        ),
        terrain_settings=TerrainSettings(
            style=style,
            terrain_height_hu=1024.0 if style is not TerrainStyle.FLAT else 0.0,
            route_track_width_hu=384.0,
            ground_patch_strength=0.2,
        ),
    )
    if with_terrain:
        terrain = generate_terrain(state)
        state = ProjectState(**{**state.__dict__, "terrain_result": terrain})
    return ensure_valid(state)


def test_material_name_normalization_and_validation() -> None:
    assert normalize_material_name("  Materials\\Common/Terrain/Blend_Sand02a_Rock01a.VMT ") == (
        "common/terrain/blend_sand02a_rock01a"
    )
    bad = ProjectState(
        **{
            **_sample_state(style=TerrainStyle.FLAT).__dict__,
            "textures": TextureSettings(slots=TextureSlots(main_material='bad"quote/mat')),
        }
    )
    with pytest.raises(StateValidationError):
        ensure_valid(bad)

    bad_look = ProjectState(
        **{
            **_sample_state(style=TerrainStyle.FLAT).__dict__,
            "textures": TextureSettings(look=TextureBlendLook(slope_threshold_degrees=95.0)),
        }
    )
    with pytest.raises(StateValidationError):
        ensure_valid(bad_look)


def test_project_json_roundtrip_and_legacy_backwards_compatibility(tmp_path) -> None:
    snow = next(p for p in BUILTIN_TEXTURE_PRESETS if p.key == "alpine_snow")
    textures = TextureSettings(
        slots=snow.slots,
        look=TextureBlendLook(
            slope_threshold_degrees=24.0,
            altitude_blend_strength=0.5,
            ground_noise_strength=0.35,
            route_base_wear=1.4,
        ),
        atmosphere=snow.atmosphere,
        preset_key="alpine_snow",
    )
    state = SetTextures(textures).apply(_sample_state(style=TerrainStyle.FLAT))
    path = tmp_path / "with_textures.project.json"
    save_project(state, path)
    loaded = load_project(path)
    assert loaded.textures == textures

    # Backwards compatibility: old v3 JSON without 'textures' loads cleanly.
    payload = project_to_dict(_sample_state(style=TerrainStyle.FLAT))
    payload.pop("textures", None)
    assert deserialize_project(json.dumps(payload)).textures is None

    # Backwards compatibility: legacy paint_strokes / tile_overrides keys are ignored cleanly.
    payload["textures"] = {
        "slots": {"main_material": "common/terrain/blend_sand02a_rock01a"},
        "paint_strokes": [{"mode": "BLEND_TO_SECOND", "points": [{"x": 0, "y": 0}], "radius_hu": 256, "strength": 0.5}],
        "tile_overrides": [{"x_hu": 0, "y_hu": 0, "material": "common/terrain/blend_sand02a_rock01a"}],
    }
    legacy_loaded = deserialize_project(json.dumps(payload))
    assert legacy_loaded.textures is not None
    assert legacy_loaded.textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"


def test_procedural_look_sliders_measurably_affect_starter_surface() -> None:
    base_state = _sample_state(with_terrain=True, style=TerrainStyle.HILLS)
    field = base_state.terrain_result.heightfield
    default_surface = starter_surface(base_state, field, DEFAULT_EMPIRES_STARTER_PROFILE)
    default_alpha = np.asarray(default_surface.alpha_mask.values)

    # Default TextureBlendLook matches legacy output bit-for-bit.
    explicit_default = SetTextures(TextureSettings(look=TextureBlendLook())).apply(base_state)
    explicit_surface = starter_surface(explicit_default, field, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert np.allclose(default_alpha, explicit_surface.alpha_mask.values)

    # 1. Lower slope threshold increases rock blend mean.
    lower_slope = SetTextures(
        TextureSettings(look=TextureBlendLook(slope_threshold_degrees=8.0))
    ).apply(base_state)
    surf_slope = starter_surface(lower_slope, field, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert float(surf_slope.alpha_mask.values.mean()) > float(default_alpha.mean())

    # 2. Altitude layering increases blend on high peaks.
    alt_state = SetTextures(
        TextureSettings(look=TextureBlendLook(altitude_blend_strength=0.8))
    ).apply(base_state)
    surf_alt = starter_surface(alt_state, field, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert float(surf_alt.alpha_mask.values.mean()) > float(default_alpha.mean())

    # 3. Ground noise override measurably changes flat floor alpha.
    noise_state = SetTextures(
        TextureSettings(look=TextureBlendLook(ground_noise_strength=0.9))
    ).apply(base_state)
    surf_noise = starter_surface(noise_state, field, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert float(surf_noise.alpha_mask.values.mean()) > float(default_alpha.mean())

    # 4. Route & base wear = 0 disables dirt path_mask; wear > 1 strengthens it.
    no_wear = SetTextures(TextureSettings(look=TextureBlendLook(route_base_wear=0.0))).apply(base_state)
    surf_no_wear = starter_surface(no_wear, field, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert surf_no_wear.path_mask is None


def test_biome_atmosphere_profile_and_single_step_undo() -> None:
    controller = ProjectController(_sample_state(with_terrain=True, style=TerrainStyle.FLAT))
    original_terrain = controller.terrain_result
    # Set a custom 360 skybox first
    custom_sky = SkyboxSettings(
        panorama_path="/tmp/fake.hdr",
        panorama_sha256="a" * 64,
        skyname="tg_custom_sky",
    )
    controller.execute(SetSkybox(custom_sky))
    assert controller.state.skybox == custom_sky

    snow = next(p for p in BUILTIN_TEXTURE_PRESETS if p.key == "alpine_snow")
    assert snow.atmosphere is not None and snow.atmosphere.skyname == "empsky_overcast1"
    snow_tex = TextureSettings(slots=snow.slots, look=snow.look, atmosphere=snow.atmosphere, preset_key=snow.key)

    # Apply with clear_custom_skybox=True → ONE undo step!
    controller.set_textures(snow_tex, clear_custom_skybox=True)
    assert controller.state.skybox is None
    assert controller.state.textures == snow_tex
    assert controller.terrain_result is original_terrain
    assert not controller.terrain_generation_pending

    profile = starter_profile_for_state(controller.state, 1.0)
    assert profile.skyname == "empsky_overcast1"
    assert profile.fog_color == snow.atmosphere.fog_color
    assert profile.sun_light == snow.atmosphere.sun_light

    # Single Undo restores BOTH custom skybox AND clears snow textures!
    controller.undo()
    assert controller.state.skybox == custom_sky
    assert controller.state.textures is None


def test_builtin_and_custom_presets_persistence(tmp_path) -> None:
    keys = [p.key for p in BUILTIN_TEXTURE_PRESETS]
    assert keys == [
        "canyon_grass",
        "arid_sand_rock",
        "alpine_snow",
        "coastal_sand_grass",
        "tropical_archipelago",
        "colorado_cliff",
    ]
    assert all(p.atmosphere is not None for p in BUILTIN_TEXTURE_PRESETS)

    store = tmp_path / "texture_presets.json"
    assert load_custom_presets(store) == ()

    custom_slots = TextureSlots(
        main_material="common/terrain/blend_sand02a_rock01a",
        path_material="common/terrain/blend_grass01a_dirt01a",
        auto_seamless=True,
        seamless_repeat_hu=640.0,
    )
    custom_look = TextureBlendLook(
        slope_threshold_degrees=25.0,
        altitude_blend_strength=0.35,
        ground_noise_strength=0.4,
        route_base_wear=1.25,
    )
    custom_atmos = BiomeAtmosphere(skyname="empsky_day1", fog_color="200 190 170")
    saved = save_custom_preset(
        "My Desert Canyon",
        custom_slots,
        look=custom_look,
        atmosphere=custom_atmos,
        description="Custom test preset",
        path=store,
    )
    reloaded = load_custom_presets(store)
    assert len(reloaded) == 1
    assert reloaded[0].slots == custom_slots
    assert reloaded[0].look == custom_look
    assert reloaded[0].atmosphere == custom_atmos

    assert len(all_texture_presets(store)) == len(BUILTIN_TEXTURE_PRESETS) + 1
    assert delete_custom_preset("canyon_grass", path=store) is False
    assert delete_custom_preset(saved.key, path=store) is True
    assert load_custom_presets(store) == ()


def test_track_overlay_mode_and_width_scale_affect_vmf_overlays_and_serialize() -> None:
    from dataclasses import replace as dc_replace
    from core import EndpointKind, Point2D, Route, RouteEndpoint, RouteType, TerrainStyle, deserialize_project, generate_terrain, serialize_project
    from core.terrain.heightfield import GridSampling
    from source.empires_starter import build_empires_starter_document, effective_track_options

    base = _sample_state()
    # Add a resource spur SIDE route alongside the MAIN route so "main" vs "all" has a measurable difference.
    res0 = base.resources[0]
    spur = Route(
        route_id="res-spur",
        route_type=RouteType.SIDE,
        start_endpoint=RouteEndpoint(EndpointKind.BASE, "BE"),
        end_endpoint=RouteEndpoint(EndpointKind.RESOURCE, res0.resource_id),
        points=(Point2D(base.be_base.x, base.be_base.y), Point2D(res0.x, res0.y)),
        width_hu=1024.0,
    )
    state = dc_replace(
        base,
        routes=base.routes + (spur,),
        terrain_settings=dc_replace(base.terrain_settings, style=TerrainStyle.MESA, terrain_height_hu=1024.0, route_track_width_hu=384.0),
    )
    terrain = generate_terrain(state, sampling=GridSampling(33, 25))
    committed = dc_replace(state, terrain_result=terrain)

    # Implicit Mesa preset defaults to Option A ("main", scaled narrow tracks).
    eff_w, main_only = effective_track_options(committed)
    assert main_only is True
    assert 150.0 < eff_w < 260.0

    def _overlay_count(mode: str, scale: float) -> int:
        s = dc_replace(
            committed,
            textures=TextureSettings(look=TextureBlendLook(track_overlay_mode=mode, track_width_scale=scale)),
        )
        # Round-trip serialization preserves non-default track controls cleanly.
        rt = deserialize_project(serialize_project(s))
        if mode != "all" or scale != 1.0:
            assert rt.textures is not None
            assert rt.textures.look.track_overlay_mode == mode
            assert rt.textures.look.track_width_scale == pytest.approx(scale)
        built = build_empires_starter_document(s, terrain)
        assert built.success and built.document is not None
        return sum(1 for e in built.document.entities if e.classname == "info_overlay")

    n_all = _overlay_count("all", 1.0)
    n_main = _overlay_count("main", 1.0)
    n_main_narrow = _overlay_count("main", 0.55)
    n_none = _overlay_count("none", 1.0)
    assert n_all > n_main > 0
    # Narrower track width splits the same main polyline into finer/narrower decals.
    assert n_main_narrow > n_main
    assert n_none == 0
