"""Parity and regression tests for consolidated lighting/atmosphere generation across VMF export paths."""

from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    GridSampling,
    HeightField,
    Point2D,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
)
from source.compiler.lighting import (
    DEFAULT_SAFE_FARZ_HU,
    DEFAULT_SUN_SPREAD_ANGLE,
    build_fog_controller_entity,
    build_light_environment_entity,
    build_synced_atmosphere_setup,
    build_synced_lighting_entities,
    build_tonemap_entities,
    compute_safe_farz_hu,
)
from source.empires_starter import (
    DEFAULT_EMPIRES_STARTER_PROFILE,
    EmpiresStarterProfile,
    build_empires_starter_document,
)
from source.skybox_2d import SkyboxAtmosphere
from source.vmf.ids import DeterministicIdAllocator
from source.vmf.writer import VMFWriter
from source.vmf_skybox_patch import patch_vmf_skybox_text


def _baseline_canyon_state() -> tuple[ProjectState, object]:
    state = ProjectState(
        map_name="parity_baseline_canyon",
        map_width_hu=28672.0,
        map_height_hu=20480.0,
        seed=42,
        be_base=Base(Faction.BE, -10000.0, 0.0),
        nf_base=Base(Faction.NF, 10000.0, 0.0),
        routes=(
            Route(
                "r1",
                RouteType.MAIN,
                (Point2D(-10000.0, 0.0), Point2D(10000.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON),
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    return replace(state, terrain_result=terrain), terrain


def test_starter_production_vmf_baseline_byte_and_entity_parity() -> None:
    """Pin exact pre-consolidation VMF output of build_empires_starter_document across 3D and custom 2D profiles."""

    committed, terrain = _baseline_canyon_state()

    # 1) Default 3D-skybox Canyon profile (auto valley sun angles, skybox horizon fog, dynamic fog distances).
    profile_3d = replace(DEFAULT_EMPIRES_STARTER_PROFILE, enable_3d_skybox=True)
    doc_3d = build_empires_starter_document(committed, terrain, profile_3d).require_document()
    vmf_3d = VMFWriter().to_text(doc_3d)
    vmf_3d_repeat = VMFWriter().to_text(
        build_empires_starter_document(committed, terrain, profile_3d).require_document()
    )
    assert hashlib.sha256(vmf_3d.encode("utf-8")).hexdigest() == (
        hashlib.sha256(vmf_3d_repeat.encode("utf-8")).hexdigest()
    )

    by_cls_3d = {e.classname: e for e in doc_3d.entities}
    assert by_cls_3d["light_environment"].properties == (
        ("spawnflags", "0"),
        ("origin", "0 0 1024"),
        ("pitch", "-46"),
        ("angles", "-46 142 0"),
        ("_light", "255 222 170 450"),
        ("_ambient", "142 174 210 220"),
        ("_lightHDR", "-1 -1 -1 1"),
        ("_ambientHDR", "-1 -1 -1 1"),
        ("_lightscaleHDR", "1"),
        ("_AmbientScaleHDR", "1"),
        ("SunSpreadAngle", "3"),
    )
    assert by_cls_3d["env_fog_controller"].properties == (
        ("targetname", "fog_controller"),
        ("origin", "0 0 1280"),
        ("spawnflags", "1"),
        ("fogenable", "1"),
        ("fogblend", "1"),
        ("fogcolor", "174 202 230"),
        ("fogcolor2", "192 207 227"),
        ("fogdir", "0.788 -0.6157 0"),
        ("fogstart", "2290.28"),
        ("fogend", "28000"),
        ("fogmaxdensity", "0.82"),
        ("farz", "49152"),
        ("angles", "0 0 0"),
    )
    assert by_cls_3d["sky_camera"].properties == (
        ("origin", "0 0 -8192"),
        ("angles", "0 0 0"),
        ("scale", "16"),
        ("fogenable", "1"),
        ("fogblend", "1"),
        ("fogcolor", "174 202 230"),
        ("fogcolor2", "192 207 227"),
        ("fogdir", "0.788 -0.6157 0"),
        ("fogstart", "2290.28"),
        ("fogend", "28000"),
        ("fogmaxdensity", "0.82"),
    )
    assert by_cls_3d["logic_auto"].connections == (
        ("OnMapSpawn", "tg_tonemap,SetAutoExposureMin,0.78,0,-1"),
        ("OnMapSpawn", "tg_tonemap,SetAutoExposureMax,1.08,0,-1"),
        ("OnMapSpawn", "tg_tonemap,SetBloomScale,0.2,0,-1"),
        ("OnMapSpawn", "tg_tonemap,SetBloomExponent,2.6,0,-1"),
        ("OnMapSpawn", "tg_tonemap,SetBloomSaturation,0.9,0,-1"),
        ("OnMapSpawn", "tg_tonemap,SetTonemapRate,0.25,0,-1"),
    )

    # 2) Custom 2D-skybox profile with explicit sun angles, colours, fog range, and z_offset_hu.
    custom_profile = EmpiresStarterProfile(
        skyname="empsky_day3_",
        sun_pitch_degrees=-34.5,
        sun_yaw_degrees=212.25,
        sun_light="250 218 172 470",
        ambient_light="138 168 208 210",
        fog_color="182 198 216",
        fog_start_hu=1600.0,
        fog_end_hu=22000.0,
        enable_3d_skybox=False,
        z_offset_hu=-256.0,
    )
    doc_2d = build_empires_starter_document(committed, terrain, custom_profile).require_document()
    vmf_2d = VMFWriter().to_text(doc_2d)
    vmf_2d_repeat = VMFWriter().to_text(
        build_empires_starter_document(committed, terrain, custom_profile).require_document()
    )
    assert hashlib.sha256(vmf_2d.encode("utf-8")).hexdigest() == (
        hashlib.sha256(vmf_2d_repeat.encode("utf-8")).hexdigest()
    )
    by_cls_2d = {e.classname: e for e in doc_2d.entities}
    assert dict(by_cls_2d["light_environment"].properties)["angles"] == "-34.5 212.25 0"
    assert dict(by_cls_2d["light_environment"].properties)["_light"] == "250 218 172 470"
    assert dict(by_cls_2d["light_environment"].properties)["_ambient"] == "138 168 208 210"
    assert dict(by_cls_2d["env_fog_controller"].properties)["fogcolor"] == "182 198 216"
    assert dict(by_cls_2d["env_fog_controller"].properties)["fogstart"] == "1600"
    assert dict(by_cls_2d["env_fog_controller"].properties)["fogend"] == "22000"
    assert int(dict(by_cls_2d["env_fog_controller"].properties)["farz"]) >= DEFAULT_SAFE_FARZ_HU
    assert "sky_camera" not in by_cls_2d


def test_synced_lighting_builders_match_starter_production_keyvalues() -> None:
    """lighting.py entity builders and setup must emit the exact canonical Empires VRAD/fog/tonemap keys."""

    setup = build_synced_atmosphere_setup(
        "sky20",
        fog_start_hu=1200.0,
        fog_end_hu=20000.0,
        sun_pitch_degrees=-46.0,
        sun_yaw_degrees=142.0,
        sun_light="255 222 170 450",
        ambient_light="142 174 210 220",
        fog_color="174 202 230",
        balance_colors=False,
        world_width_hu=28672.0,
        world_height_hu=20480.0,
        max_height_span_hu=6144.0,
        skybox_outer_half_x_hu=36608.0,
        skybox_outer_half_y_hu=32512.0,
        tonemap_min_exposure=0.78,
        tonemap_max_exposure=1.08,
        tonemap_bloom_scale=0.20,
        tonemap_bloom_exponent=2.6,
        tonemap_bloom_saturation=0.9,
        tonemap_rate=0.25,
    )
    expected_farz = compute_safe_farz_hu(28672.0, 20480.0, 6144.0)
    assert setup.farz_hu == expected_farz >= DEFAULT_SAFE_FARZ_HU

    ids = DeterministicIdAllocator(first_id=100)
    light_ent = build_light_environment_entity(setup, ids=ids, origin="0 0 1024")
    fog_ent = build_fog_controller_entity(setup, ids=ids, origin="0 0 1280")
    tonemap_ents = build_tonemap_entities(
        setup,
        ids=ids,
        origin="0 0 1312",
        logic_origin="0 0 1328",
        targetname="tg_tonemap",
        include_logic_auto=True,
    )

    light_props = dict(light_ent.properties)
    assert light_props["spawnflags"] == "0"
    assert light_props["pitch"] == "-46"
    assert light_props["angles"] == "-46 142 0"
    assert light_props["_light"] == "255 222 170 450"
    assert light_props["_ambient"] == "142 174 210 220"
    assert light_props["_AmbientScaleHDR"] == "1"
    assert "_ambientscaleHDR" not in light_props
    assert light_props["SunSpreadAngle"] == str(int(DEFAULT_SUN_SPREAD_ANGLE))

    fog_props = dict(fog_ent.properties)
    assert fog_props["targetname"] == "fog_controller"
    assert fog_props["spawnflags"] == "1"
    assert fog_props["fogenable"] == "1"
    assert fog_props["angles"] == "0 0 0"
    assert int(fog_props["farz"]) == expected_farz

    assert len(tonemap_ents) == 2
    assert tonemap_ents[0].classname == "env_tonemap_controller"
    assert tonemap_ents[1].classname == "logic_auto"
    assert any("SetTonemapRate,0.25" in spec for _, spec in tonemap_ents[1].connections)

    # build_synced_lighting_entities delegates to the exact same canonical builders.
    s_light, s_fog, s_tonemap = build_synced_lighting_entities(
        setup,
        ids=DeterministicIdAllocator(first_id=200),
    )
    assert dict(s_light.properties)["angles"] == "-46 142 0"
    assert dict(s_light.properties)["_AmbientScaleHDR"] == "1"
    assert dict(s_fog.properties)["spawnflags"] == "1"
    assert dict(s_fog.properties)["fogenable"] == "1"
    assert dict(s_fog.properties)["angles"] == "0 0 0"
    assert s_tonemap.classname == "env_tonemap_controller"

    # Missing light_environment inserted by vmf_skybox_patch uses canonical SunSpreadAngle and _AmbientScaleHDR.
    minimal_vmf = (
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "sky20"\n}\n'
        'entity\n{\n\t"id" "2"\n\t"classname" "info_player_start"\n\t"origin" "0 0 64"\n}\n'
    )
    patched = patch_vmf_skybox_text(
        minimal_vmf,
        "sky20",
        SkyboxAtmosphere(
            sun_pitch_degrees=-46.0,
            sun_yaw_degrees=142.0,
            sun_light="255 222 170 450",
            ambient_light="142 174 210 220",
            env_sun_color="244 214 166",
            fog_color="174 202 230",
        ),
    )
    assert '"_AmbientScaleHDR" "1"' in patched.text
    assert f'"SunSpreadAngle" "{int(DEFAULT_SUN_SPREAD_ANGLE)}"' in patched.text
