"""Domain tests for playable-scale fog distances, positive dynamic farz, and 3D-skybox floor underlay."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import Base, Faction, HeightField, ProjectState, TerrainSettings, TerrainStyle, generate_terrain
from source.compiler.lighting import (
    DEFAULT_SAFE_FARZ_HU,
    build_synced_atmosphere_setup,
    build_synced_lighting_entities,
    compute_dynamic_skybox_fog_distances,
    compute_safe_farz_hu,
)
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.skybox_2d import SkyboxAtmosphere
from source.skybox_3d import build_skybox_3d
from source.vmf.ids import DeterministicIdAllocator
from source.vmf_skybox_patch import patch_vmf_skybox_text
from tests.test_skybox_project import ATMOSPHERE, HAMMER_VMF, _values


@pytest.mark.parametrize(
    ("w", "h", "exp_start_min", "exp_start_max", "exp_end_min", "exp_end_max"),
    [
        (16384.0, 12288.0, 1200.0, 1800.0, 16000.0, 21000.0),
        (22528.0, 16384.0, 1200.0, 2200.0, 18000.0, 25000.0),
        (28672.0, 20480.0, 1500.0, 2500.0, 22000.0, 28000.0),
    ],
)
def test_dynamic_fog_distances_stay_in_playable_empires_range(
    w: float, h: float, exp_start_min: float, exp_start_max: float, exp_end_min: float, exp_end_max: float
) -> None:
    fog_start, fog_end = compute_dynamic_skybox_fog_distances(w, h, w / 2.0 + 22528.0, h / 2.0 + 22528.0)
    assert exp_start_min <= fog_start <= exp_start_max
    assert exp_end_min <= fog_end <= exp_end_max
    assert fog_end >= fog_start + 10000.0


@pytest.mark.parametrize(
    ("w", "h", "span"),
    [
        (16384.0, 12288.0, 2048.0),
        (22528.0, 16384.0, 3072.0),
        (28672.0, 20480.0, 4096.0),
        (32768.0, 32768.0, 4096.0),
    ],
)
def test_compute_safe_farz_exceeds_3d_diagonal_plus_margin(w: float, h: float, span: float) -> None:
    farz = compute_safe_farz_hu(w, h, span)
    diag_3d = math.hypot(w, h, span)
    assert farz >= DEFAULT_SAFE_FARZ_HU
    assert farz >= diag_3d + 8192.0
    assert farz % 1024 == 0


def test_starter_export_emits_positive_farz_and_undivided_sky_camera() -> None:
    state = ProjectState(
        map_name="fog_farz_large",
        map_width_hu=28672.0,
        map_height_hu=20480.0,
        seed=7,
        be_base=Base(Faction.BE, -10000.0, 0.0),
        nf_base=Base(Faction.NF, 10000.0, 0.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    terrain = generate_terrain(state)
    committed = ProjectState(**{**state.__dict__, "terrain_result": terrain})
    doc = build_empires_starter_document(committed, terrain, EmpiresStarterProfile()).require_document()

    fog = dict(next(e for e in doc.entities if e.classname == "env_fog_controller").properties)
    cam = dict(next(e for e in doc.entities if e.classname == "sky_camera").properties)
    diag_3d = math.hypot(28672.0, 20480.0, 4096.0)

    assert fog["fogenable"] == "1"
    assert fog["spawnflags"] == "1"
    assert int(fog["farz"]) >= DEFAULT_SAFE_FARZ_HU
    assert int(fog["farz"]) > diag_3d + 8192.0
    assert 1200.0 <= float(fog["fogstart"]) <= 2500.0
    assert 16000.0 <= float(fog["fogend"]) <= 28000.0

    # sky_camera carries exact undivided world distances and never farz/spawnflags.
    assert cam["fogstart"] == fog["fogstart"]
    assert cam["fogend"] == fog["fogend"]
    assert "farz" not in cam
    assert "spawnflags" not in cam


def test_skybox_3d_includes_interior_floor_underlay_strictly_below_terrain() -> None:
    values = np.full((17, 17), 128.0, dtype=np.float64)
    field = HeightField(values=values, world_width_hu=16384.0, world_height_hu=12288.0)
    sky3d = build_skybox_3d(
        field,
        seed=11,
        ids=DeterministicIdAllocator(first_id=1),
        material="common/terrain/blend_grass01a_rock01a",
        visgroup_id=7,
        fog_enabled=True,
        fog_color="174 202 230",
        fog_start_hu=3500.0,
        fog_end_hu=16000.0,
    )
    assert sky3d.underlay_brush_count == 1
    underlay = sky3d.solids[-1]
    top_side = underlay.sides[0]
    top_z = top_side.plane[0].z
    playable_min_sky_z = sky3d.sky_camera_z_hu + float(field.values.min()) / 16.0
    assert top_z < playable_min_sky_z - 3.5
    assert top_side.material != "tools/toolsnodraw"


def test_vmf_skybox_patch_upgrades_unsafe_farz_and_preserves_large_farz() -> None:
    with_neg = HAMMER_VMF.replace('\t"fogstart" "1000"\n', '\t"fogstart" "1000"\n\t"farz" "-1"\n')
    res_neg = patch_vmf_skybox_text(with_neg, "tg_unit_sky", ATMOSPHERE)
    assert _values(res_neg.text, "env_fog_controller")["farz"] == str(DEFAULT_SAFE_FARZ_HU)

    with_small = HAMMER_VMF.replace('\t"fogstart" "1000"\n', '\t"fogstart" "1000"\n\t"farz" "14000"\n')
    res_small = patch_vmf_skybox_text(with_small, "tg_unit_sky", ATMOSPHERE)
    assert _values(res_small.text, "env_fog_controller")["farz"] == str(DEFAULT_SAFE_FARZ_HU)

    with_large = HAMMER_VMF.replace('\t"fogstart" "1000"\n', '\t"fogstart" "1000"\n\t"farz" "65536"\n')
    res_large = patch_vmf_skybox_text(with_large, "tg_unit_sky", ATMOSPHERE)
    assert _values(res_large.text, "env_fog_controller")["farz"] == "65536"


def test_synced_lighting_entities_emit_safe_positive_farz() -> None:
    setup = build_synced_atmosphere_setup("sky20", world_width_hu=28672.0, world_height_hu=20480.0)
    entities = build_synced_lighting_entities(setup, ids=DeterministicIdAllocator(first_id=1))
    fog = dict(next(e for e in entities if e.classname == "env_fog_controller").properties)
    assert int(fog["farz"]) >= DEFAULT_SAFE_FARZ_HU
