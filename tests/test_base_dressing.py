"""Tests for military base dressing (warm floodlights, barriers/supplies, decals) and base/road dirt blend."""

from __future__ import annotations

import math
from pathlib import Path

from core import ReplaceTerrain, generate_terrain, load_project
from core.analysis.footprints import measure_footprints
from core.props import PROP_KINDS, propose_props
from source import DEFAULT_EMPIRES_STARTER_PROFILE, EmpiresStarterProfile, build_empires_starter_document
from source.base_dressing import (
    BASE_DECAL_TEXTURES,
    BE_SUPPLY_MODELS,
    CONCRETE_BARRIER_MODEL,
    FLOODLIGHT_MODEL,
    FLOODLIGHT_SPRITE,
    HEDGEHOG_MODEL,
    NF_SUPPLY_MODELS,
    ROADBLOCK_MODEL,
)
from source.empires_starter import starter_surface
from source.terrain_materials import SEAMLESS_CLIFF_GRASS_MATERIAL, SEAMLESS_DIRT_GRASS_MATERIAL

EXAMPLE_CANYON = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
KINDS = {kind.kind_id: kind for kind in PROP_KINDS}


def test_canyon_base_dressing_places_floodlights_military_groups_and_decals_safely() -> None:
    state = load_project(EXAMPLE_CANYON)
    terrain = generate_terrain(state)
    committed = ReplaceTerrain(terrain).apply(state)
    result = build_empires_starter_document(committed, terrain, EmpiresStarterProfile(prop_density=1.0))
    doc = result.require_document()

    props = [dict(e.properties) for e in doc.entities if e.classname == "prop_static"]
    spots = [dict(e.properties) for e in doc.entities if e.classname == "light_spot"]
    sprites = [dict(e.properties) for e in doc.entities if e.classname == "env_sprite"]
    decals = [dict(e.properties) for e in doc.entities if e.classname == "infodecal"]

    # 1. No unlit grassclump01 anywhere in the exported VMF.
    assert not any("grassclump01" in p["model"].lower() for p in props)

    # 2. 2-3 floodlights per base (4-6 total), each paired with a warm light_spot + subtle env_sprite.
    poles = [p for p in props if p["model"] == FLOODLIGHT_MODEL]
    assert 4 <= len(poles) <= 6
    assert len(spots) == len(poles)
    assert len(sprites) == len(poles)
    for spot, sprite in zip(spots, sprites, strict=True):
        assert sprite["model"] == FLOODLIGHT_SPRITE
        assert sprite["rendermode"] == "9"
        sx, sy, sz = (float(v) for v in spot["origin"].split())
        gx, gy, gz = (float(v) for v in sprite["origin"].split())
        # light_spot sits directly below/in front of the lamp head sprite and well above terrain.
        assert math.hypot(sx - gx, sy - gy) <= 24.0
        assert 0.0 < gz - sz <= 24.0
        assert sz - terrain.heightfield.sample_world(sx, sy) >= 150.0

    # 3. Verified military barriers + faction-appropriate crates/barrels.
    models = {p["model"] for p in props}
    assert CONCRETE_BARRIER_MODEL in models
    assert (HEDGEHOG_MODEL in models) or (ROADBLOCK_MODEL in models)
    assert any(m in models for m in BE_SUPPLY_MODELS)
    assert any(m in models for m in NF_SUPPLY_MODELS)

    # 4. Ground decals around bases, using only verified textures.
    assert len(decals) >= 12
    assert all(d["texture"] in BASE_DECAL_TEXTURES for d in decals)

    # 5. All base build footprints remain clear with base dressing + natural props present.
    natural = propose_props(committed, terrain.heightfield)
    all_solid = [
        (p.x, p.y, KINDS[p.kind_id].footprint_radius_hu)
        for p in natural
        if KINDS[p.kind_id].collides
    ]
    for p in props:
        if p["model"] in {
            FLOODLIGHT_MODEL,
            CONCRETE_BARRIER_MODEL,
            HEDGEHOG_MODEL,
            ROADBLOCK_MODEL,
            *BE_SUPPLY_MODELS,
            *NF_SUPPLY_MODELS,
        }:
            ox, oy, _ = (float(v) for v in p["origin"].split())
            all_solid.append((ox, oy, 64.0))
    assert measure_footprints(committed, terrain.heightfield, obstacles=tuple(all_solid), bases_only=True).all_fit


def test_canyon_surface_grounds_bases_and_roads_with_seamless_dirt_while_keeping_cliff_rock() -> None:
    state = load_project(EXAMPLE_CANYON)
    terrain = generate_terrain(state)
    committed = ReplaceTerrain(terrain).apply(state)
    surface = starter_surface(committed, terrain.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)

    assert surface.material == SEAMLESS_CLIFF_GRASS_MATERIAL
    assert surface.path_material == SEAMLESS_DIRT_GRASS_MATERIAL
    assert surface.path_mask is not None
    assert surface.alpha_mask is not None and surface.path_alpha_mask is not None

    # Base yards have worn dirt alpha >= 0.55 (suppressing %detailtype grass tufts in the base).
    for base in (committed.be_base, committed.nf_base):
        assert base is not None
        assert surface.path_alpha_mask.sample_world(base.x, base.y) >= 0.55
        # Worn dirt lives in the path blend only; the cliff blend must not paint rock onto the yard.
        assert surface.alpha_mask.sample_world(base.x, base.y) <= 0.05

    # Exported VMF uses both seamless dirt (flat bases/roads) and seamless cliff (walls/hills).
    doc = build_empires_starter_document(committed, terrain, DEFAULT_EMPIRES_STARTER_PROFILE).require_document()
    disp_materials = {
        side.material
        for solid in doc.world.solids
        for side in solid.sides
        if side.displacement is not None
    }
    assert SEAMLESS_DIRT_GRASS_MATERIAL in disp_materials
    assert SEAMLESS_CLIFF_GRASS_MATERIAL in disp_materials


def test_default_lighting_balance_lifts_cool_ambient_and_rotates_sun() -> None:
    amb_parts = [int(v) for v in DEFAULT_EMPIRES_STARTER_PROFILE.ambient_light.split()]
    assert amb_parts[3] >= 200
    assert amb_parts[2] > amb_parts[0]  # cool blue-tinted shadow fill
    assert DEFAULT_EMPIRES_STARTER_PROFILE.sun_yaw_degrees == 142.0
    assert DEFAULT_EMPIRES_STARTER_PROFILE.sun_pitch_degrees == -46.0
