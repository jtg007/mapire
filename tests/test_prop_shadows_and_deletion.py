"""Tests for grounded prop shadows and clean prop deletion (no ghost shadows)."""

from __future__ import annotations

import numpy as np

from core import (
    Base,
    Faction,
    Point2D,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    SetGeneratedPropOverride,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
)
from core.props import PROP_KINDS, PropPlacement, PropSettings, all_prop_placements
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.preview_assets import _render_prop_shadow_map
from source.terrain_appearance import (
    BlendMaterial,
    Texture,
    composite_props_on_appearance,
    sun_vector,
)

_PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}


def test_2d_prop_shadow_stays_grounded_and_deleting_prop_leaves_zero_residual_shadow() -> None:
    state = ProjectState(
        map_name="shadow_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=7,
        be_base=Base(Faction.BE, -3000.0, 0.0),
        nf_base=Base(Faction.NF, 3000.0, 0.0),
        routes=(
            Route(
                "r1",
                RouteType.MAIN,
                (Point2D(-3000.0, 0.0), Point2D(3000.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    terrain = generate_terrain(state)
    field = terrain.heightfield
    profile = DEFAULT_EMPIRES_STARTER_PROFILE
    base_rgb = np.full((512, 512, 3), 180, dtype=np.uint8)

    # Single tree placed at origin
    tree = PropPlacement("tree", 1, 0.0, 0.0, 45.0, "cover", placement_id="generated:testtree001")
    with_tree = composite_props_on_appearance(state, terrain, profile, base_rgb, placements=(tree,))
    without_tree = composite_props_on_appearance(state, terrain, profile, base_rgb, placements=())

    assert np.array_equal(without_tree.rgb, base_rgb)
    diff = np.abs(with_tree.rgb.astype(np.int16) - base_rgb.astype(np.int16)).max(axis=-1)
    rows, cols = np.nonzero(diff > 0)
    assert len(rows) > 0

    # Every darkened/painted pixel (canopy + cast shadow) must stay within a grounded reach of the tree
    radius = _PROP_RADIUS["tree"]
    px_hu = field.world_width_hu / 512.0
    xs = -field.world_width_hu / 2.0 + (cols + 0.5) * px_hu
    ys = field.world_height_hu / 2.0 - (rows + 0.5) * px_hu
    max_dist_hu = float(np.hypot(xs, ys).max())
    assert max_dist_hu < radius * 2.3  # bounded near the tree, never ~1700 HU detached!

    # Deleting a generated prop via SetGeneratedPropOverride(id, None) removes it and its shadow completely
    generated = all_prop_placements(
        state,
        field,
        PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset)),
    )
    if generated:
        target = generated[0]
        deleted_state = SetGeneratedPropOverride(target.placement_id, None).apply(state)
        after_delete = all_prop_placements(
            deleted_state,
            field,
            PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset)),
        )
        assert all(p.placement_id != target.placement_id for p in after_delete)

        img_all = composite_props_on_appearance(state, terrain, profile, base_rgb, placements=generated)
        img_deleted = composite_props_on_appearance(deleted_state, terrain, profile, base_rgb, placements=after_delete)
        img_expected = composite_props_on_appearance(
            deleted_state,
            terrain,
            profile,
            base_rgb,
            placements=tuple(p for p in generated if p.placement_id != target.placement_id),
        )
        assert np.array_equal(img_deleted.rgb, img_expected.rgb)
        assert not np.array_equal(img_all.rgb, img_deleted.rgb)


def test_3d_prop_shadow_map_stays_grounded_and_clears_when_deleted() -> None:
    state = ProjectState(
        map_name="shadow_3d_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=7,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    field = generate_terrain(state).heightfield
    profile = DEFAULT_EMPIRES_STARTER_PROFILE
    tree = PropPlacement("tree", 1, 0.0, 0.0, 0.0, "cover", placement_id="generated:testtree3d")

    shadow_with = _render_prop_shadow_map(field, profile, (tree,), rows=256, cols=256)
    shadow_empty = _render_prop_shadow_map(field, profile, (), rows=256, cols=256)
    assert np.allclose(shadow_empty, 1.0)
    rows, cols = np.nonzero(shadow_with < 0.999)
    assert len(rows) > 0
    px_hu = field.world_width_hu / 256.0
    xs = -field.world_width_hu / 2.0 + (cols + 0.5) * px_hu
    ys = field.world_height_hu / 2.0 - (rows + 0.5) * px_hu
    assert float(np.hypot(xs, ys).max()) < _PROP_RADIUS["tree"] * 2.4
