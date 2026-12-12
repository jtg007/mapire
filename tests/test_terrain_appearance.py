"""D-144: in-game terrain look – VTF/DXT reading, renderer behaviour, game folder discovery."""

from __future__ import annotations

from dataclasses import replace
import struct

import numpy as np
import pytest

from core import GridSampling, generate_terrain, load_project
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.game_paths import ENV_VAR, find_empires_game_dir, steam_library_paths
from source.skybox_2d import _vtf_72_header, encode_dxt1
from source.terrain_appearance import (
    BlendMaterial,
    Texture,
    parse_blend_material,
    render_terrain_appearance,
    sun_vector,
)
from source.vtf_read import FORMAT_BGR888, FORMAT_DXT1, FORMAT_DXT5, decode_dxt, read_vtf_mip
from tests.test_canyon_shaping import EXAMPLE

# ---------------------------------------------------------------- VTF / DXT


def test_dxt1_decode_round_trips_the_project_encoder():
    rng = np.random.default_rng(3)
    blocks = rng.integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    image = np.kron(blocks, np.ones((4, 4, 1), dtype=np.uint8))  # one colour per 4x4 block
    decoded = decode_dxt(encode_dxt1(image), FORMAT_DXT1, 16, 16)
    assert decoded.shape == (16, 16, 4)
    assert np.abs(decoded[..., :3].astype(int) - image.astype(int)).max() <= 8  # RGB565 quantisation
    assert (decoded[..., 3] == 255).all()


def test_dxt5_alpha_palette_and_indices():
    # a0=255, a1=0 → eight-step palette; all indices 1 → alpha 0; colour block all black.
    alpha_bits = sum(1 << (3 * i) for i in range(16)).to_bytes(6, "little")
    block = bytes([255, 0]) + alpha_bits + bytes(8)
    decoded = decode_dxt(block, FORMAT_DXT5, 4, 4)
    assert (decoded[..., 3] == 0).all()
    block_index0 = bytes([255, 0]) + bytes(6) + bytes(8)
    assert (decode_dxt(block_index0, FORMAT_DXT5, 4, 4)[..., 3] == 255).all()


def _vtf_with_mips(size: int) -> bytes:
    """Uncompressed BGR888 VTF 7.2 with a full mip chain; mip m is filled with value m."""

    mips = int(np.log2(size)) + 1
    header = bytearray(_vtf_72_header(size, size, FORMAT_BGR888))
    header[56] = mips
    struct.pack_into("<i", header, 57, -1)  # no thumbnail
    header[61] = header[62] = 0
    payload = b"".join(bytes([m]) * ((size >> m) ** 2 * 3) for m in range(mips - 1, -1, -1))
    return bytes(header) + payload


def test_read_vtf_mip_picks_the_largest_mip_within_the_limit():
    data = _vtf_with_mips(64)
    full = read_vtf_mip(data)
    assert full.shape == (64, 64, 4) and (full[..., 0] == 0).all()
    capped = read_vtf_mip(data, max_size=16)
    assert capped.shape == (16, 16, 4) and (capped[..., 0] == 2).all()


def test_parse_blend_material_reads_textures_and_transform_scale():
    material = parse_blend_material(
        '"WorldVertexTransition"\n{\n "$basetexture" "Common/Terrain/Grass"\n'
        ' "$basetexture2" "common/terrain/rock"\n'
        ' "$basetexturetransform2" "center .5 .5 scale 4 4 rotate 0 translate 0 0"\n'
        '// "$basetexture" "commented/out"\n}\n'
    )
    assert material == BlendMaterial("common/terrain/grass", "common/terrain/rock", 1.0, 4.0)


# ---------------------------------------------------------------- renderer

GRASS, ROCK, TRACK = (0.2, 0.6, 0.1), (0.5, 0.5, 0.5), (0.6, 0.4, 0.2)


class _FakeTextures:
    """Solid-colour textures so every pixel can be reasoned about."""

    def __init__(self):
        self.requested: list[str] = []

    def material(self, name):
        return BlendMaterial(f"{name}/a", f"{name}/b", 1.0, 1.0)

    def texture(self, name, max_size):
        self.requested.append(name)
        colour = GRASS if name.endswith("/a") else ROCK if name.endswith("/b") else TRACK
        size = min(8, max_size)
        rgba = np.ones((size, size, 4), dtype=np.float32)
        rgba[..., :3] = colour
        return Texture(rgba, 1024, 1024)


@pytest.fixture(scope="module")
def example():
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, sampling=GridSampling(65, 33))
    return replace(state, terrain_result=terrain), terrain


def _render(state, terrain, profile=DEFAULT_EMPIRES_STARTER_PROFILE, px=256):
    return render_terrain_appearance(state, terrain, _FakeTextures(), profile, longest_side_px=px)


def test_render_is_north_up_sized_and_deterministic(example):
    state, terrain = example
    first = _render(state, terrain)
    assert first.rgb.shape == (round(256 * state.map_height_hu / state.map_width_hu), 256, 3)
    assert np.array_equal(first.rgb, _render(state, terrain).rgb)


def test_flat_floor_is_grass_and_steep_walls_are_rock(example):
    state, terrain = example
    image = _render(replace(state, terrain_settings=replace(state.terrain_settings, cover_density=0.0,
                                                            route_track_width_hu=0.0, ground_patch_strength=0.0)),
                    terrain).rgb.astype(float)
    green_ratio = image[..., 1] / np.maximum(image[..., 0] + image[..., 2], 1.0)
    # Grass (0.2, 0.6, 0.1) has g/(r+b) = 2; rock (0.5,0.5,0.5) has 0.5.
    assert (green_ratio > 1.5).mean() > 0.2 and (green_ratio < 0.7).mean() > 0.05


def test_sun_brightness_and_shadows_change_the_picture():
    # Full project raster: the coarse 65x33 fixture averages most cast shadows away.
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state)
    state = replace(state, terrain_result=terrain)
    plain = replace(state, terrain_settings=replace(state.terrain_settings, cover_density=0.0, route_track_width_hu=0.0))
    base = _render(plain, terrain).rgb.astype(float)
    brighter = _render(plain, terrain, replace(DEFAULT_EMPIRES_STARTER_PROFILE, sun_light="245 225 180 900")).rgb
    assert brighter.astype(float).mean() > base.mean() + 5
    # Cast shadows: the darkest decile is clearly darker than the median (ambient only).
    luminance = base.mean(axis=2)
    assert np.percentile(luminance, 5) < 0.75 * np.median(luminance)


def test_tracks_and_props_follow_the_project_settings(example):
    state, terrain = example
    none = replace(state, terrain_settings=replace(state.terrain_settings, cover_density=0.0, route_track_width_hu=0.0))
    tracks = replace(none, terrain_settings=replace(none.terrain_settings, route_track_width_hu=384.0))
    textures = _FakeTextures()
    with_tracks = render_terrain_appearance(tracks, terrain, textures, DEFAULT_EMPIRES_STARTER_PROFILE, longest_side_px=256)
    from source.path_overlays import TRACK_MATERIAL
    assert TRACK_MATERIAL in textures.requested
    assert not np.array_equal(with_tracks.rgb, _render(none, terrain).rgb)
    props = replace(none.terrain_settings, cover_density=2.0)
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=1.0)
    with_props = _render(replace(none, terrain_settings=props), terrain, profile)
    assert any("props" in note for note in with_props.notes)


def test_3d_albedo_is_returned_without_second_material_pass(example):
    state, terrain = example
    no_tracks = replace(state, terrain_settings=replace(state.terrain_settings, route_track_width_hu=0.0))
    props_on = replace(no_tracks, terrain_settings=replace(no_tracks.terrain_settings, cover_density=2.0))
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=1.0)

    both = render_terrain_appearance(
        props_on, terrain, _FakeTextures(), profile, longest_side_px=256, include_clean_rgb=True
    )
    props_disabled = _render(
        replace(no_tracks, terrain_settings=replace(no_tracks.terrain_settings, cover_density=0.0)),
        terrain,
        replace(profile, prop_density=0.0),
    )

    assert any("props" in note for note in both.notes)
    assert both.rgb_without_props is not None
    assert np.array_equal(both.rgb_without_props, props_disabled.rgb)
    assert not np.array_equal(both.rgb, both.rgb_without_props)


def test_sun_vector_matches_source_angles():
    to_sun = sun_vector(DEFAULT_EMPIRES_STARTER_PROFILE)  # pitch -26 (down), yaw 150
    pitch = abs(DEFAULT_EMPIRES_STARTER_PROFILE.sun_pitch_degrees)
    assert to_sun[2] == pytest.approx(np.sin(np.radians(pitch)))
    # Light travels towards yaw 150°, so the sun sits towards yaw 330° (east-south-east of the map).
    assert to_sun[0] > 0 and to_sun[1] < 0


def test_real_game_textures_render_when_empires_is_installed(example):
    game = find_empires_game_dir()
    if game is None:
        pytest.skip("Empires client not installed")
    from source.terrain_appearance import game_texture_source

    state, terrain = example
    image = render_terrain_appearance(state, terrain, game_texture_source(str(game)), DEFAULT_EMPIRES_STARTER_PROFILE,
                                      longest_side_px=256)
    assert image.rgb.std() > 10  # textured, lit, not a flat fill


# ---------------------------------------------------------------- game folder


def test_game_folder_found_through_steam_library_manifest(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    root = tmp_path / "Steam"
    library = tmp_path / "Games"
    game = library / "steamapps/common/Empires/empires"
    game.mkdir(parents=True)
    (game / "gameinfo.txt").write_text("x", encoding="utf-8")
    (root / "steamapps").mkdir(parents=True)
    (root / "steamapps/libraryfolders.vdf").write_text(
        f'"libraryfolders"\n{{\n "1"\n {{\n  "path" "{library.as_posix()}"\n }}\n}}\n',
        encoding="utf-8",
    )
    assert library in steam_library_paths([root])
    assert find_empires_game_dir([root]) == game
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "nope"))
    assert find_empires_game_dir([tmp_path / "empty"]) is None


def test_steep_cliff_beside_road_stays_rock_in_preview_and_starter_surface(example):
    """Preview = Export: steep canyon walls adjacent to roads/bases keep rock rather than grass/dirt."""

    from source.empires_starter import starter_surface

    state, terrain = example
    field = terrain.heightfield
    gy, gx = np.gradient(
        np.asarray(field.values, dtype=np.float64),
        field.world_height_hu / max(field.grid_height - 1, 1),
        field.world_width_hu / max(field.grid_width - 1, 1),
    )
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    steep = slope_deg >= 32.0
    assert np.any(steep)

    # Verify starter_surface keeps path/dirt masks clear on steep cliffs for both track-bed and path modes.
    for path_w in (0.0, 384.0):
        st = replace(
            state,
            terrain_settings=replace(
                state.terrain_settings,
                route_path_width_hu=path_w,
                route_track_width_hu=256.0,
                cover_density=0.0,
            ),
        )
        surface = starter_surface(st, field, DEFAULT_EMPIRES_STARTER_PROFILE)
        if surface.path_mask is not None:
            assert float(np.asarray(surface.path_mask.values)[steep].max()) <= 1e-6
        if surface.path_alpha_mask is not None:
            assert float(np.asarray(surface.path_alpha_mask.values)[steep].max()) <= 1e-6

    # Distinct solid colours for Grass (green), Rock (grey), Dirt (red) so cliff pixels can be verified directly.
    class _DistinctPathTextures:
        def material(self, name):
            return BlendMaterial(f"{name}/a", f"{name}/b", 1.0, 1.0)

        def texture(self, name, max_size):
            if name.endswith("/a"):
                rgb = (0.15, 0.70, 0.12)  # grass
            elif "dirt" in name.lower():
                rgb = (0.80, 0.20, 0.10)  # dirt
            else:
                rgb = (0.52, 0.52, 0.54)  # rock
            rgba = np.ones((8, 8, 4), dtype=np.float32)
            rgba[..., :3] = rgb
            return Texture(rgba, 1024, 1024)

    with_road = replace(
        state,
        terrain_settings=replace(
            state.terrain_settings,
            route_path_width_hu=384.0,
            route_track_width_hu=0.0,
            cover_density=0.0,
            ground_patch_strength=0.0,
        ),
    )
    img = render_terrain_appearance(
        with_road,
        terrain,
        _DistinctPathTextures(),
        DEFAULT_EMPIRES_STARTER_PROFILE,
        longest_side_px=256,
        include_tracks=False,
        include_props=False,
    ).rgb.astype(np.float64)
    # Resample steep mask to image resolution (north-up) and verify steep pixels render neutral rock,
    # neither vivid green grass (G >> R) nor vivid red dirt (R >> B).
    rows_img, cols_img = img.shape[:2]
    ys_idx = np.round(np.linspace(field.grid_height - 1, 0, rows_img)).astype(int)
    xs_idx = np.round(np.linspace(0, field.grid_width - 1, cols_img)).astype(int)
    steep_img = slope_deg[np.ix_(ys_idx, xs_idx)] >= 40.0
    assert np.any(steep_img)
    steep_rgb = img[steep_img]
    lit = steep_rgb.mean(axis=1) > 10.0
    assert np.any(lit)
    lit_rgb = steep_rgb[lit]
    # Neutral rock has R ≈ G ≈ B; grass has G/R > 2.5 and dirt has R/B > 3.0.
    g_over_r = lit_rgb[:, 1] / np.maximum(lit_rgb[:, 0], 1.0)
    r_over_b = lit_rgb[:, 0] / np.maximum(lit_rgb[:, 2], 1.0)
    assert float(np.median(g_over_r)) < 1.35
    assert float(np.median(r_over_b)) < 1.50
