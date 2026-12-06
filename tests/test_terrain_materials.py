"""Tests for the Source-2013-safe ``$seamless_scale`` terrain VMT and its BSP pakfile integration."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import zipfile

import numpy as np
import pytest

from source.compiler import PakRequest, pack_custom_assets
from source.compiler.pakfile import LUMP_PAKFILE
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.skybox_3d import SKYBOX_TERRAIN_MATERIAL, skybox_material_for
from source.terrain_appearance import GameTextureSource, parse_blend_material
from source.terrain_materials import (
    GRASS_FAMILY_SCALE,
    ORIGINAL_CLIFF_GRASS_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL,
    SEAMLESS_CLIFF_GRASS_MATERIAL,
    SEAMLESS_COAST_ROCK_GRASS_MATERIAL,
    SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL,
    SEAMLESS_COAST_SAND_GRASS_MATERIAL,
    SEAMLESS_DIRT_GRASS_MATERIAL,
    SEAMLESS_MESA_CLIFF_DIRT_MATERIAL,
    SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL,
    SEAMLESS_MESA_DIRT_ROAD_MATERIAL,
    SEAMLESS_SKYBOX_3D_SCALE,
    custom_terrain_vmt_text,
    install_custom_terrain_materials,
    referenced_custom_terrain_materials,
    resolve_skybox_3d_material,
    seamless_alpine_snow_road_vmt_text,
    seamless_alpine_snow_rock_skybox_vmt_text,
    seamless_alpine_snow_rock_vmt_text,
    seamless_cliff_grass_vmt_text,
    seamless_dirt_grass_vmt_text,
    seamless_mesa_cliff_dirt_skybox_vmt_text,
    seamless_mesa_cliff_dirt_vmt_text,
    seamless_mesa_dirt_road_vmt_text,
)
from source.texture_synthesis import (
    ALPINE_ROAD_TEXTURE,
    ALPINE_ROCK_TEXTURE,
    ALPINE_SNOW_TEXTURE,
    CANYON_ROCK_TEXTURE,
    EARTH_TEXTURE,
    GRASS_TEXTURE,
    MESA_CLIFF_TEXTURE,
    MESA_FLOOR_TEXTURE,
    MESA_ROAD_TEXTURE,
    synthesized_texture_cache_dir,
)
from tests.test_bsp_pakfile import GAMEINFO, _bsp, _entities, _lumps, _pak, _vpk, _write


def test_seamless_cliff_vmt_is_source2013_compatible_and_references_synthesized_vtfs() -> None:
    vmt = seamless_cliff_grass_vmt_text()
    lowered = vmt.lower()

    assert '"worldvertextransition"' in lowered
    assert f'"$basetexture" "{GRASS_TEXTURE}"' in lowered
    assert f'"$basetexture2" "{CANYON_ROCK_TEXTURE}"' in lowered
    assert f'"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"' in lowered
    assert GRASS_FAMILY_SCALE == pytest.approx(1.0 / 1280.0)
    assert '"%detailtype" "tropicvendetta_grass01"' in lowered
    assert '"$surfaceprop" "grass"' in lowered
    assert '"$surfaceprop2" "boulder"' in lowered

    # Source 2013 WorldVertexTransition high-end setup: synthesized $ssbump 1 maps + blend modulation,
    # while keeping $detail/$detailscale/$bumptransform/HDR-override blocks absent.
    assert '"$ssbump" "1"' in lowered
    assert f'"$bumpmap" "{GRASS_TEXTURE}_ssbump"' in lowered
    assert f'"$bumpmap2" "{CANYON_ROCK_TEXTURE}_ssbump"' in lowered
    assert '"$blendmodulatetexture"' in lowered
    assert "$bumptransform" not in lowered
    assert "$detail" not in lowered
    assert "$detailscale" not in lowered
    assert "worldvertextransition_hdr_dx9" not in lowered

    parsed = parse_blend_material(vmt)
    assert parsed.base == GRASS_TEXTURE
    assert parsed.base2 == CANYON_ROCK_TEXTURE
    assert parsed.ssbump is True

    dirt_vmt = seamless_dirt_grass_vmt_text()
    dirt_low = dirt_vmt.lower()
    assert f'"$basetexture" "{GRASS_TEXTURE}"' in dirt_low
    assert f'"$basetexture2" "{EARTH_TEXTURE}"' in dirt_low
    assert f'"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"' in dirt_low
    assert '"$ssbump" "1"' in dirt_low and "$detail" not in dirt_low
    assert custom_terrain_vmt_text(SEAMLESS_DIRT_GRASS_MATERIAL) == dirt_vmt


def test_starter_profile_uses_seamless_material_while_3d_skybox_keeps_official_skybox_vmt() -> None:
    assert DEFAULT_EMPIRES_STARTER_PROFILE.path_offroad_material == SEAMLESS_CLIFF_GRASS_MATERIAL
    assert skybox_material_for(SEAMLESS_CLIFF_GRASS_MATERIAL) == SKYBOX_TERRAIN_MATERIAL
    assert skybox_material_for(ORIGINAL_CLIFF_GRASS_MATERIAL) == SKYBOX_TERRAIN_MATERIAL


def test_install_custom_terrain_materials_is_atomic_and_idempotent(tmp_path: Path) -> None:
    vmf_text = f'side {{ "material" "{SEAMLESS_CLIFF_GRASS_MATERIAL.upper()}" }}\n'
    assert referenced_custom_terrain_materials(vmf_text) == (SEAMLESS_CLIFF_GRASS_MATERIAL,)
    assert referenced_custom_terrain_materials('side { "material" "dev/dev_measuregeneric01" }') == ()

    written = install_custom_terrain_materials(tmp_path, vmf_text)
    assert len(written) == 1
    target = tmp_path / "materials" / f"{SEAMLESS_CLIFF_GRASS_MATERIAL}.vmt"
    assert written[0] == target
    assert target.read_text(encoding="utf-8") == seamless_cliff_grass_vmt_text()

    first_mtime = target.stat().st_mtime_ns
    assert install_custom_terrain_materials(tmp_path, vmf_text) == (target,)
    assert target.stat().st_mtime_ns == first_mtime


def test_pakfile_packs_seamless_vmt_with_its_synthesized_textures(tmp_path: Path) -> None:
    root = tmp_path / "Empires"
    game = root / "empires"
    _write(game / "gameinfo.txt", GAMEINFO)
    _write(
        game / "materials_dir.vpk",
        _vpk(["materials/placeholder.vmt"]),
    )
    _write(root / "hl2" / "hl2_textures_dir.vpk", _vpk(["materials/sprites/glow.vmt"]))
    _write(root / "hl2" / "materials" / "detail" / "detailsprites.vmt", '"UnlitGeneric" {}')
    for suffix in ("bk", "dn", "ft", "lf", "rt", "up"):
        _write(game / "materials" / "skybox" / f"sky20{suffix}.vmt", f'"UnlitGeneric" {{ "$basetexture" "skybox/sky20{suffix}" }}')
        _write(game / "materials" / "skybox" / f"sky20{suffix}.vtf", b"VTF")

    staging = tmp_path / "stage"
    install_custom_terrain_materials(staging)  # a staging folder has no stock textures to generate from
    _write(game / "materials" / "nature" / "terrain" / "blend_dirt_rock_genericmodulate.vtf", b"VTF")
    for texture in (
        GRASS_TEXTURE,
        CANYON_ROCK_TEXTURE,
        f"{GRASS_TEXTURE}_ssbump",
        f"{CANYON_ROCK_TEXTURE}_ssbump",
    ):  # generated once, below the game folder
        assert not (staging / "materials" / f"{texture}.vtf").exists()
        _write(game / "materials" / f"{texture}.vtf", b"VTF")

    bsp = _write(
        tmp_path / "out" / "tg_seamless_test.bsp",
        _bsp(_entities(sky="sky20"), [SEAMLESS_CLIFF_GRASS_MATERIAL]),
    )
    result = pack_custom_assets(PakRequest(bsp, game, (staging,)))
    assert result.success
    assert result.missing == ()
    vmt_rel = f"materials/{SEAMLESS_CLIFF_GRASS_MATERIAL}.vmt"
    assert vmt_rel in result.packed
    assert f"materials/{GRASS_TEXTURE}.vtf" in result.packed
    assert f"materials/{CANYON_ROCK_TEXTURE}.vtf" in result.packed
    assert f"materials/{GRASS_TEXTURE}_ssbump.vtf" in result.packed
    assert f"materials/{CANYON_ROCK_TEXTURE}_ssbump.vtf" in result.packed

    pak = _pak(bsp.read_bytes())
    assert pak[vmt_rel].decode("utf-8") == seamless_cliff_grass_vmt_text()


def test_game_texture_source_resolves_custom_seamless_vmt_without_loose_file(tmp_path: Path) -> None:
    game = tmp_path / "empires"
    game.mkdir()
    _write(game / "gameinfo.txt", GAMEINFO)
    source = GameTextureSource(game)
    blend = source.material(SEAMLESS_CLIFF_GRASS_MATERIAL)
    assert blend is not None
    assert blend.base == GRASS_TEXTURE
    assert blend.base2 == CANYON_ROCK_TEXTURE
    assert custom_terrain_vmt_text(f"materials/{SEAMLESS_CLIFF_GRASS_MATERIAL}.vmt") == seamless_cliff_grass_vmt_text()


def test_procedural_country_dirt_track_vtf_installs_parses_and_packs(tmp_path: Path) -> None:
    from source.procedural_textures import COUNTRY_DIRT_TRACK_MATERIAL, country_dirt_track_vtf_bytes
    from source.terrain_materials import custom_terrain_vtf_bytes
    from source.vtf_read import read_header, read_vtf_mip

    raw = custom_terrain_vtf_bytes(COUNTRY_DIRT_TRACK_MATERIAL)
    assert raw is not None
    assert raw == country_dirt_track_vtf_bytes()
    hdr = read_header(raw)
    assert hdr.version == (7, 2)
    assert hdr.width == 512 and hdr.height == 512
    assert hdr.mip_count == 10
    mip = read_vtf_mip(raw, max_size=256)
    assert mip.shape == (256, 256, 4)
    assert int(mip[..., 3].max()) >= 200

    root = tmp_path / "Empires"
    game = root / "empires"
    _write(game / "gameinfo.txt", GAMEINFO)
    _write(game / "materials_dir.vpk", _vpk(["materials/placeholder.vmt"]))
    _write(root / "hl2" / "hl2_textures_dir.vpk", _vpk(["materials/sprites/glow.vmt"]))
    _write(root / "hl2" / "materials" / "detail" / "detailsprites.vmt", '"UnlitGeneric" {}')
    for suffix in ("bk", "dn", "ft", "lf", "rt", "up"):
        _write(game / "materials" / "skybox" / f"sky20{suffix}.vmt", f'"UnlitGeneric" {{ "$basetexture" "skybox/sky20{suffix}" }}')
        _write(game / "materials" / "skybox" / f"sky20{suffix}.vtf", b"VTF")

    # GameTextureSource reads procedural VTF even before writing loose files
    source = GameTextureSource(game)
    tex = source.texture(COUNTRY_DIRT_TRACK_MATERIAL, 128)
    assert tex is not None and tex.full_width == 512

    # install_custom_terrain_materials writes both VMT and VTF (even when VMT already exists)
    staging = tmp_path / "stage"
    vmf_ref = f'"material" "{COUNTRY_DIRT_TRACK_MATERIAL}"'
    first = install_custom_terrain_materials(staging, vmf_ref)
    assert (staging / "materials" / f"{COUNTRY_DIRT_TRACK_MATERIAL}.vmt").is_file()
    assert (staging / "materials" / f"{COUNTRY_DIRT_TRACK_MATERIAL}.vtf").is_file()
    assert len(first) == 2

    # Re-running after deleting only VTF must restore the VTF even though VMT matches
    (staging / "materials" / f"{COUNTRY_DIRT_TRACK_MATERIAL}.vtf").unlink()
    install_custom_terrain_materials(staging, vmf_ref)
    assert (staging / "materials" / f"{COUNTRY_DIRT_TRACK_MATERIAL}.vtf").is_file()

    # Pakfile embeds both VMT and procedural VTF with zero missing files
    bsp = _write(
        tmp_path / "out" / "tg_track_test.bsp",
        _bsp(_entities(sky="sky20"), [COUNTRY_DIRT_TRACK_MATERIAL]),
    )
    result = pack_custom_assets(PakRequest(bsp, game, (staging,)))
    assert result.success
    assert result.missing == ()
    assert f"materials/{COUNTRY_DIRT_TRACK_MATERIAL}.vmt" in result.packed
    assert f"materials/{COUNTRY_DIRT_TRACK_MATERIAL}.vtf" in result.packed


def test_synthesized_textures_are_periodic_deterministic_and_installed_from_the_game(tmp_path, monkeypatch) -> None:
    from dataclasses import replace

    from source.texture_synthesis import (
        SYNTHESIZED_TEXTURES,
        encode_vtf_dxt1_mipmapped,
        synthesize_texture_rgb,
        synthesize_tile,
    )
    from source.vtf_read import read_header, read_vtf_mip

    # Stock stand-in with one dominant bright block, the feature that used to repeat on every wall.
    rng = np.random.default_rng(1)
    stock = 70.0 + 20.0 * rng.random((64, 64, 1)) * np.array([1.0, 0.9, 0.7])
    stock[16:44, 16:44] += 90.0
    tile = synthesize_tile(stock, 256, cells=5, seed=3)
    assert np.array_equal(tile, synthesize_tile(stock, 256, cells=5, seed=3))
    assert np.abs(tile.mean(axis=(0, 1)) - stock.mean(axis=(0, 1))).max() < 12.0
    luma = tile.mean(axis=2) - tile.mean()
    repeated = np.tile(stock, (4, 4, 1)).mean(axis=2)
    repeated = repeated - repeated.mean()
    correlation = lambda image: float((image * np.roll(image, 64, axis=1)).mean() / (image * image).mean())  # noqa: E731
    assert correlation(repeated) == pytest.approx(1.0) and correlation(luma) < 0.5
    inner = np.abs(np.diff(luma, axis=1)).mean()  # wrapping around the edge is as smooth as the inside
    assert np.abs(luma[:, 0] - luma[:, -1]).mean() < 2.0 * inner

    game = tmp_path / "empires"
    _write(game / "gameinfo.txt", GAMEINFO)
    vtf = encode_vtf_dxt1_mipmapped(stock)
    assert read_header(vtf).mip_count == 7
    assert np.abs(read_vtf_mip(vtf)[..., :3].astype(float) - stock).mean() < 8.0
    for name in (GRASS_TEXTURE, CANYON_ROCK_TEXTURE):
        recipe = replace(SYNTHESIZED_TEXTURES[name], size=128)
        monkeypatch.setitem(SYNTHESIZED_TEXTURES, name, recipe)
        for source in filter(None, (recipe.source, recipe.detail_source)):
            _write(game / "materials" / f"{source}.vtf", vtf)
    reference = f'"material" "{SEAMLESS_CLIFF_GRASS_MATERIAL}"'
    cache_dir = tmp_path / "vtf_cache"
    written = install_custom_terrain_materials(game, reference, cache_dir=cache_dir)
    expected_vtf_names = {
        f"{Path(GRASS_TEXTURE).name}.vtf",
        f"{Path(CANYON_ROCK_TEXTURE).name}.vtf",
        f"{Path(GRASS_TEXTURE).name}_ssbump.vtf",
        f"{Path(CANYON_ROCK_TEXTURE).name}_ssbump.vtf",
    }
    assert {path.name for path in written} >= expected_vtf_names
    target = game / "materials" / f"{CANYON_ROCK_TEXTURE}.vtf"
    assert read_header(target.read_bytes()).width == 128
    stamp = target.stat().st_mtime_ns
    install_custom_terrain_materials(game, reference, cache_dir=cache_dir)
    assert target.stat().st_mtime_ns == stamp
    # A second game folder reuses the per-user VTF cache without re-running synthesis.
    game2 = tmp_path / "empires_copy"
    _write(game2 / "gameinfo.txt", GAMEINFO)
    for name in (GRASS_TEXTURE, CANYON_ROCK_TEXTURE):
        recipe = SYNTHESIZED_TEXTURES[name]
        for source in filter(None, (recipe.source, recipe.detail_source)):
            _write(game2 / "materials" / f"{source}.vtf", vtf)
    monkeypatch.setattr(
        "source.terrain_materials.synthesize_texture_rgb",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should hit user VTF cache")),
    )
    written2 = install_custom_terrain_materials(game2, reference, cache_dir=cache_dir)
    assert {path.name for path in written2} >= expected_vtf_names
    assert (game2 / "materials" / f"{CANYON_ROCK_TEXTURE}.vtf").read_bytes() == target.read_bytes()
    # The editor preview works before the first export and for small sizes.
    target.unlink()
    texture = GameTextureSource(game).texture(CANYON_ROCK_TEXTURE, 64)
    assert texture is not None and texture.rgba.shape == (64, 64, 4) and texture.full_width == 128
    assert synthesize_texture_rgb("unknown", lambda _path: None) is None


def test_highlands_mesa_and_islands_1280hu_parity_and_detailtypes() -> None:
    from core.app_paths import user_cache_dir
    from core.texture_settings import BUILTIN_TEXTURE_PRESETS

    assert synthesized_texture_cache_dir() == user_cache_dir("terrain_generator") / "synthesized_vtf"

    # Highlands (Alpine) uses 1280-HU synthesized textures + auto_grass_profile (fixes dprp=0).
    alpine_main = seamless_alpine_snow_rock_vmt_text().lower()
    alpine_road = seamless_alpine_snow_road_vmt_text().lower()
    alpine_sky = seamless_alpine_snow_rock_skybox_vmt_text().lower()
    assert f'"$basetexture" "{ALPINE_SNOW_TEXTURE}"' in alpine_main
    assert f'"$basetexture2" "{ALPINE_ROCK_TEXTURE}"' in alpine_main
    assert f'"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"' in alpine_main
    assert '"%detailtype" "auto_grass_profile"' in alpine_main
    assert '"$ssbump" "1"' in alpine_main and "$detail" not in alpine_main
    assert f'"$basetexture" "{ALPINE_SNOW_TEXTURE}"' in alpine_road
    assert f'"$basetexture2" "{ALPINE_ROAD_TEXTURE}"' in alpine_road
    assert f'"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"' in alpine_road
    assert '"%detailtype" "auto_grass_profile"' in alpine_road
    assert resolve_skybox_3d_material(SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL) == SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL
    assert f'"$basetexture" "{ALPINE_SNOW_TEXTURE}"' in alpine_sky
    assert f'"$basetexture2" "{ALPINE_ROCK_TEXTURE}"' in alpine_sky
    assert f'"$seamless_scale" "{SEAMLESS_SKYBOX_3D_SCALE:.8f}"' in alpine_sky
    assert "%detailtype" not in alpine_sky
    alpine_sky_forest = seamless_alpine_snow_rock_skybox_vmt_text(with_forest_detail=True).lower()
    assert '"%detailtype" "tg_skybox_trees"' in alpine_sky_forest

    # Mesa uses 1280-HU synthesized textures + sparse arid auto_mesa_scrub tufts.
    mesa_main = seamless_mesa_cliff_dirt_vmt_text().lower()
    mesa_road = seamless_mesa_dirt_road_vmt_text().lower()
    mesa_sky = seamless_mesa_cliff_dirt_skybox_vmt_text().lower()
    assert f'"$basetexture" "{MESA_FLOOR_TEXTURE}"' in mesa_main
    assert f'"$basetexture2" "{MESA_CLIFF_TEXTURE}"' in mesa_main
    assert f'"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"' in mesa_main
    assert '"%detailtype" "auto_mesa_scrub"' in mesa_main
    assert '"$ssbump" "1"' in mesa_main and "$detail" not in mesa_main
    assert f'"$basetexture" "{MESA_FLOOR_TEXTURE}"' in mesa_road
    assert f'"$basetexture2" "{MESA_ROAD_TEXTURE}"' in mesa_road
    assert f'"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"' in mesa_road
    assert '"%detailtype" "auto_mesa_scrub"' in mesa_road
    assert resolve_skybox_3d_material(SEAMLESS_MESA_CLIFF_DIRT_MATERIAL) == SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL
    assert f'"$basetexture" "{MESA_FLOOR_TEXTURE}"' in mesa_sky
    assert f'"$basetexture2" "{MESA_CLIFF_TEXTURE}"' in mesa_sky
    assert f'"$seamless_scale" "{SEAMLESS_SKYBOX_3D_SCALE:.8f}"' in mesa_sky
    assert "%detailtype" not in mesa_sky

    # Islands (tropical_archipelago) uses the 1280-HU Coast grass/rock/sand family + detailtype + 3D skybox twin.
    by_key = {preset.key: preset for preset in BUILTIN_TEXTURE_PRESETS}
    islands = by_key["tropical_archipelago"]
    assert islands.slots.main_material == SEAMLESS_COAST_ROCK_GRASS_MATERIAL
    assert islands.slots.path_material == SEAMLESS_COAST_SAND_GRASS_MATERIAL
    assert resolve_skybox_3d_material(islands.slots.main_material) == SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL
    assert '"%detailtype" "tropicvendetta_grass01"' in (custom_terrain_vmt_text(SEAMLESS_COAST_ROCK_GRASS_MATERIAL) or "").lower()
    assert custom_terrain_vmt_text(SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL) == seamless_alpine_snow_road_vmt_text()
    assert custom_terrain_vmt_text(SEAMLESS_MESA_DIRT_ROAD_MATERIAL) == seamless_mesa_dirt_road_vmt_text()
