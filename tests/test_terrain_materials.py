"""Tests for the Source-2013-safe ``$seamless_scale`` terrain VMT and its BSP pakfile integration."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import zipfile

import pytest

from source.compiler import PakRequest, pack_custom_assets
from source.compiler.pakfile import LUMP_PAKFILE
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.skybox_3d import SKYBOX_TERRAIN_MATERIAL, skybox_material_for
from source.terrain_appearance import GameTextureSource, parse_blend_material
from source.terrain_materials import (
    CLIFF_BASETEXTURE,
    CLIFF_BASETEXTURE2,
    DIRT_BASETEXTURE,
    DIRT_BASETEXTURE2,
    ORIGINAL_CLIFF_GRASS_MATERIAL,
    SEAMLESS_CLIFF_GRASS_MATERIAL,
    SEAMLESS_CLIFF_GRASS_SCALE,
    SEAMLESS_DIRT_GRASS_MATERIAL,
    custom_terrain_vmt_text,
    install_custom_terrain_materials,
    referenced_custom_terrain_materials,
    seamless_cliff_grass_vmt_text,
    seamless_dirt_grass_vmt_text,
)
from tests.test_bsp_pakfile import GAMEINFO, _bsp, _entities, _lumps, _pak, _vpk, _write


def test_seamless_cliff_vmt_is_source2013_compatible_and_references_stock_vtfs() -> None:
    vmt = seamless_cliff_grass_vmt_text()
    lowered = vmt.lower()

    assert '"worldvertextransition"' in lowered
    assert f'"$basetexture" "{CLIFF_BASETEXTURE}"' in lowered
    assert f'"$basetexture2" "{CLIFF_BASETEXTURE2}"' in lowered
    assert f'"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"' in lowered
    assert SEAMLESS_CLIFF_GRASS_SCALE == pytest.approx(1.0 / 640.0)
    assert '"%detailtype" "tropicvendetta_grass01"' in lowered
    assert '"$surfaceprop" "grass"' in lowered
    assert '"$surfaceprop2" "boulder"' in lowered

    # Strict Source 2013 compatibility: no normal $bumpmap (original has no $ssbump) and no $detail.
    assert "$bumpmap" not in lowered
    assert "$bumptransform" not in lowered
    assert "$detail" not in lowered
    assert "$detailscale" not in lowered
    assert "worldvertextransition_hdr_dx9" not in lowered

    parsed = parse_blend_material(vmt)
    assert parsed.base == CLIFF_BASETEXTURE
    assert parsed.base2 == CLIFF_BASETEXTURE2

    dirt_vmt = seamless_dirt_grass_vmt_text()
    dirt_low = dirt_vmt.lower()
    assert f'"$basetexture" "{DIRT_BASETEXTURE}"' in dirt_low
    assert f'"$basetexture2" "{DIRT_BASETEXTURE2}"' in dirt_low
    assert f'"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"' in dirt_low
    assert "$bumpmap" not in dirt_low and "$detail" not in dirt_low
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


def test_pakfile_packs_seamless_vmt_and_treats_stock_vtfs_as_official(tmp_path: Path) -> None:
    root = tmp_path / "Empires"
    game = root / "empires"
    _write(game / "gameinfo.txt", GAMEINFO)
    _write(
        game / "materials_dir.vpk",
        _vpk([
            f"materials/{CLIFF_BASETEXTURE}.vtf",
            f"materials/{CLIFF_BASETEXTURE2}.vtf",
        ]),
    )
    _write(root / "hl2" / "hl2_textures_dir.vpk", _vpk(["materials/sprites/glow.vmt"]))
    _write(root / "hl2" / "materials" / "detail" / "detailsprites.vmt", '"UnlitGeneric" {}')
    for suffix in ("bk", "dn", "ft", "lf", "rt", "up"):
        _write(game / "materials" / "skybox" / f"sky20{suffix}.vmt", f'"UnlitGeneric" {{ "$basetexture" "skybox/sky20{suffix}" }}')
        _write(game / "materials" / "skybox" / f"sky20{suffix}.vtf", b"VTF")

    staging = tmp_path / "stage"
    install_custom_terrain_materials(staging)

    bsp = _write(
        tmp_path / "out" / "tg_seamless_test.bsp",
        _bsp(_entities(sky="sky20"), [SEAMLESS_CLIFF_GRASS_MATERIAL]),
    )
    result = pack_custom_assets(PakRequest(bsp, game, (staging,)))
    assert result.success
    assert result.missing == ()
    vmt_rel = f"materials/{SEAMLESS_CLIFF_GRASS_MATERIAL}.vmt"
    assert vmt_rel in result.packed
    assert f"materials/{CLIFF_BASETEXTURE}.vtf" in result.official
    assert f"materials/{CLIFF_BASETEXTURE2}.vtf" in result.official
    assert f"materials/{CLIFF_BASETEXTURE}.vtf" not in result.packed
    assert f"materials/{CLIFF_BASETEXTURE2}.vtf" not in result.packed

    pak = _pak(bsp.read_bytes())
    assert pak[vmt_rel].decode("utf-8") == seamless_cliff_grass_vmt_text()


def test_game_texture_source_resolves_custom_seamless_vmt_without_loose_file(tmp_path: Path) -> None:
    game = tmp_path / "empires"
    game.mkdir()
    _write(game / "gameinfo.txt", GAMEINFO)
    source = GameTextureSource(game)
    blend = source.material(SEAMLESS_CLIFF_GRASS_MATERIAL)
    assert blend is not None
    assert blend.base == CLIFF_BASETEXTURE
    assert blend.base2 == CLIFF_BASETEXTURE2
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
