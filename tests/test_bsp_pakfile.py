"""D-152: embed non-official assets into the BSP pakfile so a shared map is self-contained."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import zipfile

import pytest

from source.compiler import CompileResult, CompileStage, PakRequest, pack_custom_assets
from source.compiler.pakfile import (
    HEADER_SIZE,
    LUMP_PAKFILE,
    OfficialContent,
    build_pakfile,
    mdl_material_candidates,
    vmt_references,
)

GAMEINFO = """"GameInfo"
{
    FileSystem
    {
        SearchPaths
        {
            game+mod            |gameinfo_path|custom/*
            game+mod            |gameinfo_path|materials_dir.vpk
            mod+mod_write       |gameinfo_path|.
            game                |all_source_engine_paths|hl2/hl2_textures.vpk
            game                |all_source_engine_paths|hl2
            game+download       |gameinfo_path|download
        }
    }
}
"""


def _vpk(entries: list[str]) -> bytes:
    tree = bytearray()
    by_ext: dict[str, dict[str, list[str]]] = {}
    for entry in entries:
        folder, _, filename = entry.rpartition("/")
        name, _, ext = filename.rpartition(".")
        by_ext.setdefault(ext, {}).setdefault(folder or " ", []).append(name)
    for ext, folders in by_ext.items():
        tree += ext.encode() + b"\0"
        for folder, names in folders.items():
            tree += folder.encode() + b"\0"
            for name in names:
                tree += name.encode() + b"\0" + struct.pack("<IHHIIH", 0, 0, 0x7FFF, 0, 0, 0xFFFF)
            tree += b"\0"
        tree += b"\0"
    tree += b"\0"
    return struct.pack("<III", 0x55AA1234, 1, len(tree)) + bytes(tree)


def _write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def _mdl(textures: list[str], cd_paths: list[str]) -> bytes:
    header = bytearray(b"IDST" + struct.pack("<i", 48) + bytes(400))
    tex_index = len(header)
    strings = bytearray()
    table = bytearray()
    string_base = tex_index + 64 * len(textures) + 4 * len(cd_paths)
    for index, name in enumerate(textures):
        record = bytearray(64)
        struct.pack_into("<i", record, 0, string_base + len(strings) - (tex_index + 64 * index))
        table += record
        strings += name.encode() + b"\0"
    cd_index = tex_index + len(table)
    for path in cd_paths:
        table += struct.pack("<i", string_base + len(strings))
        strings += path.encode() + b"\0"
    struct.pack_into("<iiii", header, 204, len(textures), tex_index, len(cd_paths), cd_index)
    return bytes(header + table + strings)


def _bsp(entities: str, materials: list[str], models: list[str] = (), pak: dict[str, bytes] | None = None,
         pak_at_tail: bool = True) -> bytes:
    lumps: dict[int, bytes] = {0: entities.encode() + b"\0", 43: b"\0".join(m.encode() for m in materials) + b"\0"}
    lumps[1] = b"PLANES" * 7
    body_order = [1, 0, 43]
    sprp = struct.pack("<i", len(models)) + b"".join(m.encode().ljust(128, b"\0") for m in models)
    data = bytearray(HEADER_SIZE)
    data[:8] = b"VBSP" + struct.pack("<i", 20)
    table: dict[int, tuple[int, int]] = {}
    for index in body_order:
        table[index] = (len(data), len(lumps[index]))
        data += lumps[index]
        data += b"\0" * ((-len(data)) % 4)
    # game lump with an absolute sprp offset (must survive the rewrite unchanged)
    game_offset = len(data)
    sprp_offset = game_offset + 4 + 16
    game = struct.pack("<i", 1) + struct.pack("<iHHii", int.from_bytes(b"sprp", "big"), 0, 10, sprp_offset, len(sprp)) + sprp
    table[35] = (game_offset, len(game))
    data += game
    data += b"\0" * ((-len(data)) % 4)
    pak_bytes = build_pakfile(pak or {})
    if pak_at_tail:
        table[40] = (len(data), len(pak_bytes))
        data += pak_bytes
    else:
        table[40] = (len(data), len(pak_bytes))
        data += pak_bytes
        data += b"\0" * ((-len(data)) % 4)
        table[2] = (len(data), 16)
        data += b"TRAILINGLUMP0000"
    for index, (offset, length) in table.items():
        struct.pack_into("<iiii", data, 8 + index * 16, offset, length, 0, 0)
    return bytes(data)


def _lumps(data: bytes) -> list[tuple[int, int, int, int]]:
    return [struct.unpack_from("<iiii", data, 8 + i * 16) for i in range(64)]


def _pak(data: bytes) -> dict[str, bytes]:
    offset, length, _v, _f = _lumps(data)[LUMP_PAKFILE]
    with zipfile.ZipFile(io.BytesIO(data[offset : offset + length])) as archive:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist())
        return {info.filename: archive.read(info) for info in archive.infolist()}


@pytest.fixture()
def install(tmp_path: Path) -> Path:
    root = tmp_path / "Empires"
    game = root / "empires"
    _write(game / "gameinfo.txt", GAMEINFO)
    _write(game / "materials_dir.vpk", _vpk([
        "materials/nature/grass01.vmt", "materials/nature/grass01.vtf", "models/props/rock.mdl",
        "materials/models/props/rock.vmt",
    ]))
    _write(root / "hl2" / "hl2_textures_dir.vpk", _vpk(["materials/sprites/glow.vmt"]))
    _write(root / "hl2" / "materials" / "detail" / "detailsprites.vmt", '"UnlitGeneric" {}')
    sky = game / "materials" / "skybox"
    for suffix in ("bk", "dn", "ft", "lf", "rt", "up"):
        _write(sky / f"tg_skyup{suffix}.vmt", f'"UnlitGeneric" {{ "$basetexture" "skybox/tg_skyup{suffix}" }}')
        _write(sky / f"tg_skyup{suffix}.vtf", b"VTF" + suffix.encode())
    return game


def _entities(sky: str = "tg_skyup", extra: str = "") -> str:
    return (
        '{\n"classname" "worldspawn"\n"skyname" "' + sky + '"\n"detailmaterial" "detail/detailsprites"\n}\n'
        '{\n"classname" "env_sun"\n"material" "sprites/glow.spr"\n}\n' + extra
    )


def test_custom_sky_is_packed_and_official_content_is_not(install: Path, tmp_path: Path) -> None:
    bsp = _write(tmp_path / "out" / "tg_test.bsp", _bsp(_entities(), ["nature/grass01", "tools/toolsskybox"]))

    result = pack_custom_assets(PakRequest(bsp, install))

    assert result.success
    sky_files = {f"materials/skybox/tg_skyup{s}.{e}" for s in ("bk", "dn", "ft", "lf", "rt", "up") for e in ("vmt", "vtf")}
    assert set(result.packed) == sky_files
    assert set(_pak(bsp.read_bytes())) == sky_files
    assert _pak(bsp.read_bytes())["materials/skybox/tg_skyupbk.vtf"] == b"VTFbk"
    assert "materials/nature/grass01.vmt" in result.official  # game VPK
    assert "materials/sprites/glow.vmt" in result.official  # engine VPK from gameinfo
    assert "materials/detail/detailsprites.vmt" in result.official  # engine loose dir from gameinfo
    assert result.missing == ("materials/tools/toolsskybox.vmt",)
    assert [d.code for d in result.diagnostics] == ["custom_asset_missing"]


def test_rewrite_keeps_other_lumps_and_existing_entries_and_is_idempotent(install: Path, tmp_path: Path) -> None:
    original = _bsp(_entities(), ["nature/grass01"], pak={"materials/maps/x/patch.vmt": b"patch"})
    bsp = _write(tmp_path / "tg_test.bsp", original)

    first = pack_custom_assets(PakRequest(bsp, install))
    packed = bsp.read_bytes()

    old_lumps, new_lumps = _lumps(original), _lumps(packed)
    for index in range(64):
        if index != LUMP_PAKFILE:
            assert new_lumps[index] == old_lumps[index]
            offset, length = old_lumps[index][:2]
            assert packed[offset : offset + length] == original[offset : offset + length]
    # the old pakfile was the tail: it is replaced in place, not appended after
    assert new_lumps[LUMP_PAKFILE][0] == old_lumps[LUMP_PAKFILE][0]
    assert len(packed) == new_lumps[LUMP_PAKFILE][0] + new_lumps[LUMP_PAKFILE][1]
    assert _pak(packed)["materials/maps/x/patch.vmt"] == b"patch"
    assert len(first.packed) == 12

    second = pack_custom_assets(PakRequest(bsp, install))
    assert second.success and second.packed == ()
    assert len(second.already_in_bsp) == 12
    assert bsp.read_bytes() == packed

    again = _write(tmp_path / "copy" / "tg_test.bsp", original)
    pack_custom_assets(PakRequest(again, install))
    assert again.read_bytes() == packed  # deterministic bytes


def test_pakfile_not_at_tail_is_appended(install: Path, tmp_path: Path) -> None:
    original = _bsp(_entities(), [], pak_at_tail=False)
    bsp = _write(tmp_path / "tg_test.bsp", original)

    assert pack_custom_assets(PakRequest(bsp, install)).success
    packed = bsp.read_bytes()

    offset, length = _lumps(packed)[LUMP_PAKFILE][:2]
    assert offset >= len(original) and offset % 4 == 0 and offset + length == len(packed)
    assert packed[: len(original)][HEADER_SIZE:] == original[HEADER_SIZE:]
    assert len(_pak(packed)) == 12


def test_search_roots_and_minimap_are_packed_under_the_map_name(install: Path, tmp_path: Path) -> None:
    staging = tmp_path / "stage"
    _write(staging / "materials" / "maps" / "tg_shared.vmt", '"UnlitGeneric" { "$basetexture" "maps/tg_shared" }')
    _write(staging / "materials" / "maps" / "tg_shared.vtf", b"VTFmap")
    _write(staging / "resource" / "maps" / "tg_shared.txt", "overview")
    _write(staging / "materials" / "skybox" / "tg_skyupbk.vtf", b"VTFstaged")
    bsp = _write(tmp_path / "out" / "build_wrapper.bsp", _bsp(_entities(), []))

    result = pack_custom_assets(PakRequest(bsp, install, (staging,), "tg_shared"))

    pak = _pak(bsp.read_bytes())
    assert pak["materials/maps/tg_shared.vtf"] == b"VTFmap"
    assert pak["resource/maps/tg_shared.txt"] == b"overview"
    assert pak["materials/skybox/tg_skyupbk.vtf"] == b"VTFstaged"  # project staging wins over game loose
    assert result.missing == ()


def test_custom_static_prop_model_brings_its_files_and_materials(install: Path, tmp_path: Path) -> None:
    models = install / "models" / "custom"
    _write(models / "tree.mdl", _mdl(["bark"], ["models/custom/", "models/shared"]))
    _write(models / "tree.vvd", b"vvd")
    _write(models / "tree.dx90.vtx", b"vtx")
    _write(install / "materials" / "models" / "shared" / "bark.vmt",
           '"VertexLitGeneric"\n{\n "$basetexture" "models/shared/bark"\n // "$bumpmap" "models/shared/nope"\n}')
    _write(install / "materials" / "models" / "shared" / "bark.vtf", b"bark")
    bsp = _write(tmp_path / "tg_test.bsp", _bsp(_entities(), [], models=["models/custom/tree.mdl", "models/props/rock.mdl"]))

    result = pack_custom_assets(PakRequest(bsp, install))

    assert {
        "models/custom/tree.mdl", "models/custom/tree.vvd", "models/custom/tree.dx90.vtx",
        "materials/models/shared/bark.vmt", "materials/models/shared/bark.vtf",
    } <= set(result.packed)
    assert "models/props/rock.mdl" in result.official
    assert result.missing == ()


def test_invalid_bsp_fails_without_touching_the_file(install: Path, tmp_path: Path) -> None:
    bsp = _write(tmp_path / "broken.bsp", b"NOTABSP" * 200)

    result = pack_custom_assets(PakRequest(bsp, install))

    assert not result.success
    assert result.diagnostics[0].code == "pakfile_failed"
    assert bsp.read_bytes() == b"NOTABSP" * 200


def test_missing_gameinfo_is_a_structured_failure(tmp_path: Path) -> None:
    bsp = _write(tmp_path / "x.bsp", b"")
    result = pack_custom_assets(PakRequest(bsp, tmp_path))
    assert not result.success and result.diagnostics[0].code == "game_path_invalid"


def test_vmt_and_mdl_parsers() -> None:
    textures, materials = vmt_references(
        '"Patch"\n{\n include "materials/generic/base.vmt"\n insert { "$envmap" "env_cubemap" }\n'
        ' "$basetexture" "Maps\\X\\Ground"\n $bumpmap "maps/x/ground_n.vtf"\n "$refracttexture" "_rt_Refraction"\n}'
    )
    assert textures == ("maps/x/ground", "maps/x/ground_n")
    assert materials == ("generic/base",)
    assert mdl_material_candidates(_mdl(["Bark"], ["models\\custom"])) == (("bark",), ("models/custom/",))


def test_official_content_reads_gameinfo_engine_paths(install: Path) -> None:
    content = OfficialContent(install)
    assert content.contains("materials/sprites/glow.vmt")
    assert content.contains("materials/detail/detailsprites.vmt")
    assert not content.contains("materials/skybox/tg_skyupbk.vmt")  # loose in the game dir = custom


def test_compile_worker_appends_pakfile_stage(install: Path, tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    from ui.compile_worker import CompileWorker
    from source.compiler import VBSPCompileRequest

    bsp = _write(tmp_path / "tg_test.bsp", _bsp(_entities(), []))
    base = CompileResult(True, CompileStage.VRAD, 0, (), "log", "", bsp, 1.0, ())
    worker = CompileWorker(
        VBSPCompileRequest(tmp_path / "tg_test.vmf", tmp_path / "vbsp", install),
        pak_request=PakRequest(bsp, install),
    )
    result = worker._with_pakfile(base)
    assert result.success and "--- pakfile ---" in result.stdout
    assert len(_pak(bsp.read_bytes())) == 12

    _write(bsp, b"garbage")
    failed = worker._with_pakfile(base)
    assert not failed.success and failed.stage == CompileStage.PAKFILE and failed.output_bsp_path is None


def test_pakfile_canonicalizes_mixed_case_and_backslash_assets_and_blend_refs(install: Path, tmp_path: Path) -> None:
    staging = tmp_path / "stage"
    # Mixed-case directory & file names on disk with Windows backslashes inside VMT.
    _write(
        staging / "materials" / "Terrain_Generator" / "Custom_Blend.vmt",
        '"WorldVertexTransition"\n'
        "{\n"
        '\t"$basetexture" "Terrain_Generator\\Base_One"\n'
        '\t"$basetexture2" "Terrain_Generator\\Base_Two"\n'
        '\t"$bumpmap" "Terrain_Generator\\Base_One_SSBump"\n'
        '\t"$bumpmap2" "Terrain_Generator\\Base_Two_SSBump"\n'
        '\t"$blendmodulatetexture" "Terrain_Generator\\Mod_Mask"\n'
        '\t"$detail" "Terrain_Generator\\Micro_Detail"\n'
        "}\n",
    )
    for stem in ("Base_One", "Base_Two", "Base_One_SSBump", "Base_Two_SSBump", "Mod_Mask", "Micro_Detail"):
        _write(staging / "materials" / "Terrain_Generator" / f"{stem}.vtf", b"VTF" + stem.encode())

    bsp = _write(
        tmp_path / "out" / "tg_case_test.bsp",
        _bsp(_entities(), ["TERRAIN_GENERATOR\\CUSTOM_BLEND"]),
    )
    result = pack_custom_assets(PakRequest(bsp, install, (staging,)))
    assert result.success
    assert result.missing == ()
    pak = _pak(bsp.read_bytes())
    expected = {
        "materials/terrain_generator/custom_blend.vmt",
        "materials/terrain_generator/base_one.vtf",
        "materials/terrain_generator/base_two.vtf",
        "materials/terrain_generator/base_one_ssbump.vtf",
        "materials/terrain_generator/base_two_ssbump.vtf",
        "materials/terrain_generator/mod_mask.vtf",
        "materials/terrain_generator/micro_detail.vtf",
    }
    assert expected <= set(pak)
    # Every pakfile entry must be canonical lowercase forward-slash.
    assert all(name == name.lower() and "\\" not in name for name in pak)


def test_pakfile_embeds_cheap_skybox_water_patch_and_nodetail_twins(tmp_path: Path) -> None:
    """Dedicated-server safety: cheap skybox water ($forcecheap 1 via VBSP patch), cubemap VTF, and _nodetail twins."""

    from source.terrain_materials import (
        SEAMLESS_CLIFF_GRASS_MATERIAL,
        install_custom_terrain_materials,
        resolve_nodetail_terrain_material,
    )
    from source.water_cubemap import is_cheap_water_vmt, skybox_water_material_name_for

    root = tmp_path / "Empires"
    game = root / "empires"
    _write(game / "gameinfo.txt", GAMEINFO)
    _write(
        game / "materials_dir.vpk",
        _vpk([
            "materials/dev/water_dudv.vtf",
            "materials/common/nature/water/emp_water_01_normal.vtf",
            "materials/common/nature/water/emp_water_01_lake_beneath.vmt",
            "materials/nature/terrain/blend_dirt_rock_genericmodulate.vtf",
        ]),
    )
    _write(root / "hl2" / "hl2_textures_dir.vpk", _vpk(["materials/sprites/glow.vmt"]))
    _write(root / "hl2" / "materials" / "detail" / "detailsprites.vmt", '"UnlitGeneric" {}')
    sky = game / "materials" / "skybox"
    for suffix in ("bk", "dn", "ft", "lf", "rt", "up"):
        _write(sky / f"tg_skyup{suffix}.vmt", f'"UnlitGeneric" {{ "$basetexture" "skybox/tg_skyup{suffix}" }}')
        _write(sky / f"tg_skyup{suffix}.vtf", b"VTF" + suffix.encode())

    cheap_water = skybox_water_material_name_for("common/nature/water/emp_water_tropical", "138 172 198")
    nodetail_mat = resolve_nodetail_terrain_material(SEAMLESS_CLIFF_GRASS_MATERIAL)
    staging = tmp_path / "stage"
    vmf_stub = f'"material" "{cheap_water}"\n"material" "{nodetail_mat}"\n"material" "{SEAMLESS_CLIFF_GRASS_MATERIAL}"\n'
    install_custom_terrain_materials(staging, vmf_stub)
    # Stub synthesized VTFs referenced by the terrain blend VMTs so missing == ().
    for stem in ("meadow_grass_v3", "meadow_grass_v3_ssbump", "canyon_rock_v3", "canyon_rock_v3_ssbump"):
        _write(staging / "materials" / "terrain_generator" / f"{stem}.vtf", b"VTF" + stem.encode())

    # Simulate VBSP's embedded _depth_32.vmt patch that includes our cheap skybox water VMT.
    water_patch_mat = f"maps/emp_test/{cheap_water}_depth_32"
    water_patch_vmt = (
        '"patch"\n{\n'
        f'\t"include"\t\t"materials/{cheap_water}.vmt"\n'
        '\t"insert"\n\t{\n\t\t"$waterdepth"\t\t"32"\n\t}\n}\n'
    ).encode("latin-1")

    bsp = _write(
        tmp_path / "out" / "emp_test.bsp",
        _bsp(
            _entities(),
            [water_patch_mat, nodetail_mat, SEAMLESS_CLIFF_GRASS_MATERIAL],
            pak={f"materials/{water_patch_mat}.vmt": water_patch_vmt},
        ),
    )
    result = pack_custom_assets(PakRequest(bsp, game, (staging,)))
    assert result.success
    assert result.missing == ()
    pak = _pak(bsp.read_bytes())

    cheap_vmt_key = f"materials/{cheap_water}.vmt"
    cubemap_vtf_key = "materials/terrain_generator/water_cubemap_8aacc6.vtf"
    nodetail_vmt_key = f"materials/{nodetail_mat}.vmt"
    regular_vmt_key = f"materials/{SEAMLESS_CLIFF_GRASS_MATERIAL}.vmt"
    assert {cheap_vmt_key, cubemap_vtf_key, nodetail_vmt_key, regular_vmt_key} <= set(pak)
    assert is_cheap_water_vmt(pak[cheap_vmt_key].decode("latin-1"))
    assert "%detailtype" not in pak[nodetail_vmt_key].decode("latin-1").lower()
    assert all(name == name.lower() and "\\" not in name for name in pak)


def test_pakfile_packs_download_custom_mappacks_infodecal_and_ignores_breakable_enum(install: Path, tmp_path: Path) -> None:
    # Assets in download/, custom/<pack>/, and mappacks/<pack>/ must be discovered and packed.
    for suf in ("bk", "dn", "ft", "lf", "rt", "up"):
        _write(
            install / "download" / "materials" / "skybox" / f"sky_kutm{suf}.vmt",
            f'"sky" {{ "$hdrcompressedTexture" "skybox/sky_kutm{suf}" "$basetexture" "skybox/sky_kutm{suf}" }}',
        )
        _write(install / "download" / "materials" / "skybox" / f"sky_kutm{suf}.vtf", b"SKY" + suf.encode())
    _write(
        install / "download" / "materials" / "kutm" / "sign_left.vmt",
        '"LightmappedGeneric" { "$basetexture" "kutm/sign_left" }',
    )
    _write(install / "download" / "materials" / "kutm" / "sign_left.vtf", b"DECAL")
    _write(
        install / "custom" / "my_pack" / "materials" / "custom_pack" / "wall01.vmt",
        '"LightmappedGeneric" { "$basetexture" "custom_pack/wall01" }',
    )
    _write(install / "custom" / "my_pack" / "materials" / "custom_pack" / "wall01.vtf", b"WALL")
    _write(
        install / "mappacks" / "winter" / "materials" / "winter_pack" / "snow01.vmt",
        '"LightmappedGeneric" { "$basetexture" "winter_pack/snow01" }',
    )
    _write(install / "mappacks" / "winter" / "materials" / "winter_pack" / "snow01.vtf", b"SNOW")

    extra_ents = (
        '{\n"classname" "func_breakable"\n"material" "0"\n}\n'
        '{\n"classname" "infodecal"\n"texture" "kutm/sign_left"\n}\n'
    )
    # Include a VBSP-generated cubemap patch VMT referencing unbaked c128_256_64.vtf (should not warn missing)
    cube_patch = (
        '"patch"\n{\n"include" "materials/nature/grass01.vmt"\n'
        '"replace" { "$envmap" "maps/emp_dl/c128_256_64" }\n}\n'
    ).encode("latin-1")
    bsp = _write(
        tmp_path / "emp_dl.bsp",
        _bsp(
            _entities(sky="sky_kutm", extra=extra_ents),
            ["custom_pack/wall01", "winter_pack/snow01", "maps/emp_dl/nature/grass01_128_256_64"],
            pak={"materials/maps/emp_dl/nature/grass01_128_256_64.vmt": cube_patch},
        ),
    )

    result = pack_custom_assets(PakRequest(bsp, install, map_name="emp_dl"))
    assert result.success
    assert result.missing == ()
    pak = _pak(bsp.read_bytes())
    assert "materials/skybox/sky_kutmrt.vmt" in pak
    assert "materials/skybox/sky_kutmrt.vtf" in pak
    assert "materials/kutm/sign_left.vmt" in pak
    assert "materials/kutm/sign_left.vtf" in pak
    assert "materials/custom_pack/wall01.vtf" in pak
    assert "materials/winter_pack/snow01.vtf" in pak
    assert "materials/0.vmt" not in result.missing


def test_pakfile_auto_packs_custom_particles_and_per_map_manifest(install: Path, tmp_path: Path) -> None:
    # Stock particles_manifest.txt lists stock_snow.pcf (should NOT be redundantly packed).
    _write(
        install / "particles" / "particles_manifest.txt",
        'particles_manifest\n{\n\t"file"\t"!particles/stock_snow.pcf"\n}\n',
    )
    _write(install / "particles" / "stock_snow.pcf", b"<!-- dmx -->\x00stock_snow_fx\x00")

    # Custom download/particles/starfield.pcf defines particle_snowclouds & references a custom sprite VMT.
    _write(
        install / "download" / "particles" / "starfield.pcf",
        b"<!-- dmx binary -->\x00particle_snowclouds\x00particle_kutm_tracers\x00kutm/fx/star_sprite.vmt\x00",
    )
    _write(
        install / "download" / "materials" / "kutm" / "fx" / "star_sprite.vmt",
        '"UnlitGeneric" { "$basetexture" "kutm/fx/star_sprite" }',
    )
    _write(install / "download" / "materials" / "kutm" / "fx" / "star_sprite.vtf", b"STAR")

    extra_ents = (
        '{\n"classname" "info_particle_system"\n"effect_name" "particle_snowclouds"\n}\n'
        '{\n"classname" "info_particle_system"\n"effect_name" "stock_snow_fx"\n}\n'
    )
    bsp = _write(
        tmp_path / "emp_snow_test.bsp",
        _bsp(_entities(extra=extra_ents), ["nature/grass01"]),
    )

    result = pack_custom_assets(PakRequest(bsp, install, map_name="emp_snow_test"))
    assert result.success
    assert result.missing == ()
    pak = _pak(bsp.read_bytes())
    assert "particles/starfield.pcf" in pak
    assert "particles/stock_snow.pcf" not in pak
    assert "materials/kutm/fx/star_sprite.vmt" in pak
    assert "materials/kutm/fx/star_sprite.vtf" in pak
    manifest_key = "maps/emp_snow_test_particles.txt"
    assert manifest_key in pak
    assert '"!particles/starfield.pcf"' in pak[manifest_key].decode("utf-8")



