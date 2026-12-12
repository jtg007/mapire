"""Unit tests for filtered VPK catalog, lazy disk-cached thumbnails, dynamic VMT wrappers & slot export."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
from PIL import Image

from core import (
    Base,
    EndpointKind,
    Faction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    TextureSettings,
    TextureSlots,
    ensure_valid,
    generate_terrain,
)
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.material_catalog import MaterialCatalog
from source.material_thumbnails import MaterialThumbnailCache
from source.terrain_materials import (
    build_seamless_wrapper_vmt,
    build_skybox_3d_wrapper_vmt,
    custom_terrain_vmt_text,
    install_custom_terrain_materials,
    resolve_seamless_material,
    resolve_skybox_3d_material,
)
from source.vtf_read import FORMAT_RGBA8888


def _make_vtf_rgba(width: int, height: int, rgba: tuple[int, int, int, int]) -> bytes:
    """Create a minimal valid VTF 7.2 uncompressed RGBA8888 file (single mip)."""

    header_size = 80
    header = bytearray(header_size)
    header[0:4] = b"VTF\0"
    struct.pack_into("<3I", header, 4, 7, 2, header_size)
    struct.pack_into("<2HIH", header, 16, width, height, 0, 1)
    struct.pack_into("<i", header, 52, FORMAT_RGBA8888)
    header[56] = 1  # mip_count
    struct.pack_into("<i", header, 57, -1)  # low_format = NONE
    header[61] = 0
    header[62] = 0
    struct.pack_into("<H", header, 63, 1)  # depth
    pixels = np.tile(np.array(rgba, dtype=np.uint8), (height, width, 1)).tobytes()
    return bytes(header) + pixels


def _build_fake_game_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    mats = root / "materials"
    (mats / "common" / "terrain").mkdir(parents=True)
    (mats / "models" / "props").mkdir(parents=True)
    (mats / "tools").mkdir(parents=True)
    (mats / "decals").mkdir(parents=True)

    # Valid VTFs
    (mats / "common" / "terrain" / "sand.vtf").write_bytes(_make_vtf_rgba(32, 32, (220, 190, 120, 255)))
    (mats / "common" / "terrain" / "rock.vtf").write_bytes(_make_vtf_rgba(32, 32, (90, 85, 80, 255)))
    (mats / "common" / "terrain" / "dirt.vtf").write_bytes(_make_vtf_rgba(32, 32, (130, 95, 60, 255)))
    (mats / "models" / "props" / "crate.vtf").write_bytes(_make_vtf_rgba(16, 16, (100, 100, 100, 255)))
    (mats / "tools" / "nodraw.vtf").write_bytes(_make_vtf_rgba(16, 16, (255, 255, 0, 255)))
    (mats / "decals" / "stain.vtf").write_bytes(_make_vtf_rgba(16, 16, (40, 40, 40, 255)))

    # Usable WorldVertexTransition with %detailtype & $bumpmap (needs seamless & skybox wrappers)
    (mats / "common" / "terrain" / "blend_sand_rock.vmt").write_text(
        '"WorldVertexTransition"\n'
        "{\n"
        '\t"$basetexture" "common/terrain/sand"\n'
        '\t"$basetexture2" "common/terrain/rock"\n'
        '\t"$bumpmap" "common/terrain/sand_n"\n'
        '\t"$detail" "detail/noise"\n'
        '\t"%detailtype" "grass_tufts"\n'
        '\t"$surfaceprop" "sand"\n'
        '\t"$surfaceprop2" "rock"\n'
        "}\n",
        encoding="utf-8",
    )
    # Usable LightmappedGeneric
    (mats / "common" / "terrain" / "solid_dirt.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "common/terrain/dirt"\n}\n',
        encoding="utf-8",
    )
    # Excluded: prop model texture (VertexLitGeneric + models/ prefix)
    (mats / "models" / "props" / "crate.vmt").write_text(
        '"VertexLitGeneric"\n{\n\t"$basetexture" "models/props/crate"\n}\n',
        encoding="utf-8",
    )
    # Excluded: tools/ prefix even if LightmappedGeneric
    (mats / "tools" / "toolsnodraw.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "tools/nodraw"\n}\n',
        encoding="utf-8",
    )
    # Excluded: UnlitGeneric shader
    (mats / "common" / "terrain" / "ui_banner.vmt").write_text(
        '"UnlitGeneric"\n{\n\t"$basetexture" "common/terrain/sand"\n}\n',
        encoding="utf-8",
    )
    # Usable decal (LightmappedGeneric under decals/)
    (mats / "decals" / "stain.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "decals/stain"\n}\n',
        encoding="utf-8",
    )
    return root


def test_catalog_strict_shader_and_prefix_filtering(tmp_path) -> None:
    game_dir = _build_fake_game_dir(tmp_path / "empires")
    catalog = MaterialCatalog(game_dir)
    entries = catalog.list_usable_materials()
    names = {e.name for e in entries}

    assert "common/terrain/blend_sand_rock" in names
    assert "common/terrain/solid_dirt" in names
    assert "decals/stain" in names
    # Prop models, tools, and UnlitGeneric strictly excluded
    assert "models/props/crate" not in names
    assert "tools/toolsnodraw" not in names
    assert "common/terrain/ui_banner" not in names

    no_decals = {e.name for e in catalog.list_usable_materials(include_decals=False)}
    assert "decals/stain" not in no_decals

    blend = next(e for e in entries if e.name == "common/terrain/blend_sand_rock")
    assert blend.is_blend is True
    assert blend.has_detailtype is True
    assert blend.has_seamless_scale is False
    assert blend.has_bumpmap is True


def test_lazy_disk_cached_thumbnails(tmp_path) -> None:
    game_dir = _build_fake_game_dir(tmp_path / "empires")
    cache_root = tmp_path / "thumb_cache"
    catalog = MaterialCatalog(game_dir)
    cache = MaterialThumbnailCache(catalog, cache_root=cache_root, size_px=64)

    # Strictly lazy: nothing created on initialization.
    assert not cache_root.exists()

    png_path = cache.get_thumbnail_path("common/terrain/blend_sand_rock")
    assert png_path is not None and png_path.is_file()

    # Verify diagonal split: top-left pixel ~ sand (220,190,120), bottom-right ~ rock (90,85,80).
    with Image.open(png_path) as img_file:
        img = np.asarray(img_file)
    assert img.shape == (64, 64, 3)
    assert tuple(int(v) for v in img[4, 4]) == (220, 190, 120)
    assert tuple(int(v) for v in img[60, 60]) == (90, 85, 80)

    # Second call returns cached PNG without re-decoding VTF.
    mtime_before = png_path.stat().st_mtime_ns
    cache2 = MaterialThumbnailCache(catalog, cache_root=cache_root, size_px=64)
    png_path2 = cache2.get_thumbnail_path("common/terrain/blend_sand_rock")
    assert png_path2 == png_path
    assert png_path2.stat().st_mtime_ns == mtime_before


def test_dynamic_seamless_and_detail_free_skybox_wrappers_and_export(tmp_path) -> None:
    game_dir = _build_fake_game_dir(tmp_path / "empires")
    catalog = MaterialCatalog(game_dir)

    wrapped = resolve_seamless_material(
        "common/terrain/blend_sand_rock", catalog=catalog, repeat_hu=512.0, auto_seamless=True
    )
    assert wrapped.startswith("terrain_generator/s_")
    assert len(wrapped) <= 32
    vmt = custom_terrain_vmt_text(wrapped)
    assert vmt is not None
    assert '"$seamless_scale" "0.00195312"' in vmt
    assert '"%detailtype" "grass_tufts"' in vmt
    assert "$bumpmap" not in vmt
    assert "$detail" not in vmt

    sky_wrapped = resolve_skybox_3d_material(wrapped, catalog=catalog)
    assert sky_wrapped.startswith("terrain_generator/k_")
    assert len(sky_wrapped) <= 32
    sky_vmt = custom_terrain_vmt_text(sky_wrapped)
    assert sky_vmt is not None
    assert "%detailtype" not in sky_vmt
    assert '"$seamless_scale" "0.00976560"' in sky_vmt  # 512 HU repeat * 3.2 mountain factor, 1:16 space
    assert "$bumpmap" not in sky_vmt
    assert "$detail" not in sky_vmt

    # Export with overridden slots emits the wrapped seamless terrain + detail-free 3D skybox + border + track.
    state = ProjectState(
        map_name="slot_export_test",
        map_width_hu=8192.0,
        map_height_hu=4096.0,
        seed=7,
        be_base=Base(Faction.BE, -2500.0, 0.0),
        nf_base=Base(Faction.NF, 2500.0, 0.0),
        resources=(
            Resource("r1", -1500.0, 500.0),
            Resource("r2", 1500.0, -500.0),
        ),
        routes=(
            Route(
                "rt1",
                RouteType.MAIN,
                (Point2D(-2500.0, 0.0), Point2D(2500.0, 0.0)),
                512.0,
                RouteEndpoint(EndpointKind.BASE, "BE"),
                RouteEndpoint(EndpointKind.BASE, "NF"),
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, route_track_width_hu=384.0),
        textures=TextureSettings(
            slots=TextureSlots(
                main_material="common/terrain/blend_sand_rock",
                path_material="common/terrain/solid_dirt",
                skybox_3d_material=None,
                track_overlay_material="decals/stain",
                border_material="common/terrain/solid_dirt",
                auto_seamless=True,
                seamless_repeat_hu=512.0,
            )
        ),
    )
    terrain = generate_terrain(state)
    state = ensure_valid(ProjectState(**{**state.__dict__, "terrain_result": terrain}))

    result = build_empires_starter_document(
        state,
        terrain,
        EmpiresStarterProfile(enable_3d_skybox=True),
        catalog=catalog,
    )
    doc = result.require_document()
    disp_mats = {side.material for solid in doc.world.solids for side in solid.sides if side.displacement is not None}
    assert wrapped in disp_mats
    assert sky_wrapped in disp_mats

    overlay_mats = {
        dict(e.properties).get("material")
        for e in doc.entities
        if e.classname == "info_overlay"
    }
    assert overlay_mats == {"decals/stain"}

    # Installing referenced custom materials writes both dynamic wrapper VMTs atomically.
    out_root = tmp_path / "stage"
    vmf_stub = f'"material" "{wrapped}"\n"material" "{sky_wrapped}"\n'
    written = install_custom_terrain_materials(out_root, vmf_stub)
    written_names = {p.name for p in written}
    assert f"{wrapped.split('/')[-1]}.vmt" in written_names
    assert f"{sky_wrapped.split('/')[-1]}.vmt" in written_names
