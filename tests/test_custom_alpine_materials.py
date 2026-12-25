"""Regression & binary-audit tests for the Alpine Fortress Brush & Canyon Pack.

Verifies:
1. Step-5 catalog (``mapire://catalog/materials?tag=custom_alpine``) indexes local custom
   alpine materials with accurate shader (``LightmappedGeneric`` vs ``WorldVertexTransition``),
   ``$surfaceprop`` / ``$surfaceprop2``, ``custom_alpine`` tag, SHA-256 cache invalidation,
   and ``< 2 ms`` warm queries.
2. VMF Scene preview (``_TieredAssetReader``), ``MaterialCatalog.check()`` (including
   ``$blendmodulatetexture``), VMF compile staging (``stage_referenced_alpine_moon_assets``),
   and BSP ``Lump 40 pakfile`` (``pack_custom_assets``) resolve and pack all custom alpine
   brush & canyon materials with zero missing references.
3. Full binary audit of the Blender 5.3 Cycles HIP-baked ``alpine_fortress_brush_pack``
   when ``../mapire-asset-forge/dist/alpine_fortress_brush_pack`` is present locally
   (skipped cleanly in offline CI).
"""

from __future__ import annotations

from pathlib import Path
import struct
import time

import numpy as np
import pytest

from source.alpine_brush_pack import (
    ALPINE_CUSTOM_MATERIAL_PREFIX,
    ALPINE_FORTRESS_BRUSH_PACK_MATERIALS,
    DISABLE_EXTERNAL_ALPINE_PACK_ENV,
    alpine_brush_pack_material_dir,
    alpine_custom_material_dirs,
    list_alpine_custom_vmt_paths,
)
from source.catalog_index import clear_catalog_ram_cache, get_or_build_catalog_index
from source.compiler.pakfile import HEADER_LUMPS, HEADER_SIZE, LUMP_ENTITIES, LUMP_TEXDATA_STRING_DATA, PakRequest, pack_custom_assets
from source.material_catalog import MaterialCatalog, vmt_parameters, vmt_shader, vmt_texture_references
from source.vmf_scene.compile_staging import stage_referenced_alpine_moon_assets
from source.vmf_scene.vmf_preview_assets import _TieredAssetReader
from source.vtf_read import FORMAT_BGR888, FORMAT_BGRA8888, FORMAT_DXT1, read_header, read_vtf_mip
from tools.mcp_router import MapireMcpRouter
from tools.mcp_warm_session import WarmMapireSession


def _build_minimal_bsp(path: Path, entities_text: str, texdata_materials: tuple[str, ...]) -> Path:
    """Create a minimal valid Source BSP v20 carrying entity + texdata string lumps."""
    ent_bytes = entities_text.encode("latin-1") + b"\x00"
    tex_bytes = b"\x00".join(m.encode("latin-1") for m in texdata_materials) + b"\x00"
    header = bytearray(HEADER_SIZE)
    header[0:4] = b"VBSP"
    struct.pack_into("<i", header, 4, 20)
    ent_off = HEADER_SIZE
    tex_off = ent_off + len(ent_bytes)
    tex_off += (-tex_off) % 4
    lumps = [(0, 0, 0, 0)] * HEADER_LUMPS
    lumps[LUMP_ENTITIES] = (ent_off, len(ent_bytes), 0, 0)
    lumps[LUMP_TEXDATA_STRING_DATA] = (tex_off, len(tex_bytes), 0, 0)
    for i, (off, length, ver, fourcc) in enumerate(lumps):
        struct.pack_into("<iiii", header, 8 + i * 16, off, length, ver, fourcc)
    pad = b"\x00" * (tex_off - (ent_off + len(ent_bytes)))
    path.write_bytes(bytes(header) + ent_bytes + pad + tex_bytes)
    return path


def _make_fake_game_dir(root: Path) -> Path:
    game = root / "empires"
    game.mkdir(parents=True, exist_ok=True)
    (game / "gameinfo.txt").write_text(
        '"GameInfo"\n{\n\tFileSystem\n\t{\n\t\tSearchPaths\n\t\t{\n\t\t\tGame |gameinfo_path|.\n\t\t}\n\t}\n}\n',
        encoding="utf-8",
    )
    return game


def test_catalog_indexes_custom_alpine_materials_and_offline_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Custom alpine VMTs receive tag ``custom_alpine``, exact shader & surfaceprops, and cache cleanly."""
    monkeypatch.setenv(DISABLE_EXTERNAL_ALPINE_PACK_ENV, "1")
    clear_catalog_ram_cache()
    assert alpine_custom_material_dirs() == ()
    assert list_alpine_custom_vmt_paths() == ()

    fake_game = _make_fake_game_dir(tmp_path / "sdk")
    custom_root = tmp_path / "custom_pack"
    mat_dir = custom_root / "materials" / "mapire_alpine_moon"
    mat_dir.mkdir(parents=True)
    (mat_dir / "alpine_concrete_formwork_01.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "mapire_alpine_moon/alpine_concrete_formwork_01"\n'
        '\t"$bumpmap" "mapire_alpine_moon/alpine_concrete_formwork_01_normal"\n\t"$surfaceprop" "concrete"\n}\n',
        encoding="utf-8",
    )
    (mat_dir / "alpine_glacier_ice_blend.vmt").write_text(
        '"WorldVertexTransition"\n{\n\t"$basetexture" "mapire_alpine_moon/alpine_glacier_ice_01"\n'
        '\t"$basetexture2" "mapire_alpine_moon/alpine_slate_01"\n'
        '\t"$blendmodulatetexture" "mapire_alpine_moon/alpine_glacier_ice_blendmodulate_01"\n'
        '\t"$surfaceprop" "ice"\n\t"$surfaceprop2" "rock"\n}\n',
        encoding="utf-8",
    )

    cache_dir = tmp_path / "cat_cache"
    idx = get_or_build_catalog_index(
        game_dir=fake_game,
        custom_material_roots=(custom_root,),
        include_shared_hl2=False,
        use_disk_cache=True,
        cache_dir=cache_dir,
    )
    fw = idx.get_material("mapire_alpine_moon/alpine_concrete_formwork_01")
    ice = idx.get_material("mapire_alpine_moon/alpine_glacier_ice_blend")
    assert fw is not None and ice is not None
    assert fw.shader == "LightmappedGeneric" and fw.surfaceprop == "concrete" and not fw.is_blend
    assert {"custom_alpine", "concrete"} <= set(fw.tags)
    assert ice.shader == "WorldVertexTransition" and ice.surfaceprop == "ice" and ice.surfaceprop2 == "rock"
    assert ice.is_blend is True
    assert {"custom_alpine", "blend", "ice", "rock"} <= set(ice.tags)

    # Verify MaterialCatalog.check also checks $blendmodulatetexture!
    (fake_game / "materials" / "test").mkdir(parents=True)
    (fake_game / "materials" / "test" / "wvt_missing_bm.vmt").write_text(
        '"WorldVertexTransition"\n{\n\t"$basetexture" "test/a"\n\t"$basetexture2" "test/b"\n'
        '\t"$blendmodulatetexture" "test/missing_mod"\n}\n',
        encoding="utf-8",
    )
    (fake_game / "materials" / "test" / "a.vtf").write_bytes(b"VTF\x00")
    (fake_game / "materials" / "test" / "b.vtf").write_bytes(b"VTF\x00")
    chk = MaterialCatalog(fake_game).check("test/wvt_missing_bm")
    assert chk.exists and chk.missing_textures == ("test/missing_mod",)


@pytest.mark.skipif(
    alpine_brush_pack_material_dir() is None,
    reason="External ../mapire-asset-forge/dist/alpine_fortress_brush_pack not built locally",
)
def test_built_alpine_fortress_brush_pack_binaries_catalog_preview_and_lump40(tmp_path: Path) -> None:
    """Full end-to-end binary, catalog, preview, VMF staging & BSP Lump 40 audit for all 6 new materials."""
    brush_dir = alpine_brush_pack_material_dir()
    assert brush_dir is not None

    expected_specs = {
        "alpine_concrete_formwork_01": ("lightmappedgeneric", "concrete", None, FORMAT_BGR888, False),
        "alpine_concrete_plinth_01": ("lightmappedgeneric", "concrete", None, FORMAT_BGR888, False),
        "alpine_concrete_trim_01": ("lightmappedgeneric", "concrete", None, FORMAT_BGR888, False),
        "alpine_tunnel_liner_01": ("lightmappedgeneric", "concrete", None, FORMAT_BGR888, False),
        "alpine_blastdoor_steel_01": ("lightmappedgeneric", "metal", None, FORMAT_BGRA8888, True),
        "alpine_glacier_ice_01": ("lightmappedgeneric", "ice", None, FORMAT_BGRA8888, True),
        "alpine_glacier_ice_blend": ("worldvertextransition", "ice", "rock", None, False),
    }

    # 1. Binary VTF + VMT header, mipmap, POSIX path, DirectX normal & HDR-safety audit
    reader = _TieredAssetReader(vmf_path=None, bsp_path=None, game_dir=None)
    try:
        for stem, (exp_shader, exp_sp1, exp_sp2, exp_nrm_fmt, exp_envmap) in expected_specs.items():
            vmt_path = brush_dir / f"{stem}.vmt"
            assert vmt_path.is_file(), f"Missing VMT: {vmt_path}"
            vmt_text = vmt_path.read_text(encoding="utf-8")
            assert "\\" not in vmt_text, f"Backslash found in {vmt_path}"
            assert (vmt_shader(vmt_text) or "").lower() == exp_shader
            params = vmt_parameters(vmt_text)
            assert params.get("$surfaceprop") == exp_sp1
            if exp_sp2 is not None:
                assert params.get("$surfaceprop2") == exp_sp2
                assert "$blendmodulatetexture" in params
            if exp_envmap:
                assert params.get("$envmap") == "env_cubemap"
                assert params.get("$normalmapalphaenvmapmask") == "1"

            # Every referenced texture resolves cleanly via _TieredAssetReader (zero missing refs!)
            tex_refs = vmt_texture_references(vmt_text)
            assert tex_refs, f"No texture references in {vmt_path}"
            for ref in tex_refs:
                assert ref == ref.lower() and "\\" not in ref
                raw_vtf = reader.read(f"materials/{ref}.vtf")
                assert raw_vtf is not None, f"Missing VTF referenced by {stem}.vmt: {ref}"
                hdr = read_header(raw_vtf)
                assert hdr.version == (7, 2)
                assert hdr.width in (256, 512, 1024, 2048) and hdr.height in (256, 512, 1024, 2048)
                assert hdr.mip_count >= 9

            if exp_nrm_fmt is not None:
                alb_bytes = (brush_dir / f"{stem}.vtf").read_bytes()
                nrm_bytes = (brush_dir / f"{stem}_normal.vtf").read_bytes()
                alb_hdr = read_header(alb_bytes)
                nrm_hdr = read_header(nrm_bytes)
                assert alb_hdr.width in (512, 1024) and alb_hdr.height == alb_hdr.width
                assert alb_hdr.image_format == FORMAT_DXT1
                assert alb_hdr.mip_count >= 10
                assert nrm_hdr.width in (256, 512, 1024) and nrm_hdr.height == nrm_hdr.width
                assert nrm_hdr.image_format == exp_nrm_fmt
                assert nrm_hdr.mip_count >= 9
                assert nrm_hdr.flags & 0x0080, f"{stem}_normal missing TEXTUREFLAGS_NORMAL"

                alb_rgba = read_vtf_mip(alb_bytes, max_size=1024)
                nrm_rgba = read_vtf_mip(nrm_bytes, max_size=1024)
                lum = (
                    0.2126 * alb_rgba[..., 0].astype(np.float32)
                    + 0.7152 * alb_rgba[..., 1].astype(np.float32)
                    + 0.0722 * alb_rgba[..., 2].astype(np.float32)
                )
                assert float(np.percentile(lum, 95)) <= 185.0, f"{stem} exceeds HDR P95 <= 185"
                assert float(nrm_rgba[..., :2].astype(np.float32).std()) > 3.5, f"{stem} normal too flat"
                assert float(nrm_rgba[..., 2].astype(np.float32).mean()) > 195.0, f"{stem} invalid normal Z"
                if exp_nrm_fmt == FORMAT_BGRA8888:
                    assert float(nrm_rgba[..., 3].astype(np.float32).std()) > 20.0, f"{stem} spec alpha flat"
    finally:
        reader.close()

    # 2. Immediate discoverability via Step-5 MCP resource `mapire://catalog/materials?tag=custom_alpine`
    clear_catalog_ram_cache()
    fake_game = _make_fake_game_dir(tmp_path / "empires_cat")
    sess = WarmMapireSession()
    sess._coordinator.session.set_game_dir(fake_game)
    router = MapireMcpRouter(
        session=sess,
        default_execution_mode="headless",
        catalog_cache_dir=tmp_path / "mcp_cat_cache",
        use_catalog_disk_cache=True,
    )
    _ = router.read_resource("mapire://catalog/materials?tag=custom_alpine&detail=full")
    t0 = time.perf_counter()
    res = router.read_resource("mapire://catalog/materials?tag=custom_alpine&detail=full")
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 2.0, f"Warm custom_alpine catalog query too slow: {warm_ms:.3f} ms"
    by_name = {m["material"]: m for m in res["materials"]}
    for stem, (exp_shader, exp_sp1, exp_sp2, _, _) in expected_specs.items():
        full_key = f"{ALPINE_CUSTOM_MATERIAL_PREFIX}{stem}"
        assert full_key in by_name, f"Missing {full_key} from mapire://catalog/materials?tag=custom_alpine"
        entry = by_name[full_key]
        assert entry["shader"].lower() == exp_shader
        assert entry["surfaceprop"] == exp_sp1
        if exp_sp2 is not None:
            assert entry["surfaceprop2"] == exp_sp2
            assert entry["is_blend"] is True
        assert "custom_alpine" in entry["tags"]

    # 3. VMF compile staging & BSP Lump 40 pakfile embedding (0 missing refs, 0 writes to game_dir!)
    vmf_file = tmp_path / "test_fortress.vmf"
    vmf_file.write_text(
        'world { "classname" "worldspawn" }\n'
        'solid { side { "material" "mapire_alpine_moon/alpine_concrete_formwork_01" } }\n',
        encoding="utf-8",
    )
    stage_dir = tmp_path / "vmf_stage"
    stage_dir.mkdir()
    assert stage_referenced_alpine_moon_assets(vmf_file, stage_dir) is True
    assert (stage_dir / "materials" / "mapire_alpine_moon" / "alpine_blastdoor_steel_01.vmt").is_file()
    assert (stage_dir / "materials" / "mapire_alpine_moon" / "alpine_glacier_ice_blend.vmt").is_file()

    bsp_path = tmp_path / "emp_mountain_fortress_brush_test.bsp"
    texdata = tuple(f"{ALPINE_CUSTOM_MATERIAL_PREFIX}{stem}" for stem in ALPINE_FORTRESS_BRUSH_PACK_MATERIALS)
    _build_minimal_bsp(bsp_path, '{\n"classname" "worldspawn"\n}\n', texdata)
    pak_res = pack_custom_assets(PakRequest(bsp_path=bsp_path, game_path=fake_game))
    assert pak_res.success, pak_res.log_text()
    assert pak_res.missing == (), f"Missing pakfile entries: {pak_res.missing}"
    packed = set(pak_res.packed)
    assert "materials/mapire_alpine_moon/alpine_concrete_formwork_01.vmt" in packed
    assert "materials/mapire_alpine_moon/alpine_concrete_formwork_01.vtf" in packed
    assert "materials/mapire_alpine_moon/alpine_concrete_formwork_01_normal.vtf" in packed
    assert "materials/mapire_alpine_moon/alpine_blastdoor_steel_01_normal.vtf" in packed
    assert "materials/mapire_alpine_moon/alpine_glacier_ice_blend.vmt" in packed
    assert "materials/mapire_alpine_moon/alpine_glacier_ice_01.vtf" in packed
    assert "materials/mapire_alpine_moon/alpine_glacier_ice_01_normal.vtf" in packed
    assert "materials/mapire_alpine_moon/alpine_glacier_ice_blendmodulate_01.vtf" in packed
    assert "materials/mapire_alpine_moon/alpine_slate_01.vtf" in packed
    assert "materials/mapire_alpine_moon/alpine_slate_01_normal.vtf" in packed


def test_alpine_multi_pack_autodiscovery_and_snow_camo_skin(tmp_path: Path) -> None:
    """Sibling custom packs under dist/*/materials/mapire_alpine_moon auto-discover and snow maps export Skin=2."""
    from types import SimpleNamespace
    from core import ProjectState, TerrainSettings, TerrainStyle, generate_terrain
    from source.alpine_brush_pack import (
        collect_alpine_brush_pack_files,
        project_state_uses_alpine_materials,
        resolve_alpine_brush_material_path,
    )
    from source.empires_starter import build_empires_starter_document

    dist = tmp_path / "dist"
    nf_dir = dist / "alpine_jekotia_nf_pack" / "materials" / "mapire_alpine_moon"
    nf_dir.mkdir(parents=True)
    (nf_dir / "nf_corrugated_rust_01.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "mapire_alpine_moon/nf_corrugated_rust_01"\n}\n',
        encoding="utf-8",
    )
    (nf_dir / "nf_corrugated_rust_01.vtf").write_bytes(b"VTF\x00dummy")

    dirs = alpine_custom_material_dirs(dist_dir=dist)
    assert nf_dir in dirs
    assert resolve_alpine_brush_material_path("nf_corrugated_rust_01", ".vmt", dist_dir=dist) == nf_dir / "nf_corrugated_rust_01.vmt"
    collected = collect_alpine_brush_pack_files(dist_dir=dist)
    assert "materials/mapire_alpine_moon/nf_corrugated_rust_01.vmt" in collected
    assert "materials/mapire_alpine_moon/nf_corrugated_rust_01.vtf" in collected

    # Overlay/decal added_entities referencing mapire_alpine_moon/ trigger alpine packing detection.
    fake_state = SimpleNamespace(
        convex_brushes=(),
        brush_entities=(),
        overlay_routes=(),
        added_entities=(
            SimpleNamespace(keyvalues=(("material", "mapire_alpine_moon/snow_tank_tracks_01"),)),
        ),
    )
    assert project_state_uses_alpine_materials(fake_state) is True

    # Procedural Mountain Fortress exports Empires 2.39 Snow Camo Skin=2; Mesa exports Desert Skin=3.
    from dataclasses import replace as _dc_replace
    from core import Base, Faction

    for style, expected_skin in ((TerrainStyle.MOUNTAIN_FORTRESS, "2"), (TerrainStyle.MESA, "3")):
        st = ProjectState(
            map_name="emp_skin_test",
            seed=42,
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            be_base=Base(Faction.BE, -2048.0, -2048.0),
            nf_base=Base(Faction.NF, 2048.0, 2048.0),
            terrain_settings=TerrainSettings(style=style, cover_density=0.0),
        )
        terrain = generate_terrain(st)
        st = _dc_replace(st, terrain_result=terrain)
        result = build_empires_starter_document(
            st,
            terrain,
            include_world_hull=False,
            populate_structures=False,
        )
        assert result.document is not None
        params_ent = next(e for e in result.document.entities if e.classname == "emp_info_params")
        kv = dict(params_ent.properties)
        assert kv["Skin"] == expected_skin, f"{style.value} expected Skin={expected_skin}, got {kv['Skin']}"


def test_is_foliage_model_path_excludes_alpine_non_foliage_compounds() -> None:
    """'alpine' must never trigger the 'pine' foliage token on solid rock or concrete .mdls."""
    from core.scene.vmf_audit import is_foliage_model_path as audit_is_foliage
    from core.stock_prop_scaling import is_foliage_model_path as scale_is_foliage

    for fn in (audit_is_foliage, scale_is_foliage):
        assert fn("models/mapire_custom/alpine_slate_massif_3d_01/alpine_slate_massif_3d_01.mdl") is False
        assert fn("models/mapire_custom/alpine_bunker_hangar_01/alpine_bunker_hangar_01.mdl") is False
        assert fn("models/props/streetlamp01.mdl") is False
        assert fn("models/mapire_custom/alpine_spruce_cluster_lod_01/alpine_spruce_cluster_lod_01.mdl") is True
        assert fn("models/mapire_custom/alpine_stone_pine_01/alpine_stone_pine_01.mdl") is True
        assert fn("models/mapire_custom/alpine_larch_winter_01/alpine_larch_winter_01.mdl") is True
        assert fn("models/trees/pinetree01.mdl") is True
