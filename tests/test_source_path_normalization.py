"""Domain tests for unified map-name sanitization and cross-platform Source/VPK path normalization."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.layout import PropCategoryModels
from core.source_paths import (
    normalize_material_name,
    normalize_model_path,
    normalize_source_relpath,
    normalize_texture_name,
)
from core.texture_settings import normalize_material_name as texture_settings_normalize_material_name
import source.map_config as map_config_mod
from source.compiler.foliage_rad import _normalize_rad_model_path
from source.material_catalog import MaterialCatalog
import source.minimap_overview as minimap_overview_mod
from source.terrain_materials import custom_terrain_vmt_text
from source.vmf_scene.asset_bounds import _normalize_model_path as bounds_normalize_model_path


def test_sanitize_map_name_consolidated_and_falsy_safe() -> None:
    """minimap_overview.sanitize_map_name and map_config.sanitize_map_name share one authoritative implementation."""

    assert minimap_overview_mod.sanitize_map_name is map_config_mod.sanitize_map_name
    sanitize = map_config_mod.sanitize_map_name

    # Falsy, None, empty, whitespace-only, and punctuation-only inputs fall back cleanly (never 'none' or '0').
    for empty_like in (None, "", "   ", "\t\n", "---", "///", "...", False, 0):
        assert sanitize(empty_like) == "mapire_map"  # type: ignore[arg-type]
        assert sanitize(empty_like, fallback="emp_custom_fallback") == "emp_custom_fallback"  # type: ignore[arg-type]

    # Valid alphanumeric and mixed punctuation stems normalize deterministically.
    assert sanitize("  My.Map-01!  ") == "my_map_01"
    assert sanitize("01_Canyon_Test") == "01_canyon_test"
    assert sanitize("__EMP--Crossroads__") == "emp_crossroads"
    assert sanitize("__EMP__Crossroads__") == "emp__crossroads"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  \\Materials\\Common//Terrain\\Blend_Grass01a.VMT  ", "materials/common/terrain/blend_grass01a.vmt"),
        ("///models//props_foliage\\\\trees///pine01.MDL///", "models/props_foliage/trees/pine01.mdl"),
        ("   ", ""),
        ("///", ""),
    ],
)
def test_normalize_source_relpath_windows_and_linux_edge_cases(raw: str, expected: str) -> None:
    assert normalize_source_relpath(raw) == expected


def test_normalize_source_relpath_can_preserve_case() -> None:
    assert (
        normalize_source_relpath(r"  \Models//Props_Foliage\Trees\Rappe_Fir01.mdl ", lowercase=False)
        == "Models/Props_Foliage/Trees/Rappe_Fir01.mdl"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"  \Materials\\Nature//BlendGrassGravel001a.VMT ", "nature/blendgrassgravel001a"),
        ("/materials/common/terrain/blend_sand02a_rock01a.vmt/", "common/terrain/blend_sand02a_rock01a"),
        ("materials/materials_sub/custom_mat", "materials_sub/custom_mat"),
        ("sprites/light_glow02_add_noz.spr", "sprites/light_glow02_add_noz.spr"),
        ("   ", ""),
    ],
)
def test_normalize_material_name_across_windows_and_posix_paths(raw: str, expected: str) -> None:
    assert normalize_material_name(raw) == expected
    assert texture_settings_normalize_material_name(raw) == expected


def test_normalize_material_name_with_extra_extensions() -> None:
    assert (
        normalize_material_name(r"\Materials\Sprites//Light_Glow02.SPR", extra_extensions=(".spr",))
        == "sprites/light_glow02"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r" \Materials\Nature//RockWall011a.VTF ", "nature/rockwall011a"),
        ("/materials/terrain_generator/canyon_rock_v1.vtf", "terrain_generator/canyon_rock_v1"),
        ("Common\\Terrain\\Grass01.vmt", "common/terrain/grass01"),
        ("", ""),
    ],
)
def test_normalize_texture_name_strips_prefix_slashes_and_vtf_suffix(raw: str, expected: str) -> None:
    assert normalize_texture_name(raw) == expected


def test_normalize_model_path_variants_and_downstream_consumers() -> None:
    # Default canonical lowercase VPK path (PropCategoryModels & UI prop dialogs).
    raw = r"  \\Models//Props_Foliage\Trees//Rappe_Fir01.MDL  "
    assert normalize_model_path(raw) == "models/props_foliage/trees/rappe_fir01.mdl"

    cat = PropCategoryModels(tree=(raw,))
    assert cat.tree == ("models/props_foliage/trees/rappe_fir01.mdl",)

    # asset_bounds ensures .mdl suffix even when omitted in VMF keyvalues.
    assert bounds_normalize_model_path(r" \Models//Props_Rocks\Rock01 ") == "models/props_rocks/rock01.mdl"
    assert bounds_normalize_model_path("   ") == ""

    # foliage_rad strips models/ prefix, collapses //, converts \, preserves case, and requires .mdl.
    assert (
        _normalize_rad_model_path(r"  \Models//Props_Foliage\Trees\Rappe_Fir01.mdl ")
        == "Props_Foliage/Trees/Rappe_Fir01.mdl"
    )
    assert _normalize_rad_model_path(r"models\props_rocks\not_a_model.vtx") is None
    assert _normalize_rad_model_path("   ") is None


def test_material_catalog_and_terrain_materials_accept_windows_prefixed_paths(tmp_path: Path) -> None:
    game_dir = tmp_path / "empires"
    mat_dir = game_dir / "materials" / "nature"
    mat_dir.mkdir(parents=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    (mat_dir / "test_cliff.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "\\\\Materials//Nature\\\\Test_Cliff.VTF"\n}\n',
        encoding="utf-8",
    )
    (mat_dir / "test_cliff.vtf").write_bytes(b"VTF\x00dummy")

    catalog = MaterialCatalog(game_dir)
    check = catalog.check(r" \Materials//Nature\Test_Cliff.VMT ")
    assert check.material == "nature/test_cliff"
    assert check.exists is True
    assert check.textures == ("nature/test_cliff",)
    assert check.missing_textures == ()

    # Custom terrain material lookup also handles double slashes and Windows backslashes.
    from source.terrain_materials import SEAMLESS_CLIFF_GRASS_MATERIAL

    wrapped_input = f"  \\Materials//{SEAMLESS_CLIFF_GRASS_MATERIAL.replace('/', '//')}.VMT "
    assert custom_terrain_vmt_text(wrapped_input) is not None
