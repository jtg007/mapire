"""Stage 1 export tests: material catalog, slope blend,
default Empires material and core-grid-aligned export (D-095..D-097)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from core import HeightField
from source import EMPIRES_TERRAIN_MATERIAL, SourceExportError, calculate_map_size_budget
from source.displacement.alpha import combine_alpha_masks, slope_alpha_mask
from source.empires_starter import (
    DEFAULT_EMPIRES_STARTER_PROFILE,
    EmpiresStarterProfile,
    build_empires_starter_document,
)
from source.material_catalog import (
    MaterialCatalog,
    MaterialCatalogError,
    read_vpk_directory,
    vmt_shader,
    vmt_texture_references,
)
from source.game_paths import find_empires_game_dir
from source.size_budget import _aligned_tile_count

from .fixtures.source import phase7_state


def _resolve_empires_game_dir() -> Path:
    env = os.environ.get("EMPIRES_GAME_DIR")
    if env:
        return Path(env)
    found = find_empires_game_dir()
    if found is not None:
        return found
    return Path("__empires_not_installed__")


EMPIRES_GAME_DIR = _resolve_empires_game_dir()

BLEND_VMT = b'''"WorldVertexTransition"
{
	"$basetexture" "common/terrain/grass"
	"$basetexture2" "Common\\Terrain\\Rock"
//	"$bumpmap" "common/terrain/missing_commented"
	"$detail" "detail/dirt"
}
'''


def _write_vpk(directory: Path, prefix: str, files: dict[str, bytes], *, version: int = 2) -> Path:
    """Write a minimal VPK: one data archive ``_000`` plus its directory."""

    archive = b""
    tree = b""
    grouped: dict[str, dict[str, list[tuple[str, int, int]]]] = {}
    for path, payload in sorted(files.items()):
        folder, _, filename = path.rpartition("/")
        name, _, extension = filename.rpartition(".")
        grouped.setdefault(extension, {}).setdefault(folder or " ", []).append((name, len(archive), len(payload)))
        archive += payload
    for extension, folders in grouped.items():
        tree += extension.encode() + b"\0"
        for folder, names in folders.items():
            tree += folder.encode() + b"\0"
            for name, offset, length in names:
                tree += name.encode() + b"\0" + struct.pack("<IHHIIH", 0, 0, 0, offset, length, 0xFFFF)
            tree += b"\0"
        tree += b"\0"
    tree += b"\0"
    header = struct.pack("<III", 0x55AA1234, version, len(tree))
    if version == 2:
        header += struct.pack("<IIII", 0, 0, 0, 0)
    (directory / f"{prefix}_000.vpk").write_bytes(archive)
    target = directory / f"{prefix}_dir.vpk"
    target.write_bytes(header + tree)
    return target


@pytest.mark.parametrize("version", (1, 2))
def test_catalog_reads_vpk_materials_and_textures(tmp_path: Path, version: int) -> None:
    _write_vpk(
        tmp_path,
        "materials",
        {
            "materials/common/terrain/blend.vmt": BLEND_VMT,
            "materials/common/terrain/grass.vtf": b"VTF0",
            "materials/common/terrain/rock.vtf": b"VTF1",
        },
        version=version,
    )
    directory = read_vpk_directory(tmp_path / "materials_dir.vpk")
    assert directory.read("materials/common/terrain/rock.vtf") == b"VTF1"

    check = MaterialCatalog(tmp_path).check("Common/Terrain/Blend")
    assert check.exists
    assert check.shader == "WorldVertexTransition"
    # Backslashes and case are normalized; the commented bumpmap is ignored.
    assert check.textures == ("common/terrain/grass", "common/terrain/rock", "detail/dirt")
    assert check.missing_textures == ("detail/dirt",)
    assert not check.ok


def test_catalog_prefers_loose_files_and_reports_missing_material(tmp_path: Path) -> None:
    loose = tmp_path / "materials" / "detail"
    loose.mkdir(parents=True)
    (loose / "dirt.vtf").write_bytes(b"VTF")
    _write_vpk(
        tmp_path,
        "materials",
        {
            "materials/common/terrain/blend.vmt": BLEND_VMT,
            "materials/common/terrain/grass.vtf": b"VTF0",
            "materials/common/terrain/rock.vtf": b"VTF1",
        },
    )
    catalog = MaterialCatalog(tmp_path)
    assert catalog.check("common/terrain/blend").ok
    missing = catalog.check("materials/nope/none")
    assert (missing.material, missing.exists, missing.ok) == ("nope/none", False, False)


def test_catalog_rejects_malformed_vpk(tmp_path: Path) -> None:
    (tmp_path / "bad_dir.vpk").write_bytes(b"\x00" * 16)
    with pytest.raises(MaterialCatalogError):
        MaterialCatalog(tmp_path)
    with pytest.raises(MaterialCatalogError):
        MaterialCatalog(tmp_path / "does-not-exist")


def test_vmt_helpers() -> None:
    assert vmt_shader("// comment\n\"LightmappedGeneric\"\n{\n}") == "LightmappedGeneric"
    assert vmt_texture_references('$basetexture dev/a\n"$bumpmap" "dev/b"') == ("dev/a", "dev/b")


@pytest.mark.skipif(not EMPIRES_GAME_DIR.is_dir(), reason="local Empires client installation not mounted")
def test_default_terrain_material_exists_in_local_empires_install() -> None:
    check = MaterialCatalog(EMPIRES_GAME_DIR).check(EMPIRES_TERRAIN_MATERIAL)
    assert check.ok, check
    assert check.shader is not None and check.shader.lower() == "worldvertextransition"


def _plane(slope_degrees: float, size: float = 4096.0, nodes: int = 33) -> HeightField:
    xs = np.linspace(-size / 2.0, size / 2.0, nodes)
    rise = math.tan(math.radians(slope_degrees))
    return HeightField(np.tile(xs * rise, (nodes, 1)), size, size)


def test_slope_mask_follows_measured_slope() -> None:
    assert float(slope_alpha_mask(_plane(0.0), start_degrees=20.0, full_degrees=40.0).values.max()) == 0.0
    assert np.allclose(slope_alpha_mask(_plane(30.0), start_degrees=20.0, full_degrees=40.0).values, 0.5)
    assert np.allclose(slope_alpha_mask(_plane(45.0), start_degrees=20.0, full_degrees=40.0).values, 1.0)
    with pytest.raises(SourceExportError):
        slope_alpha_mask(_plane(0.0), start_degrees=40.0, full_degrees=20.0)


def test_combine_masks_takes_maximum_across_rasters() -> None:
    first = HeightField(np.array([[0.0, 0.2], [0.9, 0.0]]), 100.0, 100.0)
    second = HeightField(np.full((5, 5), 0.5), 100.0, 100.0)
    combined = combine_alpha_masks(first, second)
    assert combined.values.tolist() == [[0.5, 0.5], [0.9, 0.5]]


def test_aligned_tile_count_is_minimal_multiple() -> None:
    assert _aligned_tile_count(28, 65, 4) == 32
    assert _aligned_tile_count(20, 65, 4) == 32
    assert _aligned_tile_count(8, 129, 8) == 16
    assert _aligned_tile_count(1, 5, 4) == 1
    assert _aligned_tile_count(3, 5, 4) == 3


def test_budget_rejects_invalid_core_grid() -> None:
    with pytest.raises(SourceExportError):
        calculate_map_size_budget(phase7_state(), core_grid=(1, 65))


def test_default_starter_uses_empires_material_and_slope_alphas() -> None:
    from tests.test_empires_starter import _fixture_state

    state, terrain = _fixture_state()
    result = build_empires_starter_document(state, terrain)
    assert result.success
    sides = [side for solid in result.document.world.solids for side in solid.sides if side.displacement]
    assert sides and all(side.material == EMPIRES_TERRAIN_MATERIAL for side in sides)
    assert all(side.displacement.alphas is not None for side in sides)
    assert DEFAULT_EMPIRES_STARTER_PROFILE.slope_blend_degrees == (20.0, 40.0)

    flat = build_empires_starter_document(state, terrain, EmpiresStarterProfile(slope_blend_degrees=None))
    assert all(
        side.displacement.alphas is None
        for solid in flat.document.world.solids
        if solid.visgroup_id == 1
        for side in solid.sides
        if side.displacement
    )
    with pytest.raises(ValueError):
        EmpiresStarterProfile(slope_blend_degrees=(30.0, 10.0))


def test_default_starter_export_is_aligned_to_core_grid() -> None:
    from source.displacement.fidelity import compare_heightfield_to_export
    from tests.test_empires_starter import _fixture_state

    state, terrain = _fixture_state()
    result = build_empires_starter_document(state, terrain)
    field = terrain.heightfield
    assert result.map_size_budget.aligned_core_grid == (field.grid_width, field.grid_height)
    report = compare_heightfield_to_export(field, result.document)
    assert report.core_points.max_abs_dev_hu < 1e-9
    unaligned = build_empires_starter_document(state, terrain, EmpiresStarterProfile(align_to_core_grid=False))
    assert unaligned.map_size_budget.aligned_core_grid is None


# --- D-098: map limits and headroom for manual detail work -----------------

from source.bsp_budget import (  # noqa: E402
    BSPReadError,
    MapLimitProfile,
    estimate_generated_usage,
    measure_bsp,
)
from source.size_budget import (  # noqa: E402
    MapSizeBudgetProfile,
    calculate_aligned_map_size_budget,
    generated_displacement_budget,
)

EMPIRES_MAPS = EMPIRES_GAME_DIR / "maps"


def _fake_bsp(path: Path, lumps: dict[int, bytes]) -> Path:
    header_size = 8 + 64 * 16 + 4
    body = b""
    directory = []
    for index in range(64):
        payload = lumps.get(index, b"")
        directory.append(struct.pack("<iiii", header_size + len(body), len(payload), 0, 0))
        body += payload
    path.write_bytes(b"VBSP" + struct.pack("<i", 20) + b"".join(directory) + struct.pack("<i", 1) + body)
    return path


def test_measure_bsp_counts_records_and_flags_headroom(tmp_path: Path) -> None:
    bsp = _fake_bsp(
        tmp_path / "m.bsp",
        {0: b'{ "classname" "worldspawn" }\n{ "classname" "light" }\n', 18: b"\0" * 12 * 5, 26: b"\0" * 176 * 3},
    )
    profile = MapLimitProfile(limits={"brushes": 8, "dispinfo": 4, "entities": 100})
    report = measure_bsp(bsp, profile)
    used = {usage.name: usage.used for usage in report.usages}
    assert used == {"brushes": 5, "dispinfo": 3, "entities": 2}
    assert {usage.name for usage in report.over_headroom} == {"brushes", "dispinfo"}
    assert not report.over_limit and not report.ok
    assert any("dispinfo: 3 of 4" in warning for warning in report.warnings())


def test_measure_bsp_rejects_non_bsp(tmp_path: Path) -> None:
    (tmp_path / "x.bsp").write_bytes(b"nope" * 400)
    with pytest.raises(BSPReadError):
        measure_bsp(tmp_path / "x.bsp")
    with pytest.raises(ValueError):
        MapLimitProfile(generated_share_max=0.0)


def test_generated_share_reserves_half_of_dispinfo() -> None:
    assert generated_displacement_budget() == 1024
    estimate = estimate_generated_usage(displacement_count=1500, vertices_per_displacement=25, power=2, entity_count=10)
    assert [usage.name for usage in estimate.over_headroom] == ["dispinfo"]


@pytest.mark.parametrize(
    ("size", "grid", "expected"),
    (
        ((8192.0, 4096.0), (65, 33), (3, 8, 4)),
        ((28672.0, 20480.0), (65, 65), (2, 16, 16)),
        ((30720.0, 30720.0), (129, 129), (3, 16, 16)),
        ((30720.0, 30720.0), (257, 257), (4, 16, 16)),
        ((32768.0, 32768.0), (513, 513), (4, 32, 32)),
    ),
)
def test_aligned_chooser_exports_core_grid_exactly_within_budget(size, grid, expected) -> None:
    state = phase7_state(width=size[0], height=size[1])
    budget = calculate_aligned_map_size_budget(
        state, MapSizeBudgetProfile(tile_target_width_hu=2000.0, power=2), grid
    )
    assert (budget.power, budget.tiles_x, budget.tiles_y) == expected
    assert (budget.vertex_columns, budget.vertex_rows) == grid
    assert budget.displacement_count <= generated_displacement_budget()
    assert max(budget.tile_width_hu, budget.tile_height_hu) <= 2000.0


def test_aligned_chooser_falls_back_to_fewest_displacements() -> None:
    state = phase7_state(width=8192.0, height=8192.0)
    budget = calculate_aligned_map_size_budget(
        state, MapSizeBudgetProfile(tile_target_width_hu=2000.0, power=2), (65, 65), max_displacements=1
    )
    # Power 3 and 4 both need 8 x 8 tiles; the tie goes to fewer vertices.
    assert (budget.power, budget.displacement_count) == (3, 64)


@pytest.mark.skipif(not EMPIRES_MAPS.is_dir(), reason="local Empires client installation not mounted")
def test_official_maps_respect_profile_displacement_and_brush_limits() -> None:
    """Survey evidence (D-098): official maps stay within dispinfo/brush limits."""

    measured = 0
    for path in sorted(EMPIRES_MAPS.glob("emp_*.bsp")):
        report = measure_bsp(path)
        assert not [usage.name for usage in report.over_limit if usage.name in {"dispinfo", "brushes"}], path
        measured += 1
    assert measured > 0


def test_steep_tiles_get_slope_compensated_texture_axes_and_flat_tiles_keep_defaults() -> None:
    """D-114: texture density is restored on walls (stretch sqrt(1+s^2)); flat ground is untouched."""

    import math

    import numpy as np

    from source.displacement.builder import BASE_TEXTURE_SCALE, slope_texture_axes
    from source.displacement.sampler import DisplacementTile

    def tile(z):
        return DisplacementTile(0, 0, 0.0, 800.0, 0.0, 800.0, 3, z, None)

    columns = np.linspace(0.0, 1.0, 9)
    flat = np.zeros((9, 9))
    wall = np.tile(columns * 800.0 * 2.0, (9, 1))  # slope 2 along +x
    flat_axes = slope_texture_axes(tile(flat))
    assert flat_axes == (f"[1 0 0 0] {BASE_TEXTURE_SCALE}", f"[0 -1 0 0] {BASE_TEXTURE_SCALE}")
    u_axis, v_axis = slope_texture_axes(tile(wall))
    assert u_axis.startswith("[-0.0000 1.0000") or u_axis.startswith("[0.0000 1.0000")
    assert v_axis.startswith("[1.0000 0.0000")
    assert float(v_axis.rsplit(" ", 1)[1]) == pytest.approx(BASE_TEXTURE_SCALE / math.sqrt(5.0), rel=1e-3)
