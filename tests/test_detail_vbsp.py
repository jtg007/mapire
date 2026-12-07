"""D-110: alias table for the unknown detail type of the default terrain material."""

from __future__ import annotations

from pathlib import Path

import pytest

from source.compiler.detail_vbsp import (
    DETAIL_DENSITY,
    DETAIL_EDGE_MODELS,
    DETAIL_MEADOW_MODELS,
    DETAIL_MESA_SCRUB_MODELS,
    DETAIL_PROP_SAFE_BUDGET,
    DETAIL_TYPE_NAMES,
    DETAIL_VBSP_NAME,
    LEGACY_DETAIL_VBSP_NAMES,
    MESA_SCRUB_DENSITY,
    MESA_SCRUB_DETAIL_TYPE,
    SKYBOX_TREES_DENSITY,
    SKYBOX_TREES_DETAIL_TYPE,
    build_detail_vbsp,
    build_standalone_detail_vbsp,
    compute_detail_density_scale,
    estimate_vmf_detail_props,
    extract_worldspawn_detailvbsp,
    install_detail_vbsp,
    resolve_requested_detail_vbsp,
)
from source.compiler.service import VBSPCompileRequest, VBSPCompileService
from source.skybox_detailsprites import SKYBOX_TREE_SPRITE_SLOTS
from source.compiler.errors import CompileRequestError

BASE = 'detail\n{\n\tgrass02\n\t{\n\t\t"density" "600.0"\n\t\tGroup1\n\t\t{\n\t\t\t"alpha" "1"\n\t\t}\n\t}\n\n\trocks1\n\t{\n\t\t"density" "1.0"\n\t}\n}\n'


def test_grass_block_is_added_and_the_base_table_is_kept() -> None:
    text = build_detail_vbsp(BASE)
    assert all(f"\t{name}\n" in text for name in DETAIL_TYPE_NAMES) and "\tgrass02\n" in text and "\trocks1\n" in text
    assert f"\t{MESA_SCRUB_DETAIL_TYPE}\n" in text
    assert 100 <= DETAIL_DENSITY <= 150
    assert text.count('"density" "600.0"') == 1
    assert text.count(f'"density" "{DETAIL_DENSITY}.0"') == len(DETAIL_TYPE_NAMES)
    assert text.count(f'"density" "{MESA_SCRUB_DENSITY}.0"') == 1
    assert f"\t{SKYBOX_TREES_DETAIL_TYPE}\n" in text
    assert text.count(f'"density" "{SKYBOX_TREES_DENSITY}.0"') == 1
    expected_models = (
        (len(DETAIL_MEADOW_MODELS) + len(DETAIL_EDGE_MODELS)) * len(DETAIL_TYPE_NAMES)
        + len(DETAIL_MESA_SCRUB_MODELS)
        + 2 * len(SKYBOX_TREE_SPRITE_SLOTS)
    )
    assert text.count('"spritesize"') == expected_models
    ours = text[text.index(DETAIL_TYPE_NAMES[0]):]
    # Models belong to alpha 0.0 (grass) and transition alpha 0.30, cleanly zero by alpha 0.5 (rock/dirt).
    assert ours.index('"alpha" "0.0"') < ours.index('"sprite"') < ours.index('"alpha" "0.30"') < ours.index('"alpha" "0.5"')
    mesa_section = text[text.index(MESA_SCRUB_DETAIL_TYPE):]
    assert mesa_section.index('"alpha" "0.0"') < mesa_section.index('"sprite"') < mesa_section.index('"alpha" "0.30"')
    assert text.count("{") == text.count("}")
    assert text.rstrip().endswith("}")


def test_authoritative_detail_vbsp_defines_highlands_and_mesa_profiles_without_repo_duplicates() -> None:
    """Stage 7b: source.compiler.detail_vbsp is the single source of truth (no static materials/vmf_generator_assets copy)."""

    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "materials" / "vmf_generator_assets" / "auto_detail.vbsp").exists()
    assert not (repo_root / "tools" / "compile_vmf.py").exists()

    standalone = build_standalone_detail_vbsp()
    assert "auto_grass_profile" in standalone
    assert MESA_SCRUB_DETAIL_TYPE in standalone
    assert SKYBOX_TREES_DETAIL_TYPE in standalone
    assert standalone.count("{") == standalone.count("}")
    assert standalone.rstrip().endswith("}")


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (DETAIL_VBSP_NAME, DETAIL_VBSP_NAME),
        ("auto_detail.vbsp", "auto_detail.vbsp"),
        ("AUTO_DETAIL.VBSP", "auto_detail.vbsp"),
        ("materials/vmf_generator_assets/auto_detail.vbsp", "materials/vmf_generator_assets/auto_detail.vbsp"),
        (r"materials\vmf_generator_assets\auto_detail.vbsp", "materials/vmf_generator_assets/auto_detail.vbsp"),
        ("./auto_detail.vbsp", "auto_detail.vbsp"),
        ("detail.vbsp", None),
        ("custom_other.vbsp", None),
    ],
)
def test_resolve_requested_detail_vbsp_covers_modern_and_legacy_auto_detail(
    raw_value: str, expected: str | None
) -> None:
    vmf_text = f'world\n{{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"detailvbsp" "{raw_value}"\n}}\n'
    assert extract_worldspawn_detailvbsp(vmf_text) == raw_value.replace("\\", "/").removeprefix("./")
    assert resolve_requested_detail_vbsp(vmf_text) == expected


@pytest.mark.parametrize("legacy_relpath", LEGACY_DETAIL_VBSP_NAMES)
def test_install_legacy_auto_detail_vbsp_stages_with_and_without_stock_table(
    tmp_path: Path, legacy_relpath: str
) -> None:
    # 1) Minimal game dir without stock detail.vbsp still gets standalone auto_detail profiles.
    minimal_game = tmp_path / "minimal"
    minimal_game.mkdir()
    staged = install_detail_vbsp(minimal_game, target_relative_path=legacy_relpath)
    assert staged is not None and staged.is_file()
    assert staged == minimal_game / Path(legacy_relpath)
    standalone_text = staged.read_text(encoding="utf-8")
    assert "auto_grass_profile" in standalone_text
    assert MESA_SCRUB_DETAIL_TYPE in standalone_text
    assert standalone_text.count("{") == standalone_text.count("}")

    # 2) Game dir with stock detail.vbsp merges stock entries + managed profiles without modifying detail.vbsp.
    full_game = tmp_path / "full"
    full_game.mkdir()
    (full_game / "detail.vbsp").write_text(BASE, encoding="utf-8")
    merged = install_detail_vbsp(full_game, target_relative_path=legacy_relpath)
    assert merged is not None and merged.is_file()
    merged_text = merged.read_text(encoding="utf-8")
    assert "\tgrass02\n" in merged_text
    assert "auto_grass_profile" in merged_text
    assert MESA_SCRUB_DETAIL_TYPE in merged_text
    assert (full_game / "detail.vbsp").read_text(encoding="utf-8") == BASE


@pytest.mark.parametrize("bad_path", ["", "/etc/auto_detail.vbsp", "../auto_detail.vbsp", "a/../../auto_detail.vbsp", r"C:\auto_detail.vbsp"])
def test_install_detail_vbsp_rejects_non_relative_or_traversal_paths(tmp_path: Path, bad_path: str) -> None:
    with pytest.raises(CompileRequestError) as error:
        install_detail_vbsp(tmp_path, target_relative_path=bad_path)
    assert error.value.code == "detail_vbsp_invalid_path"


@pytest.mark.parametrize("detail_ref", (DETAIL_VBSP_NAME, *LEGACY_DETAIL_VBSP_NAMES))
def test_vbsp_service_and_pakfile_stage_and_embed_detail_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, detail_ref: str
) -> None:
    import struct
    import subprocess
    from source.compiler.pakfile import BSP_IDENT, HEADER_LUMPS, LUMP_ENTITIES, PakRequest, pack_custom_assets

    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    (game / "detail.vbsp").write_text(BASE, encoding="utf-8")

    vmf_path = tmp_path / "legacy_detail_map.vmf"
    vmf_path.write_text(
        f'world\n{{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"detailvbsp" "{detail_ref}"\n}}\n',
        encoding="utf-8",
    )
    compiler = tmp_path / "vbsp"
    compiler.write_text("#!/bin/sh\n", encoding="utf-8")

    staged_before_vbsp: list[bool] = []
    expected_staged = game / Path(detail_ref)

    def fake_run(arguments, **kwargs):
        staged_before_vbsp.append(expected_staged.is_file())
        ent_bytes = f'{{\n"classname" "worldspawn"\n"detailvbsp" "{detail_ref}"\n}}\n\x00'.encode("latin-1")
        header = bytearray(8 + HEADER_LUMPS * 16 + 4)
        header[:4] = BSP_IDENT
        struct.pack_into("<i", header, 4, 20)
        struct.pack_into("<iiii", header, 8 + LUMP_ENTITIES * 16, len(header), len(ent_bytes), 0, 0)
        vmf_path.with_suffix(".bsp").write_bytes(bytes(header) + ent_bytes)
        return subprocess.CompletedProcess(arguments, 0, "vbsp ok\n", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    compile_result = VBSPCompileService().compile(
        VBSPCompileRequest(
            input_vmf_path=vmf_path,
            compiler_executable=compiler,
            game_path=game,
            working_directory=tmp_path,
        )
    )
    assert compile_result.success
    assert staged_before_vbsp == [True]
    assert expected_staged.is_file()
    staged_text = expected_staged.read_text(encoding="utf-8")
    assert "auto_grass_profile" in staged_text
    assert MESA_SCRUB_DETAIL_TYPE in staged_text

    pak_result = pack_custom_assets(PakRequest(bsp_path=compile_result.output_bsp_path, game_path=game))
    assert pak_result.success
    assert detail_ref in pak_result.packed


def test_pakfile_embeds_custom_detail_vbsp_from_worldspawn(tmp_path) -> None:
    import struct
    from source.compiler.pakfile import BSP_IDENT, HEADER_LUMPS, LUMP_ENTITIES, PakRequest, pack_custom_assets

    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    (game / "detail.vbsp").write_text(BASE, encoding="utf-8")
    detail_path = install_detail_vbsp(game)
    assert detail_path is not None and detail_path.is_file()

    # Build minimal valid BSP v20 whose worldspawn references detail_tg.vbsp.
    ent_bytes = f'{{\n"classname" "worldspawn"\n"detailvbsp" "{DETAIL_VBSP_NAME}"\n}}\n\x00'.encode("latin-1")
    header = bytearray(8 + HEADER_LUMPS * 16 + 4)
    header[:4] = BSP_IDENT
    struct.pack_into("<i", header, 4, 20)
    struct.pack_into("<iiii", header, 8 + LUMP_ENTITIES * 16, len(header), len(ent_bytes), 0, 0)
    bsp_path = tmp_path / "test_detail.bsp"
    bsp_path.write_bytes(bytes(header) + ent_bytes)

    result = pack_custom_assets(PakRequest(bsp_path=bsp_path, game_path=game))
    assert result.success
    assert DETAIL_VBSP_NAME in result.packed


def test_table_without_closing_brace_is_a_structured_error() -> None:
    with pytest.raises(CompileRequestError) as error:
        build_detail_vbsp("detail\n")
    assert error.value.code == "detail_vbsp_invalid"


def test_install_is_idempotent_and_never_touches_the_base_file(tmp_path) -> None:
    (tmp_path / "detail.vbsp").write_text(BASE, encoding="utf-8")
    target = install_detail_vbsp(tmp_path)
    assert target.name == DETAIL_VBSP_NAME
    first = target.stat().st_mtime_ns
    assert install_detail_vbsp(tmp_path) == target and target.stat().st_mtime_ns == first
    assert (tmp_path / "detail.vbsp").read_text(encoding="utf-8") == BASE


def test_game_directory_without_detail_vbsp_is_left_alone(tmp_path) -> None:
    assert install_detail_vbsp(tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def _make_disp_side(
    width_hu: float,
    height_hu: float,
    *,
    material: str = "terrain_generator/blend_rocklayered01grass_01_seamless",
    alpha_value: int = 0,
    flags: int = 0,
) -> str:
    row = " ".join(str(alpha_value) for _ in range(5))
    alphas = "\n".join(f'\t\t\t\t"row{i}" "{row}"' for i in range(5))
    return (
        "\tside\n\t{\n"
        '\t\t"id" "1"\n'
        f'\t\t"plane" "(0 {height_hu:.0f} 0) ({width_hu:.0f} {height_hu:.0f} 0) ({width_hu:.0f} 0 0)"\n'
        f'\t\t"material" "{material}"\n'
        "\t\tdispinfo\n\t\t{\n"
        '\t\t\t"power" "2"\n'
        f'\t\t\t"flags" "{flags}"\n'
        "\t\t\talphas\n\t\t\t{\n"
        f"{alphas}\n"
        "\t\t\t}\n"
        "\t\t}\n"
        "\t}\n"
    )


def test_huge_grass_map_scales_density_below_64k_budget(tmp_path: Path) -> None:
    # 300 tiles of 2048x2048 pure flat grass (alpha=0) -> 1.26e9 HU^2 -> ~151K sprites at density 120.
    huge_vmf = "world\n{\n" + (_make_disp_side(2048.0, 2048.0, alpha_value=0) * 300) + "}\n"
    estimated_unscaled = estimate_vmf_detail_props(huge_vmf)
    assert estimated_unscaled > 100_000.0

    scale = compute_detail_density_scale(huge_vmf)
    assert 0.0 < scale < 1.0
    assert estimated_unscaled * scale <= DETAIL_PROP_SAFE_BUDGET + 1e-6

    (tmp_path / "detail.vbsp").write_text(BASE, encoding="utf-8")
    target = install_detail_vbsp(tmp_path, vmf_text=huge_vmf)
    assert target is not None
    written = target.read_text(encoding="utf-8")
    # Extract the scaled grass density written into detail_tg.vbsp and verify it stays safely under 45K.
    import re
    densities = [
        float(m.group(1))
        for m in re.finditer(r'tropicvendetta_grass01\s*\{\s*"density"\s+"([0-9.]+)"', written)
    ]
    assert len(densities) == 1
    scaled_density = densities[0]
    assert scaled_density < DETAIL_DENSITY
    assert estimate_vmf_detail_props(huge_vmf, grass_density=scaled_density) <= DETAIL_PROP_SAFE_BUDGET


def test_skybox_3d_displacements_and_rock_alpha_are_excluded_from_detail_budget() -> None:
    vmf = (
        "world\n{\n"
        # Arid Mesa 3D-skybox tiles emit no forest sprites; pure-rock forested skybox tiles (alpha=255) emit 0.
        + (_make_disp_side(512.0, 512.0, material="terrain_generator/blend_mesa_cliff_dirt_skybox3d", flags=14) * 40)
        + (_make_disp_side(512.0, 512.0, material="terrain_generator/blend_rocklayered01grass_01_skybox3d", alpha_value=255, flags=14) * 40)
        # Pure rock playable displacements (alpha=255) emit zero grass sprites.
        + (_make_disp_side(4096.0, 4096.0, alpha_value=255) * 40)
        # One modest playable grass tile (4096x4096 = 16.78M HU^2 -> ~2013 sprites at density 120).
        + _make_disp_side(4096.0, 4096.0, alpha_value=0)
        + "}\n"
    )
    estimated = estimate_vmf_detail_props(vmf)
    assert 1500.0 < estimated < 3000.0
    assert compute_detail_density_scale(vmf) == 1.0

    # Real 1:16 forested Ring 2/3 skybox tiles (e.g. 256x256 HU at alpha=0) DO count toward the shared 64K budget.
    skybox_forest_vmf = (
        "world\n{\n"
        + (_make_disp_side(256.0, 256.0, material="terrain_generator/blend_rocklayered01grass_01_skybox3d_forest", alpha_value=0, flags=14) * 20)
        + "}\n"
    )
    sky_est = estimate_vmf_detail_props(skybox_forest_vmf)
    assert 1000.0 < sky_est < 3000.0
