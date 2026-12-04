"""D-110: alias table for the unknown detail type of the default terrain material."""

from __future__ import annotations

from pathlib import Path

import pytest

from source.compiler.detail_vbsp import (
    DETAIL_DENSITY,
    DETAIL_EDGE_MODELS,
    DETAIL_MEADOW_MODELS,
    DETAIL_MESA_SCRUB_MODELS,
    DETAIL_TYPE_NAMES,
    DETAIL_VBSP_NAME,
    MESA_SCRUB_DENSITY,
    MESA_SCRUB_DETAIL_TYPE,
    build_detail_vbsp,
    install_detail_vbsp,
)
from source.compiler.errors import CompileRequestError

BASE = 'detail\n{\n\tgrass02\n\t{\n\t\t"density" "600.0"\n\t\tGroup1\n\t\t{\n\t\t\t"alpha" "1"\n\t\t}\n\t}\n\n\trocks1\n\t{\n\t\t"density" "1.0"\n\t}\n}\n'


def test_grass_block_is_added_and_the_base_table_is_kept() -> None:
    text = build_detail_vbsp(BASE)
    assert all(f"\t{name}\n" in text for name in DETAIL_TYPE_NAMES) and "\tgrass02\n" in text and "\trocks1\n" in text
    assert f"\t{MESA_SCRUB_DETAIL_TYPE}\n" in text
    assert DETAIL_DENSITY >= 150
    assert text.count('"density" "600.0"') == 1
    assert text.count(f'"density" "{DETAIL_DENSITY}.0"') == len(DETAIL_TYPE_NAMES)
    assert text.count(f'"density" "{MESA_SCRUB_DENSITY}.0"') == 1
    expected_models = (len(DETAIL_MEADOW_MODELS) + len(DETAIL_EDGE_MODELS)) * len(DETAIL_TYPE_NAMES) + len(
        DETAIL_MESA_SCRUB_MODELS
    )
    assert text.count('"spritesize"') == expected_models
    ours = text[text.index(DETAIL_TYPE_NAMES[0]):]
    # Models belong to alpha 0.0 (grass) and transition alpha 0.30, cleanly zero by alpha 0.5 (rock/dirt).
    assert ours.index('"alpha" "0.0"') < ours.index('"sprite"') < ours.index('"alpha" "0.30"') < ours.index('"alpha" "0.5"')
    mesa_section = text[text.index(MESA_SCRUB_DETAIL_TYPE):]
    assert mesa_section.index('"alpha" "0.0"') < mesa_section.index('"sprite"') < mesa_section.index('"alpha" "0.30"')
    assert text.count("{") == text.count("}")
    assert text.rstrip().endswith("}")


def test_repo_auto_detail_vbsp_defines_highlands_and_mesa_profiles() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    auto_detail = (repo_root / "materials" / "vmf_generator_assets" / "auto_detail.vbsp").read_text(encoding="utf-8")
    assert "auto_grass_profile" in auto_detail
    assert MESA_SCRUB_DETAIL_TYPE in auto_detail
    assert auto_detail.count("{") == auto_detail.count("}")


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
