"""D-110: alias table for the unknown detail type of the default terrain material."""

from __future__ import annotations

import pytest

from source.compiler.detail_vbsp import DETAIL_DENSITY, DETAIL_TYPE_NAMES, DETAIL_VBSP_NAME, build_detail_vbsp, install_detail_vbsp
from source.compiler.errors import CompileRequestError

BASE = 'detail\n{\n\tgrass02\n\t{\n\t\t"density" "600.0"\n\t\tGroup1\n\t\t{\n\t\t\t"alpha" "1"\n\t\t}\n\t}\n\n\trocks1\n\t{\n\t\t"density" "1.0"\n\t}\n}\n'


def test_grass_block_is_added_and_the_base_table_is_kept() -> None:
    text = build_detail_vbsp(BASE)
    assert all(f"\t{name}\n" in text for name in DETAIL_TYPE_NAMES) and "\tgrass02\n" in text and "\trocks1\n" in text
    assert text.count('"density" "600.0"') == 1 and text.count(f'"density" "{DETAIL_DENSITY}.0"') == len(DETAIL_TYPE_NAMES)
    assert text.count('"spritesize" "0.5 0.0 40 20"') == 4 * len(DETAIL_TYPE_NAMES)
    ours = text[text.index(DETAIL_TYPE_NAMES[0]):]
    # models belong to alpha 0 (grass texture), not to alpha 1 (rock)
    assert ours.index('"alpha" "0.0"') < ours.index('"sprite"') < ours.index('"alpha" "0.5"')
    assert text.count("{") == text.count("}")
    assert text.rstrip().endswith("}")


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
