"""Focused checks for the QA generator's FGD and Source VPK preflights."""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

from tools.qa_map_validation import validate_empires_fgd, validate_required_map_resources


def _write_vpk_index(path: Path, file_path: str) -> None:
    directory, filename = file_path.rsplit("/", 1)
    stem, extension = filename.rsplit(".", 1)
    tree = (
        extension.encode()
        + b"\0"
        + directory.encode()
        + b"\0"
        + stem.encode()
        + b"\0"
        + struct.pack("<IHHIIH", 0, 0, 0x7FFF, 0, 0, 0xFFFF)
        + b"\0\0\0"
    )
    path.write_bytes(struct.pack("<III", 0x55AA1234, 1, len(tree)) + tree)


def test_empires_fgd_validation_checks_classes_inherited_keys_and_absent_required_class(tmp_path: Path) -> None:
    (tmp_path / "base.fgd").write_text(
        '@BaseClass = Targetname\n[\n targetname(string) : "Target name"\n]\n',
        encoding="utf-8",
    )
    fgd = tmp_path / "empires.fgd"
    fgd.write_text(
        '@include "base.fgd"\n'
        '@PointClass base(Targetname) = emp_resource_point:\n'
        '[\n Enabled(choices) : "Enabled"\n ResourcesSecond(float) : "Rate"\n]\n',
        encoding="utf-8",
    )
    document = SimpleNamespace(
        entities=(
            SimpleNamespace(
                classname="emp_resource_point",
                properties=(("targetname", "resource_a"), ("Enabled", "1"), ("ResourcesSecond", "1"), ("origin", "0 0 0")),
            ),
        )
    )

    result = validate_empires_fgd(document, fgd, required_classes=("emp_building_nf_radar",))

    assert result["status"] == "FAIL"
    assert result["unknown_classnames"] == ["emp_building_nf_radar"]
    assert result["unknown_keyvalues"] == []
    assert result["required_but_initially_absent_classnames"] == ["emp_building_nf_radar"]


def test_vpk_asset_validation_recognizes_mounted_asset_and_written_overview_files(tmp_path: Path) -> None:
    game = tmp_path / "game"
    hl2 = tmp_path / "hl2"
    (game / "materials/maps").mkdir(parents=True)
    (game / "resource/maps").mkdir(parents=True)
    (hl2 / "models").mkdir(parents=True)
    for relative in (
        "materials/maps/qa.vtf",
        "materials/maps/qa.vmt",
        "resource/maps/qa.txt",
    ):
        target = game / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"generated")
    _write_vpk_index(hl2 / "models_dir.vpk", "models/props_wasteland/rockcliff01b.mdl")
    manifest = {
        "required_map_resources": [
            "materials/maps/qa.vtf",
            "materials/maps/qa.vmt",
            "resource/maps/qa.txt",
            "models/props_wasteland/rockcliff01b.mdl",
        ]
    }

    result = validate_required_map_resources(manifest, game, game)

    assert result["status"] == "PASS"
    assert result["missing_generated_files"] == []
    assert result["missing_game_assets"] == []

