"""Old projects must reach the Omni editor as complete maps."""

from __future__ import annotations

from pathlib import Path

import pytest

from core import Base, Faction, ProjectState, TerrainSettings, TerrainStyle, save_project
from tools.export_omni_map import export_project, main, map_name_of

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "v2"


def test_map_name_drops_every_project_suffix() -> None:
    assert map_name_of(Path("emp_canyon.tgv2.json")) == "emp_canyon"
    assert map_name_of(Path("emp_canyon.project.json")) == "emp_canyon"
    assert map_name_of(Path("emp_canyon.json")) == "emp_canyon"


def test_export_contains_terrain_bases_and_never_overwrites(tmp_path: Path) -> None:
    state = ProjectState(
        map_name="corners",
        map_width_hu=8192,
        map_height_hu=8192,
        seed=7,
        be_base=Base(Faction.BE, -2400, -2400),
        nf_base=Base(Faction.NF, 2400, 2400),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    project = tmp_path / "corners.tgv2.json"
    save_project(state, project)
    before = project.read_bytes()

    target = export_project(project)

    text = target.read_text(encoding="utf-8")
    assert target == tmp_path / "corners_omni.vmf"
    assert text.count("dispinfo") > 0
    for classname in ("emp_imp_commander", "emp_nf_commander", "light_environment"):
        assert f'"{classname}"' in text
    assert project.read_bytes() == before
    with pytest.raises(FileExistsError):
        export_project(project)


def test_map_without_room_for_bases_keeps_its_terrain(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = EXAMPLES / "tester_hills_reference.tgv2.json"
    text = export_project(source, tmp_path / "hills.vmf").read_text(encoding="utf-8")
    assert text.count("dispinfo") > 0
    assert "emp_imp_commander" not in text
    assert "only the terrain was exported" in capsys.readouterr().err


def test_command_line_reports_broken_projects(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = tmp_path / "broken.tgv2.json"
    broken.write_text("{}", encoding="utf-8")
    assert main([str(broken)]) == 1
    assert "broken.tgv2.json" in capsys.readouterr().err
    assert not (tmp_path / "broken_omni.vmf").exists()
