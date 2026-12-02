"""Tests for tools/nav_overview.py on synthetic navigation meshes.

The synthetic .nav bytes come from the writer in tests/test_navmesh.py.  The
real maps are not required here.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from source.bsp_entities import PointEntity, parse_entities, select_point_entities  # noqa: E402
from source.navmesh import read_nav  # noqa: E402
from test_navmesh import _area, build_nav  # noqa: E402

from tools import nav_overview as overview  # noqa: E402


def _block(first_id: int, count: int, *, x0: float, y0: float, z: float = 0.0) -> list[dict]:
    """``count`` areas in a row along +x starting at (x0, y0), linked both ways."""

    areas = []
    for index in range(count):
        east = (first_id + index + 1,) if index + 1 < count else ()
        west = (first_id + index - 1,) if index > 0 else ()
        left = x0 + index * 100.0
        areas.append(
            _area(
                first_id + index,
                (left, y0, z),
                (left + 100.0, y0 + 100.0, z),
                links=((), east, (), west),
            )
        )
    return areas


def _mesh(tmp_path: Path, areas: list[dict]):
    path = tmp_path / "synthetic.nav"
    path.write_bytes(build_nav(areas))
    return read_nav(path)


@pytest.fixture()
def mesh(tmp_path: Path):
    # main: 6 areas in a row; island: 5 areas; speck: 1 area; all separated.
    areas = (
        _block(1, 6, x0=0.0, y0=0.0, z=0.0)
        + _block(10, 5, x0=0.0, y0=500.0, z=200.0)
        + _block(20, 1, x0=0.0, y0=1000.0, z=0.0)
    )
    return _mesh(tmp_path, areas)


def _points() -> tuple[PointEntity, ...]:
    return (
        PointEntity(name="emp_imp_commander#1", classname="emp_imp_commander", targetname="be_cmd", origin=(50.0, 50.0, 0.0)),
        PointEntity(name="emp_resource_point#2", classname="emp_resource_point", targetname="isle_res", origin=(150.0, 550.0, 200.0)),
    )


def _summary(mesh, marks=()):
    return overview.build_summary(mesh, "synthetic", _points(), tuple(marks))


def test_renders_with_expected_size_and_mode(mesh) -> None:
    image = overview.render_overview(mesh, _summary(mesh), 600)
    assert image.mode == "RGB"
    assert image.size == (600 + overview.PANEL_WIDTH, 600)


def test_same_input_gives_identical_png_bytes(mesh) -> None:
    summary = _summary(mesh)
    first = io.BytesIO()
    second = io.BytesIO()
    overview.render_overview(mesh, summary, 600).save(first, format="PNG")
    overview.render_overview(mesh, _summary(mesh), 600).save(second, format="PNG")
    assert first.getvalue() == second.getvalue()


def test_components_get_distinct_colours(mesh) -> None:
    summary = _summary(mesh)
    colors = overview._area_colors(mesh, summary.comps)
    assert len(summary.comps) == 3
    # largest component: gray-green shading, not a palette or island colour
    assert colors[1] not in overview.PALETTE and colors[1] != overview.MAGENTA
    # 3-area island gets a palette colour, the 1-area speck is magenta
    assert colors[10] in overview.PALETTE
    assert colors[20] == overview.MAGENTA
    assert colors[10] != colors[1]


def test_small_island_is_drawn_magenta(mesh) -> None:
    image = overview.render_overview(mesh, _summary(mesh), 600)
    counts = dict((color, n) for n, color in image.getcolors(image.size[0] * image.size[1]))
    assert counts.get(overview.MAGENTA, 0) > 0


def test_off_main_entity_is_flagged_and_labelled(mesh) -> None:
    summary = _summary(mesh)
    rows = {row["name"]: row for row in summary.point_rows}
    assert rows["emp_imp_commander#1"]["off_main"] is False
    assert rows["emp_resource_point#2"]["off_main"] is True
    assert rows["emp_resource_point#2"]["component"] == 1
    data = overview.summary_to_json(summary, Path("x.nav"), None)
    assert data["not_in_main_component"] == ["emp_resource_point#2"]
    assert data["components"]["count"] == 3
    assert data["components"]["small_islands"] == 1
    assert data["components"]["largest_areas"] == 6


def test_marks_overlay_changes_image_and_appears_in_json(mesh, tmp_path: Path) -> None:
    marks_path = tmp_path / "marks.json"
    marks_path.write_text(json.dumps([{"x": 350, "y": 50, "label": "stuck", "color": "#00ff00"}]), encoding="utf-8")
    marks = tuple(overview.load_marks(marks_path))
    plain = io.BytesIO()
    marked = io.BytesIO()
    overview.render_overview(mesh, _summary(mesh), 600).save(plain, format="PNG")
    overview.render_overview(mesh, _summary(mesh, marks), 600).save(marked, format="PNG")
    assert plain.getvalue() != marked.getvalue()

    image = overview.render_overview(mesh, _summary(mesh, marks), 600)
    colors = {color for _n, color in image.getcolors(image.size[0] * image.size[1])}
    assert (0, 255, 0) in colors
    data = overview.summary_to_json(_summary(mesh, marks), Path("x.nav"), None)
    assert data["marks"] == [{"x": 350.0, "y": 50.0, "label": "stuck", "color": "#00ff00"}]


def test_bad_marks_are_rejected(tmp_path: Path) -> None:
    bad_color = tmp_path / "bad_color.json"
    bad_color.write_text(json.dumps([{"x": 1, "y": 2, "color": "red"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        overview.load_marks(bad_color)
    no_xy = tmp_path / "no_xy.json"
    no_xy.write_text(json.dumps([{"label": "x"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        overview.load_marks(no_xy)


def test_cli_writes_png_and_json(tmp_path: Path) -> None:
    areas = _block(1, 6, x0=0.0, y0=0.0) + _block(10, 5, x0=0.0, y0=500.0)
    nav = tmp_path / "cli.nav"
    nav.write_bytes(build_nav(areas))
    out = tmp_path / "out.png"
    js = tmp_path / "out.json"
    assert overview.main([str(nav), "--output", str(out), "--json", str(js), "--size", "500"]) == 0
    with Image.open(out) as image:
        assert image.size == (500 + overview.PANEL_WIDTH, 500)
    assert json.loads(js.read_text(encoding="utf-8"))["areas"] == 11


def test_cli_missing_nav_is_exit_code_two(tmp_path: Path) -> None:
    assert overview.main([str(tmp_path / "missing.nav"), "--output", str(tmp_path / "x.png")]) == 2


def test_point_selection_skips_unknown_and_missing_origin() -> None:
    lump = (
        b'{\n"classname" "emp_resource_point"\n"origin" "1 2 3"\n"targetname" "r"\n}\n'
        b'{\n"classname" "emp_resource_point"\n}\n'
        b'{\n"classname" "light"\n"origin" "0 0 0"\n}\n'
    )
    entities = parse_entities(lump)
    points, skipped = select_point_entities(entities)
    assert [point.name for point in points] == ["emp_resource_point#0"]
    assert points[0].origin == (1.0, 2.0, 3.0)
    assert len(skipped) == 1
