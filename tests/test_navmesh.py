"""Tests for the offline Source .nav reader and connectivity checks.

The synthetic files are built here with ``struct`` in the version-16 layout.
The two real files are parsed only when present.
"""

from __future__ import annotations

import os
from pathlib import Path
import struct

import pytest

from source.navmesh import (
    NavReadError,
    check_points,
    components,
    nearest_area,
    read_nav,
    reachable_from,
)

_TEST_SERVER_ROOT = Path(os.environ.get("EMPIRES_TEST_SERVER", "")) if os.environ.get("EMPIRES_TEST_SERVER") else None
REAL_NAV_FILES = (
    (_TEST_SERVER_ROOT / "empires/maps/tg_medium_stage1c_20261116.nav") if _TEST_SERVER_ROOT else Path("tg_medium_stage1c_20261116.nav"),
    (_TEST_SERVER_ROOT / "empires/maps/emp_streetsoffire.nav") if _TEST_SERVER_ROOT else Path("emp_streetsoffire.nav"),
)


def _area(
    area_id: int,
    nw: tuple[float, float, float],
    se: tuple[float, float, float],
    *,
    links: tuple[tuple[int, ...], ...] = ((), (), (), ()),
    ladders: tuple[tuple[int, ...], ...] = ((), ()),
    attributes: int = 0,
    hiding: tuple[tuple[int, tuple[float, float, float], int], ...] = (),
    encounters: tuple[tuple[int, int, int, int, tuple[tuple[int, int], ...]], ...] = (),
    visible: tuple[tuple[int, int], ...] = (),
    ne_z: float | None = None,
    sw_z: float | None = None,
) -> dict:
    return {
        "id": area_id,
        "nw": nw,
        "se": se,
        "ne_z": nw[2] if ne_z is None else ne_z,
        "sw_z": nw[2] if sw_z is None else sw_z,
        "links": links,
        "ladders": ladders,
        "attributes": attributes,
        "hiding": hiding,
        "encounters": encounters,
        "visible": visible,
    }


def build_nav(areas: list[dict], *, ladder_records: int = 0) -> bytes:
    """Write a version-16, subversion-0 .nav file for the given areas."""

    out = bytearray()
    out += struct.pack("<IIII", 0xFEEDFACE, 16, 0, 0)  # magic, version, subversion, bspSize
    out += struct.pack("<BH", 0, 1)  # isAnalyzed, place count
    out += struct.pack("<H", 5) + b"place"  # one place name
    out += struct.pack("<B", 0)  # hasUnnamedAreas
    out += struct.pack("<I", len(areas))
    for area in areas:
        out += struct.pack("<II", area["id"], area["attributes"])
        out += struct.pack("<3f", *area["nw"]) + struct.pack("<3f", *area["se"])
        out += struct.pack("<ff", area["ne_z"], area["sw_z"])
        for direction in area["links"]:
            out += struct.pack("<I", len(direction)) + b"".join(struct.pack("<I", v) for v in direction)
        out += struct.pack("<B", len(area["hiding"]))
        for spot_id, position, flags in area["hiding"]:
            out += struct.pack("<I3fB", spot_id, *position, flags)
        out += struct.pack("<I", len(area["encounters"]))
        for from_id, from_dir, to_id, to_dir, spots in area["encounters"]:
            out += struct.pack("<IBIBB", from_id, from_dir, to_id, to_dir, len(spots))
            for spot_id, t in spots:
                out += struct.pack("<IB", spot_id, t)
        out += struct.pack("<H", 0)  # place id
        for direction in area["ladders"]:
            out += struct.pack("<I", len(direction)) + b"".join(struct.pack("<I", v) for v in direction)
        out += struct.pack("<2f", 0.0, 0.0)  # earliest occupy times
        out += struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)  # light intensities
        out += struct.pack("<I", len(area["visible"]))
        for visible_id, attributes in area["visible"]:
            out += struct.pack("<IB", visible_id, attributes)
        out += struct.pack("<I", 0)  # inheritVisibilityFrom
    out += struct.pack("<I", ladder_records)
    for index in range(ladder_records):
        # id, width, top, bottom, length, direction, five area ids
        out += struct.pack("<If3f3ffI5I", 900 + index, 50.0, 0.0, 0.0, 100.0, 0.0, 10.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0)
    return bytes(out)


def _row(first_id: int, count: int, *, step: float = 100.0, z: float = 0.0) -> list[dict]:
    """A row of ``count`` areas along +x, linked both ways."""

    areas = []
    for index in range(count):
        east = (first_id + index + 1,) if index + 1 < count else ()
        west = (first_id + index - 1,) if index > 0 else ()
        x0 = index * step
        areas.append(
            _area(
                first_id + index,
                (x0, 0.0, z),
                (x0 + step, step, z),
                links=((), east, (), west),
            )
        )
    return areas


def _write(tmp_path: Path, data: bytes, name: str = "test.nav") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_parses_synthetic_fields_and_directions(tmp_path: Path) -> None:
    areas = [
        _area(
            1,
            (0.0, 0.0, 10.0),
            (100.0, 100.0, 20.0),
            links=((2,), (), (3, 4), ()),
            attributes=0x20,
            hiding=((7, (5.0, 5.0, 12.0), 1),),
            encounters=((1, 0, 2, 2, ((8, 3), (9, 200))),),
            visible=((2, 1), (3, 0)),
            ne_z=11.0,
            sw_z=12.0,
        ),
        _area(2, (100.0, 0.0, 0.0), (200.0, 100.0, 0.0)),
        _area(3, (0.0, 100.0, 0.0), (100.0, 200.0, 0.0)),
        _area(4, (100.0, 100.0, 0.0), (200.0, 200.0, 0.0)),
    ]
    mesh = read_nav(_write(tmp_path, build_nav(areas)))

    assert (mesh.version, mesh.subversion, mesh.ladder_count) == (16, 0, 0)
    assert [area.id for area in mesh.areas] == [1, 2, 3, 4]
    first = mesh.areas[0]
    assert first.nw == (0.0, 0.0, 10.0)
    assert first.se == (100.0, 100.0, 20.0)
    assert first.ne_z == 11.0
    assert first.sw_z == 12.0
    assert first.attributes == 0x20
    assert first.connections == (2, 3, 4)
    assert first.ladder_connections == ()


def test_ladder_links_are_read_and_skipped_by_default(tmp_path: Path) -> None:
    areas = [
        _area(1, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0), ladders=((2,), ())),
        _area(2, (200.0, 0.0, 0.0), (300.0, 100.0, 0.0)),
    ]
    mesh = read_nav(_write(tmp_path, build_nav(areas, ladder_records=2)))

    assert mesh.ladder_count == 2
    assert mesh.areas[0].ladder_connections == (2,)
    assert len(components(mesh)) == 2
    assert len(components(mesh, include_ladders=True)) == 1
    assert reachable_from(mesh, 1) == frozenset({1})
    assert reachable_from(mesh, 1, include_ladders=True) == frozenset({1, 2})


def test_components_are_undirected_and_sorted_by_size(tmp_path: Path) -> None:
    islands = _row(1, 3) + [
        _area(10, (0.0, 1000.0, 0.0), (100.0, 1100.0, 0.0), links=((), (11,), (), ())),
        _area(11, (100.0, 1000.0, 0.0), (200.0, 1100.0, 0.0), links=((), (), (), (10,))),
        _area(20, (0.0, 2000.0, 0.0), (100.0, 2100.0, 0.0)),
    ]
    mesh = read_nav(_write(tmp_path, build_nav(islands)))

    assert components(mesh) == ((1, 2, 3), (10, 11), (20,))


def test_one_way_link_is_one_component_but_not_mutual(tmp_path: Path) -> None:
    areas = [
        _area(1, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0), links=((), (2,), (), ())),
        _area(2, (100.0, 0.0, 0.0), (200.0, 100.0, 0.0), links=((), (), (), ())),
    ]
    mesh = read_nav(_write(tmp_path, build_nav(areas)))

    assert components(mesh) == ((1, 2),)
    assert reachable_from(mesh, 1) == frozenset({1, 2})
    assert reachable_from(mesh, 2) == frozenset({2})


def test_check_points_reports_each_direction(tmp_path: Path) -> None:
    areas = [
        _area(1, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0), links=((), (2,), (), ())),
        _area(2, (100.0, 0.0, 0.0), (200.0, 100.0, 0.0), links=((), (), (), ())),
        _area(3, (500.0, 0.0, 0.0), (600.0, 100.0, 0.0)),
    ]
    mesh = read_nav(_write(tmp_path, build_nav(areas)))
    report = check_points(
        mesh,
        {"start": (10.0, 10.0, 0.0), "east": (150.0, 10.0, 0.0), "island": (550.0, 10.0, 0.0)},
    )

    assert report.component_count == 2
    assert report.locations["start"].area_id == 1
    assert report.locations["start"].component == report.locations["east"].component == 0
    assert report.locations["island"].component == 1

    pairs = {(pair.a, pair.b): pair for pair in report.pairs}
    start_east = pairs[("start", "east")]
    assert start_east.a_to_b is True
    assert start_east.b_to_a is False
    assert start_east.both is False
    assert pairs[("start", "island")].a_to_b is False
    assert pairs[("start", "island")].b_to_a is False
    assert report.all_mutually_reachable is False


def test_check_points_all_mutual_when_bidirectional(tmp_path: Path) -> None:
    mesh = read_nav(_write(tmp_path, build_nav(_row(1, 3))))
    report = check_points(mesh, {"a": (10.0, 10.0, 0.0), "c": (250.0, 10.0, 0.0)})

    assert report.all_mutually_reachable is True
    assert report.pairs[0].both is True


def test_nearest_area_inside_and_by_center(tmp_path: Path) -> None:
    mesh = read_nav(_write(tmp_path, build_nav(_row(1, 2))))

    inside = nearest_area(mesh, 150.0, 50.0)
    assert inside.area_id == 2
    assert inside.inside is True
    assert inside.distance == pytest.approx(0.0)

    outside = nearest_area(mesh, -40.0, 50.0)
    assert outside.area_id == 1
    assert outside.inside is False
    assert outside.distance == pytest.approx(40.0)


def test_nearest_area_uses_height_for_z(tmp_path: Path) -> None:
    upper = _area(1, (0.0, 0.0, 100.0), (100.0, 100.0, 100.0))
    lower = _area(2, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0))
    mesh = read_nav(_write(tmp_path, build_nav([upper, lower])))

    assert nearest_area(mesh, 50.0, 50.0, z=95.0).area_id == 1
    assert nearest_area(mesh, 50.0, 50.0, z=5.0).area_id == 2
    # The upper surface is at z = 100, so z = 95 is 5 units below it.
    assert nearest_area(mesh, 50.0, 50.0, z=95.0).distance == pytest.approx(5.0)


def test_bilinear_height_is_used_for_distance(tmp_path: Path) -> None:
    sloped = _area(1, (0.0, 0.0, 0.0), (100.0, 100.0, 100.0), ne_z=0.0, sw_z=100.0)
    mesh = read_nav(_write(tmp_path, build_nav([sloped])))

    # Centre of the slope sits at z = 50, so z = 80 is 30 units above it.
    assert nearest_area(mesh, 50.0, 50.0, z=80.0).distance == pytest.approx(30.0)


def test_truncated_file_raises_at_every_cut(tmp_path: Path) -> None:
    areas = [
        _area(1, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0), links=((), (2,), (), ()), hiding=((5, (1.0, 1.0, 1.0), 0),)),
        _area(2, (100.0, 0.0, 0.0), (200.0, 100.0, 0.0), visible=((1, 0),)),
    ]
    data = build_nav(areas)
    for cut in range(len(data)):
        path = _write(tmp_path, data[:cut], name=f"cut_{cut}.nav")
        with pytest.raises(NavReadError) as info:
            read_nav(path)
        assert info.value.code == "nav_truncated", cut


def test_trailing_bytes_are_an_error(tmp_path: Path) -> None:
    data = build_nav(_row(1, 2)) + b"\x00\x00\x00\x00"
    with pytest.raises(NavReadError) as info:
        read_nav(_write(tmp_path, data))
    assert info.value.code == "nav_trailing_bytes"


def test_bad_magic_and_version_are_errors(tmp_path: Path) -> None:
    good = build_nav(_row(1, 1))
    with pytest.raises(NavReadError) as magic:
        read_nav(_write(tmp_path, b"\x00\x00\x00\x00" + good[4:], name="magic.nav"))
    assert magic.value.code == "nav_bad_magic"

    wrong_version = good[:4] + struct.pack("<I", 15) + good[8:]
    with pytest.raises(NavReadError) as version:
        read_nav(_write(tmp_path, wrong_version, name="version.nav"))
    assert version.value.code == "nav_unsupported_version"


def test_dangling_connection_is_an_error(tmp_path: Path) -> None:
    areas = [_area(1, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0), links=((), (99,), (), ()))]
    with pytest.raises(NavReadError) as info:
        read_nav(_write(tmp_path, build_nav(areas)))
    assert info.value.code == "nav_bad_reference"


def test_duplicate_area_id_is_an_error(tmp_path: Path) -> None:
    areas = [_area(1, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0)), _area(1, (100.0, 0.0, 0.0), (200.0, 100.0, 0.0))]
    with pytest.raises(NavReadError) as info:
        read_nav(_write(tmp_path, build_nav(areas)))
    assert info.value.code == "nav_duplicate_id"


def test_missing_file_is_a_structured_error(tmp_path: Path) -> None:
    with pytest.raises(NavReadError) as info:
        read_nav(tmp_path / "absent.nav")
    assert info.value.code == "nav_io"


@pytest.mark.parametrize("nav_path", REAL_NAV_FILES, ids=lambda path: path.name)
def test_real_nav_files_parse_completely(nav_path: Path) -> None:
    if not nav_path.exists():
        pytest.skip(f"real nav file not present: {nav_path}")

    mesh = read_nav(nav_path)

    assert mesh.version == 16
    assert mesh.subversion == 0
    assert mesh.areas
    comps = components(mesh)
    assert sum(len(members) for members in comps) == len(mesh.areas)
