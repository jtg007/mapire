"""tools/check_nav.py helpers that need no BSP (D-130: linkless nearest cells)."""

from __future__ import annotations

from tools.check_nav import linkless_nearest
from source.navmesh import NavArea, NavMesh, PointLocation


def _area(area_id: int, x: float, connections: tuple[int, ...] = (), ladders: tuple[int, ...] = ()) -> NavArea:
    return NavArea(area_id, (x, 0.0, 0.0), (x + 25.0, 25.0, 0.0), 0.0, 0.0, connections, 0, ladders)


def _at(name: str, area_id: int) -> PointLocation:
    return PointLocation(name, (0.0, 0.0, 0.0), area_id, 0, True, 0.0, 0.0)


def test_only_cells_without_any_link_in_or_out_are_reported():
    mesh = NavMesh(16, 0, (
        _area(1, 0.0, (2,)),  # links out
        _area(2, 100.0),  # only linked into: not isolated
        _area(3, 200.0),  # closed cell
        _area(4, 300.0, ladders=(1,)),  # ladder link counts
    ))
    locations = {name: _at(name, area) for name, area in (("a", 1), ("b", 2), ("refinery#7", 3), ("d", 4))}
    assert linkless_nearest(mesh, locations) == [("refinery#7", 3)]
