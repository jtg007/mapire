#!/usr/bin/env python3
"""Export a comparison VMF with solid nodraw brushes buried under high terrain."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import ReplaceTerrain, generate_terrain, load_project  # noqa: E402
from source import EmpiresStarterProfile, build_empires_starter_document, write_vmf_file  # noqa: E402
from source.empires_starter import _existing_max_id  # noqa: E402
from source.smoke import SmokeEnclosureSettings, _box_solid, add_smoke_enclosure  # noqa: E402
from source.vmf.document import VMFDocument  # noqa: E402

# Each rectangle uses half-open tile indices (south, north, west, east).
Rectangle = tuple[int, int, int, int]


def _interior_ridges(tiles: np.ndarray) -> np.ndarray:
    """Keep the high terrain islands that are separate from the map border."""

    interior = tiles.copy()
    rows, columns = tiles.shape
    border = deque(
        (int(y), int(x))
        for y, x in zip(*np.nonzero(tiles))
        if y in {0, rows - 1} or x in {0, columns - 1}
    )
    while border:
        y, x = border.popleft()
        if not interior[y, x]:
            continue
        interior[y, x] = False
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < rows and 0 <= nx < columns and interior[ny, nx]:
                border.append((ny, nx))
    return interior


def _largest_rectangle(tiles: np.ndarray) -> tuple[int, Rectangle]:
    best_area = 0
    best = (0, 0, 0, 0)
    for south in range(tiles.shape[0]):
        strip = tiles[south].copy()
        for north in range(south, tiles.shape[0]):
            strip &= tiles[north]
            if not strip.any():
                break
            edges = np.flatnonzero(np.diff(np.r_[False, strip, False]))
            for west, east in zip(edges[::2], edges[1::2]):
                area = (north - south + 1) * (east - west)
                if area > best_area:
                    best_area = int(area)
                    best = south, north + 1, int(west), int(east)
    return best_area, best


def _blocker_rectangles(tiles: np.ndarray, min_tiles: int) -> list[Rectangle]:
    remaining = tiles.copy()
    rectangles = []
    while True:
        area, rectangle = _largest_rectangle(remaining)
        if area < min_tiles:
            return rectangles
        south, north, west, east = rectangle
        remaining[south:north, west:east] = False
        rectangles.append(rectangle)


def _apply_blockers(
    document: VMFDocument,
    *,
    floor_z: float,
    height: float,
    clearance: float,
    min_tiles: int,
    interior_only: bool,
) -> tuple[VMFDocument, list[Rectangle], np.ndarray]:
    """Use minima of the exact emitted tile vertices to avoid exposed solid brushes."""

    min_heights = {}
    xs = set()
    ys = set()
    for solid in document.world.solids:
        for side in solid.sides:
            disp = side.displacement
            if disp is None:
                continue
            xs.update(point.x for point in side.plane)
            ys.update(point.y for point in side.plane)
            min_heights[disp.start_position.x, disp.start_position.y] = min(map(min, disp.distances))

    x = sorted(xs)
    y = sorted(ys)
    tile_heights = np.array([[min_heights[west, south] for west in x[:-1]] for south in y[:-1]])
    eligible = tile_heights >= height + clearance
    if interior_only:
        eligible = _interior_ridges(eligible)
    rectangles = _blocker_rectangles(eligible, min_tiles)
    next_id = _existing_max_id(document) + 1
    blockers = tuple(
        _box_solid(
            next_id=next_id + index * 7,
            min_x_hu=x[west],
            max_x_hu=x[east],
            min_y_hu=y[south],
            max_y_hu=y[north],
            min_z_hu=floor_z,
            max_z_hu=height,
            material="tools/toolsnodraw",
        )
        for index, (south, north, west, east) in enumerate(rectangles)
    )
    world = replace(document.world, solids=document.world.solids + blockers)
    return replace(document, world=world), rectangles, tile_heights


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path, help="path of the new .vmf")
    parser.add_argument("--height-hu", type=float, default=1024, help="test top elevation above Z=0")
    parser.add_argument("--clearance-hu", type=float, default=128, help="minimum vertical burial below the terrain")
    parser.add_argument("--min-tiles", type=int, default=2, help="minimum blocker footprint in displacement tiles")
    parser.add_argument("--interior-only", action="store_true", help="skip ridges connected to the map border")
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in (args.height_hu, args.clearance_hu, args.min_tiles)):
        parser.error("height, clearance and min-tiles must be finite and positive")

    state = load_project(args.project)
    terrain = state.terrain_result or generate_terrain(state)
    if state.terrain_result is None:
        state = ReplaceTerrain(terrain).apply(state)
    starter = build_empires_starter_document(
        state, terrain, EmpiresStarterProfile(), include_world_hull=False,
    ).require_document()
    settings = SmokeEnclosureSettings()
    wrapper = add_smoke_enclosure(starter, terrain.heightfield, settings)
    blocked, rectangles, tile_heights = _apply_blockers(
        wrapper,
        floor_z=terrain.min_height_hu - settings.floor_clearance_hu,
        height=args.height_hu,
        clearance=args.clearance_hu,
        min_tiles=args.min_tiles,
        interior_only=args.interior_only,
    )
    if not rectangles:
        parser.error("no terrain rectangles meet the requested blocker settings")
    print(json.dumps({
        "vmf": str(write_vmf_file(blocked, args.output)),
        "height_hu": args.height_hu,
        "interior_only": args.interior_only,
        "blockers": len(rectangles),
        "tiles_covered": sum((north - south) * (east - west) for south, north, west, east in rectangles),
        "minimum_clearance_hu": min(
            float(tile_heights[south:north, west:east].min()) - args.height_hu
            for south, north, west, east in rectangles
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
