#!/usr/bin/env python3
"""Ground slope and height spread around pre-built buildings of official maps (D-112 stage 1).

Usage: EMPIRES_MAPS=<client>/empires/maps/ tools/research/measure_official_build_tolerance.py [map ...]
Per building class (commander, barracks, refinery) the nav areas within RADIUS HU of the building
origin give: area-weighted slope (degrees, steepest of the two area diagonals) and height spread
(max - min of area-corner z).  Nav areas approximate the walkable ground; maps without a ``.nav``
are skipped.  Read-only; the product never imports this tool.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from source.bsp_entities import read_bsp_entities  # noqa: E402
from source.navmesh import read_nav  # noqa: E402

RADIUS_HU = 400.0  # about the refinery hull half side (D-100)
CLASSES = ("commander", "barracks", "refinery")


def _slope_degrees(area) -> float:
    width = abs(area.se[0] - area.nw[0]) or 1.0
    depth = abs(area.se[1] - area.nw[1]) or 1.0
    dz_x = max(abs(area.ne_z - area.nw[2]), abs(area.se[2] - area.sw_z)) / width
    dz_y = max(abs(area.sw_z - area.nw[2]), abs(area.se[2] - area.ne_z)) / depth
    return math.degrees(math.atan(math.hypot(dz_x, dz_y)))


def measure(nav: Path, bsp: Path) -> dict[str, list[tuple[float, float]]]:
    mesh = read_nav(nav)
    out: dict[str, list[tuple[float, float]]] = {name: [] for name in CLASSES}
    for entity in read_bsp_entities(bsp):
        name = next((c for c in CLASSES if c in entity.get("classname", "")), None)
        if name is None or "origin" not in entity or "vehicle" in entity["classname"]:
            continue
        ox, oy, _ = (float(v) for v in entity["origin"].split())
        slopes, weights, zs = [], [], []
        for area in mesh.areas:
            cx, cy = (area.nw[0] + area.se[0]) / 2, (area.nw[1] + area.se[1]) / 2
            if math.hypot(cx - ox, cy - oy) > RADIUS_HU:
                continue
            slopes.append(_slope_degrees(area))
            weights.append(abs(area.se[0] - area.nw[0]) * abs(area.se[1] - area.nw[1]))
            zs += [area.nw[2], area.se[2], area.ne_z, area.sw_z]
        if weights and sum(weights) > 0:
            out[name].append((float(np.average(slopes, weights=weights)), max(zs) - min(zs)))
    return out


def main(argv: list[str]) -> int:
    maps_dir = Path(os.environ.get("EMPIRES_MAPS", ""))
    names = argv or sorted(p.stem for p in maps_dir.glob("*.nav"))
    pooled: dict[str, list[tuple[float, float]]] = {name: [] for name in CLASSES}
    for name in names:
        nav, bsp = maps_dir / f"{name}.nav", maps_dir / f"{name}.bsp"
        if not (nav.is_file() and bsp.is_file()):
            continue
        for key, values in measure(nav, bsp).items():
            pooled[key] += values
    for key, values in pooled.items():
        if not values:
            continue
        slopes, spreads = np.array([v[0] for v in values]), np.array([v[1] for v in values])
        print(
            f"{key:10s} n={len(values):3d} slope deg p50/p90/max={np.percentile(slopes, 50):.1f}/"
            f"{np.percentile(slopes, 90):.1f}/{slopes.max():.1f}  height spread HU p50/p90/max="
            f"{np.percentile(spreads, 50):.0f}/{np.percentile(spreads, 90):.0f}/{spreads.max():.0f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
