#!/usr/bin/env python3
"""Walkable-ground statistics of official Empires maps from their ``.nav`` meshes (D-118 measurement).

Usage: EMPIRES_MAPS=<dir with .nav> tools/research/measure_official_terrain.py [map ...]
Per map (area-weighted unless noted): walkable area, extent, ground slope percentiles and shares above 5/10/20/30
degrees (steepest area diagonal), elevation spread (p5..p95 of area-centre z, HU), share of the walkable area within
+-128 HU of the most common 64-HU level, and area-link height steps (|dz| between the centres of linked areas).
Nav areas approximate where bots (and vehicles) can stand; they are not a driving-limit measurement.
Read-only; the product never imports this tool.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from source.navmesh import read_nav  # noqa: E402


def _slope(area) -> float:
    width = abs(area.se[0] - area.nw[0]) or 1.0
    depth = abs(area.se[1] - area.nw[1]) or 1.0
    dz_x = max(abs(area.ne_z - area.nw[2]), abs(area.se[2] - area.sw_z)) / width
    dz_y = max(abs(area.sw_z - area.nw[2]), abs(area.se[2] - area.ne_z)) / depth
    return math.degrees(math.atan(math.hypot(dz_x, dz_y)))


def _wpercentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, q / 100.0 * cumulative[-1])])


CELL_HU = 64.0
OPEN_SLOPE_DEGREES = 25.0  # ground counted as open play space when raster-measuring clearance
CLEARANCE_RADII_HU = (256.0, 512.0, 1024.0, 2048.0)


def _clearance_shares(areas, slopes: np.ndarray) -> dict[str, float]:
    """Share of the gently sloped walkable raster whose square clearance (to the nearest non-walkable cell) is >= r."""

    x0 = min(min(a.nw[0], a.se[0]) for a in areas)
    y0 = min(min(a.nw[1], a.se[1]) for a in areas)
    x1 = max(max(a.nw[0], a.se[0]) for a in areas)
    y1 = max(max(a.nw[1], a.se[1]) for a in areas)
    width, height = int((x1 - x0) / CELL_HU) + 3, int((y1 - y0) / CELL_HU) + 3
    mask = np.zeros((height, width), dtype=bool)
    for area, slope in zip(areas, slopes):
        if slope > OPEN_SLOPE_DEGREES:
            continue
        ax0, ax1 = sorted((area.nw[0], area.se[0]))
        ay0, ay1 = sorted((area.nw[1], area.se[1]))
        mask[int((ay0 - y0) / CELL_HU) + 1 : int(math.ceil((ay1 - y0) / CELL_HU)) + 1,
             int((ax0 - x0) / CELL_HU) + 1 : int(math.ceil((ax1 - x0) / CELL_HU)) + 1] = True
    total = int(mask.sum())
    shares: dict[str, float] = {}
    eroded = mask.copy()
    steps_done = 0
    for radius in CLEARANCE_RADII_HU:
        target = int(radius / CELL_HU)
        while steps_done < target:
            padded = np.pad(eroded, 1, constant_values=False)
            eroded = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
                      & padded[:-2, :-2] & padded[:-2, 2:] & padded[2:, :-2] & padded[2:, 2:])
            steps_done += 1
        shares[f"open_{int(radius)}"] = float(eroded.sum() / total) if total else 0.0
    shares["open_cells_km2"] = total * CELL_HU * CELL_HU / 2.76e9
    return shares


def measure(nav: Path) -> dict[str, float]:
    mesh = read_nav(nav)
    areas = mesh.areas
    weights = np.array([abs(a.se[0] - a.nw[0]) * abs(a.se[1] - a.nw[1]) for a in areas])
    slopes = np.array([_slope(a) for a in areas])
    centre_z = np.array([(a.nw[2] + a.se[2] + a.ne_z + a.sw_z) / 4.0 for a in areas])
    xs = np.array([(a.nw[0] + a.se[0]) / 2 for a in areas])
    ys = np.array([(a.nw[1] + a.se[1]) / 2 for a in areas])
    index = {a.id: i for i, a in enumerate(areas)}
    steps = []
    for i, area in enumerate(areas):
        for other in set(area.connections):
            j = index.get(other)
            if j is not None and j > i:
                steps.append(abs(centre_z[i] - centre_z[j]))
    steps_a = np.array(steps) if steps else np.zeros(1)
    bins = np.floor(centre_z / 64.0).astype(int)
    level_share = {}
    for b in np.unique(bins):
        level_share[b] = weights[bins == b].sum()
    mode_bin = max(level_share, key=level_share.get)
    near_mode = weights[np.abs(centre_z - (mode_bin + 0.5) * 64.0) <= 128.0].sum() / weights.sum()
    total = weights.sum()
    openness = _clearance_shares(areas, slopes)
    return {
        **openness,
        "areas": len(areas),
        "walkable_km2": total / 2.76e9,
        "extent_x": float(xs.max() - xs.min()),
        "extent_y": float(ys.max() - ys.min()),
        "slope_p50": _wpercentile(slopes, weights, 50),
        "slope_p90": _wpercentile(slopes, weights, 90),
        "slope_p99": _wpercentile(slopes, weights, 99),
        "slope_max": float(slopes.max()),
        "share_gt5": float(weights[slopes > 5].sum() / total),
        "share_gt10": float(weights[slopes > 10].sum() / total),
        "share_gt20": float(weights[slopes > 20].sum() / total),
        "share_gt30": float(weights[slopes > 30].sum() / total),
        "z_p5": _wpercentile(centre_z, weights, 5),
        "z_p95": _wpercentile(centre_z, weights, 95),
        "near_mode_level": float(near_mode),
        "step_p50": float(np.percentile(steps_a, 50)),
        "step_p90": float(np.percentile(steps_a, 90)),
        "step_p99": float(np.percentile(steps_a, 99)),
        "step_max": float(steps_a.max()),
    }


def main(argv: list[str]) -> int:
    maps_dir = Path(os.environ.get("EMPIRES_MAPS", ""))
    names = argv or sorted(p.stem for p in maps_dir.glob("*.nav") if p.stem.count(".") == 0)
    rows = {}
    for name in names:
        path = Path(name) if name.endswith(".nav") else maps_dir / f"{name}.nav"
        if path.is_file():
            rows[Path(name).stem] = measure(path)
    keys = ["areas", "walkable_km2", "extent_x", "extent_y", "slope_p50", "slope_p90", "slope_p99", "slope_max",
            "share_gt5", "share_gt10", "share_gt20", "share_gt30", "z_p5", "z_p95", "near_mode_level",
            "step_p50", "step_p90", "step_p99", "step_max",
            "open_cells_km2", "open_256", "open_512", "open_1024", "open_2048"]
    print(f"{'map':28s}" + "".join(f"{k:>11s}" for k in keys))
    for name, row in rows.items():
        print(f"{name:28s}" + "".join(f"{row[k]:11.2f}" if k != "areas" else f"{row[k]:11d}" for k in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
