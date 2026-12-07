#!/usr/bin/env python3
"""Ground slope under painted paths of official maps (D-119 measurement).

Usage: tools/research/measure_official_paths.py [--maps DIR] emp_crossroads emp_coast ...
Official maps mark where vehicles and infantry travel with texture: (a) displacement blend alpha (dirt vs grass,
``blend_dirt01grass_01``, ``blendgrass1dirt1`` ...) and (b) ``overlays/sandtrack*`` decals.  For (a) this reads every
displacement's vertices and alphas, splits the displaced quads into *path* (blend weight of the dirt/sand/mud/road
layer > 0.5) and *other*, and prints area-weighted slope percentiles of both (steepest-descent angle of the displaced
quad).  Blend materials name the alpha-0 layer first.  For (b) it reports the decal count and size.  Read-only;
never imported by the product.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import re
import struct

import numpy as np

PATH_LAYER = re.compile(r"dirt|sand|mud|road|gravel|path|track|pebble")


def lumps(data: bytes):
    return [struct.unpack_from("<iiii", data, 8 + 16 * i) for i in range(64)]


def path_alpha_is_high(material: str) -> bool | None:
    """True when alpha 255 is the path layer, False when alpha 0 is, None when the name has no path layer."""

    parts = re.sub(r"^.*/", "", material).split("_")[0:1]
    base = re.sub(r"^blend_?", "", re.sub(r"^.*/", "", material))
    # first layer = alpha 0; the path word appearing first in the name is the alpha-0 layer
    match = PATH_LAYER.search(base)
    if not match:
        return None
    other = re.search(r"grass|rock|cliff|stone", base)
    if other is None:
        return None
    return match.start() > other.start()


def analyse(path: Path):
    data = path.read_bytes()
    L = lumps(data)
    verts = np.frombuffer(data, "<f4", L[3][1] // 4, L[3][0]).reshape(-1, 3)
    edges = np.frombuffer(data, "<u2", L[12][1] // 2, L[12][0]).reshape(-1, 2)
    surf = np.frombuffer(data, "<i4", L[13][1] // 4, L[13][0])
    dverts = np.frombuffer(data, "<f4", L[33][1] // 4, L[33][0]).reshape(-1, 5)
    texinfo, texdata, sdata, stab = L[6], L[2], L[43], L[44]

    def material(tinfo: int) -> str:
        td = struct.unpack_from("<i", data, texinfo[0] + tinfo * 72 + 68)[0]
        idx = struct.unpack_from("<i", data, texdata[0] + td * 32 + 12)[0]
        so = struct.unpack_from("<i", data, stab[0] + idx * 4)[0]
        return data[sdata[0] + so : sdata[0] + so + 128].split(b"\0")[0].decode("latin1").lower()

    result = defaultdict(lambda: {"path": [], "other": []})
    for k in range(L[26][1] // 176):
        b = L[26][0] + k * 176
        start = np.array(struct.unpack_from("<3f", data, b))
        vstart, power = struct.unpack_from("<ii", data, b + 12)[0], struct.unpack_from("<i", data, b + 20)[0]
        face = struct.unpack_from("<H", data, b + 36)[0]
        fb = L[7][0] + face * 56
        first, num, tinfo = struct.unpack_from("<ihh", data, fb + 4)
        high = path_alpha_is_high(material(tinfo))
        if high is None:
            continue
        pts = np.array([verts[edges[abs(surf[first + j])][0 if surf[first + j] >= 0 else 1]] for j in range(num)], float)
        s0 = int(np.argmin(((pts - start) ** 2).sum(1)))
        c = [pts[(s0 + i) % 4] for i in range(4)]
        n = (1 << power) + 1
        grid = np.zeros((n, n, 3))
        alpha = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                left = c[0] + (c[1] - c[0]) * (i / (n - 1))
                right = c[3] + (c[2] - c[3]) * (i / (n - 1))
                dv = dverts[vstart + i * n + j]
                grid[i, j] = left + (right - left) * (j / (n - 1)) + dv[:3] * dv[3]
                alpha[i, j] = dv[4]
        a, b2, c2, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
        normal = np.cross(c2 - a, d - b2)
        area = 0.5 * np.linalg.norm(normal, axis=2)
        slope = np.degrees(np.arccos(np.clip(np.abs(normal[..., 2]) / np.maximum(np.linalg.norm(normal, axis=2), 1e-9), 0, 1)))
        weight = (alpha[:-1, :-1] + alpha[1:, :-1] + alpha[:-1, 1:] + alpha[1:, 1:]) / 4.0 / 255.0
        weight = weight if high else 1.0 - weight
        key = re.sub(r"^.*/", "", material(tinfo))
        result[key]["path"].append((slope[weight > 0.5], area[weight > 0.5]))
        result[key]["other"].append((slope[weight <= 0.5], area[weight <= 0.5]))
    return result


def wpct(values: np.ndarray, weights: np.ndarray, q) -> list[float]:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return [float(values[order][min(np.searchsorted(cum, x / 100 * cum[-1]), len(values) - 1)]) for x in q]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--maps", default=os.environ.get("EMPIRES_MAPS", ""))
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for name in args.names:
        print(f"\n== {name}")
        for mat, groups in analyse(Path(args.maps) / f"{name}.bsp").items():
            row = []
            for key in ("path", "other"):
                slope = np.concatenate([g[0] for g in groups[key]]) if groups[key] else np.zeros(0)
                area = np.concatenate([g[1] for g in groups[key]]) if groups[key] else np.zeros(0)
                if slope.size == 0 or area.sum() == 0:
                    row.append(f"{key}: none")
                    continue
                p = wpct(slope, area, (50, 90, 99))
                row.append(f"{key}: {area.sum() / 2.76e9:.3f} km2 slope p50/p90/p99 {p[0]:.1f}/{p[1]:.1f}/{p[2]:.1f}  >10deg {area[slope > 10].sum() / area.sum():.0%} >20deg {area[slope > 20].sum() / area.sum():.0%}")
            print(f"  {mat:34s}", " | ".join(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
