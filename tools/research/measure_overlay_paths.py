#!/usr/bin/env python3
"""Ground slope under path/road/track overlays of official maps (D-119 measurement).

Usage: tools/research/measure_overlay_paths.py [--maps DIR] [--grep REGEX] emp_coast emp_mvalley emp_bush emp_dmz_b1 ...
Overlays (``sandtrack``, ``road_overlay``, ``pathway``, ``trail``, ``road01a`` ...) are the decals designers lay along
the routes vehicles and infantry use.  For every matching overlay this takes the displaced ground quads whose centre
lies within HALF_WIDTH of the overlay origin (xy) and reports area-weighted quad slopes, the overlay's own size, and the
share of the overlay's neighbourhood that is steeper than 10/20/30 degrees.  Overlays lying on brush faces (no
displacement quads within reach) are counted as "no displacement ground".  Read-only; never imported by the product.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import struct

import numpy as np

DEFAULT_GREP = r"track|road|pathway|trail"
EXCLUDE = re.compile(r"roadlines|hazard|crater|sign|stain")
HALF_WIDTH = 160.0


def lumps(data: bytes):
    return [struct.unpack_from("<iiii", data, 8 + 16 * i) for i in range(64)]


def ground_quads(data: bytes, L):
    verts = np.frombuffer(data, "<f4", L[3][1] // 4, L[3][0]).reshape(-1, 3)
    edges = np.frombuffer(data, "<u2", L[12][1] // 2, L[12][0]).reshape(-1, 2)
    surf = np.frombuffer(data, "<i4", L[13][1] // 4, L[13][0])
    dverts = np.frombuffer(data, "<f4", L[33][1] // 4, L[33][0]).reshape(-1, 5)
    centres, slopes, areas = [], [], []
    for k in range(L[26][1] // 176):
        b = L[26][0] + k * 176
        start = np.array(struct.unpack_from("<3f", data, b))
        vstart, _, power = struct.unpack_from("<iii", data, b + 12)
        face = struct.unpack_from("<H", data, b + 36)[0]
        first, num = struct.unpack_from("<ih", data, L[7][0] + face * 56 + 4)
        pts = np.array([verts[edges[abs(surf[first + j])][0 if surf[first + j] >= 0 else 1]] for j in range(num)], float)
        s0 = int(np.argmin(((pts - start) ** 2).sum(1)))
        c = [pts[(s0 + i) % 4] for i in range(4)]
        n = (1 << power) + 1
        t = np.linspace(0.0, 1.0, n)
        left = c[0][None, :] + (c[1] - c[0])[None, :] * t[:, None]
        right = c[3][None, :] + (c[2] - c[3])[None, :] * t[:, None]
        grid = left[:, None, :] + (right - left)[:, None, :] * t[None, :, None]
        dv = dverts[vstart : vstart + n * n].reshape(n, n, 5)
        grid = grid + dv[..., :3] * dv[..., 3:4]
        a, b2, c2, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
        normal = np.cross(c2 - a, d - b2)
        norm = np.linalg.norm(normal, axis=2)
        slopes.append(np.degrees(np.arccos(np.clip(np.abs(normal[..., 2]) / np.maximum(norm, 1e-9), 0, 1))).ravel())
        areas.append((0.5 * norm).ravel())
        centres.append(((a + b2 + c2 + d) / 4.0).reshape(-1, 3))
    return np.concatenate(centres), np.concatenate(slopes), np.concatenate(areas)


def overlays(data: bytes, L, pattern, exclude):
    ti, td, sd, st = L[6], L[2], L[43], L[44]

    def name(t: int) -> str:
        tdi = struct.unpack_from("<i", data, ti[0] + t * 72 + 68)[0]
        idx = struct.unpack_from("<i", data, td[0] + tdi * 32 + 12)[0]
        so = struct.unpack_from("<i", data, st[0] + idx * 4)[0]
        return data[sd[0] + so : sd[0] + so + 120].split(b"\0")[0].decode("latin1").lower()

    result = []
    for k in range(L[45][1] // 352):
        b = L[45][0] + k * 352
        material = name(struct.unpack_from("<h", data, b + 4)[0])
        if pattern.search(material) and not exclude.search(material):
            uv = np.array(struct.unpack_from("<12f", data, b + 280)).reshape(4, 3)
            origin = np.array(struct.unpack_from("<3f", data, b + 328))
            result.append((material, origin, float(np.ptp(uv[:, 0])), float(np.ptp(uv[:, 1]))))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--maps", default=os.environ.get("EMPIRES_MAPS", ""))
    parser.add_argument("--grep", default=DEFAULT_GREP)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    pattern = re.compile(args.grep)
    for name in args.names:
        data = (Path(args.maps) / f"{name}.bsp").read_bytes()
        L = lumps(data)
        found = overlays(data, L, pattern, EXCLUDE)
        if not found:
            print(f"\n== {name}: no matching overlays")
            continue
        centres, slopes, areas = ground_quads(data, L)
        print(f"\n== {name}: {len(found)} overlays")
        by_material: dict[str, list] = {}
        for material, origin, width, length in found:
            near = (np.hypot(centres[:, 0] - origin[0], centres[:, 1] - origin[1]) <= HALF_WIDTH) & (np.abs(centres[:, 2] - origin[2]) < 120.0)
            by_material.setdefault(material, []).append((near, width, length))
        for material, entries in by_material.items():
            qs = np.concatenate([slopes[n] for n, _, _ in entries])
            qa = np.concatenate([areas[n] for n, _, _ in entries])
            empty = sum(1 for n, _, _ in entries if not n.any())
            widths = np.array([min(w, l) for _, w, l in entries])
            lengths = np.array([max(w, l) for _, w, l in entries])
            if qa.sum() == 0:
                print(f"  {material:48s} n={len(entries)} no displacement ground under them")
                continue
            order = np.argsort(qs)
            cum = np.cumsum(qa[order])
            p = [float(qs[order][min(np.searchsorted(cum, x / 100 * cum[-1]), len(qs) - 1)]) for x in (50, 90, 99)]
            print(f"  {material:48s} n={len(entries)} (no disp: {empty})  slope p50/p90/p99 {p[0]:.1f}/{p[1]:.1f}/{p[2]:.1f}  "
                  f">10: {qa[qs > 10].sum() / qa.sum():.0%} >20: {qa[qs > 20].sum() / qa.sum():.0%} >30: {qa[qs > 30].sum() / qa.sum():.0%}  "
                  f"decal width/length median {np.median(widths):.0f}/{np.median(lengths):.0f} HU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
