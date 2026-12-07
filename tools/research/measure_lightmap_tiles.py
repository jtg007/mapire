#!/usr/bin/env python3
"""Baked lightmap brightness of the displacement tiles in a BSP (D-133 measurement, read-only).

Usage: tools/research/measure_lightmap_tiles.py <map.bsp> [--png <out.png>] [--hdr]

Reads faces, dispinfo, vertices/edges and the lighting lump (LDR 8, or HDR 53 with --hdr) of a Source 2013 BSP
(version 20).  A displacement's lightmap follows its own vertex grid from the start corner: luxel (s, t) lies at
start + s/(w-1) * (c3 - c0) + t/(h-1) * (c1 - c0) of the base face corners c0.. ordered from the start corner
(the other assignment draws every tile rotated; checked on tg_kink1: round prop shadows at the bush positions).
Luminance from ColorRGBExp32, style 0 only.
Prints, on a 32 HU raster: the mean absolute brightness step between neighbouring cells that lie on a tile edge
versus inside a tile, per axis, and the tiles whose mean brightness differs most from their neighbours.  A
tile-edge step much larger than the interior step means the lightmap itself draws the tile grid (rectangles).
Never imported by the product.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import sys

import numpy as np

LUMP_VERTEXES, LUMP_FACES, LUMP_LIGHTING, LUMP_EDGES, LUMP_SURFEDGES = 3, 7, 8, 12, 13
LUMP_LIGHTING_HDR, LUMP_FACES_HDR = 53, 58
LUMP_DISPINFO = 26
CELL_HU = 32.0


def _lump(data: bytes, index: int) -> bytes:
    offset, length = struct.unpack_from("<ii", data, 8 + 16 * index)
    return data[offset:offset + length]


def read_displacement_luxels(path: Path, hdr: bool = False):
    data = path.read_bytes()
    if data[:4] != b"VBSP":
        raise ValueError("not a VBSP file")
    vertexes = np.frombuffer(_lump(data, LUMP_VERTEXES), dtype="<f4").reshape(-1, 3)
    edges = np.frombuffer(_lump(data, LUMP_EDGES), dtype="<u2").reshape(-1, 2)
    surfedges = np.frombuffer(_lump(data, LUMP_SURFEDGES), dtype="<i4")
    faces = (_lump(data, LUMP_FACES_HDR) if hdr else b"") or _lump(data, LUMP_FACES)
    lighting = _lump(data, LUMP_LIGHTING_HDR if hdr else LUMP_LIGHTING)
    dispinfos = _lump(data, LUMP_DISPINFO)
    if not lighting:
        raise ValueError("no lighting lump (compiled without VRAD?)")
    out = []  # (face index, centre x, centre y, xs, ys, luminance)
    for index in range(len(faces) // 56):
        (plane, side, on_node, first_edge, num_edges, tex, disp, fog, s0, s1, s2, s3, light_ofs, area,
         min_s, min_t, size_s, size_t, orig, prims, first_prim, smoothing) = struct.unpack_from(
            "<HBBihhhhBBBBifiiiiiHHI", faces, 56 * index)
        if disp < 0 or light_ofs < 0 or s0 == 255:
            continue
        w, h = size_s + 1, size_t + 1
        raw = np.frombuffer(lighting, dtype=np.uint8, count=4 * w * h, offset=light_ofs).reshape(h, w, 4)
        exponent = raw[..., 3].astype(np.int8).astype(np.float64)
        rgb = raw[..., :3].astype(np.float64) * np.power(2.0, exponent)[..., None]
        luminance = rgb @ np.array([0.299, 0.587, 0.114])
        ids = [surfedges[first_edge + k] for k in range(num_edges)]
        corners = np.array([vertexes[edges[e][0]] if e >= 0 else vertexes[edges[-e][1]] for e in ids])
        # A displacement's lightmap follows its own vertex grid from the start corner (not the texinfo
        # lightmap vectors): luxel (s, t) = start + s/(w-1) * (c3 - c0) + t/(h-1) * (c1 - c0).
        start = np.array(struct.unpack_from("<3f", dispinfos, 176 * disp))
        first = int(np.argmin(np.linalg.norm(corners - start, axis=1)))
        c = np.roll(corners, -first, axis=0)[:, :2]
        a, b = c[3] - c[0], c[1] - c[0]
        ss, tt = np.meshgrid(np.arange(w) / max(w - 1, 1), np.arange(h) / max(h - 1, 1))
        world = c[0] + ss[..., None] * a + tt[..., None] * b
        out.append((index, float(corners[:, 0].mean()), float(corners[:, 1].mean()),
                    corners[:, :2].min(0), corners[:, :2].max(0), world[..., 0], world[..., 1], luminance))
    return out


def raster(tiles):
    xs = np.concatenate([t[5].ravel() for t in tiles])
    ys = np.concatenate([t[6].ravel() for t in tiles])
    lum = np.concatenate([t[7].ravel() for t in tiles])
    x0, y0 = xs.min(), ys.min()
    cols = int((xs.max() - x0) // CELL_HU) + 1
    rows = int((ys.max() - y0) // CELL_HU) + 1
    total = np.zeros((rows, cols))
    count = np.zeros((rows, cols))
    c = ((xs - x0) // CELL_HU).astype(int)
    r = ((ys - y0) // CELL_HU).astype(int)
    np.add.at(total, (r, c), lum)
    np.add.at(count, (r, c), 1)
    with np.errstate(invalid="ignore"):
        mean = total / count
    return mean, x0, y0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bsp", type=Path)
    parser.add_argument("--png", type=Path)
    parser.add_argument("--hdr", action="store_true")
    args = parser.parse_args(argv)
    tiles = read_displacement_luxels(args.bsp, args.hdr)
    if not tiles:
        print("no lit displacement faces")
        return 1
    mean, x0, y0 = raster(tiles)
    tile_w = float(np.median([t[4][0] - t[3][0] for t in tiles]))
    tile_h = float(np.median([t[4][1] - t[3][1] for t in tiles]))
    edges_x = sorted({round(float(t[3][0])) for t in tiles})
    edges_y = sorted({round(float(t[3][1])) for t in tiles})
    print(f"{args.bsp.name}: {len(tiles)} lit displacement faces, tile {tile_w:.0f} x {tile_h:.0f} HU, raster {CELL_HU:.0f} HU")
    centres_x = x0 + (np.arange(mean.shape[1]) + 0.5) * CELL_HU
    centres_y = y0 + (np.arange(mean.shape[0]) + 0.5) * CELL_HU
    step_x = np.abs(np.diff(mean, axis=1))  # between column j and j+1
    step_y = np.abs(np.diff(mean, axis=0))
    border_x = np.array([any(centres_x[j] < e <= centres_x[j + 1] for e in edges_x) for j in range(mean.shape[1] - 1)])
    border_y = np.array([any(centres_y[i] < e <= centres_y[i + 1] for e in edges_y) for i in range(mean.shape[0] - 1)])
    level = float(np.nanmedian(mean))
    for name, step, border, axis in (("x", step_x, border_x, 1), ("y", step_y, border_y, 0)):
        on = step[:, border] if axis == 1 else step[border, :]
        off = step[:, ~border] if axis == 1 else step[~border, :]
        print(f"  steps across {name}: tile edge mean {np.nanmean(on):.2f} p95 {np.nanpercentile(on, 95):.2f} | "
              f"inside mean {np.nanmean(off):.2f} p95 {np.nanpercentile(off, 95):.2f} | ratio "
              f"{np.nanmean(on) / max(np.nanmean(off), 1e-9):.2f} (median luminance {level:.1f})")
    means = {(round(float(t[3][0])), round(float(t[3][1]))): float(t[7].mean()) for t in tiles}
    worst = []
    for (x, y), value in means.items():
        neighbours = [means.get((round(x + dx), round(y + dy))) for dx, dy in
                      ((tile_w, 0), (-tile_w, 0), (0, tile_h), (0, -tile_h))]
        neighbours = [n for n in neighbours if n is not None]
        if neighbours:
            worst.append((abs(value - float(np.mean(neighbours))), x, y, value))
    worst.sort(reverse=True)
    print("  tiles differing most from their neighbours (|diff|, min corner, mean):")
    for diff, x, y, value in worst[:8]:
        print(f"    {diff:7.2f}  ({x}, {y})  {value:.1f}")
    if args.png:
        from PIL import Image

        finite = np.nan_to_num(mean, nan=0.0)
        top = float(np.nanpercentile(mean, 99)) or 1.0
        image = np.clip(finite / top * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(np.flipud(image)).save(args.png)
        print(f"  wrote {args.png} (north up, {CELL_HU:.0f} HU per pixel)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
