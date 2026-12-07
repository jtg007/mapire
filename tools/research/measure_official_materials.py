#!/usr/bin/env python3
"""Ground materials of official Empires BSPs: which textures paint roads, tracks and paths (D-119 measurement).

Usage: tools/research/measure_official_materials.py [--maps DIR] [--grep REGEX] [--top N] emp_crossroads ...
Per map: face area by material (displacement faces use their flat base face, brush faces their polygon), and the
decals/overlays (``infodecal`` texture keys, overlay lump texinfo).  ``--grep`` filters material names
(default: road|track|path|dirt|mud|sand|street|asphalt|tire|trail|gravel|concrete).  Read-only; never imported by the product.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import struct

DEFAULT_GREP = r"road|track|path|dirt|mud|sand|street|asphalt|tire|trail|gravel|concrete|tarmac"


def lumps(data: bytes):
    return [struct.unpack_from("<iiii", data, 8 + 16 * i) for i in range(64)]


def read(data: bytes, table, index: int, size: int):
    off, length = table[index][0], table[index][1]
    return [struct.unpack_from("<" + "x" * 0, data, 0)] if False else (off, length // size)


def analyse(path: Path):
    data = path.read_bytes()
    L = lumps(data)
    verts = struct.unpack_from(f"<{L[3][1] // 4}f", data, L[3][0])
    edges = struct.unpack_from(f"<{L[12][1] // 2}H", data, L[12][0])
    surf = struct.unpack_from(f"<{L[13][1] // 4}i", data, L[13][0])
    n_faces = L[7][1] // 56
    n_texinfo = L[6][1] // 72
    n_texdata = L[2][1] // 32
    sdata, stab = L[43], L[44]

    def name(td: int) -> str:
        idx = struct.unpack_from("<i", data, L[2][0] + td * 32 + 12)[0]
        so = struct.unpack_from("<i", data, stab[0] + idx * 4)[0]
        return data[sdata[0] + so : sdata[0] + so + 128].split(b"\0")[0].decode("latin1").lower()

    tex_name = []
    for ti in range(n_texinfo):
        td = struct.unpack_from("<i", data, L[6][0] + ti * 72 + 68)[0]
        tex_name.append(name(td) if 0 <= td < n_texdata else "?")
    area = defaultdict(float)
    count = Counter()
    disp_area = defaultdict(float)
    for i in range(n_faces):
        b = L[7][0] + i * 56
        _, _, _, first, num, tinf, dinfo = struct.unpack_from("<HBBihhh", data, b)
        if tinf < 0 or num < 3:
            continue
        pts = []
        for k in range(num):
            se = surf[first + k]
            v = edges[2 * abs(se) + (0 if se >= 0 else 1)]
            pts.append(verts[3 * v : 3 * v + 3])
        ax = ay = az = 0.0
        for k in range(1, num - 1):
            u = [pts[k][j] - pts[0][j] for j in range(3)]
            w = [pts[k + 1][j] - pts[0][j] for j in range(3)]
            ax += u[1] * w[2] - u[2] * w[1]
            ay += u[2] * w[0] - u[0] * w[2]
            az += u[0] * w[1] - u[1] * w[0]
        size = 0.5 * (ax * ax + ay * ay + az * az) ** 0.5
        m = tex_name[tinf]
        area[m] += size
        count[m] += 1
        if dinfo >= 0:
            disp_area[m] += size
    # overlays
    overlays = Counter()
    if L[45][1]:
        for k in range(L[45][1] // 352):
            ti = struct.unpack_from("<h", data, L[45][0] + k * 352 + 4)[0]
            if 0 <= ti < len(tex_name):
                overlays[tex_name[ti]] += 1
    ent_text = data[L[0][0] : L[0][0] + L[0][1]].decode("latin1")
    decals = Counter(re.findall(r'"classname" "infodecal"[^}]*?"texture" "([^"]*)"', ent_text, re.S))
    decals.update(re.findall(r'"texture" "([^"]*)"[^}]*?"classname" "infodecal"', ent_text, re.S))
    return area, count, disp_area, overlays, decals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--maps", default=os.environ.get("EMPIRES_MAPS", ""))
    parser.add_argument("--grep", default=DEFAULT_GREP)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    pattern = re.compile(args.grep)
    total_area: dict[str, float] = defaultdict(float)
    for name in args.names:
        area, count, disp, overlays, decals = analyse(Path(args.maps) / f"{name}.bsp")
        total = sum(area.values())
        print(f"\n== {name}: {len(area)} materials, face area {total / 2.76e9:.3f} km2, displacement share {sum(disp.values()) / total:.0%}, overlays {sum(overlays.values())}, decals {sum(decals.values())}")
        for mat, a in sorted(area.items(), key=lambda kv: -kv[1])[: args.top]:
            print(f"   {a / total:6.1%}  {mat}{'  [disp %.0f%%]' % (100 * disp.get(mat, 0) / a) if disp.get(mat) else ''}")
        hits = [(m, a) for m, a in area.items() if pattern.search(m)]
        if hits:
            print("   matches:", ", ".join(f"{m} {a / total:.1%}" for m, a in sorted(hits, key=lambda kv: -kv[1])[:8]))
        if overlays:
            print("   overlay textures:", dict(overlays.most_common(6)))
        if decals:
            print("   decals:", dict(decals.most_common(6)))
        for m, a in area.items():
            total_area[m] += a
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
