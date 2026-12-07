#!/usr/bin/env python3
"""Count static props in official Empires BSPs (D-117 measurement; read-only, never imported by the product).

Usage: tools/research/measure_official_props.py [--maps DIR] [--top N] emp_crossroads emp_canyon ...
Reads the 'sprp' game lump (model dictionary + prop entries) and the entity lump (prop_dynamic/physics counts).
Prints per map: prop count, density per km^2 of playfield (bounding box of the displacement/world extents is not
available, so the count is per map only), solid-type split, and the most used models overall.
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import struct

SOLID_NAMES = {0: "none", 1: "bsp", 2: "bbox", 3: "obb", 4: "obb_yaw", 5: "custom", 6: "vphysics"}


def read_lumps(data: bytes):
    return [struct.unpack_from("<iiii", data, 8 + 16 * i) for i in range(64)]


def static_props(data: bytes):
    lumps = read_lumps(data)
    off, length, _, _ = lumps[35]
    count = struct.unpack_from("<i", data, off)[0]
    for i in range(count):
        gid, flags, version, fofs, flen = struct.unpack_from("<4sHHii", data, off + 4 + 16 * i)
        if gid[::-1] != b"sprp" and gid != b"sprp":
            continue
        p = fofs
        n_dict = struct.unpack_from("<i", data, p)[0]
        p += 4
        names = [data[p + 128 * k : p + 128 * (k + 1)].split(b"\0")[0].decode() for k in range(n_dict)]
        p += 128 * n_dict
        n_leaf = struct.unpack_from("<i", data, p)[0]
        p += 4 + 2 * n_leaf
        n_props = struct.unpack_from("<i", data, p)[0]
        p += 4
        end = fofs + flen
        size = (end - p) // n_props if n_props else 0
        props = []
        for k in range(n_props):
            q = p + size * k
            origin = struct.unpack_from("<3f", data, q)
            angles = struct.unpack_from("<3f", data, q + 12)
            ptype = struct.unpack_from("<H", data, q + 24)[0]
            solid = data[q + 30]
            props.append((names[ptype] if ptype < len(names) else "?", origin, angles, solid))
        return version, size, props
    return None, 0, []


def entity_models(data: bytes) -> Counter:
    off, length, _, _ = read_lumps(data)[0]
    text = data[off : off + length].decode("latin1")
    counts: Counter = Counter()
    for block in re.findall(r"\{(.*?)\}", text, re.S):
        cls = re.search(r'"classname" "([^"]*)"', block)
        if cls and cls.group(1).startswith("prop_"):
            counts[cls.group(1)] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--maps", default=os.environ.get("EMPIRES_MAPS", ""), help="directory with the .bsp files")
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("maps_names", nargs="+")
    args = parser.parse_args()
    overall: Counter = Counter()
    solid_by_model: dict[str, Counter] = {}
    for name in args.maps_names:
        data = (Path(args.maps) / f"{name}.bsp").read_bytes()
        version, size, props = static_props(data)
        solids = Counter(SOLID_NAMES.get(p[3], str(p[3])) for p in props)
        print(f"{name}: sprp v{version} entry={size}B props={len(props)} solid={dict(solids)} entities={dict(entity_models(data))}")
        for model, _, _, solid in props:
            overall[model] += 1
            solid_by_model.setdefault(model, Counter())[SOLID_NAMES.get(solid, str(solid))] += 1
    print(f"\nmost used models over {len(args.maps_names)} maps:")
    for model, n in overall.most_common(args.top):
        print(f"{n:6d}  {model}  {dict(solid_by_model[model])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
