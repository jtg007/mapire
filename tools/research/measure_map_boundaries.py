#!/usr/bin/env python3
"""Count boundary-relevant BSP evidence; counts do not locate the map edge."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import re
import struct


def measure(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    if data[:4] != b'VBSP':
        raise ValueError(f'{path}: not a Source BSP')
    ent_offset, ent_size, _, _ = struct.unpack_from('<iiii', data, 8)
    brush_offset, brush_size, _, _ = struct.unpack_from('<iiii', data, 8 + 18 * 16)
    if brush_size % 12 or ent_offset + ent_size > len(data) or brush_offset + brush_size > len(data):
        raise ValueError(f'{path}: malformed entity or brush lump')
    entities = data[ent_offset:ent_offset + ent_size].decode('latin1')
    classes = ('sky_camera', 'trigger_hurt', 'trigger_teleport', 'func_brush')
    counts = {name: len(re.findall(r'"classname"\s+"' + name + r'"', entities, re.I)) for name in classes}
    brushes: Counter[str] = Counter()
    for offset in range(brush_offset, brush_offset + brush_size, 12):
        _, _, contents = struct.unpack_from('<iii', data, offset)
        for name, flag in (('solid', 1), ('water', 0x20), ('playerclip', 0x10000), ('monsterclip', 0x20000)):
            if contents & flag:
                brushes[name] += 1
    return {'entities': counts, 'brush_contents': dict(brushes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps', type=Path, required=True)
    parser.add_argument('names', nargs='+')
    args = parser.parse_args()
    for name in args.names:
        print(name, measure(args.maps / f'{name}.bsp'))


if __name__ == '__main__':
    main()
