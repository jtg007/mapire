#!/usr/bin/env python3
"""Existence and bounding boxes of Source models inside the client VPKs (D-117 measurement, read-only).

Usage: tools/measure_model_bounds.py [--game <client>/Empires/empires] models/x/y.mdl ...
Prints hull (collision hull from the studio header) and view bounding box in HU, and whether a .phy exists.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source.material_catalog import read_vpk_directory  # noqa: E402
from src.steam_paths import find_empires_path as _find_empires_path  # noqa: E402


def _default_game_dir() -> Path:
    env = os.environ.get("EMPIRES_GAME_DIR")
    if env:
        return Path(env)
    found = _find_empires_path()
    if found:
        return Path(found) / "empires"
    return Path("empires")


DEFAULT_GAME = _default_game_dir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", type=Path, default=DEFAULT_GAME)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    directories = [read_vpk_directory(args.game / name) for name in ("models_dir.vpk", "models_legacy_dir.vpk")]
    for model in args.models:
        key = model.lower().replace("\\", "/")
        found = next((d for d in directories if key in d.entries), None)
        if found is None:
            loose = args.game / key
            print(f"MISSING  {model}" + ("  (loose file exists)" if loose.is_file() else ""))
            continue
        head = found.read(key)[:152]
        hull_min = struct.unpack_from("<3f", head, 104)
        hull_max = struct.unpack_from("<3f", head, 116)
        view_min = struct.unpack_from("<3f", head, 128)
        view_max = struct.unpack_from("<3f", head, 140)
        phy = any(key[:-4] + ".phy" in d.entries for d in directories)
        size = tuple(round(b - a) for a, b in zip(view_min, view_max))
        print(f"OK  {model}  view_size={size} view_min={tuple(round(v) for v in view_min)} view_max={tuple(round(v) for v in view_max)} "
              f"hull={tuple(round(v) for v in hull_min)}..{tuple(round(v) for v in hull_max)} phy={phy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
