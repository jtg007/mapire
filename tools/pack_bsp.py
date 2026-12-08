#!/usr/bin/env python3
"""Embed custom assets (sky, minimap, loose materials/models) into an existing BSP (D-152).

Makes an already compiled map shareable: every file the BSP references that is not part of a
stock Empires install is copied into the BSP's pakfile lump.  The BSP is rewritten in place
(atomically); use ``--output`` to write a packed copy instead.  Prints one JSON summary; exit
code 0 only on success without missing files (``--allow-missing`` relaxes the latter).

Usage: tools/pack_bsp.py <map.bsp> [--game DIR] [--search DIR ...] [--map-name NAME] [--output OUT.bsp]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from source.compiler import PakRequest, pack_custom_assets  # noqa: E402
from source.game_paths import find_empires_game_dir  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bsp", type=Path)
    parser.add_argument("--game", type=Path, help="client game directory (.../Empires/empires); default: auto-detect")
    parser.add_argument("--search", type=Path, action="append", default=[],
                        help="extra folder in game layout (materials/, models/, resource/) searched first")
    parser.add_argument("--map-name", help="minimap name (materials/maps/<name>.vmt); default: BSP stem")
    parser.add_argument("--output", type=Path, help="write a packed copy here instead of rewriting the BSP")
    parser.add_argument("--allow-missing", action="store_true", help="exit 0 even if referenced files are missing")
    args = parser.parse_args(argv)

    game = args.game or find_empires_game_dir()
    if game is None:
        print(json.dumps({"success": False, "error": "Empires game directory not found; pass --game"}))
        return 2
    target = args.bsp.resolve()
    if args.output is not None:
        target = args.output.resolve()
        if target.exists():
            print(json.dumps({"success": False, "error": f"refusing to overwrite {target}"}))
            return 2
        shutil.copy2(args.bsp, target)
    result = pack_custom_assets(PakRequest(target, game.resolve(), tuple(args.search), args.map_name))
    print(json.dumps(result.to_dict(), indent=2))
    if not result.success:
        return 1
    return 0 if args.allow_missing or not result.missing else 3


if __name__ == "__main__":
    raise SystemExit(main())
