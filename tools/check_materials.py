"""Check that terrain materials and their textures exist in a game directory.

Usage: python tools/check_materials.py <game_dir> [material ...]

Without material names the exporter's default Empires terrain material is
checked.  Exit code 0 when every material and texture exists, 1 otherwise.
Read-only: nothing in the game directory is modified.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.export import EMPIRES_TERRAIN_MATERIAL  # noqa: E402
from source.material_catalog import MaterialCatalog, MaterialCatalogError  # noqa: E402


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    try:
        catalog = MaterialCatalog(argv[0])
    except (MaterialCatalogError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    all_ok = True
    for material in argv[1:] or [EMPIRES_TERRAIN_MATERIAL]:
        check = catalog.check(material)
        status = "OK" if check.ok else ("MISSING" if not check.exists else "MISSING TEXTURES")
        print(f"{status:17} {check.material}  shader={check.shader}")
        for texture in check.missing_textures:
            print(f"                  missing texture: {texture}")
        all_ok = all_ok and check.ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
