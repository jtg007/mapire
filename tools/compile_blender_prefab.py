"""Thin CLI adapter invoking sibling ``mapire-asset-forge`` (``forge build``) for ``.blend -> .mprefab``.

Does NOT duplicate any Blender/SMD/QC/VTF compiler inside Mapire; delegates to
:mod:`source.mprefab_bundle` which discovers ``../mapire-asset-forge`` (or ``forge`` in ``PATH``)
and validates the resulting Schema v1 ``.mprefab`` bundle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from source.mprefab_bundle import (
    MprefabBundleError,
    find_asset_forge_root,
    load_mprefab_bundle,
    run_forge_build_subprocess,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compile_blender_prefab",
        description="Build or inspect a Blender .mprefab bundle via sibling mapire-asset-forge.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Compile a .blend file into a .mprefab bundle via forge build.")
    p_build.add_argument("input_blend", help="Source .blend file")
    p_build.add_argument("--id", required=True, dest="asset_id", help="Asset ID (strictly ^[a-z0-9_]+$)")
    p_build.add_argument("--out", required=True, dest="output_path", help="Output .mprefab file or folder")
    p_build.add_argument("--forge-root", default=None, help="Explicit path to mapire-asset-forge checkout")
    p_build.add_argument("--scale", default="metric", help="Scale preset: metric, grid64, hu, or float")
    p_build.add_argument("--kind", choices=("auto", "prop", "prefab"), default="auto")
    p_build.add_argument("--surfaceprop", default=None)
    p_build.add_argument("--compress-normals", choices=("dxt5", "dxt1"), default=None)
    p_build.add_argument("--blender", default=None)
    p_build.add_argument("--studiomdl", default=None)
    p_build.add_argument("--wine", default=None)
    p_build.add_argument("--no-preview", action="store_true")
    p_build.add_argument("--json", action="store_true", dest="as_json")

    p_insp = sub.add_parser("inspect", help="Validate and inspect an existing .mprefab bundle.")
    p_insp.add_argument("bundle", help="Path to .mprefab archive or unpacked directory")
    p_insp.add_argument("--json", action="store_true", dest="as_json")

    p_check = sub.add_parser("check", help="Check whether sibling mapire-asset-forge is available.")
    p_check.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        root = find_asset_forge_root()
        if args.as_json:
            print(json.dumps({"available": root is not None, "forge_root": str(root) if root else None}))
        else:
            print(f"mapire-asset-forge: {root}" if root is not None else "mapire-asset-forge: not found")
        return 0 if root is not None else 1

    if args.command == "inspect":
        try:
            loaded = load_mprefab_bundle(args.bundle)
        except MprefabBundleError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(loaded.definition.to_dict(), indent=2, ensure_ascii=False))
        else:
            d = loaded.definition
            sx, sy, sz = d.size_hu
            print(
                f"{d.asset_id} ({d.kind}) — {sx:.0f}x{sy:.0f}x{sz:.0f} HU, "
                f"{d.collision_solid_count} solid(s), {len(d.vis_blockers)} VIS blocker(s), "
                f"{len(d.zones)} zone(s), {len(d.pak_files)} pak file(s)"
            )
        return 0

    if args.command == "build":
        try:
            res = run_forge_build_subprocess(
                args.input_blend,
                asset_id=args.asset_id,
                output_path=args.output_path,
                forge_root=Path(args.forge_root) if args.forge_root else None,
                scale=args.scale,
                kind=args.kind,
                surfaceprop=args.surfaceprop,
                compress_normals=args.compress_normals,
                blender_bin=args.blender,
                studiomdl_exe=args.studiomdl,
                wine_bin=args.wine,
                no_preview=bool(args.no_preview),
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(
                json.dumps(
                    {
                        "success": res.success,
                        "output_path": str(res.output_path) if res.output_path else None,
                        "returncode": res.returncode,
                        "definition": res.bundle.definition.to_dict() if res.bundle else None,
                        "stdout": res.stdout,
                        "stderr": res.stderr,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            if res.stdout:
                print(res.stdout, end="")
            if not res.success and res.stderr:
                print(res.stderr, file=sys.stderr)
        return 0 if res.success else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
