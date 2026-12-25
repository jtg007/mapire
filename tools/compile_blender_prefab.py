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

from source.glb_compile import (
    GlbCompileError,
    compile_glb_to_mprefab,
    inspect_glb_for_import,
)
from source.glb_read import GlbParseError
from source.mprefab_bundle import (
    MprefabBundleError,
    find_asset_forge_root,
    load_mprefab_bundle,
    run_forge_build_subprocess,
)
from core.collision_validation import GlbCollisionValidationError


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

    p_glb = sub.add_parser("build-glb", help="Compile a .glb file directly into a canonical .mprefab bundle (0 Blender required).")
    p_glb.add_argument("input_glb", help="Source glTF 2.0 binary .glb file")
    p_glb.add_argument("--id", default=None, dest="asset_id", help="Optional asset ID (auto-derived <= 18 chars if omitted)")
    p_glb.add_argument("--out", default=None, dest="output_path", help="Optional output .mprefab file path")
    p_glb.add_argument("--scale", default="source_52", help="Scale preset: source_52 (52.49), grid48, grid40, metric (39.37), hu, or float")
    p_glb.add_argument("--collision", default="auto", choices=("auto", "explicit_hulls", "auto_convex", "nonsolid", "clip_brushes"))
    p_glb.add_argument("--kind", choices=("auto", "prop", "prefab"), default="auto")
    p_glb.add_argument("--surfaceprop", default="concrete")
    p_glb.add_argument("--max-texture-px", type=int, default=1024)
    p_glb.add_argument("--game-dir", default=None)
    p_glb.add_argument("--studiomdl", default=None)
    p_glb.add_argument("--wine", default=None)
    p_glb.add_argument("--no-preview", action="store_true")
    p_glb.add_argument("--force", action="store_true")
    p_glb.add_argument("--json", action="store_true", dest="as_json")

    p_audit = sub.add_parser("audit-glb", help="Parse and run the 3-way collision validator on a .glb without compiling.")
    p_audit.add_argument("input_glb", help="Source glTF 2.0 binary .glb file")
    p_audit.add_argument("--id", default=None, dest="asset_id")
    p_audit.add_argument("--scale", default="source_52")
    p_audit.add_argument("--collision", default="auto", choices=("auto", "explicit_hulls", "auto_convex", "nonsolid", "clip_brushes"))
    p_audit.add_argument("--json", action="store_true", dest="as_json")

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

    if args.command == "audit-glb":
        try:
            rep = inspect_glb_for_import(
                args.input_glb,
                asset_id=args.asset_id,
                scale_preset=args.scale,
                collision_mode=args.collision,
            )
        except (GlbParseError, ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        else:
            sx, sy, sz = rep.size_hu
            status = "PASS" if rep.collision_ok else f"FAIL ({rep.collision_error_code}: {rep.collision_error_message})"
            print(
                f"{rep.suggested_asset_id} — {sx:.1f}x{sy:.1f}x{sz:.1f} HU, "
                f"{rep.triangle_count} tris, {len(rep.material_names)} mats, "
                f"explicit_hulls={len(rep.explicit_hull_names)}, collision={status}"
            )
        return 0 if rep.collision_ok else 2

    if args.command == "build-glb":
        try:
            res = compile_glb_to_mprefab(
                args.input_glb,
                asset_id=args.asset_id,
                output_path=args.output_path,
                scale_preset=args.scale,
                collision_mode=args.collision,
                kind=args.kind,
                surfaceprop=args.surfaceprop,
                max_texture_px=int(args.max_texture_px),
                no_preview=bool(args.no_preview),
                force_rebuild=bool(args.force),
                game_dir=args.game_dir,
                studiomdl_executable=args.studiomdl,
                wine_executable=args.wine,
            )
        except GlbCollisionValidationError as exc:
            if args.as_json:
                print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(f"COLLISION VALIDATION FAILED [{exc.code}]: {exc}", file=sys.stderr)
            return 2
        except (GlbParseError, GlbCompileError, MprefabBundleError, ValueError, OSError) as exc:
            if args.as_json:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False))
            else:
                print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "asset_id": res.asset_id,
                        "bundle_path": str(res.bundle_path),
                        "model_path": res.model_path,
                        "cache_hit": res.cache_hit,
                        "compile_duration_seconds": round(res.compile_duration_seconds, 4),
                        "collision": res.collision.to_summary_dict(),
                        "definition": res.bundle.definition.to_dict(),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(
                f"Compiled {res.asset_id} -> {res.bundle_path} "
                f"({res.collision.resolved_mode}, {res.collision.solid_count} solid(s), "
                f"cache_hit={res.cache_hit}, {res.compile_duration_seconds * 1000:.1f}ms)"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
