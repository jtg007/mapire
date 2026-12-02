#!/usr/bin/env python3
"""Convert a 360-degree equirectangular panorama into 12 Source skybox files + auto-atmosphere.

Usage:
    python3 tools/convert_skybox.py <panorama.hdr|jpg|png> --skyname <name> [--out-dir <dir>] [--deploy-game <empires_dir>]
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

from source.skybox_2d import SKYBOX_VTF_FORMATS, auto_face_size, convert_skybox_panorama, panorama_dimensions  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("panorama", type=Path, help="Input 360-degree equirectangular image (.hdr, .jpg, .png)")
    parser.add_argument("--skyname", required=True, help="Source skybox base name (^[a-zA-Z0-9_]+$)")
    parser.add_argument("--out-dir", type=Path, help="Output directory for the 12 VTF/VMT files")
    parser.add_argument(
        "--face-size",
        default="auto",
        help="Face size in px (1024, 2048) or 'auto' = panorama width / 4 (8k -> 2048, 4k -> 1024; default)",
    )
    parser.add_argument("--exposure-ev", type=float, default=0.0, help="Exposure shift in stops (default 0)")
    parser.add_argument(
        "--rotation", type=float, default=0.0, help="Rotate sky (and sun) counter-clockwise in degrees (default 0)"
    )
    parser.add_argument(
        "--format",
        choices=SKYBOX_VTF_FORMATS,
        default="bgr888",
        help="VTF pixel format: bgr888 (lossless 24-bit, default) or dxt1 (compressed)",
    )
    parser.add_argument(
        "--deploy-game",
        type=Path,
        help="Optional Empires client game dir (copies the 12 files into <game>/materials/skybox/)",
    )
    args = parser.parse_args(argv)

    out_dir = (args.out_dir or (args.panorama.parent / f"skybox_{args.skyname}")).resolve()
    if args.face_size == "auto":
        face_size = auto_face_size(panorama_dimensions(args.panorama)[0])
    else:
        face_size = int(args.face_size)
    result = convert_skybox_panorama(
        args.panorama,
        args.skyname,
        out_dir,
        face_size=face_size,
        vtf_format=args.format,
        exposure_ev=args.exposure_ev,
        rotation_degrees=args.rotation,
    )

    deployed: list[str] = []
    if args.deploy_game is not None:
        sky_dir = args.deploy_game.resolve() / "materials" / "skybox"
        sky_dir.mkdir(parents=True, exist_ok=True)
        for src in (*result.vtf_paths, *result.vmt_paths):
            dst = sky_dir / src.name
            shutil.copy2(src, dst)
            deployed.append(str(dst))

    summary = {
        "skyname": result.skyname,
        "output_dir": str(out_dir),
        "files_written": len(result.vtf_paths) + len(result.vmt_paths),
        "atmosphere": result.atmosphere.to_dict(),
        "deployed_files": deployed,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
