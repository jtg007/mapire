#!/usr/bin/env python3
"""Sightline measurements for one project (D-128), before any compile.

Usage: tools/sightlines.py <project.json> [--seed N] [--rays 120] [--spacing 1024] [--eye 64] [--target 64]
                           [--json <out.json>] [--png <out.png>]

Prints whether the bases see each other, the longest clear sightlines and the mean map fraction seen from
the routes. ``--png`` draws the height field, the exposure grid (how many observers see a cell) and the
longest sightlines (needs Pillow). Eye/target heights are profile hypotheses (SDK 2013 default 64 HU).
Read-only; the product never imports this tool.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from core import generate_terrain, load_project  # noqa: E402
from core.analysis.sightlines import SightlineSettings, analyze_sightlines  # noqa: E402


def render_png(field, result, path: Path, scale: int = 3) -> None:
    from PIL import Image, ImageDraw

    heights = field.values
    low, high = float(heights.min()), float(heights.max())
    grey = ((heights - low) / max(high - low, 1e-9) * 160.0 + 40.0).astype(np.uint8)
    exposure = result.exposure.astype(np.float64)
    red = exposure / max(float(exposure.max()), 1.0)
    rgb = np.stack([grey, grey, grey], axis=-1).astype(np.float64)
    rgb[..., 0] = rgb[..., 0] * (1.0 - red) + 255.0 * red
    rgb[..., 1] = rgb[..., 1] * (1.0 - 0.5 * red)
    rgb[..., 2] = rgb[..., 2] * (1.0 - 0.5 * red)
    # Row 0 is -Y; flip so +Y points up like the editor.
    image = Image.fromarray(np.flipud(rgb).astype(np.uint8), "RGB")
    image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
    draw = ImageDraw.Draw(image)

    def pixel(x: float, y: float) -> tuple[float, float]:
        gx = (x + field.world_width_hu / 2.0) / field.world_width_hu * (field.grid_width - 1)
        gy = (y + field.world_height_hu / 2.0) / field.world_height_hu * (field.grid_height - 1)
        return gx * scale, (field.grid_height - 1 - gy) * scale

    for line in result.longest_sightlines:
        draw.line([pixel(line.x_hu, line.y_hu), pixel(line.end_x_hu, line.end_y_hu)], fill=(255, 230, 0), width=2)
    for observer in result.observers:
        px, py = pixel(observer.x_hu, observer.y_hu)
        radius = 5 if observer.kind == "base" else 3 if observer.kind == "resource" else 1
        draw.ellipse([px - radius, py - radius, px + radius, py + radius], outline=(0, 200, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", type=Path)
    parser.add_argument("--seed", type=int, default=None, help="measure with this seed instead of the project's")
    parser.add_argument("--rays", type=int, default=SightlineSettings.ray_count)
    parser.add_argument("--spacing", type=float, default=SightlineSettings.observer_spacing_hu, help="route observer spacing (HU)")
    parser.add_argument("--eye", type=float, default=SightlineSettings.eye_height_hu)
    parser.add_argument("--target", type=float, default=SightlineSettings.target_height_hu)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--png", type=Path, default=None)
    args = parser.parse_args(argv)

    state = load_project(args.project)
    if args.seed is not None:
        state = replace(state, seed=args.seed, terrain_result=None)
    terrain = generate_terrain(state)
    settings = SightlineSettings(
        eye_height_hu=args.eye, target_height_hu=args.target, ray_count=args.rays, observer_spacing_hu=args.spacing
    )
    result = analyze_sightlines(state, terrain, settings)

    print(f"seed {state.seed}: {len(result.observers)} observers, {settings.ray_count} rays each")
    print(f"bases see each other: {result.bases_see_each_other}")
    print(f"longest clear sightline: {result.max_clear_distance_hu:.0f} HU")
    if result.route_mean_visible_area_fraction is not None:
        print(f"mean map fraction seen from routes: {result.route_mean_visible_area_fraction * 100.0:.1f} %")
    for kind in ("base", "resource"):
        for observer in (item for item in result.observers if item.kind == kind):
            print(
                f"  {observer.observer_id}: sees {observer.visible_area_fraction * 100.0:.1f} % of the map, "
                f"longest {observer.longest.clear_distance_hu:.0f} HU at {observer.longest.direction_degrees:.0f}°"
            )
    print("longest sightlines (one per observer):")
    for line in result.longest_sightlines:
        print(
            f"  {line.clear_distance_hu:7.0f} HU  {line.observer_id}  ({line.x_hu:.0f}, {line.y_hu:.0f}) "
            f"→ ({line.end_x_hu:.0f}, {line.end_y_hu:.0f})"
        )
    if args.json is not None:
        payload = {
            "project": str(args.project),
            "seed": state.seed,
            "settings": asdict(settings),
            "bases_see_each_other": result.bases_see_each_other,
            "max_clear_distance_hu": result.max_clear_distance_hu,
            "route_mean_visible_area_fraction": result.route_mean_visible_area_fraction,
            "observers": [asdict(item) for item in result.observers],
            "longest_sightlines": [asdict(item) for item in result.longest_sightlines],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    if args.png is not None:
        render_png(terrain.heightfield, result, args.png)
        print(f"wrote {args.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
