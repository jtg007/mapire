#!/usr/bin/env python3
"""Compare seeds of one layout by terrain measurements (D-129), before any compile or bot run.

Usage: tools/seed_sweep.py <project.json> --seeds 1-20 [--objectives a,b,...] [--json <out.json>]
                           [--write-project <out.project.json> --pick <seed>]

Prints one row per seed, the spread of every measurement over the seeds and the Pareto front over the
objectives (seeds no other seed beats on every objective). No combined score (AGENTS §5.7): choose from
the front. ``--write-project`` saves a copy of the project with the picked seed; the input is unchanged.
Read-only otherwise; the product never imports this tool.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import load_project, save_project  # noqa: E402
from core.analysis.seed_sweep import DEFAULT_OBJECTIVES, METRICS, METRIC_NAMES, parse_seed_list, sweep_seeds  # noqa: E402

SHORT = {
    "route_max_slope_degrees": "rtMax°",
    "route_mean_slope_degrees": "rtMean°",
    "min_corridor_width_hu": "corrW",
    "relief_std_hu": "reliefσ",
    "min_base_build_side_hu": "baseSq",
    "min_resource_build_side_hu": "resSq",
    "max_clear_sightline_hu": "sight",
    "route_visible_area_fraction": "seen%",
    "track_cross_slope_p95_degrees": "tilt95",
    "track_grade_max_degrees": "grade",
    "slope_band_fraction": "band%",
    "footprints_missing": "nofit",
}


def _format(name: str, value: float | None) -> str:
    if value is None:
        return "-"
    if name in ("route_visible_area_fraction", "slope_band_fraction"):
        return f"{value * 100.0:.1f}"
    if name.endswith("_degrees"):
        return f"{value:.1f}"
    return f"{value:.0f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", type=Path)
    parser.add_argument("--seeds", required=True, help='e.g. "1-20" or "3,7,100-110"')
    parser.add_argument("--objectives", default=",".join(DEFAULT_OBJECTIVES))
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--write-project", type=Path, default=None)
    parser.add_argument("--pick", type=int, default=None, help="seed for --write-project")
    args = parser.parse_args(argv)
    if (args.write_project is None) != (args.pick is None):
        parser.error("--write-project and --pick belong together")

    state = load_project(args.project)
    seeds = parse_seed_list(args.seeds)
    objectives = tuple(item.strip() for item in args.objectives.split(",") if item.strip())
    result = sweep_seeds(state, seeds, objectives=objectives)

    print("metrics: " + ", ".join(f"{SHORT[m.name]}={m.name} ({m.prefer or 'info'})" for m in METRICS))
    header = f"{'seed':>10} " + " ".join(f"{SHORT[name]:>8}" for name in METRIC_NAMES) + "  conn  bases↔  front"
    print(header)
    front = set(result.pareto_seeds)
    for item in result.measurements:
        row = " ".join(f"{_format(name, item.value(name)):>8}" for name in METRIC_NAMES)
        connected = "-" if item.terrain_connected is None else "yes" if item.terrain_connected else "NO"
        if item.unreachable_resources:
            connected += f" ({len(item.unreachable_resources)} res!)"
        sees = "-" if item.bases_see_each_other is None else "see" if item.bases_see_each_other else "hidden"
        print(f"{item.seed:>10} {row}  {connected:>4}  {sees:>6}  {'*' if item.seed in front else ''}")
    print("spread over seeds (max - min) / |mean|:")
    for spread in result.spreads:
        if spread.relative_spread is not None:
            print(f"  {spread.name}: {_format(spread.name, spread.minimum)} … {_format(spread.name, spread.maximum)} "
                  f"({spread.relative_spread * 100.0:.0f} %)")
    print(f"Pareto front over {', '.join(result.objectives)}: {', '.join(map(str, result.pareto_seeds)) or 'none'}")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"project": str(args.project), **asdict(result)}, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    if args.write_project is not None:
        if args.pick not in result.seeds:
            parser.error("--pick must be one of the swept seeds")
        if args.write_project.resolve() == args.project.resolve():
            parser.error("--write-project must not overwrite the input project")
        save_project(replace(state, seed=args.pick, terrain_result=None), args.write_project)
        print(f"wrote {args.write_project} (seed {args.pick})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
