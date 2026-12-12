#!/usr/bin/env python3
"""Map-editor verdict from one bot run: what the bots show about the *map*, not about the bots (D-113).

Usage: tools/map_report.py <run dir> --project <project.json> [--nav <.nav> --bsp <.bsp>]

Reads ``<run>/summary.txt`` and ``<run>/server.log`` and maps every bot-built building and every failed
path goal onto the editor's modules (bases, resources, build plots, junctions).  Output is a short list
of PASS/WARN/FAIL lines plus the module table, so a run answers editor questions directly:
reachability, movement, where the commander built what, and which path failures point at the map.
Exit code 1 if any FAIL.  Read-only; the product never imports this tool.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import load_project  # noqa: E402
from source.navmesh import nearest_area, read_nav, reachable_from  # noqa: E402

CREATED = re.compile(
    r"commander-econ result=CREATED type=\d+ entity=\d+ class=(\w+) pos=\(([-\d.]+) ([-\d.]+) ([-\d.]+)\) "
    r"obb=\(([-\d.]+) ([-\d.]+)\)-\(([-\d.]+) ([-\d.]+)\)"
)
PLAN_FAIL = re.compile(r"navmesh-plan-failed path_result=(\S+) start=\(([-\d.]+) ([-\d.]+) ([-\d.]+)\) goal=\(([-\d.]+) ([-\d.]+) ([-\d.]+)\)")
ENTRY = re.compile(r"commander-entry result=(\w+)(?: reason=(\w+))?(?: userid=(\d+))?")
SUMMARY_TOTAL = re.compile(r"^TOTAL\s+(\d+)\s+(\d+)\s+(\d+)")
BELOW_MAP_Z = -100.0  # goals far below the play area: the bot picked a vehicle-entry z, not a map location


def modules(state) -> list[tuple[str, str, float, float, float]]:
    """(kind, id, x, y, pad radius) for every editor module."""

    pad = state.terrain_settings
    out = [("base", b.faction.value, b.x, b.y, pad.base_pad_radius_hu or 0.0) for b in state.bases]
    out += [("resource", r.resource_id, r.x, r.y, pad.resource_pad_radius_hu or 0.0) for r in state.resources]
    out += [("plot", p.plot_id, p.x, p.y, p.radius_hu) for p in state.build_plots]
    out += [("junction", j.junction_id, j.x, j.y, 0.0) for j in state.junctions]
    return out


def nearest(mods, x: float, y: float):
    best = min(mods, key=lambda m: math.hypot(m[2] - x, m[3] - y))
    return best, math.hypot(best[2] - x, best[3] - y)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--nav", type=Path)
    parser.add_argument("--bsp", type=Path)
    args = parser.parse_args(argv)

    state = load_project(args.project)
    mods = modules(state)
    log = (args.run / "server.log").read_text(encoding="utf-8", errors="replace")
    summary = (args.run / "summary.txt").read_text(encoding="utf-8", errors="replace")
    lines: list[tuple[str, str]] = []

    if args.nav and args.bsp:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("check_nav.py")), str(args.nav), "--bsp", str(args.bsp)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        unreachable = re.search(r"unreachable points: (\d+)", result.stdout)
        count = int(unreachable.group(1)) if unreachable else -1
        lines.append(("PASS" if count == 0 else "FAIL", f"reachability: {count} unreachable points (check_nav)"))

    stuck = re.search(r"Stuck share of lifetime: ([\d.]+) %", summary)
    share = float(stuck.group(1)) if stuck else math.nan
    lines.append(("PASS" if share < 5.0 else "FAIL", f"movement: STUCK share {share} % of bot lifetime"))
    crashes = "Crashes: none" in summary
    lines.append(("PASS" if crashes else "FAIL", "server: no crashes" if crashes else "server: CRASHES in summary"))

    # path failures: group goals on a 512 HU grid, attribute to the nearest module
    goals: Counter = Counter()
    below = 0
    connected = 0  # failures whose start and goal the offline nav connects (directed): planner problem, not map
    mesh = read_nav(args.nav) if args.nav else None
    reach_cache: dict[int, frozenset[int]] = {}
    for match in PLAN_FAIL.finditer(log):
        kind = match.group(1)
        sx, sy, sz, gx, gy, gz = (float(match.group(i)) for i in range(2, 8))
        if gz < BELOW_MAP_Z:
            below += 1
            continue
        if mesh is not None:
            start_area, goal_area = nearest_area(mesh, sx, sy, sz).area_id, nearest_area(mesh, gx, gy, gz).area_id
            if start_area not in reach_cache:
                reach_cache[start_area] = reachable_from(mesh, start_area)
            if goal_area in reach_cache[start_area]:
                connected += 1
                continue
        module, distance = nearest(mods, gx, gy)
        goals[(kind, module[0], module[1], round(distance / 256) * 256)] += 1
    total_fail = below + connected + sum(goals.values())
    lines.append((
        "WARN" if goals else "PASS",
        f"path failures: {total_fail} = {below} goals below the map (z < {BELOW_MAP_Z:.0f}, bot vehicle-entry) + "
        f"{connected} start->goal pairs the nav connects (planner, not map) + {sum(goals.values())} unconnected on the map",
    ))
    for (kind, mkind, mid, dist), n in goals.most_common(5):
        lines.append(("WARN", f"  {n:3d}x {kind} near {mkind} {mid} (~{dist} HU away): nav does not connect it -> map"))

    # commander entry per run
    entries = [(m.group(1), m.group(2) or "") for m in ENTRY.finditer(log)]
    lines.append(("PASS" if entries and all(e[0] == "COMPLETE" for e in entries) else "WARN",
                  "commander entry: " + (", ".join(f"{r}{'/' + why if why else ''}" for r, why in entries) or "none seen")))

    # buildings the commanders placed, mapped to modules
    built: dict[str, list[str]] = {}
    refineries: set[str] = set()
    plots_used: set[str] = set()
    for match in CREATED.finditer(log):
        cls = match.group(1).replace("emp_building_", "")
        x, y = float(match.group(2)), float(match.group(3))
        module, distance = nearest(mods, x, y)
        inside = distance <= max(module[4], 600.0)
        built.setdefault(cls, []).append(f"{module[0]}:{module[1]}{'' if inside else '+' + str(round(distance)) + 'HU'}")
        if cls.endswith("refinery") and module[0] == "resource" and inside:
            refineries.add(module[1])
        if module[0] == "plot" and inside:
            plots_used.add(module[1])
    for cls, where in sorted(built.items()):
        lines.append(("INFO", f"built {cls}: " + ", ".join(where)))
    lines.append(("INFO", f"refineries on resources: {len(refineries)}/{len(state.resources)}; "
                          f"plots used: {len(plots_used)}/{len(state.build_plots)}"))
    lines.append(("PASS" if any(c.endswith("vehiclefactory") for c in built) else "INFO",
                  "vehicle factory: " + ("built" if any(c.endswith("vehiclefactory") for c in built) else "not built in this run")))

    for tag, text in lines:
        print(f"{tag:5s} {text}")
    return 1 if any(tag == "FAIL" for tag, _ in lines) else 0


if __name__ == "__main__":
    raise SystemExit(main())
