#!/usr/bin/env python3
"""In-game screenshot of a bot run's SourceTV demo (AGENTS.md §19a, read-only evidence).

Wraps the bot project's capture_empires_demo.py (never modified). The demo must
exist in the run folder (see tools/quick_bot_test.sh with TG_DEMO=1). The target
is either an explicit server tick + bot name, or the first server.log line that
matches a regex and carries a `tick=` value inside the demo's coverage.

Output: <repo>/temp/screenshots/<run>-<tick>-v<view>/<name>.png (temp/ is gitignored).
Scratch files of the capture run are deleted afterwards; the demo is kept unless
--delete-demo is given.

Usage:
  tools/ingame_screenshot.py <run dir or name> --tick 13266 --bot RCBot
  tools/ingame_screenshot.py <run dir or name> --event 'navmesh-stuck.*point=12/34' --bot RCBot
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from source.game_paths import find_empires_game_dir  # noqa: E402

OUT_ROOT = REPO / "temp" / "screenshots"
CAPTURE_TOOL = Path(os.environ.get("EMPIRES_CAPTURE_TOOL", ""))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TICK = re.compile(r"(?<![A-Za-z_])tick=(\d+)")
NAME = re.compile(r'"([^"<]+)<\d+>')


def server_root() -> Path:
    value = os.environ.get("EMPIRES_TEST_SERVER")
    if not value:
        raise SystemExit("Set EMPIRES_TEST_SERVER to the isolated test server root")
    return Path(value)


def demo_coverage(demo: Path, capture_dir: Path) -> tuple[int, int]:
    """First and last absolute server tick the demo covers (same method as the capture tool)."""
    sys.path.insert(0, str(capture_dir))
    try:
        from source_tv_evidence import demo_records  # bot project, read-only use
    finally:
        sys.path.pop(0)
    _, records = demo_records(demo)
    ticks = [(int.from_bytes(b[:5], "little") >> 6) & 0xFFFFFFFF
             for c, _t, b in records if c == 2 and len(b) >= 5 and b[0] & 63 == 3]
    if not ticks:
        raise SystemExit(f"demo has no validated NET_Tick packets: {demo}")
    return min(ticks), max(ticks)


_DETECTED_GAME = find_empires_game_dir()
CLIENT_ROOT = Path(os.environ.get("EMPIRES_CLIENT") or (_DETECTED_GAME.parent if _DETECTED_GAME is not None else "Empires"))


def demo_map_name(demo: Path) -> str:
    """Map name from the Source demo header (magic, two ints, three 260-byte strings)."""
    header = demo.read_bytes()[:16 + 3 * 260]
    if not header.startswith(b"HL2DEMO\0"):
        raise SystemExit(f"not a Source demo: {demo}")
    return header[16 + 2 * 260:16 + 3 * 260].split(b"\0", 1)[0].decode("ascii", "replace")


def ensure_client_map(demo: Path) -> None:
    """The capture tool clones the installed client; a generated map exists only on the server.

    Copies the server BSP into the client's maps folder under the same (new)
    name. Never overwrites: an existing client file with different content
    stops the capture.
    """
    map_name = demo_map_name(demo)
    client_bsp = CLIENT_ROOT / "empires" / "maps" / f"{map_name}.bsp"
    server_bsp = server_root() / "empires" / "maps" / f"{map_name}.bsp"
    if client_bsp.is_file():
        if server_bsp.is_file() and client_bsp.read_bytes() != server_bsp.read_bytes():
            raise SystemExit(f"client map differs from the server map, refusing to overwrite: {client_bsp}")
        return
    if not server_bsp.is_file():
        raise SystemExit(f"map {map_name} found neither in the client nor on the server")
    shutil.copy2(server_bsp, client_bsp)
    print(f"copied {map_name}.bsp into the client maps folder: {client_bsp}", flush=True)


def find_event(log: Path, pattern: str, lo: int, hi: int) -> tuple[int, str | None, str]:
    regex = re.compile(pattern)
    skipped = 0
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        clean = ANSI.sub("", line)
        if not regex.search(clean):
            continue
        m = TICK.search(clean)
        if not m:
            continue
        tick = int(m.group(1))
        if not lo <= tick <= hi:
            skipped += 1
            continue
        name = NAME.search(clean)
        if skipped:
            print(f"skipped {skipped} matching line(s) with tick outside the demo", flush=True)
        return tick, (name.group(1) if name else None), clean.strip()
    raise SystemExit(f"no server.log line matches {pattern!r} with tick= inside demo range {lo}..{hi}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run dir (path, or name under <server>/dev-runs)")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--tick", type=int, help="absolute server tick measured in the demo")
    target.add_argument("--event", metavar="REGEX", help="first server.log line matching REGEX with tick=")
    p.add_argument("--bot", help="bot name for spec_player (required with --tick; with --event used if the line has none)")
    p.add_argument("--demo", type=Path, help="demo file (default: the single .dem in the run dir)")
    p.add_argument("--view-mode", type=int, choices=[4, 5], default=5, help="4 first person, 5 chase")
    p.add_argument("--bot-entity", type=int, help="explicit demo entity index (see capture tool)")
    p.add_argument("--timescale", type=float, default=1.0)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--fast-seek", action="store_true",
                   help="seek near the target first; needed for ticks deep in a demo (plain playback is ~real time)")
    p.add_argument("--label", default="", help="suffix for the output folder name")
    p.add_argument("--delete-demo", action="store_true", help="delete the demo from the run dir afterwards")
    p.add_argument("--keep-scratch", action="store_true", help="keep the capture logs and config files")
    args = p.parse_args()

    if not CAPTURE_TOOL.is_file():
        raise SystemExit(f"capture tool not found: {CAPTURE_TOOL}")
    run = Path(args.run)
    if not run.is_absolute() and not run.is_dir():
        run = server_root() / "dev-runs" / args.run
    if not run.is_dir():
        raise SystemExit(f"run dir not found: {run}")

    demo = args.demo
    if demo is None:
        dems = sorted(run.glob("*.dem"))
        if len(dems) != 1:
            raise SystemExit(f"expected exactly one .dem in {run}, found {len(dems)}; pass --demo")
        demo = dems[0]
    demo = demo.resolve()
    if not demo.is_file():
        raise SystemExit(f"demo not found: {demo}")

    if not os.environ.get("EMPIRES_CAPTURE_TOOL") or not CAPTURE_TOOL.is_file():
        raise SystemExit("Set EMPIRES_CAPTURE_TOOL to capture_empires_demo.py")
    lo, hi = demo_coverage(demo, CAPTURE_TOOL.parent)
    log = run / "server.log"
    if args.event:
        if not log.is_file():
            raise SystemExit(f"no server.log in {run}")
        tick, found_name, line = find_event(log, args.event, lo, hi)
        bot = args.bot or found_name
        print(f"event line: {line}", flush=True)
    else:
        tick, bot = args.tick, args.bot
    if not bot:
        raise SystemExit("no bot name: pass --bot (the matched line has no name)")
    if not lo <= tick <= hi:
        raise SystemExit(f"tick {tick} outside demo coverage {lo}..{hi}")

    name = f"{run.name}-{tick}-v{args.view_mode}" + (f"-{args.label}" if args.label else "")
    out_dir = OUT_ROOT / name
    if out_dir.exists():
        raise SystemExit(f"output exists, choose --label: {out_dir}")
    out_dir.mkdir(parents=True)
    scratch = out_dir / "scratch"  # the capture tool needs a path that does not exist yet

    ensure_client_map(demo)
    cmd = [sys.executable, str(CAPTURE_TOOL), "--demo", str(demo), "--output", str(scratch),
           "--server-tick", str(tick), "--bot-name", bot, "--view-mode", str(args.view_mode),
           "--timescale", str(args.timescale), "--timeout", str(args.timeout)]
    if args.bot_entity is not None:
        cmd += ["--bot-entity", str(args.bot_entity)]
    if args.fast_seek:
        cmd += ["--fast-seek"]
    print(f"capture: tick={tick} bot={bot!r} view={args.view_mode} demo={demo}", flush=True)
    result = subprocess.run(cmd, cwd=CAPTURE_TOOL.parent)
    capture_json = scratch / "capture.json"
    png = scratch / "bot-scene.png"
    info = json.loads(capture_json.read_text(encoding="utf-8")) if capture_json.is_file() else {}
    if result.returncode != 0 or not png.is_file():
        print(f"capture FAILED (exit {result.returncode}): {info.get('error', 'no error recorded')}", file=sys.stderr)
        print(f"scratch kept for diagnosis: {scratch}", file=sys.stderr)
        return 1

    final_png = out_dir / f"{name}.png"
    shutil.copy2(png, final_png)
    shutil.copy2(capture_json, out_dir / "capture.json")
    if not args.keep_scratch:
        shutil.rmtree(scratch)
    if args.delete_demo:
        demo.unlink()
    print(f"PNG: {final_png}")
    print(f"metadata: {out_dir / 'capture.json'}")
    print(f"demo: {'deleted' if args.delete_demo else 'kept at ' + str(demo)}")
    print(f"scratch: {'kept at ' + str(scratch) if args.keep_scratch else 'deleted'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
