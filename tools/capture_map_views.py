#!/usr/bin/env python3
"""Take real in-game screenshots of compiled maps without touching the user's game or Steam session.

Linux only (``gamescope`` + ``wine``).  The Empires client is cloned into a temporary directory, runs on a
headless Gamescope display with its own Wine prefix, and hosts the map itself (``+map`` on a loopback listen
server), so neither a dedicated server nor a Steam login is needed.

All commands go through Source's ``-hijack`` switch, which hands a console command to the running client.  That
is independent of open VGUI panels, unlike simulated keys or clicks.

Example::

    python tools/capture_map_views.py --project map.project.json --output shots build/my_map.bsp
    python tools/capture_map_views.py --views views.json --output shots a.bsp b.bsp

``views.json`` maps each map name to ``[name, x, y, z, pitch, yaw]`` rows (Source angles, pitch > 0 looks down).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from source.game_paths import find_empires_game_dir  # noqa: E402

View = tuple[str, float, float, float, float, float]

_CLIENT_FOLDERS = ("bin", "empires", "hl2", "hl2mp", "sourcetest", "platform")
_SKIPPED = {"addons", "analysis", "logs", "screenshots", "download", "downloads", "custom", "console.log"}
_WINDOW = ("1280", "720")
EYE_HEIGHT_HU = 74.0


def default_views(project_path: Path) -> list[View]:
    """Overview, eye level on a main route, grass close-up, base yard and border view for one project."""

    from core import generate_terrain, load_project

    state = load_project(project_path)
    field = (state.terrain_result or generate_terrain(state)).heightfield
    z_offset = float(getattr(state, "export_z_offset_hu", 0.0))
    half_x, half_y = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    top = float(field.values.max()) + z_offset
    x, y = -0.62 * half_x, -0.64 * half_y
    views: list[View] = [("overview", x, y, top + 850.0, 12.0, math.degrees(math.atan2(0.86 * half_y, 0.80 * half_x)))]
    if state.routes:
        route = max(state.routes, key=lambda item: item.width_hu)
        first, second = route.points[0], route.points[1]
        x, y = 0.5 * (first.x + second.x), 0.5 * (first.y + second.y)
        ground = float(field.sample_world(x, y)) + z_offset
        yaw = math.degrees(math.atan2(second.y - first.y, second.x - first.x)) + 28.0
        views.append(("eye_level", x, y, ground + EYE_HEIGHT_HU, 3.0, yaw))
        views.append(("grass", x, y, ground + EYE_HEIGHT_HU - 14.0, 18.0, yaw))
    if state.be_base is not None:
        base = state.be_base
        outward = math.degrees(math.atan2(base.y, base.x))
        ground = float(field.sample_world(base.x, base.y)) + z_offset
        x = base.x - 900.0 * math.cos(math.radians(outward))
        y = base.y - 900.0 * math.sin(math.radians(outward))
        views.append(("base", x, y, float(field.sample_world(x, y)) + z_offset + EYE_HEIGHT_HU, 2.0, outward))
        views.append(("border", base.x, base.y, ground + 500.0, -4.0, outward - 30.0))
    return views


def clone_client(source: Path, destination: Path) -> None:
    """Copy the client without user content; the large VPK archives stay read-only references."""

    maps = source / "empires" / "maps"

    def ignore(directory: str, names: list[str]) -> list[str]:
        if Path(directory) == maps:
            return names
        return [name for name in names if name in _SKIPPED or ".bak" in name or name.endswith((".dem", ".log", ".dmp"))]

    def copy(origin: str, target: str) -> str:
        if origin.endswith(".vpk"):
            Path(target).symlink_to(Path(origin).resolve())
            return target
        return shutil.copy2(origin, target)

    destination.mkdir()
    for name in _CLIENT_FOLDERS:
        shutil.copytree(source / name, destination / name, ignore=ignore, copy_function=copy)
    shutil.copy2(source / "hl2.exe", destination / "hl2.exe")
    (destination / "steam_appid.txt").write_text("17740\n", encoding="utf-8")
    (destination / "empires" / "cfg" / "autoexec.cfg").unlink(missing_ok=True)


def _wine_env(scratch: Path) -> dict[str, str]:
    return dict(
        os.environ,
        WINEPREFIX=str(scratch / "prefix"),
        WINEDLLOVERRIDES="d3d9=b;mscoree,mshtml=",
        WINEDEBUG="-all",
        SteamAppId="17740",
        SteamGameId="17740",
    )


def _run_child(scratch: Path, first_map: str) -> None:
    """Runs inside Gamescope: publish the private display, then become the game client."""

    (scratch / "display.json").write_text(
        json.dumps({key: os.environ.get(key) for key in ("DISPLAY", "XAUTHORITY")}), encoding="utf-8"
    )
    client = scratch / "client"
    os.chdir(client)
    os.execvpe("wine", [
        "wine", str(client / "hl2.exe"), "-game", "empires", "-sw", "-w", _WINDOW[0], "-h", _WINDOW[1],
        "-console", "-novid", "-nojoy", "-insecure", "-nocrashdialog", "-condebug",
        "+sv_lan", "1", "+sv_cheats", "1", "+maxplayers", "1", "+exec", "capture_init", "+map", first_map,
    ], _wine_env(scratch))


def _kill_owned(scratch: Path) -> None:
    """Stop every process that still belongs to this run (Wine detaches from its process group)."""

    marker = os.fsencode(str(scratch))
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if marker in (entry / "environ").read_bytes() or marker in (entry / "cmdline").read_bytes():
                os.kill(int(entry.name), signal.SIGKILL)
        except OSError:
            continue


@contextmanager
def _compositor(scratch: Path, first_map: str, log_path: Path):
    command = [
        "gamescope", "--backend", "headless", "-W", _WINDOW[0], "-H", _WINDOW[1], "-w", _WINDOW[0], "-h", _WINDOW[1],
        "--xwayland-count", "1", "--", sys.executable, str(Path(__file__).resolve()), "--child", str(scratch), first_map,
    ]
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
        try:
            yield process
        finally:
            _kill_owned(scratch)
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)


def capture(client_source: Path, bsps: list[Path], views: dict[str, list[View]], output: Path, timeout: float) -> list[Path]:
    """Capture every view of every map and return the written JPEG files."""

    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with TemporaryDirectory(prefix="mapire_capture_") as directory:
        scratch = Path(directory)
        (scratch / "prefix").mkdir()
        client = scratch / "client"
        clone_client(client_source, client)
        for bsp in bsps:
            shutil.copy2(bsp, client / "empires" / "maps" / bsp.name)
        cfg, shots, log = (client / "empires" / name for name in ("cfg", "screenshots", "console.log"))
        shots.mkdir(exist_ok=True)
        for name in ("server.cfg", "listenserver.cfg"):
            (cfg / name).write_text("sv_lan 1\nsv_cheats 1\ntv_enable 0\n", encoding="utf-8")
        (cfg / "capture_init.cfg").write_text(
            "sv_lan 1\nsv_cheats 1\nmat_hdr_level 2\nr_lod 0\ncl_disablehtmlmotd 1\n", encoding="utf-8"
        )

        def console(since: int = 0) -> str:
            return log.read_text(encoding="utf-8", errors="replace")[since:] if log.is_file() else ""

        def wait_for(condition, label: str) -> None:
            deadline = time.monotonic() + timeout
            while not condition():
                if process.poll() is not None:
                    raise RuntimeError(f"{label}: gamescope exited with {process.returncode}")
                if time.monotonic() > deadline:
                    raise TimeoutError(label)
                time.sleep(0.25)

        def command(text: str, settle: float) -> None:
            (cfg / "capture_cmd.cfg").write_text(text, encoding="utf-8")
            subprocess.run(
                ["wine", str(client / "hl2.exe"), "-game", "empires", "-hijack", "+exec", "capture_cmd"],
                cwd=client, env=env, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
            time.sleep(settle)

        with _compositor(scratch, bsps[0].stem, output / "gamescope.log") as process:
            try:
                wait_for((scratch / "display.json").is_file, "private display")
                display = json.loads((scratch / "display.json").read_text(encoding="utf-8"))
                if not display["DISPLAY"] or display["DISPLAY"] == os.environ.get("DISPLAY"):
                    raise RuntimeError("expected a separate Gamescope display")
                env = _wine_env(scratch) | {key: value for key, value in display.items() if value}
                for index, bsp in enumerate(bsps):
                    start = len(console()) if index else 0
                    if index:
                        command(f"changelevel {bsp.stem}\n", 0.0)
                    wait_for(lambda: "Redownloading all lightmaps" in console(start), f"{bsp.stem} loaded")
                    time.sleep(5.0)
                    for _attempt in range(6):
                        command("jointeam 1\n", 1.5)
                        if 'joined team "Spectator"' in console(start):
                            break
                    else:
                        raise RuntimeError(f"{bsp.stem}: could not join the spectators")
                    # The first spectator mode is a fixed map camera; one ``spec_mode`` step enables free roaming.
                    command("hidepanel all\nhideconsole\nspec_mode\ncl_drawhud 0\nr_drawviewmodel 0\n", 2.0)
                    for name, x, y, z, pitch, yaw in views[bsp.stem]:
                        stem = f"{bsp.stem}_{name}"
                        command(f"hidepanel all\ncl_drawhud 0\nsetpos {x:.1f} {y:.1f} {z:.1f}\nsetang {pitch:.1f} {yaw:.1f} 0\n", 2.5)
                        command(f"jpeg {stem} 95\n", 1.5)
                        shot = shots / f"{stem}.jpg"
                        if not shot.is_file():
                            raise RuntimeError(f"{stem}: the client wrote no screenshot")
                        written.append(Path(shutil.copy2(shot, output / shot.name)))
                        print(written[-1], flush=True)
            finally:
                if log.is_file():
                    shutil.copy2(log, output / "client-console.log")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bsps", nargs="+", type=Path, help="compiled maps (with packed assets) in capture order")
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--project", type=Path, help="project .json of a single map; picks default cameras")
    source.add_argument("--views", type=Path, help="JSON file with explicit cameras per map name")
    parser.add_argument("--game", type=Path, help="client game directory (.../Empires/empires); default: auto-detected")
    parser.add_argument("--timeout", type=float, default=150.0, help="seconds for each readiness check")
    args = parser.parse_args()
    missing = [tool for tool in ("gamescope", "wine") if shutil.which(tool) is None]
    if missing:
        parser.error(f"required programs not found: {', '.join(missing)} (this tool is Linux only)")
    game = args.game or find_empires_game_dir()
    if game is None:
        parser.error("Empires was not found; pass --game")
    if args.project is not None:
        if len(args.bsps) != 1:
            parser.error("--project describes exactly one map; use --views for several")
        views = {args.bsps[0].stem: default_views(args.project)}
    else:
        views = json.loads(args.views.read_text(encoding="utf-8"))
    for bsp in args.bsps:
        if not bsp.is_file():
            parser.error(f"{bsp} does not exist")
        if not views.get(bsp.stem):
            parser.error(f"no cameras for {bsp.stem}")
    capture(Path(game).parent, args.bsps, views, args.output, args.timeout)
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        _run_child(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit(main())
