#!/usr/bin/env python3
"""Capture multi-angle scenic in-game views of deployed maps on an isolated Gamescope display.

Uses ``sv_cheats 1``, free-roam spectator (``jointeam 1; spec_mode 6``), and bound
``setpos``/``setang`` camera configs so we can inspect water reflections, coastlines,
island causeways, 3D-skybox horizons, and props directly in Empires without bots.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import capture_map_overhead as _overhead
from capture_map_overhead import (
    CAPTURE_TOOL,
    HOST,
    SERVER,
    close_team_panel,
    read_log,
    run_process,
    server_console,
)

# Dedicated capture port distinct from dev_navgen/dev.sh (49925) so visual QA never collides with navmesh runs.
PORT = 49931
_overhead.PORT = PORT

# Default scenic camera presets (name, x, y, z, pitch, yaw) looking OVER the ocean, coastline, beaches & islands!
# Note: in Source angles, yaw -90 = South (out to sea on Coast!), yaw 0 = East, yaw 90 = North (inland).
DEFAULT_VIEWS: tuple[tuple[str, float, float, float, float, float], ...] = (
    ("ocean_horizon", -1800.0, -4200.0, 1150.0, 16.0, -72.0),
    ("beach_surf", 3600.0, -6800.0, 560.0, 10.0, -145.0),
    ("archipelago_aerial", -8200.0, -7600.0, 3600.0, 28.0, 34.0),
    ("inland_pan", 0.0, -6200.0, 1450.0, 14.0, 82.0),
)
_VIEW_KEYS = ("F5", "F6", "F7", "F8", "F9")


def _click_xy(display: str, x: int, y: int) -> None:
    """Click a specific coordinate in the private 1280×720 Gamescope window."""

    x11 = ctypes.CDLL("libX11.so.6")
    xtest = ctypes.CDLL("libXtst.so.6")
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XFlush.argtypes = [ctypes.c_void_p]
    xtest.XTestFakeMotionEvent.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong,
    ]
    xtest.XTestFakeButtonEvent.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong,
    ]
    connection = x11.XOpenDisplay(display.encode())
    if not connection:
        return
    try:
        xtest.XTestFakeMotionEvent(connection, -1, int(x), int(y), 0)
        x11.XFlush(connection)
        time.sleep(0.12)
        xtest.XTestFakeButtonEvent(connection, 1, 1, 0)
        x11.XFlush(connection)
        time.sleep(0.08)
        xtest.XTestFakeButtonEvent(connection, 1, 0, 0)
        x11.XFlush(connection)
    finally:
        x11.XCloseDisplay(connection)


def capture_views(
    capture,
    names: list[str],
    views: tuple[tuple[str, float, float, float, float, float], ...],
    output: Path,
    scratch: Path,
    timeout: float,
) -> None:
    client = scratch / "client"
    capture.clone_client(capture.DEFAULT_CLIENT, client, names[0])
    for name in names[1:]:
        shutil.copy2(capture.DEFAULT_CLIENT / "empires/maps" / f"{name}.bsp", client / "empires/maps")
    cfg_dir = client / "empires/cfg"
    binds = [f"connect {HOST}:{PORT}", 'bind F10 "quit"', 'bind F4 "exec spec_init"']
    (cfg_dir / "spec_init.cfg").write_text("cl_disablehtmlmotd 1\njointeam 1\nspec_mode 6\ncl_drawhud 0\n")
    for idx, (vname, x, y, z, pitch, yaw) in enumerate(views):
        key_name = _VIEW_KEYS[idx]
        binds.append(f'bind {key_name} "exec view_{idx}"')
        (cfg_dir / f"view_{idx}.cfg").write_text(
            f"spec_mode 6\ncl_drawhud 0\nsetpos {x:.1f} {y:.1f} {z:.1f}\nsetang {pitch:.1f} {yaw:.1f} 0\n"
        )
    (cfg_dir / "visual.cfg").write_text("\n".join(binds) + "\n")
    client_log = client / "empires/console.log"
    server_log = output / "server.log"
    command = [
        "gamescope", "--backend", "headless", "-W", "1280", "-H", "720", "-w", "1280", "-h", "720",
        "--xwayland-count", "1", "--", sys.executable, str(CAPTURE_TOOL), "--child", str(scratch),
    ]
    try:
        with server_console(names[0], server_log) as (server, terminal):
            capture.wait_for(
                lambda: "Server is hibernating" in read_log(server_log),
                time.monotonic() + timeout, "isolated server ready", server,
            )
            os.write(terminal, b"sv_cheats 1\n")
            with (output / "gamescope.log").open("wb", buffering=0) as gamescope_log:
                with run_process(command, stdout=gamescope_log, stderr=gamescope_log) as compositor:
                    deadline = time.monotonic() + timeout
                    display_info = scratch / "display-env.json"
                    capture.wait_for(display_info.is_file, deadline, "private display", compositor)
                    display = json.loads(display_info.read_text())["DISPLAY"]
                    if not display or display == os.environ.get("DISPLAY"):
                        raise RuntimeError("Expected a separate Gamescope display")
                    capture.wait_for(
                        lambda: "Connected to" in read_log(client_log),
                        deadline, "client connection", compositor,
                    )
                    active = subprocess.check_output(["xprop", "-display", display, "-root", "_NET_ACTIVE_WINDOW"], text=True)
                    window = int(active.split("#")[-1].strip(), 16)
                    properties = subprocess.check_output(
                        ["xprop", "-display", display, "-id", hex(window), "WM_NAME", "_NET_WM_PID"], text=True,
                    )
                    match = re.search(r"_NET_WM_PID.*= (\d+)", properties)
                    if "Empires" not in properties or match is None:
                        raise RuntimeError("Expected an Empires window on the private display")
                    client_pid = int(match[1])
                    cmdline = Path(f"/proc/{client_pid}/cmdline")
                    expected_client = os.fsencode(client / "hl2.exe")
                    if expected_client not in cmdline.read_bytes():
                        raise RuntimeError("Active window does not belong to the private Empires client")
                    try:
                        for index, name in enumerate(names):
                            if index:
                                os.write(terminal, f"changelevel {name}\n".encode())
                            capture.wait_for(
                                lambda: f"Map: {name}" in read_log(client_log).splitlines(),
                                time.monotonic() + timeout, f"{name} loaded", compositor,
                            )
                            os.write(terminal, b"sv_cheats 1\n")
                            time.sleep(6)
                            _click_xy(display, 1055, 620)  # MOTD OK button if visible
                            time.sleep(0.5)
                            capture.key(display, window, "Return")
                            time.sleep(0.8)
                            _click_xy(display, 1055, 620)
                            time.sleep(0.5)
                            close_team_panel(display)
                            time.sleep(1.0)
                            capture.key(display, window, "F4")
                            time.sleep(1.2)
                            capture.key(display, window, "F4")
                            time.sleep(0.8)
                            for v_idx, (vname, *_coords) in enumerate(views):
                                capture.key(display, window, _VIEW_KEYS[v_idx])
                                time.sleep(1.5)
                                image = output / f"{name}-{vname}.png"
                                subprocess.run([
                                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                                    "-f", "x11grab", "-window_id", hex(window), "-i", display + ".0",
                                    "-frames:v", "1", "-threads", "1", str(image),
                                ], check=True, timeout=15)
                                print(image, flush=True)
                    finally:
                        try:
                            if expected_client in cmdline.read_bytes():
                                os.kill(client_pid, signal.SIGTERM)
                        except FileNotFoundError:
                            pass
    finally:
        if client_log.is_file():
            shutil.copy2(client_log, output / "client-console.log")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("maps", nargs="+")
    args = parser.parse_args()
    if len(set(args.maps)) != len(args.maps) or any(not re.fullmatch("[a-z0-9_]+", name) for name in args.maps):
        parser.error("map names must be unique and contain only lower-case letters, digits or underscores")
    spec = importlib.util.spec_from_file_location("_empires_capture", CAPTURE_TOOL)
    capture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(capture)
    for name in args.maps:
        for game_path in (SERVER / "empires", capture.DEFAULT_CLIENT / "empires"):
            if not (game_path / "maps" / f"{name}.bsp").is_file():
                parser.error(f"{game_path}/maps/{name}.bsp is missing")
    sys.path.insert(0, str(capture.HARNESS))
    from runtime_ownership import acquire_runtime_ownership

    with acquire_runtime_ownership():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind((HOST, PORT))
        args.output.mkdir(parents=True, exist_ok=False)
        with TemporaryDirectory(prefix="tg_map_views_") as directory:
            capture_views(capture, args.maps, DEFAULT_VIEWS, args.output.resolve(), Path(directory), args.timeout)


if __name__ == "__main__":
    main()
