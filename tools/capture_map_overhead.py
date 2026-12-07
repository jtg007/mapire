#!/usr/bin/env python3
"""Capture matching starting views of deployed maps on an isolated Gamescope display, with no bots."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import pty
import re
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time


SERVER = Path(os.environ.get("EMPIRES_TEST_SERVER", ""))
CAPTURE_TOOL = Path(os.environ.get("EMPIRES_CAPTURE_TOOL", ""))
HOST = os.environ.get("EMPIRES_BIND_HOST", "127.0.0.1")
PORT = 49925


def read_log(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def close_team_panel(display: str) -> None:
    """Click the team panel's close button in the private 1280×720 window."""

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
        raise RuntimeError("Cannot open the private Gamescope display")
    try:
        xtest.XTestFakeMotionEvent(connection, -1, 965, 29, 0)
        x11.XFlush(connection)
        time.sleep(0.15)
        xtest.XTestFakeButtonEvent(connection, 1, 1, 0)
        x11.XFlush(connection)
        time.sleep(0.08)
        xtest.XTestFakeButtonEvent(connection, 1, 0, 0)
        x11.XFlush(connection)
    finally:
        x11.XCloseDisplay(connection)


@contextmanager
def run_process(command, **options):
    process = subprocess.Popen(command, start_new_session=True, **options)
    try:
        yield process
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


@contextmanager
def server_console(map_name: str, output: Path):
    command = [
        "./srcds_run", "-norestart", "-console", "-game", "empires", "-insecure",
        "-nomaster", "-nohltv", "-nojoy", "-ip", HOST, "-port", str(PORT),
        "+sv_lan", "1", "+tv_enable", "0", "+map", map_name,
    ]
    master, terminal = pty.openpty()
    with output.open("wb", buffering=0) as log:
        def drain():
            try:
                while data := os.read(master, 32768):
                    log.write(data)
            except OSError:
                return  # The PTY ends with EIO when the server closes its terminal.

        try:
            with run_process(command, cwd=SERVER, stdin=terminal, stdout=terminal, stderr=terminal,
                             env=dict(os.environ, SteamAppId="17740", SteamGameId="17740")) as server:
                os.close(terminal)
                terminal = None
                reader = Thread(target=drain, daemon=True)
                reader.start()
                try:
                    yield server, master
                finally:
                    if server.poll() is None:
                        os.write(master, b"quit\n")
                        try:
                            server.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            pass  # run_process terminates the owned server group.
            reader.join(timeout=2)
        finally:
            if terminal is not None:
                os.close(terminal)
            os.close(master)


def capture_maps(capture, names: list[str], output: Path, scratch: Path, timeout: float) -> None:
    client = scratch / "client"
    capture.clone_client(capture.DEFAULT_CLIENT, client, names[0])
    for name in names[1:]:
        shutil.copy2(capture.DEFAULT_CLIENT / "empires/maps" / f"{name}.bsp", client / "empires/maps")
    (client / "empires/cfg/visual.cfg").write_text(f'connect {HOST}:{PORT}\nbind F10 "quit"\n', encoding="utf-8")
    client_log = client / "empires/console.log"
    server_log = output / "server.log"
    command = [
        "gamescope", "--backend", "headless", "-W", "1280", "-H", "720", "-w", "1280", "-h", "720",
        "--xwayland-count", "1", "--", sys.executable, str(CAPTURE_TOOL), "--child", str(scratch),
    ]
    try:
        with server_console(names[0], server_log) as (server, terminal):
            capture.wait_for(lambda: "Server is hibernating" in read_log(server_log),
                             time.monotonic() + timeout, "isolated server ready", server)
            with (output / "gamescope.log").open("wb", buffering=0) as gamescope_log:
                with run_process(command, stdout=gamescope_log, stderr=gamescope_log) as compositor:
                    deadline = time.monotonic() + timeout
                    display_info = scratch / "display-env.json"
                    capture.wait_for(display_info.is_file, deadline, "private display", compositor)
                    display = json.loads(display_info.read_text(encoding="utf-8"))["DISPLAY"]
                    if not display or display == os.environ.get("DISPLAY"):
                        raise RuntimeError("Expected a separate Gamescope display")
                    capture.wait_for(lambda: "Connected to" in read_log(client_log),
                                     deadline, "client connection", compositor)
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
                            capture.wait_for(lambda: f"Map: {name}" in read_log(client_log).splitlines(),
                                             time.monotonic() + timeout, f"{name} loaded", compositor)
                            time.sleep(5)  # Allow the map, lightmaps and initial VGUI panel to render.
                            capture.key(display, window, "Return")  # Accept the welcome panel.
                            time.sleep(1)
                            close_team_panel(display)
                            time.sleep(2)
                            image = output / f"{name}-overhead.png"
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
                            pass  # The private client already closed.
    finally:
        if client_log.is_file():
            shutil.copy2(client_log, output / "client-console.log")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory for images and run logs")
    parser.add_argument("--timeout", type=float, default=90.0, help="maximum seconds for each readiness check")
    parser.add_argument("maps", nargs="+", help="unique deployed map names in capture order")
    args = parser.parse_args()
    if len(set(args.maps)) != len(args.maps) or any(not re.fullmatch("[a-z0-9_]+", name) for name in args.maps):
        parser.error("map names must be unique and contain only lower-case letters, digits or underscores")
    if not os.environ.get("EMPIRES_TEST_SERVER") or not SERVER.is_dir():
        parser.error("Set EMPIRES_TEST_SERVER to the isolated Empires test server root")
    if not os.environ.get("EMPIRES_CAPTURE_TOOL") or not CAPTURE_TOOL.is_file():
        parser.error("Set EMPIRES_CAPTURE_TOOL to capture_empires_demo.py")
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
        with TemporaryDirectory(prefix="tg_map_overhead_") as directory:
            capture_maps(capture, args.maps, args.output.resolve(), Path(directory), args.timeout)


if __name__ == "__main__":
    main()
