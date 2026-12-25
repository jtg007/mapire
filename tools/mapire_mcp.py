#!/usr/bin/env python3
"""Native Dual-Mode Model Context Protocol (MCP) server for Mapire 3.0 Studio.

Automatically routes requests to a live authenticated Mapire Studio GUI instance over
local ``127.0.0.1`` TCP when available (``live_gui``) and falls back seamlessly to the
persistent warm in-RAM ``WarmMapireSession`` + OpenGL 3.3 FBO (``headless_warm``) over
standard JSON-RPC 2.0 ``stdio`` (zero external MCP SDKs, zero Docker).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any, BinaryIO, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.live_bridge_protocol import BridgeTimeoutClass, classify_bridge_timeout  # noqa: E402
from tools.mcp_prompts import (  # noqa: E402
    PROMPT_DEFINITIONS,
    PROMPT_NAMES,
    SERVER_INSTRUCTIONS,
    get_prompt,
)
from tools.mcp_router import MapireMcpRouter, _TOOL_TO_BRIDGE_METHOD  # noqa: E402
from tools.mcp_schemas import (  # noqa: E402
    ALL_TOOL_NAMES,
    RESOURCE_DEFINITIONS,
    RESOURCE_TEMPLATES,
    TOOL_DEFINITIONS,
)
from tools.mcp_visual_renderer import WarmVisualRenderer  # noqa: E402
from tools.mcp_warm_session import WarmMapireSession  # noqa: E402

SERVER_NAME, SERVER_VERSION, DEFAULT_PROTOCOL_VERSION = "mapire-mcp", "3.0.0", "2024-11-05"
PAYLOAD_MODE_ENV_VAR = "MAPIRE_MCP_PAYLOAD_MODE"
PROGRESS_INTERVAL_ENV_VAR = "MAPIRE_MCP_PROGRESS_INTERVAL_S"
DEFAULT_PROGRESS_INTERVAL_S = 2.0
VALID_PAYLOAD_MODES: frozenset[str] = frozenset({"dual", "text_only", "compact_text"})


def _normalize_payload_mode(raw: object, *, default: str = "dual") -> str:
    val = str(raw or "").strip().lower()
    return val if val in VALID_PAYLOAD_MODES else default


def _parse_progress_interval(raw: object, *, default: float = DEFAULT_PROGRESS_INTERVAL_S) -> float:
    try:
        val = float(raw)  # type: ignore[arg-type]
        return max(0.01, min(30.0, val)) if val > 0.0 else default
    except (TypeError, ValueError):
        return default


def _extract_progress_token(params: Mapping[str, Any]) -> str | int | None:
    meta = params.get("_meta")
    if not isinstance(meta, Mapping):
        return None
    tok = meta.get("progressToken")
    if isinstance(tok, bool) or tok is None:
        return None
    if isinstance(tok, int):
        return tok
    if isinstance(tok, str) and tok.strip():
        return tok
    return None


def _is_heavy_tool_call(name: str, args: Mapping[str, Any]) -> bool:
    bridge_method = _TOOL_TO_BRIDGE_METHOD.get(name, name)
    return classify_bridge_timeout(bridge_method, args) is BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE


class _ProgressHeartbeat:
    """Thread-safe periodic MCP ``notifications/progress`` emitter for heavy tool calls."""

    def __init__(
        self,
        emit_fn: Callable[[dict[str, Any]], None] | None,
        *,
        progress_token: str | int | None,
        tool_name: str,
        interval_s: float = DEFAULT_PROGRESS_INTERVAL_S,
    ) -> None:
        self._emit_fn = emit_fn
        self._token = progress_token
        self._tool_name = tool_name
        self._interval_s = max(0.01, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._step = 0
        self._started_at = 0.0

    def _emit(self, *, progress: int, message: str, total: int | None = None) -> None:
        if self._emit_fn is None or self._token is None:
            return
        params: dict[str, Any] = {
            "progressToken": self._token,
            "progress": int(progress),
            "message": message,
        }
        if total is not None:
            params["total"] = int(total)
        try:
            self._emit_fn({"jsonrpc": "2.0", "method": "notifications/progress", "params": params})
        except Exception:
            pass

    def _run_loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._step += 1
            elapsed = time.monotonic() - self._started_at
            self._emit(progress=self._step, message=f"{self._tool_name}: running ({elapsed:.1f}s)...")

    def __enter__(self) -> "_ProgressHeartbeat":
        if self._emit_fn is None or self._token is None:
            return self
        self._started_at = time.monotonic()
        self._step = 0
        self._emit(progress=0, message=f"{self._tool_name}: started")
        self._thread = threading.Thread(target=self._run_loop, name="mapire-mcp-progress", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._emit_fn is None or self._token is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._step += 1
        elapsed = time.monotonic() - self._started_at
        status = "failed" if exc_type is not None else "completed"
        self._emit(progress=self._step, total=self._step, message=f"{self._tool_name}: {status} ({elapsed:.1f}s)")


def _compact_tool_text_summary(name: str, data: Mapping[str, Any]) -> str:
    summary: dict[str, Any] = {"ok": bool(data.get("ok", True)), "tool": name, "structured": True}
    for key in ("execution_mode", "workflow", "mode", "action", "scene_revision", "view_count", "output_png"):
        if key in data and data[key] is not None:
            summary[key] = data[key]
    return json.dumps(summary, separators=(",", ":"), ensure_ascii=False)


class MapireMcpServer:
    """Standard JSON-RPC 2.0 MCP server backed by :class:`MapireMcpRouter` (Dual-Mode Live/Headless)."""

    def __init__(
        self,
        session: WarmMapireSession | None = None,
        *,
        router: MapireMcpRouter | None = None,
        sessions_dir: Path | str | None = None,
        default_execution_mode: str | None = None,
        payload_mode: str | None = None,
        notification_sink: Callable[[dict[str, Any]], None] | None = None,
        progress_interval_s: float | None = None,
    ) -> None:
        if router is not None:
            self._router = router
        else:
            self._router = MapireMcpRouter(
                session=session,
                sessions_dir=sessions_dir,
                default_execution_mode=default_execution_mode,
            )
        env_payload = os.environ.get(PAYLOAD_MODE_ENV_VAR, "dual")
        self._payload_mode: str = _normalize_payload_mode(payload_mode if payload_mode is not None else env_payload)
        self._notification_sink = notification_sink
        env_prog = os.environ.get(PROGRESS_INTERVAL_ENV_VAR, "")
        self._progress_interval_s: float = _parse_progress_interval(
            progress_interval_s if progress_interval_s is not None else env_prog
        )

    @property
    def payload_mode(self) -> str:
        return self._payload_mode

    @property
    def router(self) -> MapireMcpRouter:
        return self._router

    @property
    def session(self) -> WarmMapireSession:
        return self._router.session

    def dispose(self) -> None:
        self._router.dispose()

    def handle_message(
        self,
        msg: dict[str, Any],
        *,
        notify: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any] | None:
        rid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if not isinstance(method, str):
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32600, "message": "Invalid Request: missing string 'method'"},
            }
        if method.startswith("notifications/"):
            return None
        if method == "initialize":
            proto = params.get("protocolVersion")
            caps = params.get("capabilities")
            if isinstance(caps, Mapping):
                exp = caps.get("experimental")
                if isinstance(exp, Mapping):
                    mapire_cap = exp.get("mapire")
                    if isinstance(mapire_cap, Mapping) and mapire_cap.get("payloadMode") is not None:
                        self._payload_mode = _normalize_payload_mode(
                            mapire_cap.get("payloadMode"), default=self._payload_mode
                        )
            res = {
                "protocolVersion": proto if isinstance(proto, str) and proto else DEFAULT_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": SERVER_INSTRUCTIONS,
            }
            return {"jsonrpc": "2.0", "id": rid, "result": res}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": list(TOOL_DEFINITIONS)}}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"resources": list(RESOURCE_DEFINITIONS)}}
        if method == "resources/templates/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"resourceTemplates": list(RESOURCE_TEMPLATES)}}
        if method == "resources/read":
            return self._read_resource(rid, params)
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"prompts": list(PROMPT_DEFINITIONS)}}
        if method == "prompts/get":
            return self._get_prompt(rid, params)
        if method == "tools/call":
            return self._call_tool(rid, params, notify=notify or self._notification_sink)
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def _get_prompt(self, rid: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        raw_args = params.get("arguments")
        if not isinstance(name, str) or not name.strip():
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32602, "message": "Invalid params: expected non-empty string 'name'"},
            }
        if raw_args is not None and not isinstance(raw_args, Mapping):
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object when provided"},
            }
        try:
            prompt_res = get_prompt(name, raw_args)
            return {"jsonrpc": "2.0", "id": rid, "result": prompt_res}
        except (KeyError, ValueError) as exc:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": str(exc)}}

    def _read_resource(self, rid: Any, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32602, "message": "Invalid params: expected non-empty string 'uri'"},
            }
        try:
            data = self._router.read_resource(
                uri,
                execution_mode=params.get("execution_mode"),
                document_path=params.get("document_path"),
            )
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(data, separators=(",", ":"), ensure_ascii=False),
                        }
                    ]
                },
            }
        except ValueError as exc:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": str(exc)}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": str(exc)}}

    def _format_tool_result(
        self,
        name: str,
        data: dict[str, Any],
        *,
        is_err: bool,
        inline_images: Any = None,
    ) -> dict[str, Any]:
        serialized = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        if self._payload_mode == "compact_text" and not is_err and len(serialized) > 512:
            text_payload = _compact_tool_text_summary(name, data)
        else:
            text_payload = serialized
        content_blocks: list[dict[str, Any]] = [{"type": "text", "text": text_payload}]
        if isinstance(inline_images, list):
            for img_item in inline_images:
                if isinstance(img_item, dict) and img_item.get("data_b64") and img_item.get("mime_type"):
                    content_blocks.append(
                        {
                            "type": "image",
                            "data": str(img_item["data_b64"]),
                            "mimeType": str(img_item["mime_type"]),
                        }
                    )
        res_obj: dict[str, Any] = {"content": content_blocks, "isError": is_err}
        if self._payload_mode != "text_only":
            res_obj["structuredContent"] = data
        return res_obj

    def _call_tool(
        self,
        rid: Any,
        params: dict[str, Any],
        *,
        notify: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        name, args = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32602, "message": "Invalid params: expected string 'name' and object 'arguments'"},
            }
        if name not in ALL_TOOL_NAMES:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"Unknown tool: {name}"}}
        prog_token = _extract_progress_token(params)
        use_progress = prog_token is not None and notify is not None and _is_heavy_tool_call(name, args)
        try:
            with _ProgressHeartbeat(
                notify if use_progress else None,
                progress_token=prog_token if use_progress else None,
                tool_name=name,
                interval_s=self._progress_interval_s,
            ):
                data = self._router.call_tool(name, args)
            is_err = not bool(data.get("ok", True))
            inline_images = data.pop("_inline_images", None) if isinstance(data, dict) else None
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": self._format_tool_result(name, data, is_err=is_err, inline_images=inline_images),
            }
        except Exception as exc:
            err = {
                "ok": False,
                "tool": name,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=6),
            }
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": self._format_tool_result(name, err, is_err=True),
            }


def _read_msg(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    while (line := stream.readline()):
        if not (stripped := line.strip()):
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while (hdr := stream.readline()) and hdr not in (b"\r\n", b"\n"):
                pass
            body = stream.read(length)
            return (json.loads(body.decode("utf-8")) if body else None), "lsp"
        return json.loads(stripped.decode("utf-8")), "jsonl"
    return None, "jsonl"


def _write_msg(stream: BinaryIO, payload: dict[str, Any], framing: str, lock: threading.Lock | None = None) -> None:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    frame = (f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw) if framing == "lsp" else (raw + b"\n")
    if lock is not None:
        with lock:
            stream.write(frame)
            stream.flush()
    else:
        stream.write(frame)
        stream.flush()


def serve_stdio(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    *,
    server: MapireMcpServer | None = None,
) -> int:
    in_s, out_s, prev_stdout = stdin or sys.stdin.buffer, stdout or sys.stdout.buffer, sys.stdout
    sys.stdout = sys.stderr
    owns_server = server is None
    srv = server if server is not None else MapireMcpServer()
    write_lock = threading.Lock()
    try:
        while True:
            try:
                msg, framing = _read_msg(in_s)
            except json.JSONDecodeError as exc:
                _write_msg(
                    out_s,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                    "jsonl",
                    write_lock,
                )
                continue
            if msg is None:
                break
            if (
                resp := srv.handle_message(
                    msg,
                    notify=lambda note, _f=framing: _write_msg(out_s, note, _f, write_lock),
                )
            ) is not None:
                _write_msg(out_s, resp, framing, write_lock)
    finally:
        if owns_server:
            srv.dispose()
        sys.stdout = prev_stdout
    return 0


def main() -> int:
    return serve_stdio()


__all__ = [
    "ALL_TOOL_NAMES",
    "DEFAULT_PROGRESS_INTERVAL_S",
    "DEFAULT_PROTOCOL_VERSION",
    "MapireMcpRouter",
    "MapireMcpServer",
    "PAYLOAD_MODE_ENV_VAR",
    "PROGRESS_INTERVAL_ENV_VAR",
    "PROMPT_DEFINITIONS",
    "PROMPT_NAMES",
    "REPO_ROOT",
    "RESOURCE_DEFINITIONS",
    "RESOURCE_TEMPLATES",
    "SERVER_INSTRUCTIONS",
    "SERVER_NAME",
    "SERVER_VERSION",
    "TOOL_DEFINITIONS",
    "VALID_PAYLOAD_MODES",
    "WarmMapireSession",
    "WarmVisualRenderer",
    "get_prompt",
    "main",
    "serve_stdio",
]


if __name__ == "__main__":
    raise SystemExit(main())
