"""Cross-platform local IPC discovery, auth token, and framing protocol for Mapire Live Studio Bridge.

Pure-core stdlib module (zero Qt, OpenGL, ``source/``, ``ui/``, or ``tools/`` imports).
Shared identically by the Studio live TCP host (``ui/studio_live_bridge.py``) and the
MCP client/router (``tools/mcp_router.py``) across Linux x86_64 and Windows x64.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from enum import Enum
import json
import os
from pathlib import Path
import secrets
import select
import socket
import sys
import time
from typing import Any, Mapping
import uuid

from .app_paths import user_cache_dir
from .atomic_io import atomic_write_text, safe_unlink

BRIDGE_PROTOCOL_VERSION: int = 1
BRIDGE_HOST: str = "127.0.0.1"
SESSIONS_DIR_ENV_VAR: str = "MAPIRE_STUDIO_SESSIONS_DIR"
DISABLE_LIVE_BRIDGE_ENV_VAR: str = "MAPIRE_DISABLE_LIVE_BRIDGE"
MAX_BRIDGE_MESSAGE_BYTES: int = 16 * 1024 * 1024  # 16 MiB safety cap

# Canonical machine-readable error codes returned over the live bridge.
ERR_AUTH_FAILED: str = "STUDIO_AUTH_FAILED"
ERR_BUSY_ACTIVE_GESTURE: str = "STUDIO_BUSY_ACTIVE_GESTURE"
ERR_LOCKED_BY_USER: str = "STUDIO_LOCKED_BY_USER"
ERR_INVALID_REQUEST: str = "STUDIO_INVALID_REQUEST"
ERR_UNKNOWN_METHOD: str = "STUDIO_UNKNOWN_METHOD"
ERR_BATCH_VALIDATION_FAILED: str = "BATCH_VALIDATION_FAILED"
ERR_NO_LIVE_STUDIO: str = "NO_LIVE_STUDIO"
ERR_INTERNAL: str = "STUDIO_INTERNAL_ERROR"

# Methods that mutate live Studio state and must NEVER execute while the user is dragging/modal.
WRITE_BRIDGE_METHODS: frozenset[str] = frozenset(
    {
        "load_or_generate",
        "promote_to_vmf_overlay",
        "import_glb",
        "place_or_hot_reload_mprefab",
        "apply_scene_batch",
        "clear_chalk_annotations",
        "focus_or_select",
        "save_checkpoint",
        "history",
    }
)


class BridgeTimeoutClass(str, Enum):
    """Tiered localhost bridge RPC timeout classes preventing premature Wine/compile aborts."""

    FAST_QUERY = "FAST_QUERY"
    SCENE_BATCH = "SCENE_BATCH"
    HEAVY_BAKE_OR_COMPILE = "HEAVY_BAKE_OR_COMPILE"


TIMEOUT_FAST_QUERY_S: float = 30.0
TIMEOUT_SCENE_BATCH_S: float = 75.0
TIMEOUT_HEAVY_BAKE_OR_COMPILE_S: float = 180.0

BRIDGE_TIMEOUT_SECONDS: dict[BridgeTimeoutClass, float] = {
    BridgeTimeoutClass.FAST_QUERY: TIMEOUT_FAST_QUERY_S,
    BridgeTimeoutClass.SCENE_BATCH: TIMEOUT_SCENE_BATCH_S,
    BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE: TIMEOUT_HEAVY_BAKE_OR_COMPILE_S,
}

_HEAVY_BRIDGE_METHODS: frozenset[str] = frozenset(
    {
        "import_glb",
        "place_or_hot_reload_mprefab",
        "audit_and_compile",
        "scale_prop",
    }
)
_SCENE_BATCH_METHODS: frozenset[str] = frozenset(
    {
        "apply_scene_batch",
        "load_or_generate",
        "promote_to_vmf_overlay",
        "render_visual_sheet",
        "export_blockout_glb",
    }
)
_HEAVY_BATCH_OPS: frozenset[str] = frozenset(
    {
        "scale_prop",
        "import_glb",
        "replace_blockout_with_model",
    }
)


def _op_requires_heavy_bake(raw_op: Mapping[str, Any]) -> bool:
    op = str(raw_op.get("op") or raw_op.get("type") or "").strip().lower()
    if op in _HEAVY_BATCH_OPS:
        return True
    for key in ("mprefab_path", "glb_path", "model_path", "path"):
        val = raw_op.get(key)
        if isinstance(val, str) and val.strip().lower().endswith(".glb"):
            return True
    if "scale" in raw_op and raw_op.get("scale") is not None:
        try:
            sc = float(raw_op["scale"])
            if abs(sc - 1.0) > 1e-4 and ("mprefab" in op or "prop" in op or op == "scale_object"):
                return True
        except (TypeError, ValueError):
            pass
    if op == "expand_recipe":
        recipe_params = raw_op.get("params") if isinstance(raw_op.get("params"), Mapping) else raw_op
        for key in ("mprefab_path", "glb_path"):
            val = recipe_params.get(key)
            if isinstance(val, str) and val.strip().lower().endswith(".glb"):
                return True
    return False


def classify_bridge_timeout(
    method: str,
    params: Mapping[str, Any] | None = None,
) -> BridgeTimeoutClass:
    """Classify a live bridge RPC into ``FAST_QUERY``, ``SCENE_BATCH``, or ``HEAVY_BAKE_OR_COMPILE``."""

    m = str(method or "").strip()
    p = params if isinstance(params, Mapping) else {}
    if m in _HEAVY_BRIDGE_METHODS:
        return BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE
    if m == "apply_scene_batch":
        ops = p.get("operations")
        if isinstance(ops, (list, tuple)):
            for item in ops:
                if isinstance(item, Mapping) and _op_requires_heavy_bake(item):
                    return BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE
        return BridgeTimeoutClass.SCENE_BATCH
    if m in _SCENE_BATCH_METHODS:
        return BridgeTimeoutClass.SCENE_BATCH
    return BridgeTimeoutClass.FAST_QUERY


def resolve_bridge_timeout_s(
    method: str,
    params: Mapping[str, Any] | None = None,
    *,
    timeout_override_s: float | None = None,
) -> float:
    """Resolve the socket timeout in seconds for ``(method, params)``."""

    if timeout_override_s is not None:
        return max(0.5, float(timeout_override_s))
    return float(BRIDGE_TIMEOUT_SECONDS[classify_bridge_timeout(method, params)])


@dataclass(frozen=True)
class StudioSessionManifest:
    """Discovery manifest persisted atomically per live Studio instance."""

    pid: int
    host: str
    port: int
    auth_token: str
    mode: str = "procedural"  # "procedural" | "vmf_overlay"
    document_path: str | None = None
    map_name: str = ""
    started_at: float = 0.0
    updated_at: float = 0.0
    protocol_version: int = BRIDGE_PROTOCOL_VERSION
    gl_renderer: str | None = None
    game_dir: str | None = None
    manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": int(self.protocol_version),
            "pid": int(self.pid),
            "host": str(self.host),
            "port": int(self.port),
            "auth_token": str(self.auth_token),
            "mode": str(self.mode),
            "document_path": str(self.document_path) if self.document_path else None,
            "map_name": str(self.map_name or ""),
            "started_at": float(self.started_at),
            "updated_at": float(self.updated_at),
            "gl_renderer": str(self.gl_renderer) if self.gl_renderer else None,
            "game_dir": str(self.game_dir) if self.game_dir else None,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        manifest_path: Path | str | None = None,
    ) -> "StudioSessionManifest | None":
        try:
            pid = int(data["pid"])
            host = str(data.get("host", BRIDGE_HOST)).strip()
            port = int(data["port"])
            token = str(data["auth_token"]).strip()
        except (KeyError, TypeError, ValueError):
            return None
        if pid <= 0 or host != BRIDGE_HOST or not (1 <= port <= 65535) or len(token) < 16:
            return None
        raw_doc = data.get("document_path")
        doc_path = str(raw_doc).strip() if isinstance(raw_doc, str) and raw_doc.strip() else None
        raw_gl = data.get("gl_renderer")
        gl_ren = str(raw_gl).strip() if isinstance(raw_gl, str) and raw_gl.strip() else None
        raw_gd = data.get("game_dir")
        game_dir = str(raw_gd).strip() if isinstance(raw_gd, str) and raw_gd.strip() else None
        try:
            started_at = float(data.get("started_at", 0.0))
            updated_at = float(data.get("updated_at", started_at))
            proto = int(data.get("protocol_version", BRIDGE_PROTOCOL_VERSION))
        except (TypeError, ValueError):
            started_at, updated_at, proto = 0.0, 0.0, BRIDGE_PROTOCOL_VERSION
        return cls(
            pid=pid,
            host=host,
            port=port,
            auth_token=token,
            mode=str(data.get("mode", "procedural") or "procedural"),
            document_path=doc_path,
            map_name=str(data.get("map_name", "") or ""),
            started_at=started_at,
            updated_at=updated_at,
            protocol_version=proto,
            gl_renderer=gl_ren,
            game_dir=game_dir,
            manifest_path=str(manifest_path) if manifest_path is not None else None,
        )


def generate_auth_token() -> str:
    """Return a cryptographically strong 256-bit hex auth token."""

    return secrets.token_hex(32)


def verify_auth_token(candidate: object, expected: str) -> bool:
    """Constant-time comparison for bridge authentication tokens."""

    if not isinstance(candidate, str) or not candidate or not expected:
        return False
    return secrets.compare_digest(candidate, expected)


def studio_sessions_dir(
    *,
    override_dir: Path | str | None = None,
    create: bool = True,
) -> Path:
    """Return the per-user directory storing live Studio IPC discovery manifests."""

    if override_dir is not None:
        target = Path(override_dir).expanduser().resolve()
    else:
        env_raw = os.environ.get(SESSIONS_DIR_ENV_VAR, "").strip()
        target = Path(env_raw).expanduser().resolve() if env_raw else (user_cache_dir() / "studio_sessions")
    if create:
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            try:
                os.chmod(target, 0o700)
            except OSError:
                pass
    return target


def manifest_path_for_pid(pid: int, *, sessions_dir: Path | str | None = None) -> Path:
    """Return canonical ``session_<pid>.json`` path inside the sessions directory."""

    base = studio_sessions_dir(override_dir=sessions_dir, create=True)
    return base / f"session_{int(pid)}.json"


def write_session_manifest(
    manifest: StudioSessionManifest,
    *,
    sessions_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
) -> Path:
    """Atomically write *manifest* with owner-only (``0o600``) permissions on POSIX."""

    target = (
        Path(manifest_path)
        if manifest_path is not None
        else manifest_path_for_pid(manifest.pid, sessions_dir=sessions_dir)
    )
    payload = json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(
        target,
        payload,
        encoding="utf-8",
        newline="\n",
        create_parents=True,
        fsync=False,
        default_posix_mode=0o600,
        preserve_mode=False,
    )
    return target


def remove_session_manifest(
    manifest_path: Path | str,
    *,
    expected_token: str | None = None,
) -> bool:
    """Safely remove *manifest_path*, optionally guarding against deleting a newer token's file."""

    target = Path(manifest_path)
    if not target.exists():
        return False
    if expected_token is not None:
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping) and str(raw.get("auth_token", "")) != expected_token:
                return False
        except (OSError, ValueError):
            pass
    return safe_unlink(target, ignore_errors=True)


def is_pid_alive(pid: int) -> bool:
    """Cross-platform check whether OS process *pid* is currently alive (Linux & Windows)."""

    proc_id = int(pid)
    if proc_id <= 0:
        return False
    if proc_id == os.getpid():
        return True
    if sys.platform == "win32":
        process_query_limited_information = 0x1000
        still_active = 259
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(process_query_limited_information, False, proc_id)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                return int(exit_code.value) == still_active
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(proc_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def discover_live_sessions(
    *,
    sessions_dir: Path | str | None = None,
    cleanup_dead: bool = True,
) -> tuple[StudioSessionManifest, ...]:
    """Scan discovery manifests, prune stale/dead PIDs, and return active Studio sessions."""

    base = studio_sessions_dir(override_dir=sessions_dir, create=False)
    if not base.is_dir():
        return ()
    live: list[StudioSessionManifest] = []
    for path in sorted(base.glob("session_*.json")):
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if cleanup_dead:
                safe_unlink(path, ignore_errors=True)
            continue
        if not isinstance(raw, Mapping):
            if cleanup_dead:
                safe_unlink(path, ignore_errors=True)
            continue
        manifest = StudioSessionManifest.from_dict(raw, manifest_path=path)
        if manifest is None:
            if cleanup_dead:
                safe_unlink(path, ignore_errors=True)
            continue
        if not is_pid_alive(manifest.pid):
            if cleanup_dead:
                safe_unlink(path, ignore_errors=True)
            continue
        live.append(manifest)
    live.sort(key=lambda m: (m.updated_at, m.started_at, m.pid), reverse=True)
    return tuple(live)


def _norm_doc_path(raw: str | Path | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        resolved = str(Path(text).expanduser().resolve())
    except OSError:
        resolved = text
    return resolved.lower() if sys.platform == "win32" else resolved


def select_matching_session(
    sessions: tuple[StudioSessionManifest, ...] | list[StudioSessionManifest],
    *,
    document_path: str | Path | None = None,
) -> StudioSessionManifest | None:
    """Pick the live Studio matching *document_path*, or the most recently active Studio."""

    if not sessions:
        return None
    wanted = _norm_doc_path(document_path)
    if wanted is not None:
        for sess in sessions:
            if _norm_doc_path(sess.document_path) == wanted:
                return sess
    return sessions[0]


def encode_bridge_line(payload: Mapping[str, Any]) -> bytes:
    """Serialize one JSON object into a single newline-delimited UTF-8 frame."""

    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_BRIDGE_MESSAGE_BYTES:
        raise ValueError(f"Bridge payload exceeds maximum frame size ({len(raw)} > {MAX_BRIDGE_MESSAGE_BYTES})")
    return raw + b"\n"


def decode_bridge_line(line: bytes) -> dict[str, Any]:
    """Decode one newline-delimited UTF-8 JSON frame into a dictionary."""

    if len(line) > MAX_BRIDGE_MESSAGE_BYTES:
        raise ValueError("Bridge frame exceeds maximum allowed size")
    obj = json.loads(line.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Bridge frame must decode to a JSON object")
    return obj


def _is_mutating_bridge_call(method: str, params: Mapping[str, Any] | None) -> bool:
    if method == "history":
        act = str(params.get("action") or "").strip().lower() if isinstance(params, Mapping) else ""
        return act != "list_checkpoints"
    if method in WRITE_BRIDGE_METHODS:
        return True
    if method == "audit_and_compile" and isinstance(params, Mapping):
        return bool(params.get("run_compile") or params.get("capture_ingame"))
    return False


def _socket_has_pending_or_eof(sock: socket.socket) -> bool:
    """Return True if *sock* is already readable (peer FIN/RST or stray data), indicating a stale connection."""
    try:
        readable, _, errored = select.select([sock], [], [sock], 0.0)
        return bool(readable or errored)
    except (OSError, ValueError):
        return True


def _configure_loopback_socket(sock: socket.socket, timeout_s: float) -> None:
    sock.settimeout(timeout_s)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


class BridgeConnectionClient:
    """Reusable keep-alive loopback TCP client for Mapire Live Studio Bridge (Linux & Windows).

    Keeps a single authenticated ``127.0.0.1`` socket open across sequential MCP tool calls
    (eliminating per-call TCP handshakes), checks for idle peer closes before sending, and
    reconnects cleanly without ever double-applying mutating requests.
    """

    def __init__(self) -> None:
        self._sock: socket.socket | None = None
        self._endpoint_key: tuple[int, str] | None = None
        self._rx_buf: bytearray = bytearray()

    @property
    def is_connected(self) -> bool:
        return self._sock is not None

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None
        self._endpoint_key = None
        self._rx_buf.clear()

    def _ensure_connected(self, port: int, token: str, timeout_s: float) -> tuple[socket.socket, bool]:
        key = (int(port), str(token))
        if self._sock is not None:
            if self._endpoint_key != key or self._rx_buf or _socket_has_pending_or_eof(self._sock):
                self.close()
            else:
                _configure_loopback_socket(self._sock, timeout_s)
                return self._sock, True
        sock = socket.create_connection((BRIDGE_HOST, int(port)), timeout=timeout_s)
        _configure_loopback_socket(sock, timeout_s)
        self._sock = sock
        self._endpoint_key = key
        self._rx_buf.clear()
        return sock, False

    def _recv_line(self, sock: socket.socket) -> dict[str, Any]:
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl >= 0:
                raw_line = bytes(self._rx_buf[:nl])
                del self._rx_buf[: nl + 1]
                return decode_bridge_line(raw_line)
            chunk = sock.recv(65536)
            if not chunk:
                if self._rx_buf:
                    raw_line = bytes(self._rx_buf)
                    self._rx_buf.clear()
                    return decode_bridge_line(raw_line)
                raise ConnectionError("Live Studio bridge closed connection without sending a response")
            self._rx_buf.extend(chunk)
            if len(self._rx_buf) > MAX_BRIDGE_MESSAGE_BYTES:
                self.close()
                raise ValueError("Bridge response exceeded maximum allowed frame size")

    def send_request(
        self,
        manifest: StudioSessionManifest,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        auth_token: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Send one authenticated RPC over the persistent loopback TCP socket."""
        if manifest.host != BRIDGE_HOST:
            raise ValueError(f"Refusing non-loopback bridge host: {manifest.host!r}")
        eff_timeout = resolve_bridge_timeout_s(method, params, timeout_override_s=timeout_s)
        token = manifest.auth_token if auth_token is None else str(auth_token)
        req_payload = {
            "id": uuid.uuid4().hex,
            "protocol_version": BRIDGE_PROTOCOL_VERSION,
            "auth_token": token,
            "method": str(method),
            "params": dict(params) if params is not None else {},
        }
        encoded = encode_bridge_line(req_payload)
        is_write = _is_mutating_bridge_call(str(method), params)

        for attempt in range(2):
            sock, reused = self._ensure_connected(int(manifest.port), token, eff_timeout)
            sent = False
            try:
                sock.sendall(encoded)
                sent = True
                reply = self._recv_line(sock)
                if reply.get("error_code") == ERR_AUTH_FAILED:
                    self.close()
                return reply
            except (ConnectionError, BrokenPipeError, OSError) as exc:
                self.close()
                if isinstance(exc, TimeoutError):
                    raise
                can_retry = attempt == 0 and reused and (not sent or not is_write)
                if not can_retry:
                    raise
        raise ConnectionError("Live Studio bridge closed connection without sending a response")


class LiveSessionCache:
    """Directory-mtime + short-TTL cache over :func:`discover_live_sessions`."""

    def __init__(
        self,
        *,
        sessions_dir: Path | str | None = None,
        ttl_seconds: float = 1.5,
    ) -> None:
        self._sessions_dir = Path(sessions_dir) if sessions_dir is not None else None
        self._ttl_seconds = max(0.05, float(ttl_seconds))
        self._cached_sessions: tuple[StudioSessionManifest, ...] = ()
        self._cached_dir_sig: tuple[int, int] | None = None
        self._cached_at: float = 0.0

    def invalidate(self) -> None:
        self._cached_sessions = ()
        self._cached_dir_sig = None
        self._cached_at = 0.0

    def _dir_signature(self) -> tuple[int, int] | None:
        base = studio_sessions_dir(override_dir=self._sessions_dir, create=False)
        try:
            st = base.stat()
            return (int(st.st_mtime_ns), int(st.st_ctime_ns))
        except OSError:
            return None

    def get_sessions(self, *, force_refresh: bool = False) -> tuple[StudioSessionManifest, ...]:
        now = time.monotonic()
        sig = self._dir_signature()
        if (
            not force_refresh
            and sig is not None
            and sig == self._cached_dir_sig
            and (now - self._cached_at) < self._ttl_seconds
            and all(is_pid_alive(m.pid) for m in self._cached_sessions)
        ):
            return self._cached_sessions
        sessions = discover_live_sessions(sessions_dir=self._sessions_dir, cleanup_dead=True)
        self._cached_sessions = sessions
        self._cached_dir_sig = self._dir_signature()
        self._cached_at = now
        return sessions

    def select_session(
        self,
        *,
        document_path: str | Path | None = None,
        force_refresh: bool = False,
    ) -> StudioSessionManifest | None:
        sessions = self.get_sessions(force_refresh=force_refresh)
        return select_matching_session(sessions, document_path=document_path)


def send_bridge_request(
    manifest: StudioSessionManifest,
    method: str,
    params: Mapping[str, Any] | None = None,
    *,
    auth_token: str | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Send one authenticated request to a live Studio bridge over localhost TCP and return its reply."""

    if manifest.host != BRIDGE_HOST:
        raise ValueError(f"Refusing non-loopback bridge host: {manifest.host!r}")
    eff_timeout = resolve_bridge_timeout_s(method, params, timeout_override_s=timeout_s)
    req_id = uuid.uuid4().hex
    req_payload = {
        "id": req_id,
        "protocol_version": BRIDGE_PROTOCOL_VERSION,
        "auth_token": manifest.auth_token if auth_token is None else str(auth_token),
        "method": str(method),
        "params": dict(params) if params is not None else {},
    }
    encoded = encode_bridge_line(req_payload)
    with socket.create_connection((BRIDGE_HOST, int(manifest.port)), timeout=eff_timeout) as sock:
        _configure_loopback_socket(sock, eff_timeout)
        sock.sendall(encoded)
        buf = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > MAX_BRIDGE_MESSAGE_BYTES:
                raise ValueError("Bridge response exceeded maximum allowed frame size")
            nl = buf.find(b"\n")
            if nl >= 0:
                return decode_bridge_line(bytes(buf[:nl]))
        if buf:
            return decode_bridge_line(bytes(buf))
    raise ConnectionError("Live Studio bridge closed connection without sending a response")


def probe_session_alive(manifest: StudioSessionManifest, *, timeout_s: float = 2.0) -> bool:
    """Quick authenticated ping verifying a discovered Studio TCP host is responsive."""

    try:
        resp = send_bridge_request(manifest, "bridge_status", {}, timeout_s=timeout_s)
        return bool(resp.get("ok"))
    except Exception:
        return False


def make_updated_manifest(
    manifest: StudioSessionManifest,
    *,
    mode: str,
    document_path: str | None,
    map_name: str,
    gl_renderer: str | None = None,
    game_dir: str | None = None,
) -> StudioSessionManifest:
    """Return an updated manifest copy stamped with the current timestamp."""

    return replace(
        manifest,
        mode=str(mode),
        document_path=str(document_path) if document_path else None,
        map_name=str(map_name or ""),
        updated_at=time.time(),
        gl_renderer=gl_renderer if gl_renderer is not None else manifest.gl_renderer,
        game_dir=str(game_dir) if game_dir is not None else manifest.game_dir,
    )


__all__ = [
    "BRIDGE_HOST",
    "BRIDGE_PROTOCOL_VERSION",
    "BRIDGE_TIMEOUT_SECONDS",
    "BridgeConnectionClient",
    "BridgeTimeoutClass",
    "DISABLE_LIVE_BRIDGE_ENV_VAR",
    "ERR_AUTH_FAILED",
    "ERR_BATCH_VALIDATION_FAILED",
    "ERR_BUSY_ACTIVE_GESTURE",
    "ERR_INTERNAL",
    "ERR_INVALID_REQUEST",
    "ERR_LOCKED_BY_USER",
    "ERR_NO_LIVE_STUDIO",
    "ERR_UNKNOWN_METHOD",
    "LiveSessionCache",
    "MAX_BRIDGE_MESSAGE_BYTES",
    "SESSIONS_DIR_ENV_VAR",
    "StudioSessionManifest",
    "TIMEOUT_FAST_QUERY_S",
    "TIMEOUT_HEAVY_BAKE_OR_COMPILE_S",
    "TIMEOUT_SCENE_BATCH_S",
    "WRITE_BRIDGE_METHODS",
    "classify_bridge_timeout",
    "decode_bridge_line",
    "discover_live_sessions",
    "encode_bridge_line",
    "generate_auth_token",
    "is_pid_alive",
    "make_updated_manifest",
    "manifest_path_for_pid",
    "probe_session_alive",
    "remove_session_manifest",
    "resolve_bridge_timeout_s",
    "select_matching_session",
    "send_bridge_request",
    "studio_sessions_dir",
    "verify_auth_token",
    "write_session_manifest",
]
