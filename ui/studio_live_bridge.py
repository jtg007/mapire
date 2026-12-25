"""Event-driven local TCP live Studio bridge host (0 % idle CPU/GPU, Windows & Linux).

Runs strictly on ``127.0.0.1`` with an OS-assigned ephemeral port (``port=0``) using
``PySide6.QtNetwork.QTcpServer`` directly on the Qt main thread — **zero QTimers** and
**zero polling loops**. Authenticates every request with a 256-bit per-session token,
blocks mutating requests while the user holds an active drag/modal gesture
(``STUDIO_BUSY_ACTIVE_GESTURE``), and routes all agent scene mutations through ACID
1-Undo transactions.

Boundary rules: zero ``source.*``, ``tools.*``, ``srctools``, or ``mapire_native`` imports.
"""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import time
import traceback
from typing import TYPE_CHECKING, Any, Mapping, Sequence
import weakref

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QHostAddress, QTcpServer, QTcpSocket
from PySide6.QtWidgets import QApplication

from core.agent_context import build_live_context_payload
from core.agent_resources import parse_resource_uri_params
from core.agent_scene_batch import BatchValidationError
from core.agent_tactics_probe import build_scene_check_report, probe_tactics_and_vehicle
from core.io_logic_simulator import (
    DEFAULT_MAX_EVENTS,
    extract_sim_entities_from_procedural_state,
    extract_sim_entities_from_vmf_backend,
    simulate_io_logic,
)
from core.live_bridge_protocol import (
    BRIDGE_HOST,
    BRIDGE_PROTOCOL_VERSION,
    BRIDGE_TIMEOUT_SECONDS,
    DISABLE_LIVE_BRIDGE_ENV_VAR,
    ERR_AUTH_FAILED,
    ERR_BUSY_ACTIVE_GESTURE,
    ERR_INTERNAL,
    ERR_INVALID_REQUEST,
    ERR_LOCKED_BY_USER,
    ERR_UNKNOWN_METHOD,
    MAX_BRIDGE_MESSAGE_BYTES,
    WRITE_BRIDGE_METHODS,
    StudioSessionManifest,
    classify_bridge_timeout,
    decode_bridge_line,
    encode_bridge_line,
    generate_auth_token,
    make_updated_manifest,
    remove_session_manifest,
    verify_auth_token,
    write_session_manifest,
)
from core.scene_snapshot import (
    serialize_snapshot_items,
    summarize_procedural_inventory_counts,
    summarize_vmf_inventory_counts,
)

from .mprefab_service import get_mprefab_bake_status, get_stock_prop_bake_status
from .studio_guardians_ops import live_run_studio_guardians
from .studio_live_bridge_handlers import (
    MAX_MCP_FEED_ENTRIES,
    McpFeedEntry,
    build_live_bridge_header,
    build_live_scene_snapshot,
    build_mcp_feed_entry,
    finish_live_batch_payload,
    is_wine_bake_request,
    live_build_agent_scene_dossier_text,
    live_focus_or_select,
    live_read_resource,
    prewarm_batch_scaled_mprefabs_procedural,
    prewarm_batch_scaled_mprefabs_vmf,
    prewarm_batch_scaled_props_procedural,
    prewarm_batch_scaled_props_vmf,
    run_live_scene_batch,
)
from .studio_live_bridge_ops import (
    capture_live_studio_views,
    live_export_blockout_glb,
    live_get_scene_and_pockets,
    live_import_glb,
    live_place_or_hot_reload_mprefab,
    live_render_visual_sheet,
    read_live_camera_dict,
    read_window_gl_renderer,
)
from .studio_live_promote_ops import (
    live_load_or_generate_seamless,
    live_promote_to_vmf_overlay,
)
from .studio_live_query_ops import (
    build_live_audit_and_compile_payload,
    live_history_op,
    live_read_scene_objects,
    live_register_precompiled_glb_mprefab,
    live_sample_surface,
)

if TYPE_CHECKING:
    from .main_window import MainWindow


class StudioLiveBridge(QObject):
    """Zero-polling Qt main-thread TCP IPC host exposing live Studio state & ACID batches to MCP."""

    activity_changed = Signal(str, str, str, bool)  # (status_state, tool_name, timeout_class, wine_bake_hint)
    lock_changed = Signal(bool)
    action_recorded = Signal(object)  # McpFeedEntry
    save_state_changed = Signal(bool, int, object)  # (has_unsaved_changes, scene_revision, last_saved_revision)

    def __init__(
        self,
        window: MainWindow,
        *,
        sessions_dir: Path | str | None = None,
        auto_start: bool = True,
    ) -> None:
        super().__init__(window)
        self._win = window
        self._sessions_dir = Path(sessions_dir) if sessions_dir is not None else None
        self._server: QTcpServer | None = None
        self._buffers: dict[QTcpSocket, bytearray] = {}
        self._auth_token: str = ""
        self._manifest: StudioSessionManifest | None = None
        self._manifest_path: Path | None = None
        self._started_at: float = 0.0
        self._subscribed: bool = False
        self._shutdown_done: bool = False
        self._studio_locked_by_user: bool = False
        self._active_tool: str = ""
        self._active_timeout_class: str = ""
        self._active_wine_bake_hint: bool = False
        self._recent_actions: list[McpFeedEntry] = []
        self._next_feed_entry_id: int = 1
        self._subscribe_session_events()

        if auto_start and os.environ.get(DISABLE_LIVE_BRIDGE_ENV_VAR, "").strip() != "1":
            self.start()

    @property
    def studio_locked_by_user(self) -> bool:
        return self._studio_locked_by_user

    def set_studio_locked(self, locked: bool) -> bool:
        nxt = bool(locked)
        if nxt != self._studio_locked_by_user:
            self._studio_locked_by_user = nxt
            self.lock_changed.emit(nxt)
            self._emit_activity_status()
        return self._studio_locked_by_user

    @property
    def recent_actions(self) -> tuple[McpFeedEntry, ...]:
        return tuple(self._recent_actions)

    @property
    def current_hud_status(self) -> tuple[str, str, str, bool]:
        if self._active_tool:
            return ("busy", self._active_tool, self._active_timeout_class, self._active_wine_bake_hint)
        if not self.is_listening:
            return ("inactive", "", "", False)
        return ("locked" if self._studio_locked_by_user else "ready", "", "", False)

    @property
    def current_save_state(self) -> tuple[bool, int, int | None]:
        sess = self._win.session
        return (bool(sess.is_dirty), int(sess.scene_revision), sess.last_saved_revision)

    def _emit_activity_status(self) -> None:
        st, tool, tcls, wine = self.current_hud_status
        self.activity_changed.emit(st, tool, tcls, wine)

    def _emit_save_state(self) -> None:
        dirty, rev, saved_rev = self.current_save_state
        self.save_state_changed.emit(dirty, rev, saved_rev)

    def _record_action(self, method: str, params: Mapping[str, Any], reply: Mapping[str, Any], *, elapsed_ms: float) -> None:
        if method == "bridge_status":
            return
        entry = build_mcp_feed_entry(
            self._next_feed_entry_id, method, params, reply,
            scene_revision=int(self._win.session.scene_revision), elapsed_ms=elapsed_ms,
        )
        self._next_feed_entry_id += 1
        self._recent_actions.insert(0, entry)
        del self._recent_actions[MAX_MCP_FEED_ENTRIES:]
        self.action_recorded.emit(entry)

    @property
    def is_listening(self) -> bool:
        return self._server is not None and self._server.isListening()

    @property
    def port(self) -> int:
        return int(self._server.serverPort()) if self._server is not None else 0

    @property
    def auth_token(self) -> str:
        return self._auth_token

    @property
    def manifest(self) -> StudioSessionManifest | None:
        return self._manifest

    @property
    def manifest_path(self) -> Path | None:
        return self._manifest_path

    # ------------------------------------------------------------------ Lifecycle

    def start(self) -> bool:
        """Start listening on ``127.0.0.1:0`` and atomically publish the discovery manifest."""

        if self.is_listening:
            return True
        server = QTcpServer(self)
        if not server.listen(QHostAddress.SpecialAddress.LocalHost, 0):
            server.deleteLater()
            return False
        server.newConnection.connect(self._on_new_connection)
        self._server = server
        self._auth_token = generate_auth_token()
        self._started_at = time.time()
        self._shutdown_done = False

        self._manifest = StudioSessionManifest(
            pid=os.getpid(),
            host=BRIDGE_HOST,
            port=int(server.serverPort()),
            auth_token=self._auth_token,
            mode=self._current_workflow_mode(),
            document_path=self._current_document_path(),
            map_name=self._current_map_name(),
            started_at=self._started_at,
            updated_at=self._started_at,
            protocol_version=BRIDGE_PROTOCOL_VERSION,
            gl_renderer=read_window_gl_renderer(self._win),
            game_dir=self._current_game_dir(),
        )
        self._manifest_path = write_session_manifest(self._manifest, sessions_dir=self._sessions_dir)
        self._subscribe_session_events()

        ref = weakref.ref(self)
        mpath = self._manifest_path
        tok = self._auth_token

        def _cleanup_on_exit() -> None:
            inst = ref()
            if inst is not None:
                inst._remove_manifest_safe()
            elif mpath is not None:
                remove_session_manifest(mpath, expected_token=tok)

        atexit.register(_cleanup_on_exit)
        self._emit_activity_status()
        self._emit_save_state()
        return True

    def _subscribe_session_events(self) -> None:
        if self._subscribed:
            return
        self._subscribed = True
        self._win.session.subscribe(self._on_session_changed)

    def _on_session_changed(self, _session: object) -> None:
        if self._shutdown_done:
            return
        self._emit_save_state()
        if not self.is_listening or self._manifest is None:
            return
        mode = self._current_workflow_mode()
        doc_path = self._current_document_path()
        map_name = self._current_map_name()
        gl_ren = read_window_gl_renderer(self._win)
        game_dir = self._current_game_dir()
        if (
            self._manifest.mode == mode
            and self._manifest.document_path == doc_path
            and self._manifest.map_name == map_name
            and (gl_ren is None or self._manifest.gl_renderer == gl_ren)
            and self._manifest.game_dir == game_dir
        ):
            return
        self._manifest = make_updated_manifest(
            self._manifest, mode=mode, document_path=doc_path, map_name=map_name, gl_renderer=gl_ren, game_dir=game_dir
        )
        try:
            self._manifest_path = write_session_manifest(
                self._manifest, sessions_dir=self._sessions_dir, manifest_path=self._manifest_path
            )
        except OSError:
            pass

    def _remove_manifest_safe(self) -> None:
        if self._manifest_path is not None:
            remove_session_manifest(self._manifest_path, expected_token=self._auth_token)
            self._manifest_path = None

    def shutdown(self) -> None:
        """Stop TCP server, disconnect active sockets, and clean up the discovery manifest."""

        if self._shutdown_done:
            return
        self._shutdown_done = True
        if self._subscribed:
            self._subscribed = False
            try:
                self._win.session.unsubscribe(self._on_session_changed)
            except Exception:
                pass
        for sock in list(self._buffers.keys()):
            try:
                sock.close()
                sock.deleteLater()
            except Exception:
                pass
        self._buffers.clear()
        if self._server is not None:
            try:
                self._server.close()
                self._server.deleteLater()
            except Exception:
                pass
            self._server = None
        self._remove_manifest_safe()
        self.activity_changed.emit("inactive", "", "", False)

    # ------------------------------------------------------------------ Active-Gesture Guard & Helpers

    def has_blocking_studio_activity(self) -> bool:
        """Return True if a user drag gesture, modal dialog, or blocking background I/O is active."""

        if self._win.has_active_drag_gesture():
            return True
        if self._win.io_busy:
            return True
        if getattr(self._win._terrain_bridge, "running", False):
            return True
        if QApplication.activeModalWidget() is not None:
            return True
        return False

    def _current_workflow_mode(self) -> str:
        return "vmf_overlay" if self._win.session.is_vmf_overlay_mode else "procedural"

    def _current_document_path(self) -> str | None:
        p = self._win.session.active_document_path
        return str(p) if p is not None else None

    def _current_game_dir(self) -> str | None:
        gd = self._win.session.game_dir
        return str(gd) if gd is not None else None

    def _current_scene_key(self) -> str:
        return f"{self._current_workflow_mode()}:{self._current_document_path() or self._current_map_name() or 'scene'}"

    def _build_scene_inventory_summary(self) -> dict[str, Any]:
        if self._win.session.is_vmf_overlay_mode and self._win.scene_controller.vmf_backend is not None:
            return summarize_vmf_inventory_counts(self._win.scene_controller.vmf_backend)
        return summarize_procedural_inventory_counts(self._win.project_controller.state)

    def _attach_inventory_if_needed(
        self,
        payload: dict[str, Any],
        params: Mapping[str, Any],
        *,
        pockets: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if params.get("_compact_summary_only"):
            payload["_inventory_summary"] = self._build_scene_inventory_summary()
            return
        if not params.get("_include_inventory"):
            return
        cur_rev = int(self._win.session.scene_revision)
        cached_revs = params.get("_cached_revisions")
        cached_key = params.get("_cached_scene_key")
        if (
            not pockets
            and cached_key == self._current_scene_key()
            and isinstance(cached_revs, (list, tuple))
            and cur_rev in cached_revs
        ):
            payload["_inventory_reused_revision"] = cur_rev
            return
        payload["_inventory_items"] = serialize_snapshot_items(self._build_scene_snapshot(pockets=pockets))

    def _current_map_name(self) -> str:
        if self._win.session.is_vmf_overlay_mode and self._win.scene_controller.vmf_backend is not None:
            return str(self._win.scene_controller.vmf_backend.base_data.scene_name)
        return str(self._win.project_controller.state.map_name)

    def _current_revision_id(self) -> str:
        tok = self._win.session.active_revision_token
        return ":".join(str(getattr(part, "value", part)) for part in tok)

    def _world_bounds_xy(self) -> tuple[float, float, float, float]:
        if self._win.session.is_vmf_overlay_mode and self._win.scene_controller.vmf_backend is not None:
            b = self._win.scene_controller.vmf_backend.surface.bounds
            return (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
        st = self._win.project_controller.state
        return (-0.5 * float(st.map_width_hu), 0.5 * float(st.map_width_hu), -0.5 * float(st.map_height_hu), 0.5 * float(st.map_height_hu))

    def _active_procedural_selections(self) -> list[Any]:
        vp = self._win.viewport_3d
        if vp is not None and self._win.map_stack.currentWidget() is vp:
            return list(vp._multi_selection) or ([vp.selection] if vp.selection is not None else [])
        ed = self._win.map_editor
        return list(ed._multi_selection) or ([ed.selection] if ed.selection is not None else [])

    # ------------------------------------------------------------------ Socket Event Handlers

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            self._buffers[sock] = bytearray()
            sock.readyRead.connect(lambda s=sock: self._on_socket_ready_read(s))
            sock.disconnected.connect(lambda s=sock: self._on_socket_disconnected(s))

    def _on_socket_disconnected(self, sock: QTcpSocket) -> None:
        self._buffers.pop(sock, None)
        sock.deleteLater()

    def _send_reply(self, sock: QTcpSocket, payload: Mapping[str, Any], *, close_after: bool = False) -> None:
        try:
            sock.write(encode_bridge_line(payload))
            sock.flush()
            if close_after:
                sock.disconnectFromHost()
        except Exception:
            pass

    def _on_socket_ready_read(self, sock: QTcpSocket) -> None:
        buf = self._buffers.get(sock)
        if buf is None:
            return
        buf.extend(bytes(sock.readAll()))
        if len(buf) > MAX_BRIDGE_MESSAGE_BYTES:
            self._send_reply(
                sock,
                {"ok": False, "error_code": ERR_INVALID_REQUEST, "error": "Request exceeded maximum frame size"},
                close_after=True,
            )
            buf.clear()
            return
        while (nl := buf.find(b"\n")) >= 0:
            raw_line = bytes(buf[:nl])
            del buf[: nl + 1]
            if not raw_line.strip():
                continue
            reply = self.handle_request_line(raw_line)
            self._send_reply(sock, reply, close_after=(reply.get("error_code") == ERR_AUTH_FAILED))

    # ------------------------------------------------------------------ Request Dispatch

    def handle_request_line(self, raw_line: bytes) -> dict[str, Any]:
        """Parse, authenticate, gesture-guard, and execute one bridge JSON line."""

        try:
            req = decode_bridge_line(raw_line)
        except Exception as exc:
            return {"ok": False, "id": None, "error_code": ERR_INVALID_REQUEST, "error": f"Malformed JSON frame: {exc}"}

        req_id = req.get("id")
        if not verify_auth_token(req.get("auth_token"), self._auth_token):
            return {"ok": False, "id": req_id, "error_code": ERR_AUTH_FAILED, "error": "Invalid or missing auth_token."}

        method = str(req.get("method") or "").strip()
        params = req.get("params")
        if not method or not isinstance(params, Mapping):
            return {"ok": False, "id": req_id, "error_code": ERR_INVALID_REQUEST, "error": "Expected string 'method' and object 'params'."}

        is_write = (
            method in WRITE_BRIDGE_METHODS
            and not (method == "history" and str(params.get("action") or "").strip().lower() == "list_checkpoints")
        ) or (
            method == "audit_and_compile" and bool(params.get("run_compile") or params.get("capture_ingame"))
        )
        if is_write and self._studio_locked_by_user:
            locked_reply = {
                "ok": False,
                "id": req_id,
                "error_code": ERR_LOCKED_BY_USER,
                "error": "Studio is manually locked by the user ([Lock] active); write MCP operations are paused.",
            }
            self._record_action(method, params, locked_reply, elapsed_ms=0.0)
            return locked_reply
        if is_write and self.has_blocking_studio_activity():
            return {
                "ok": False,
                "id": req_id,
                "error_code": ERR_BUSY_ACTIVE_GESTURE,
                "error": "Studio is busy with an active user drag gesture, modal dialog, or background I/O.",
            }

        t_class = classify_bridge_timeout(method, params)
        self._active_tool = method
        self._active_timeout_class = t_class.value
        self._active_wine_bake_hint = is_wine_bake_request(method, params, t_class)
        self._emit_activity_status()
        t0 = time.perf_counter()
        try:
            data = self.dispatch_method(method, params)
            reply: dict[str, Any] = {"ok": bool(data.get("ok", True)), "id": req_id, "data": data}
        except BatchValidationError as berr:
            reply = {"ok": False, "id": req_id, "error_code": berr.code, "data": berr.to_dict(), "error": str(berr)}
        except KeyError as exc:
            reply = {"ok": False, "id": req_id, "error_code": ERR_UNKNOWN_METHOD, "error": f"Unknown bridge method: {exc}"}
        except Exception as exc:
            reply = {
                "ok": False,
                "id": req_id,
                "error_code": ERR_INTERNAL,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(limit=6),
            }
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._active_tool = ""
            self._active_timeout_class = ""
            self._active_wine_bake_hint = False
            self._emit_activity_status()
            self._emit_save_state()
        self._record_action(method, params, reply, elapsed_ms=elapsed_ms)
        return reply

    def dispatch_method(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        """Dispatch an already-authenticated bridge method directly on the Qt main thread."""

        if method == "bridge_status":
            return self.get_bridge_status()
        if method == "get_live_context":
            ctx = self.get_live_context(include_geometry_lists=bool(params.get("_include_geometry_lists", True)))
            self._attach_inventory_if_needed(ctx, params)
            return ctx
        if method == "focus_or_select":
            return self.focus_or_select(params)
        if method == "apply_scene_batch":
            res = self.apply_scene_batch(params)
            if params.get("_compiled_off_gui") and isinstance(res, dict):
                res["compiled_off_gui"] = True
            return res
        if method == "capture_live_views":
            cap = capture_live_studio_views(
                self._win,
                include_current_view=bool(params.get("include_current_view", True)),
                cameras=params.get("cameras") or (),
                width=int(params["width"]) if params.get("width") is not None else None,
                height=int(params["height"]) if params.get("height") is not None else None,
                preset=str(params.get("preset") or "fast_agent"),
                z_cutaway=params.get("z_cutaway"),
                collision_ghost=params.get("collision_ghost"),
                output_dir=params.get("output_dir"),
                include_chalk_overlay=bool(params.get("include_chalk_overlay", True)),
                in_game=params.get("in_game"),
            )
            cap["scene_revision"] = int(self._win.session.scene_revision)
            cap["scene_key"] = f"{self._current_workflow_mode()}:{self._current_document_path() or self._current_map_name()}"
            return cap
        if method == "probe_tactics_and_vehicle":
            return self.probe_tactics_and_vehicle(params)
        if method == "read_resource":
            return self.read_resource(str(params.get("uri") or ""), metadata_only=bool(params.get("metadata_only", False)))
        if method == "load_or_generate":
            res = live_load_or_generate_seamless(self._win, params)
            self._on_session_changed(self._win.session)
            return res
        if method == "promote_to_vmf_overlay":
            return self.promote_to_vmf_overlay(params)
        if method == "get_scene_and_pockets":
            res = live_get_scene_and_pockets(self._win)
            res["scene_revision"] = int(self._win.session.scene_revision)
            self._attach_inventory_if_needed(res, params, pockets=res.get("pockets") or ())
            return res
        if method == "import_glb":
            if params.get("_precompiled_bundle_path"):
                return live_register_precompiled_glb_mprefab(
                    self._win, params, place_fn=live_place_or_hot_reload_mprefab
                )
            return live_import_glb(self._win, params)
        if method == "place_or_hot_reload_mprefab":
            res = live_place_or_hot_reload_mprefab(self._win, params)
            if params.get("_compiled_off_gui") and isinstance(res, dict):
                res["compiled_off_gui"] = True
            return res
        if method == "render_visual_sheet":
            return live_render_visual_sheet(self._win, params)
        if method == "audit_and_compile":
            return self.audit_live_scene(params)
        if method == "export_blockout_glb":
            return live_export_blockout_glb(self._win, params)
        if method == "run_studio_guardians":
            res = live_run_studio_guardians(self._win, params)
            if self._win.viewport_3d is not None and isinstance(res, Mapping):
                self._win.viewport_3d.canvas._collab_overlay_3d.set_clearance_guardian_result(res)
            return res
        if method == "save_checkpoint":
            return self.save_checkpoint(params)
        if method == "clear_chalk_annotations":
            return self.clear_chalk_annotations(params)
        if method == "simulate_io_logic":
            return self.simulate_io_logic(params)
        if method == "sample_surface":
            return live_sample_surface(self._win, params, world_bounds_xy=self._world_bounds_xy())
        if method == "history":
            return live_history_op(self._win, params, current_revision_id=self._current_revision_id)
        raise KeyError(method)

    # ------------------------------------------------------------------ Core Live Bridge Methods

    def get_bridge_status(self) -> dict[str, Any]:
        """Return live Studio status, workflow mode, dirty state, revision ID, and GL renderer."""

        sess = self._win.session
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "workflow": self._current_workflow_mode(),
            "document_path": self._current_document_path(),
            "map_name": self._current_map_name(),
            "is_dirty": bool(sess.is_dirty),
            "has_unsaved_changes": bool(sess.is_dirty),
            "scene_revision": int(sess.scene_revision),
            "last_saved_revision": sess.last_saved_revision,
            "overlay_path": str(sess.overlay_path) if sess.overlay_path else None,
            "revision_id": self._current_revision_id(),
            "timeout_classes": {k.value: float(v) for k, v in BRIDGE_TIMEOUT_SECONDS.items()},
            "gl_renderer": read_window_gl_renderer(self._win),
            "game_dir": self._current_game_dir(),
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "has_active_gesture": bool(self.has_blocking_studio_activity()),
            "studio_locked_by_user": bool(self._studio_locked_by_user),
            "pid": os.getpid(),
            "port": self.port,
            "protocol_version": BRIDGE_PROTOCOL_VERSION,
        }

    def get_live_context(self, *, include_geometry_lists: bool = True) -> dict[str, Any]:
        """Read full live viewport context (camera, crosshair raycast, selections, symmetry, cordon, quick-hide, cutaway)."""

        w = self._win
        sess = w.session
        zc = w._studio_tabs.z_cutaway_controller.state
        cutaway_dict = {
            "enabled": bool(zc.enabled),
            "cut_z_hu": float(zc.cut_z_hu),
            "min_z_hu": float(zc.min_z_hu),
            "max_z_hu": float(zc.max_z_hu),
        }
        vp = w.viewport_3d
        ghost_active = bool(vp is not None and getattr(getattr(vp.canvas, "_collision_ghost_3d", None), "evaluation", None) is not None)
        be = w.scene_controller.vmf_backend if sess.is_vmf_overlay_mode else None
        tr = w.project_controller.terrain_result
        hf = tr.heightfield if (be is None and tr is not None) else None
        return build_live_context_payload(
            mode=self._current_workflow_mode(),
            document_path=self._current_document_path(),
            map_name=self._current_map_name(),
            is_dirty=bool(sess.is_dirty),
            revision_id=self._current_revision_id(),
            scene_revision=int(sess.scene_revision),
            last_saved_revision=sess.last_saved_revision,
            overlay_path=str(sess.overlay_path) if sess.overlay_path else None,
            camera=read_live_camera_dict(w),
            bounds_xy=self._world_bounds_xy(),
            vmf_backend=be,
            project_state=None if be is not None else w.project_controller.state,
            heightfield=hf,
            selected_vmf_refs=w.scene_controller.selected_refs if be is not None else (),
            selected_procedural=() if be is not None else self._active_procedural_selections(),
            mirror_axis=w.workspace.vmf_editing.empires.mirror_axis if be is not None else None,
            z_cutaway=cutaway_dict,
            collision_ghost_active=ghost_active,
            chalk_annotations=w.workspace.chalk_annotations.to_context_dict(),
            studio_locked_by_user=bool(getattr(self, "_studio_locked_by_user", False)),
            bake_status_fn=get_mprefab_bake_status,
            stock_prop_bake_status_fn=get_stock_prop_bake_status,
            bridge=build_live_bridge_header(self),
            include_geometry_lists=include_geometry_lists,
        )

    def clear_chalk_annotations(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Clear active volatile 3D chalk annotations (all or matching IDs/labels/colors)."""

        p = params if isinstance(params, Mapping) else {}
        selector = p.get("ids") or p.get("annotation_ids") or p.get("colors") or p.get("selector")
        cleared = self._win.workspace.chalk_annotations.clear(True if selector is None else selector)
        if self._win.viewport_3d is not None:
            self._win.viewport_3d.canvas.update()
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "cleared_ids": cleared,
            "cleared_count": len(cleared),
            "annotations_revision": int(self._win.workspace.chalk_annotations.annotations_revision),
        }

    def focus_or_select(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Select unified refs, jump 2D/3D camera to coord/sector/ref, and toggle Z-Cutaway or Collision Ghost."""

        return live_focus_or_select(
            self._win,
            params,
            world_bounds_xy=self._world_bounds_xy(),
            get_live_context=lambda: self.get_live_context(include_geometry_lists=False),
        )

    def _build_scene_snapshot(self, *, pockets: Sequence[Mapping[str, Any]] = ()):
        return build_live_scene_snapshot(
            self._win,
            document_path=self._current_document_path(),
            pockets=pockets,
        )

    def _finish_batch_payload(self, workflow: str, summary: str, step_results: list[dict[str, Any]], before_snap: Any, before_vis: int) -> dict[str, Any]:
        return finish_live_batch_payload(
            self._win,
            workflow,
            summary,
            step_results,
            before_snap,
            before_vis,
            revision_id=self._current_revision_id(),
            document_path=self._current_document_path(),
        )

    def promote_to_vmf_overlay(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Deterministically export the active procedural project to VMF and switch Studio live to ``vmf_overlay``."""

        res = live_promote_to_vmf_overlay(self._win, params)
        self._on_session_changed(self._win.session)
        return res

    def apply_scene_batch(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Validate & commit a multi-step ACID scene batch (+ optional Stage 5D pipeline) as 1 Undo step."""

        return run_live_scene_batch(self, params)

    def _prewarm_batch_scaled_mprefabs_vmf(self, doc: Any, step_results: Sequence[Mapping[str, Any]]) -> None:
        prewarm_batch_scaled_mprefabs_vmf(self._win, doc, step_results)

    def _prewarm_batch_scaled_mprefabs_procedural(self, state: Any, step_results: Sequence[Mapping[str, Any]]) -> None:
        prewarm_batch_scaled_mprefabs_procedural(self._win, state, step_results)

    def _prewarm_batch_scaled_props_vmf(self, be: Any, step_results: Sequence[Mapping[str, Any]]) -> None:
        prewarm_batch_scaled_props_vmf(self._win, be, step_results)

    def _prewarm_batch_scaled_props_procedural(self, state: Any, step_results: Sequence[Mapping[str, Any]]) -> None:
        prewarm_batch_scaled_props_procedural(self._win, state, step_results)

    def probe_tactics_and_vehicle(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Run deterministic Empires vehicle/infantry drive simulation, build probes & check audit."""

        w = self._win
        is_vmf = w.session.is_vmf_overlay_mode
        be = w.scene_controller.vmf_backend if is_vmf else None
        st = None if is_vmf else w.project_controller.state
        tr = None if is_vmf else w.project_controller.terrain_result
        res = probe_tactics_and_vehicle(
            vmf_backend=be,
            project_state=st,
            terrain_result=tr,
            start_xy=params.get("start_xy"),
            goal_xy=params.get("goal_xy"),
            waypoints=params.get("waypoints") or (),
            unit=str(params.get("unit") or params.get("vehicle_id") or "nf_heavy"),
            max_time_s=float(params.get("max_time_s", 90.0)),
            goal_tolerance_hu=float(params.get("goal_tolerance_hu", 160.0)),
            build_probes=params.get("build_probes") or (),
            include_check_report=bool(params.get("include_check_report", True)),
            spatial_cache=w.session.spatial_probe_cache,
            force_recompute=bool(params.get("force_recompute", False)),
            scene_revision=w.session.scene_revision,
        )
        res["execution_mode"] = "live_gui"
        if w.viewport_3d is not None:
            w.viewport_3d.canvas._collab_overlay_3d.set_vehicle_probe_result(res)
        return res

    def save_checkpoint(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Atomically persist active overlay/project state and optional named checkpoint snapshot."""

        w = self._win
        sess = w.session
        label = params.get("checkpoint_label")
        raw_path = params.get("overlay_path") or params.get("path")
        target = Path(str(raw_path)).expanduser().resolve() if raw_path else None
        if sess.is_vmf_overlay_mode and w.scene_controller.vmf_backend is not None:
            res = w.scene_controller.save_checkpoint(path=target, checkpoint_label=str(label) if label else None)
        else:
            res = w.project_controller.save_checkpoint(path=target, checkpoint_label=str(label) if label else None)
        w._refresh()
        snap_note = f" + checkpoint '{res['checkpoint_label']}'" if res.get("checkpoint_label") else ""
        w.statusBar().showMessage(f"Saved overlay atomically{snap_note}.", 3500)
        res["execution_mode"] = "live_gui"
        res["revision_id"] = self._current_revision_id()
        res["timeout_class"] = classify_bridge_timeout("save_checkpoint", params).value
        return res

    def audit_live_scene(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Run live check/audit report (+ optional zero-disk-I/O compile snapshot) on the open Studio scene."""
        return build_live_audit_and_compile_payload(self._win, params)

    def read_resource(self, uri: str, *, metadata_only: bool = False) -> dict[str, Any]:
        """Serve read-only ``mapire://...`` MCP resources directly from live Studio state."""

        if parse_resource_uri_params(uri).base_uri == "mapire://scene/objects":
            return live_read_scene_objects(self._win, uri, world_bounds_xy=self._world_bounds_xy())
        return live_read_resource(self._win, uri, metadata_only=metadata_only)

    def simulate_io_logic(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Deterministically dry-run Source 2013 entity I/O logic on the active live Studio scene."""

        w = self._win
        is_vmf = w.session.is_vmf_overlay_mode and w.scene_controller.vmf_backend is not None
        ents = (
            extract_sim_entities_from_vmf_backend(w.scene_controller.vmf_backend)
            if is_vmf
            else extract_sim_entities_from_procedural_state(w.project_controller.state)
        )
        res = simulate_io_logic(
            ents,
            params.get("stimuli"),
            max_events=int(params.get("max_events", DEFAULT_MAX_EVENTS)),
            auto_advance_timers=bool(params.get("auto_advance_timers", True)),
            horizon_sec=float(params["horizon_sec"]) if params.get("horizon_sec") is not None else None,
            assertions=params.get("assertions") or (),
        )
        res["execution_mode"] = "live_gui"
        res["entity_source"] = "vmf_overlay_live" if is_vmf else "procedural_live"
        return res

    def build_agent_scene_dossier_text(self) -> str:
        """Build the copy-pasteable Markdown + JSON Agent Scene Dossier for ``Ctrl+K``."""

        return live_build_agent_scene_dossier_text(
            self._win,
            get_live_context=self.get_live_context,
            get_bridge_status=self.get_bridge_status,
        )


def copy_agent_scene_dossier_to_clipboard(window: MainWindow) -> str:
    """Copy the current live Studio Agent Scene Dossier to the system clipboard and return its text."""

    dossier = window.live_bridge.build_agent_scene_dossier_text()
    clipboard = QApplication.clipboard()
    if clipboard is not None:
        clipboard.setText(dossier)
    window.statusBar().showMessage(
        f"Copied Agent Scene Dossier ({len(dossier)} chars) to clipboard — paste directly into your coding agent.",
        4000,
    )
    return dossier


__all__ = [
    "StudioLiveBridge",
    "copy_agent_scene_dossier_to_clipboard",
]
