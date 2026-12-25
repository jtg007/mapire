"""Dual-Mode Live-GUI + Headless-Warm router for Mapire MCP tools & resources (Etappe 1.1–1.3).

Automatically detects an authenticated running Mapire Studio instance via
``core/live_bridge_protocol.py`` (matching ``document_path`` or the active Studio) and
routes tool/resource calls over local ``127.0.0.1`` TCP. When no Studio is open (or when
``execution_mode="headless"``), falls back seamlessly to ``WarmMapireSession`` with full
support for all 11 MCP tools and 6 ``mapire://`` read-only resources.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

from core.agent_batch_catalog import serialize_batch_ops_catalog
from core.agent_context import build_live_context_payload
from core.agent_guardians import format_compact_guardians_payload
from core.agent_resources import parse_resource_uri, parse_resource_uri_params, serialize_zones_catalog
from core.agent_scene_batch import BatchValidationError
from core.live_bridge_protocol import (
    BRIDGE_TIMEOUT_SECONDS,
    BridgeConnectionClient,
    ERR_NO_LIVE_STUDIO,
    LiveSessionCache,
    StudioSessionManifest,
    discover_live_sessions,
    resolve_bridge_timeout_s,
    select_matching_session,
    send_bridge_request,
)
from core.scene.vmf_object_adapters import describe_vmf_object
from core.scene.vmf_selection import VmfSelectionRef
from core.scene_snapshot import (
    build_procedural_inventory_snapshot,
    build_vmf_inventory_snapshot,
    summarize_procedural_inventory_counts,
    summarize_vmf_inventory_counts,
)
from tools.mcp_catalog_service import (
    attach_fgd_schema_to_live_guardians,
    enrich_live_catalog_resource_off_gui,
)
from tools.mcp_delta_tracker import McpDeltaTracker, build_compact_focus_receipt, snapshot_from_payload_inventory
from tools.mcp_glb_ops import headless_import_glb
from tools import mcp_parity_ops as _mp
from tools import mcp_query_ops as _mq
from tools.mcp_promote_ops import headless_load_or_generate_seamless
from tools.mcp_router_headless import (
    enrich_mprefab_catalog_off_gui,
    headless_apply_scene_batch,
    headless_capture_live_views,
    headless_export_blockout_glb,
    headless_patch_bsp_entities,
    headless_probe_tactics,
    headless_run_studio_guardians,
    headless_save_checkpoint,
    headless_simulate_io_logic,
    read_headless_resource,
)
from tools.mcp_warm_session import REPO_ROOT, WarmMapireSession
from ui.command_palette_service import parse_minimap_sector_query
from ui.mprefab_service import MprefabLibraryService, get_mprefab_bake_status, get_stock_prop_bake_status

_TOOL_TO_BRIDGE_METHOD: dict[str, str] = {
    "mapire_load_or_generate": "load_or_generate",
    "mapire_get_scene_and_pockets": "get_scene_and_pockets",
    "mapire_import_glb": "import_glb",
    "mapire_place_or_hot_reload_mprefab": "place_or_hot_reload_mprefab",
    "mapire_render_visual_sheet": "render_visual_sheet",
    "mapire_audit_and_compile": "audit_and_compile",
    "mapire_bridge_status": "bridge_status",
    "mapire_get_live_context": "get_live_context",
    "mapire_focus_or_select": "focus_or_select",
    "mapire_apply_scene_batch": "apply_scene_batch",
    "mapire_export_blockout_glb": "export_blockout_glb",
    "mapire_scale_prop": "apply_scene_batch",
    "mapire_capture_live_views": "capture_live_views",
    "mapire_probe_tactics_and_vehicle": "probe_tactics_and_vehicle",
    "mapire_run_studio_guardians": "run_studio_guardians",
    "mapire_save_checkpoint": "save_checkpoint",
    "mapire_patch_bsp_entities": "patch_bsp_entities",
    "mapire_simulate_io_logic": "simulate_io_logic",
    "mapire_sample_surface": "sample_surface",
    "mapire_history": "history",
}


class MapireMcpRouter:
    """Dual-mode dispatcher routing MCP tools/resources between Live Studio GUI and Headless Warm RAM."""

    def __init__(
        self,
        session: WarmMapireSession | None = None,
        *,
        sessions_dir: Path | str | None = None,
        default_execution_mode: str | None = None,
        bridge_timeout_s: float | None = None,
        catalog_cache_dir: Path | str | None = None,
        use_catalog_disk_cache: bool = True,
        glb_compile_runner: Any = None,
    ) -> None:
        self._session_instance: WarmMapireSession | None = session
        self._live_mprefab_service: MprefabLibraryService | None = None
        self._glb_compile_runner: Any = glb_compile_runner
        self._sessions_dir = Path(sessions_dir) if sessions_dir is not None else None
        self._session_cache = LiveSessionCache(sessions_dir=self._sessions_dir)
        self._bridge_client = BridgeConnectionClient()
        self._catalog_cache_dir = Path(catalog_cache_dir) if catalog_cache_dir is not None else None
        self._use_catalog_disk_cache = bool(use_catalog_disk_cache)
        env_mode = os.environ.get("MAPIRE_MCP_EXECUTION_MODE", "").strip().lower()
        self._default_mode = (default_execution_mode or env_mode or "auto").strip().lower()
        self._bridge_timeout_s = float(bridge_timeout_s) if bridge_timeout_s is not None else None
        # Headless virtual camera & view toggles for focus_or_select / get_live_context.
        self._headless_camera: dict[str, Any] = {
            "is_3d_active": True,
            "eye_hu": [0.0, -8000.0, 5000.0],
            "target_hu": [0.0, 0.0, 300.0],
            "forward": [0.0, 0.8588, -0.5123],
            "yaw": 0.0,
            "pitch": 30.8,
            "distance_hu": 9314.5,
            "fov": 55.0,
        }
        self._headless_cutaway: dict[str, Any] = {"enabled": False, "cut_z_hu": 512.0}
        self._headless_collision_ghost: bool = False
        self._headless_selected_procedural: list[Any] = []
        self._delta_tracker = McpDeltaTracker()
        self._last_guardian_summary: dict[str, Any] | None = None

    @property
    def delta_tracker(self) -> McpDeltaTracker:
        return self._delta_tracker

    @property
    def has_headless_session(self) -> bool:
        return self._session_instance is not None

    @property
    def session(self) -> WarmMapireSession:
        if self._session_instance is None:
            self._session_instance = WarmMapireSession()
        return self._session_instance

    @property
    def _session(self) -> WarmMapireSession:
        return self.session

    @_session.setter
    def _session(self, value: WarmMapireSession | None) -> None:
        self._session_instance = value

    def _live_fallback_game_dir(self, manifest: StudioSessionManifest | None) -> str | Path | None:
        if manifest is not None and manifest.game_dir:
            return manifest.game_dir
        if self._session_instance is not None:
            return self._session_instance._coordinator.session.game_dir
        return None

    def dispose(self) -> None:
        self._bridge_client.close()
        self._session_cache.invalidate()
        if self._session_instance is not None:
            self._session_instance.dispose()

    # ------------------------------------------------------------------ Live Session Discovery

    def _find_live_manifest(
        self,
        document_path: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> StudioSessionManifest | None:
        return self._session_cache.select_session(document_path=document_path, force_refresh=force_refresh)

    def _resolve_execution_mode(self, raw_mode: Any) -> str:
        mode = str(raw_mode or self._default_mode or "auto").strip().lower()
        if mode not in ("auto", "live", "headless"):
            raise ValueError(f"Unsupported execution_mode {raw_mode!r}; expected 'auto', 'live', or 'headless'.")
        return mode

    def _call_live_bridge(
        self,
        manifest: StudioSessionManifest,
        method: str,
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        eff_timeout = resolve_bridge_timeout_s(method, params, timeout_override_s=self._bridge_timeout_s)
        try:
            reply = self._bridge_client.send_request(manifest, method, params, timeout_s=eff_timeout)
        except (ConnectionError, OSError, TimeoutError):
            self._bridge_client.close()
            self._session_cache.invalidate()
            raise
        if not reply.get("ok"):
            data = reply.get("data")
            if isinstance(data, dict):
                out = dict(data)
                out.setdefault("ok", False)
                if reply.get("error_code") and "error_code" not in out:
                    out["error_code"] = reply["error_code"]
                if reply.get("error") and "error" not in out:
                    out["error"] = reply["error"]
                return out
            return {
                "ok": False,
                "execution_mode": "live_gui",
                "error_code": reply.get("error_code", "STUDIO_ERROR"),
                "error": str(reply.get("error") or "Live Studio request failed"),
            }
        data = reply.get("data")
        return dict(data) if isinstance(data, dict) else {"ok": True, "data": data}

    # ------------------------------------------------------------------ Tool Dispatch

    def call_tool(self, name: str, raw_args: Mapping[str, Any]) -> dict[str, Any]:
        if name not in _TOOL_TO_BRIDGE_METHOD:
            raise KeyError(f"Unknown tool: {name}")
        args = dict(raw_args)
        exec_mode = self._resolve_execution_mode(args.pop("execution_mode", None))
        doc_hint = args.pop("document_path", None)
        if name == "mapire_patch_bsp_entities":
            return headless_patch_bsp_entities(args)
        if name == "mapire_simulate_io_logic" and any(args.get(k) is not None for k in ("entities", "overlay_path", "bsp_path")):
            return headless_simulate_io_logic(self._session, args)
        if name == "mapire_scale_prop":
            op_obj: dict[str, Any] = {"op": "scale_prop", "scale": args.get("scale")}
            for k in ("item_id", "object_id", "prop_id", "id", "item_ids", "object_ids", "ids"):
                if args.get(k) is not None:
                    op_obj[k] = args[k]
            name = "mapire_apply_scene_batch"
            args = {"operations": [op_obj], "summary": str(args.get("summary") or "Scale stock prop")}
        if doc_hint is None and name == "mapire_load_or_generate":
            doc_hint = args.get("project_path")

        # Extract Etappe 2B/5B transport-diet controls cleanly before dispatch.
        since_rev = args.pop("since_revision", None) if name in ("mapire_get_live_context", "mapire_get_scene_and_pockets") else None
        full_snap = bool(args.pop("full_snapshot", False)) if name in ("mapire_get_live_context", "mapire_get_scene_and_pockets") else False
        compact_inline = bool(args.pop("compact_inline", True)) if name == "mapire_get_live_context" else False
        focus_bounds = args.pop("focus_bounds_hu", None) if name in ("mapire_get_live_context", "mapire_get_scene_and_pockets") else None
        focus_radius = args.pop("focus_radius_hu", None) if name in ("mapire_get_live_context", "mapire_get_scene_and_pockets") else None
        compact_receipt = bool(args.pop("compact_receipt", True)) if name == "mapire_apply_scene_batch" else True
        skip_unchanged = bool(args.pop("skip_unchanged", True)) if name == "mapire_capture_live_views" else True
        full_guardian_report = bool(args.pop("full_report", False)) if name == "mapire_run_studio_guardians" else False
        compact_guardians = (not full_guardian_report) and bool(args.pop("compact_inline", True)) if name == "mapire_run_studio_guardians" else False
        inline_img_opts, capture_views_opt = _mq.extract_capture_and_image_opts(name, args)

        summary_only = (
            name == "mapire_get_live_context"
            and compact_inline
            and not full_snap
            and since_rev is None
            and focus_bounds is None
            and focus_radius is None
        )
        routed_live = False
        live_manifest: StudioSessionManifest | None = None
        raw_res: dict[str, Any] | None = None
        if exec_mode != "headless":
            manifest = self._find_live_manifest(
                document_path=doc_hint,
                force_refresh=(name == "mapire_bridge_status"),
            )
            if manifest is not None:
                live_manifest = manifest
                live_args, early_resp = _mp.prepare_live_tool_args_off_gui(
                    name, args, delta_tracker=self._delta_tracker, summary_only=summary_only,
                    full_snap=full_snap, focus_bounds=focus_bounds, focus_radius=focus_radius,
                    game_dir=self._live_fallback_game_dir(manifest), use_disk_cache=self._use_catalog_disk_cache,
                    cache_dir=self._catalog_cache_dir, mprefab_service=self._get_live_mprefab_service(),
                    repo_root=REPO_ROOT, glb_compile_runner=self._glb_compile_runner,
                )
                if early_resp is not None:
                    return early_resp
                try:
                    raw_res = self._call_live_bridge(manifest, _TOOL_TO_BRIDGE_METHOD[name], live_args)
                    routed_live = True
                except (ConnectionError, OSError, TimeoutError) as exc:
                    if exec_mode == "live":
                        return {
                            "ok": False,
                            "error_code": ERR_NO_LIVE_STUDIO,
                            "error": f"Failed to reach live Mapire Studio on port {manifest.port}: {exc}",
                        }
            elif exec_mode == "live":
                return {
                    "ok": False,
                    "error_code": ERR_NO_LIVE_STUDIO,
                    "error": "No running authenticated Mapire Studio instance found for execution_mode='live'.",
                }

        if not routed_live:
            raw_res = self._call_headless(name, args, include_geometry_lists=(not summary_only))

        assert raw_res is not None
        if name == "mapire_focus_or_select":
            return build_compact_focus_receipt(raw_res)
        if name in ("mapire_get_live_context", "mapire_get_scene_and_pockets") and raw_res.get("ok", True):
            if name == "mapire_get_live_context" and raw_res.get("last_guardian_summary") is None and self._last_guardian_summary is not None:
                raw_res["last_guardian_summary"] = dict(self._last_guardian_summary)
            if summary_only:
                inv_summary = (
                    raw_res.pop("_inventory_summary", None)
                    if routed_live
                    else self._build_headless_inventory_summary()
                )
                if isinstance(inv_summary, Mapping):
                    return self._delta_tracker.build_compact_inline_from_summary(raw_res, inv_summary)
            if routed_live:
                sc_key = self._scene_key_from_payload(raw_res)
                sc_rev = int(raw_res.get("scene_revision") or 0)
                reused_rev = raw_res.pop("_inventory_reused_revision", None)
                snap = (
                    self._delta_tracker.get_cached_snapshot(sc_key, int(reused_rev))
                    if reused_rev is not None
                    else None
                )
                if snap is None:
                    snap = snapshot_from_payload_inventory(raw_res, scene_key=sc_key, scene_revision=sc_rev)
            else:
                pockets = raw_res.get("pockets") or ()
                sc_key = self._headless_scene_key()
                sc_rev = int(self._session._coordinator.session.scene_revision)
                snap = None if pockets else self._delta_tracker.get_cached_snapshot(sc_key, sc_rev)
                if snap is None:
                    snap = self._build_headless_snapshot(pockets=pockets)
            return self._delta_tracker.apply_delta_or_focus(
                name,
                raw_res,
                snap,
                since_revision=since_rev,
                full_snapshot=full_snap,
                compact_inline=compact_inline,
                focus_bounds_hu=focus_bounds,
                focus_radius_hu=focus_radius,
            )
        if name == "mapire_apply_scene_batch":
            if routed_live:
                raw_res = _mp.attach_fgd_schema_to_live_batch_receipt(
                    raw_res,
                    game_dir=self._live_fallback_game_dir(live_manifest),
                    use_disk_cache=self._use_catalog_disk_cache,
                    cache_dir=self._catalog_cache_dir,
                )
            is_dry_run = bool(raw_res.get("dry_run"))
            if (
                not is_dry_run
                and raw_res.get("ok")
                and not raw_res.get("rolled_back")
                and isinstance(raw_res.get("guardians"), Mapping)
                and isinstance(raw_res["guardians"].get("summary"), Mapping)
            ):
                self._last_guardian_summary = dict(raw_res["guardians"]["summary"])
            receipt = self._delta_tracker.build_batch_receipt(
                raw_res,
                before_snapshot=raw_res.pop("_before_snapshot", None),
                after_snapshot=raw_res.pop("_after_snapshot", None),
                compact_receipt=compact_receipt,
                symmetry_ok=raw_res.get("symmetry_ok"),
                vis_splitter_delta=raw_res.get("vis_splitter_delta"),
                record_after_snapshot=not is_dry_run,
            )
            return _mq.run_post_batch_capture_views(self, receipt, capture_views_opt, execution_mode=exec_mode, document_path=doc_hint)
        if name == "mapire_capture_live_views" and raw_res.get("ok", True):
            sc_key = str(raw_res.get("scene_key") or ("live:scene" if routed_live else self._headless_scene_key()))
            if raw_res.get("scene_revision") is not None:
                sc_rev = int(raw_res["scene_revision"])
            elif self._session_instance is not None:
                sc_rev = int(self._session_instance._coordinator.session.scene_revision)
            else:
                sc_rev = 0
            gated = self._delta_tracker.apply_screenshot_hash_gate(
                raw_res, scene_key=sc_key, scene_revision=sc_rev, skip_unchanged=skip_unchanged,
            )
            return _mq.attach_inline_images_to_capture_payload(gated, **inline_img_opts) if inline_img_opts else gated
        if name == "mapire_render_visual_sheet" and inline_img_opts and raw_res.get("ok", True):
            return _mq.attach_inline_image_to_visual_sheet(raw_res, **inline_img_opts)
        if name == "mapire_run_studio_guardians":
            if routed_live:
                raw_res = attach_fgd_schema_to_live_guardians(
                    raw_res,
                    game_dir=self._live_fallback_game_dir(live_manifest),
                    use_disk_cache=self._use_catalog_disk_cache,
                    cache_dir=self._catalog_cache_dir,
                )
            if raw_res.get("ok") and isinstance(raw_res.get("summary"), Mapping):
                self._last_guardian_summary = dict(raw_res["summary"])
            if compact_guardians and raw_res.get("ok", True):
                return format_compact_guardians_payload(raw_res)
            if full_guardian_report and raw_res.get("ok", True):
                raw_res["compact_inline"] = False
                raw_res["full_report"] = True
            return raw_res
        if name == "mapire_audit_and_compile" and routed_live:
            return _mp.run_off_gui_compile_for_live_audit(
                raw_res,
                args,
                fallback_game_dir=self._live_fallback_game_dir(live_manifest),
            )
        return raw_res

    @staticmethod
    def _scene_key_from_payload(payload: Mapping[str, Any]) -> str:
        wf = str(payload.get("workflow") or payload.get("mode") or "procedural")
        scene_obj = payload.get("scene") if isinstance(payload.get("scene"), Mapping) else {}
        doc = payload.get("document_path") or scene_obj.get("document_path") or payload.get("map_name") or scene_obj.get("map_name") or "scene"
        return f"{wf}:{doc}"

    def _headless_scene_key(self) -> str:
        sess = self._session._coordinator.session
        if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
            be = sess.scene_controller.vmf_backend
            return f"vmf:{sess.active_document_path or be.base_data.scene_name}"
        st = sess.project_controller.state
        return f"proc:{sess.active_document_path or st.map_name}:{st.seed}"

    def _build_headless_snapshot(self, *, pockets: Any = ()):
        sess = self._session._coordinator.session
        if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
            return build_vmf_inventory_snapshot(
                sess.scene_controller.vmf_backend,
                scene_revision=int(sess.scene_revision),
                document_path=str(sess.active_document_path) if sess.active_document_path else None,
            )
        tr = sess.project_controller.terrain_result
        return build_procedural_inventory_snapshot(
            sess.project_controller.state,
            tr.heightfield if tr is not None else None,
            scene_revision=int(sess.scene_revision),
            document_path=str(sess.active_document_path) if sess.active_document_path else None,
            pockets=pockets,
        )

    def _build_headless_inventory_summary(self) -> dict[str, Any]:
        sess = self._session._coordinator.session
        if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
            return summarize_vmf_inventory_counts(sess.scene_controller.vmf_backend)
        return summarize_procedural_inventory_counts(sess.project_controller.state)

    # ------------------------------------------------------------------ Headless Warm Fallback

    def _call_headless(self, name: str, args: dict[str, Any], *, include_geometry_lists: bool = True) -> dict[str, Any]:
        if name == "mapire_bridge_status":
            return self._headless_bridge_status()
        if name == "mapire_get_live_context":
            return self._headless_live_context(include_geometry_lists=include_geometry_lists)
        if name == "mapire_focus_or_select":
            return self._headless_focus_or_select(args)
        if name == "mapire_apply_scene_batch":
            return self._headless_apply_scene_batch(args)
        if name == "mapire_export_blockout_glb":
            return self._headless_export_blockout_glb(args)
        if name == "mapire_capture_live_views":
            return self._headless_capture_live_views(args)
        if name == "mapire_probe_tactics_and_vehicle":
            return self._headless_probe_tactics(args)
        if name == "mapire_run_studio_guardians":
            return self._headless_run_studio_guardians(args)
        if name == "mapire_save_checkpoint":
            return self._headless_save_checkpoint(args)
        if name == "mapire_patch_bsp_entities":
            return headless_patch_bsp_entities(args)
        if name == "mapire_simulate_io_logic":
            return headless_simulate_io_logic(self._session, args)
        if name == "mapire_sample_surface":
            return _mq.headless_sample_surface(self._session, args, bounds_xy=self._headless_bounds_xy())
        if name == "mapire_history":
            return _mq.headless_history_op(self._session, args)
        if name == "mapire_load_or_generate":
            pp = args.get("project_path")
            if pp and str(pp).lower().endswith(".vmf") and args.get("mode") in (None, "open"):
                return self._headless_open_vmf(str(pp), game_dir=args.get("game_dir"))
            return headless_load_or_generate_seamless(
                self._session,
                args,
                headless_camera=self._headless_camera,
            )
        if name == "mapire_get_scene_and_pockets":
            res = self._session.get_scene_and_pockets(**args)
            res.setdefault("execution_mode", "headless_warm")
            return res
        if name == "mapire_import_glb":
            try:
                return headless_import_glb(self._session, args)
            except BatchValidationError as berr:
                err = berr.to_dict()
                err["execution_mode"] = "headless_warm"
                return err
        if name == "mapire_place_or_hot_reload_mprefab":
            mp_raw = str(args.get("mprefab_path") or "")
            if mp_raw.lower().endswith(".glb"):
                glb_res = headless_import_glb(
                    self._session,
                    {
                        "glb_path": mp_raw,
                        "asset_id": args.get("asset_id"),
                        "scale_preset": args.get("scale_preset", "source_52"),
                        "collision_mode": args.get("collision_mode", "auto"),
                        "surfaceprop": args.get("surfaceprop", "concrete"),
                        "studiomdl_executable": args.get("studiomdl_executable"),
                        "place": False,
                    },
                )
                if not glb_res.get("ok"):
                    return glb_res
                args = {
                    k: v
                    for k, v in args.items()
                    if k not in ("asset_id", "scale_preset", "collision_mode", "surfaceprop", "studiomdl_executable")
                }
                args["mprefab_path"] = glb_res["bundle_path"]
            else:
                args = {
                    k: v
                    for k, v in args.items()
                    if k not in ("asset_id", "scale_preset", "collision_mode", "surfaceprop", "studiomdl_executable")
                }
            try:
                res = self._session.place_or_hot_reload_mprefab(**args)
            except BatchValidationError as berr:
                err = berr.to_dict()
                err["execution_mode"] = "headless_warm"
                return err
            res.setdefault("execution_mode", "headless_warm")
            return res
        if name == "mapire_render_visual_sheet":
            if isinstance(args.get("cameras"), (list, tuple)):
                args = {**args, "cameras": [_mq.resolve_headless_camera_spec(self._session, c) if isinstance(c, Mapping) else c for c in args["cameras"]]}
            res = self._session.render_visual_sheet(**args)
            res.setdefault("execution_mode", "headless_warm")
            return res
        if name == "mapire_audit_and_compile":
            res = self._session.audit_and_compile(**args)
            res.setdefault("execution_mode", "headless_warm")
            return res
        raise KeyError(f"Unknown tool: {name}")

    def _headless_open_vmf(self, vmf_path: str, *, game_dir: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        coord = self._session._coordinator
        if game_dir:
            coord.set_game_dir(Path(game_dir))
        p = Path(vmf_path).expanduser()
        resolved = p.resolve() if p.is_absolute() else (self._session._repo_root / p).resolve()
        loaded = coord.vmf_editing.open_scene(resolved, build_preview_package=False)
        be = loaded.backend
        b = be.surface.bounds
        return {
            "ok": True,
            "execution_mode": "headless_warm",
            "mode": "loaded",
            "workflow": "vmf_overlay",
            "map_name": be.base_data.scene_name,
            "document_path": str(resolved),
            "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    def _headless_bridge_status(self) -> dict[str, Any]:
        sess = self._session._coordinator.session
        is_vmf = sess.is_vmf_overlay_mode
        be = sess.scene_controller.vmf_backend if is_vmf else None
        tok = sess.active_revision_token
        rev = ":".join(str(getattr(part, "value", part)) for part in tok)
        live_list = discover_live_sessions(sessions_dir=self._sessions_dir, cleanup_dead=True)
        return {
            "ok": True,
            "execution_mode": "headless_warm",
            "workflow": "vmf_overlay" if is_vmf else "procedural",
            "document_path": str(sess.active_document_path) if sess.active_document_path else None,
            "map_name": be.base_data.scene_name if be is not None else sess.project_controller.state.map_name,
            "is_dirty": bool(sess.is_dirty),
            "has_unsaved_changes": bool(sess.is_dirty),
            "scene_revision": int(sess.scene_revision),
            "last_saved_revision": sess.last_saved_revision,
            "overlay_path": str(sess.overlay_path) if sess.overlay_path else None,
            "revision_id": rev,
            "timeout_classes": {k.value: float(v) for k, v in BRIDGE_TIMEOUT_SECONDS.items()},
            "gl_renderer": "opengl_fbo" if self._session._renderer._gl_available else "software_fallback",
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "live_studios_detected": len(live_list),
        }

    def _headless_bounds_xy(self) -> tuple[float, float, float, float]:
        sess = self._session._coordinator.session
        if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
            b = sess.scene_controller.vmf_backend.surface.bounds
            return (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
        st = sess.project_controller.state
        return (-0.5 * float(st.map_width_hu), 0.5 * float(st.map_width_hu), -0.5 * float(st.map_height_hu), 0.5 * float(st.map_height_hu))

    def _headless_live_context(self, *, include_geometry_lists: bool = True) -> dict[str, Any]:
        sess = self._session._coordinator.session
        is_vmf = sess.is_vmf_overlay_mode
        be = sess.scene_controller.vmf_backend if is_vmf else None
        st = None if is_vmf else sess.project_controller.state
        tr = None if is_vmf else sess.project_controller.terrain_result
        tok = sess.active_revision_token
        rev = ":".join(str(getattr(part, "value", part)) for part in tok)
        ctx = build_live_context_payload(
            mode="vmf_overlay" if is_vmf else "procedural",
            document_path=str(sess.active_document_path) if sess.active_document_path else None,
            map_name=be.base_data.scene_name if be is not None else (st.map_name if st is not None else ""),
            is_dirty=bool(sess.is_dirty),
            revision_id=rev,
            scene_revision=int(sess.scene_revision),
            last_saved_revision=sess.last_saved_revision,
            overlay_path=str(sess.overlay_path) if sess.overlay_path else None,
            camera=self._headless_camera,
            bounds_xy=self._headless_bounds_xy(),
            vmf_backend=be,
            project_state=st,
            heightfield=tr.heightfield if tr is not None else None,
            selected_vmf_refs=sess.scene_controller.selected_refs if is_vmf else (),
            selected_procedural=() if is_vmf else tuple(self._headless_selected_procedural),
            mirror_axis=self._session._coordinator.vmf_editing.empires.mirror_axis if is_vmf else None,
            z_cutaway=self._headless_cutaway,
            collision_ghost_active=self._headless_collision_ghost,
            chalk_annotations=self._session._coordinator.chalk_annotations.to_context_dict(),
            studio_locked_by_user=False,
            bake_status_fn=get_mprefab_bake_status,
            stock_prop_bake_status_fn=get_stock_prop_bake_status,
            bridge={
                "execution_mode": "headless_warm",
                "workflow": "vmf_overlay" if is_vmf else "procedural",
                "pid": os.getpid(),
                "port": None,
                "studio_locked_by_user": False,
                "has_unsaved_changes": bool(sess.is_dirty),
                "last_saved_revision": sess.last_saved_revision,
                "scene_revision": int(sess.scene_revision),
                "overlay_path": str(sess.overlay_path) if sess.overlay_path else None,
                "can_undo": bool(sess.can_undo),
                "can_redo": bool(sess.can_redo),
            },
            last_guardian_summary=self._last_guardian_summary,
            include_geometry_lists=include_geometry_lists,
        )
        ctx["execution_mode"] = "headless_warm"
        return ctx

    def _headless_focus_or_select(self, args: Mapping[str, Any]) -> dict[str, Any]:
        sess = self._session._coordinator.session
        is_vmf = sess.is_vmf_overlay_mode
        be = sess.scene_controller.vmf_backend if is_vmf else None
        if isinstance(args.get("selected_refs"), (list, tuple)):
            if is_vmf and be is not None:
                refs = tuple(
                    VmfSelectionRef(str(r["kind"]), str(r["item_id"]))
                    for r in args["selected_refs"]
                    if isinstance(r, Mapping) and r.get("kind") and r.get("item_id")
                )
                sess.scene_controller.select_refs(refs)
            else:
                self._headless_selected_procedural = [
                    type("_HeadlessSel", (), {"kind": str(r["kind"]), "item_id": str(r["item_id"])})()
                    for r in args["selected_refs"]
                    if isinstance(r, Mapping) and r.get("kind") and r.get("item_id")
                ]
        tgt: list[float] | None = None
        if isinstance(args.get("ref"), Mapping):
            if is_vmf and be is not None:
                vref = VmfSelectionRef(str(args["ref"]["kind"]), str(args["ref"]["item_id"]))
                desc = describe_vmf_object(be, vref)
                if desc is not None:
                    tgt = [round(v, 2) for v in desc.origin]
                if args.get("selected_refs") is None:
                    sess.scene_controller.select_refs((vref,))
            elif str(args["ref"].get("kind", "")).strip().lower() == "convex_brush":
                bid = str(args["ref"].get("item_id", ""))
                br = next((b for b in sess.project_controller.state.convex_brushes if b.brush_id == bid), None)
                if br is not None:
                    tgt = [round(v, 2) for v in br.center_xyz]
                    if args.get("selected_refs") is None:
                        self._headless_selected_procedural = [
                            type("_HeadlessSel", (), {"kind": "convex_brush", "item_id": bid})()
                        ]
        elif args.get("sector"):
            parsed = parse_minimap_sector_query(str(args["sector"]), self._headless_bounds_xy(), default_z=0.0)
            if parsed is not None:
                tgt = [round(v, 2) for v in parsed[1]]
        elif isinstance(args.get("origin_hu"), (list, tuple)) and len(args["origin_hu"]) >= 2:
            raw = args["origin_hu"]
            tgt = [float(raw[0]), float(raw[1]), float(raw[2]) if len(raw) >= 3 else 0.0]

        if tgt is not None:
            yaw = float(args.get("yaw_deg", self._headless_camera["yaw"])) % 360.0
            pitch = max(-80.0, min(88.0, float(args.get("pitch_deg", self._headless_camera["pitch"]))))
            dist = max(160.0, float(args.get("distance_hu", self._headless_camera["distance_hu"])))
            fov = max(20.0, min(110.0, float(args.get("fov_deg", self._headless_camera["fov"]))))
            yr, pr = math.radians(yaw), math.radians(pitch)
            fwd = [math.sin(yr) * math.cos(pr), math.cos(yr) * math.cos(pr), -math.sin(pr)]
            eye = [tgt[i] - fwd[i] * dist for i in range(3)]
            self._headless_camera = {
                "is_3d_active": True,
                "eye_hu": [round(v, 2) for v in eye],
                "target_hu": [round(v, 2) for v in tgt],
                "forward": [round(v, 5) for v in fwd],
                "yaw": round(yaw, 2),
                "pitch": round(pitch, 2),
                "distance_hu": round(dist, 2),
                "fov": round(fov, 2),
            }
        if isinstance(args.get("z_cutaway"), Mapping):
            self._headless_cutaway = {**self._headless_cutaway, **dict(args["z_cutaway"])}
        if isinstance(args.get("collision_ghost"), Mapping):
            self._headless_collision_ghost = bool(args["collision_ghost"].get("enabled", False))
        if args.get("clear_chalk_annotations"):
            self._session._coordinator.chalk_annotations.clear(args["clear_chalk_annotations"])
        ctx = self._headless_live_context(include_geometry_lists=False)
        ctx["focused_xyz"] = [round(v, 2) for v in tgt] if tgt is not None else None
        return ctx

    def _headless_apply_scene_batch(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return headless_apply_scene_batch(
            self._session,
            args,
            build_snapshot=self._build_headless_snapshot,
            scene_key=self._headless_scene_key(),
            catalog_cache_dir=self._catalog_cache_dir,
            use_catalog_disk_cache=self._use_catalog_disk_cache,
            headless_camera=self._headless_camera,
        )

    def _headless_export_blockout_glb(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return headless_export_blockout_glb(self._session, args)

    def _headless_capture_live_views(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return headless_capture_live_views(self._session, self._headless_camera, args)

    def _headless_probe_tactics(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return headless_probe_tactics(self._session, args)

    # ------------------------------------------------------------------ Read-Only MCP Resources

    def _get_live_mprefab_service(self) -> MprefabLibraryService:
        if self._session_instance is not None:
            return self._session_instance._mprefab_service
        if self._live_mprefab_service is None:
            self._live_mprefab_service = MprefabLibraryService(repo_root=REPO_ROOT)
        return self._live_mprefab_service

    def _enrich_mprefab_catalog_off_gui(self, payload: dict[str, Any], *, query: str | None) -> dict[str, Any]:
        """Merge disk-discovered ``.mprefab`` bundles in the MCP worker process (0 Qt main-thread I/O)."""
        return enrich_mprefab_catalog_off_gui(
            self._session_instance, payload, query=query, mprefab_service=self._get_live_mprefab_service()
        )

    def _headless_save_checkpoint(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return headless_save_checkpoint(self._session, args)

    def _headless_run_studio_guardians(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return headless_run_studio_guardians(
            self._session,
            args,
            catalog_cache_dir=self._catalog_cache_dir,
            use_catalog_disk_cache=self._use_catalog_disk_cache,
        )

    def read_resource(
        self,
        uri: str,
        *,
        execution_mode: str | None = None,
        document_path: str | None = None,
    ) -> dict[str, Any]:
        """Read a ``mapire://...`` resource from live Studio (if open) or headless warm session."""

        mode = self._resolve_execution_mode(execution_mode)
        uri_params = parse_resource_uri_params(uri)
        base_uri, query = uri_params.base_uri, uri_params.query
        if base_uri == "mapire://catalog/batch_ops":
            return serialize_batch_ops_catalog(query=query, detail=uri_params.detail, limit=uri_params.limit)
        if base_uri == "mapire://catalog/zones":
            return serialize_zones_catalog(query=query)
        if mode != "headless":
            manifest = self._find_live_manifest(document_path=document_path)
            if manifest is not None:
                try:
                    is_indexed_cat = base_uri in ("mapire://catalog/entities", "mapire://catalog/materials", "mapire://catalog/props")
                    req_params: dict[str, Any] = {"uri": uri, "metadata_only": True} if is_indexed_cat else {"uri": uri}
                    data = self._call_live_bridge(manifest, "read_resource", req_params)
                    if data.get("ok", True):
                        if base_uri == "mapire://catalog/mprefabs":
                            data = self._enrich_mprefab_catalog_off_gui(data, query=query)
                        elif is_indexed_cat:
                            data = enrich_live_catalog_resource_off_gui(
                                base_uri,
                                uri,
                                data,
                                fallback_game_dir=self._live_fallback_game_dir(manifest),
                                use_disk_cache=self._use_catalog_disk_cache,
                                cache_dir=self._catalog_cache_dir,
                            )
                        return data
                except (ConnectionError, OSError, TimeoutError):
                    if mode == "live":
                        raise
        return read_headless_resource(
            self._session,
            base_uri,
            query,
            uri,
            catalog_cache_dir=self._catalog_cache_dir,
            use_catalog_disk_cache=self._use_catalog_disk_cache,
        )


__all__ = ["MapireMcpRouter"]
