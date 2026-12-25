"""Stateless live-Studio bridge handlers extracted from ``ui/studio_live_bridge.py`` (Etappe 3.0).

Pure Qt view helpers for focus/select, resource catalog reading, scene dossier formatting,
snapshot/receipt assembly, and off-thread scaled-asset prewarming. Zero ``source.*``,
``tools.*``, ``srctools``, or ``mapire_native`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from core.agent_batch_pipeline import (
    build_dry_run_validation_error_receipt,
    build_rollback_receipt,
    capture_pre_batch_guardian_baseline,
    compact_guardian_summary,
    evaluate_guardian_rollback,
    parse_batch_pipeline_options,
    run_batch_clearance_probes,
    run_post_batch_guardians,
    run_post_batch_io_simulation,
    should_save_post_batch_checkpoint,
)
from core.agent_context import collect_nearby_objects, format_agent_scene_dossier
from core.agent_procedural_batch import validate_and_build_procedural_batch
from core.agent_scene_batch import BatchValidationError, validate_and_build_vmf_batch
from core.chalk_annotations import partition_chalk_batch_ops
from core.scene.overlay_history import validate_checkpoint_label
from core.live_bridge_protocol import (
    BridgeTimeoutClass,
    ERR_LOCKED_BY_USER,
    WRITE_BRIDGE_METHODS,
)
from core.agent_resources import (
    build_scene_topology,
    filter_check_report,
    parse_resource_uri_params,
    serialize_batch_ops_catalog,
    serialize_entities_catalog,
    serialize_live_catalog_metadata,
    serialize_materials_catalog,
    serialize_mprefabs_catalog,
    serialize_props_catalog,
    serialize_zones_catalog,
)
from core.agent_tactics_probe import build_scene_check_report
from core.mprefab import extract_vmf_mprefabs
from core.mprefab_scaling import is_identity_scale
from core.scene.vmf_object_adapters import describe_vmf_object
from core.scene.vmf_selection import VmfSelectionRef
from core.scene_snapshot import (
    build_batch_receipt_summary,
    build_procedural_inventory_snapshot,
    build_vmf_inventory_snapshot,
    compute_vis_and_symmetry_metrics,
)

from .command_palette_service import parse_minimap_sector_query
from .map_overlay import VIEW_3D
from .mprefab_batch_autoload import autoload_batch_mprefabs_for_window
from .studio_live_batch_dry_run import run_live_scene_batch_dry_run
from .studio_live_query_ops import attach_live_batch_fgd_inputs
from .mprefab_service import get_mprefab_bake_status, get_stock_prop_bake_status
from .stock_prop_scale_worker import (
    prewarm_vmf_stock_prop_scales,
    prewarm_widget_stock_prop_scales,
)
from .studio_live_bridge_ops import (
    apply_camera_pose_to_viewport,
    toggle_collision_ghost_on_viewport,
)
from .studio_live_promote_ops import (
    ensure_vmf_overlay_for_live_batch,
    sync_live_viewport_after_terrain_mutation,
)
from .tools import Selection, SelectionKind

if TYPE_CHECKING:
    from .main_window import MainWindow


def build_live_bridge_header(bridge: Any) -> dict[str, Any]:
    """Build zero-disk-I/O embedded ``bridge`` status header for ``mapire_get_live_context``."""
    sess = bridge._win.session
    return {
        "execution_mode": "live_gui",
        "workflow": "vmf_overlay" if sess.is_vmf_overlay_mode else "procedural",
        "pid": os.getpid(),
        "port": int(bridge.port),
        "studio_locked_by_user": bool(bridge.studio_locked_by_user),
        "has_unsaved_changes": bool(sess.is_dirty),
        "last_saved_revision": sess.last_saved_revision,
        "scene_revision": int(sess.scene_revision),
        "overlay_path": str(sess.overlay_path) if sess.overlay_path else None,
        "can_undo": bool(sess.can_undo),
        "can_redo": bool(sess.can_redo),
    }


def build_live_scene_snapshot(
    window: MainWindow,
    *,
    document_path: str | None,
    pockets: Sequence[Mapping[str, Any]] = (),
):
    sess = window.session
    if sess.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        return build_vmf_inventory_snapshot(
            window.scene_controller.vmf_backend,
            scene_revision=int(sess.scene_revision),
            document_path=document_path,
        )
    tr = window.project_controller.terrain_result
    return build_procedural_inventory_snapshot(
        window.project_controller.state,
        tr.heightfield if tr is not None else None,
        scene_revision=int(sess.scene_revision),
        document_path=document_path,
        pockets=pockets,
    )


def finish_live_batch_payload(
    window: MainWindow,
    workflow: str,
    summary: str,
    step_results: list[dict[str, Any]],
    before_snap: Any,
    before_vis: int,
    *,
    revision_id: str,
    document_path: str | None,
) -> dict[str, Any]:
    is_vmf = workflow == "vmf_overlay"
    after_vis, sym_ok = compute_vis_and_symmetry_metrics(
        vmf_backend=window.scene_controller.vmf_backend if is_vmf else None,
        project_state=None if is_vmf else window.project_controller.state,
    )
    return build_batch_receipt_summary(
        execution_mode="live_gui",
        workflow=workflow,
        summary=summary,
        step_results=step_results,
        before_snap=before_snap,
        after_snap=build_live_scene_snapshot(window, document_path=document_path),
        before_vis=before_vis,
        after_vis=after_vis,
        symmetry_ok=sym_ok,
        revision_id=revision_id,
    )


def live_focus_or_select(
    window: MainWindow,
    params: Mapping[str, Any],
    *,
    world_bounds_xy: tuple[float, float, float, float],
    get_live_context: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Select unified refs, jump 2D/3D camera to coord/sector/ref, and toggle Z-Cutaway or Collision Ghost."""

    w = window
    is_vmf = w.session.is_vmf_overlay_mode
    be = w.scene_controller.vmf_backend if is_vmf else None
    focus_xyz: tuple[float, float, float] | None = None

    raw_refs = params.get("selected_refs")
    if isinstance(raw_refs, (list, tuple)):
        if is_vmf and be is not None:
            parsed_refs = tuple(
                VmfSelectionRef(str(r["kind"]), str(r["item_id"]))
                for r in raw_refs
                if isinstance(r, Mapping) and r.get("kind") and r.get("item_id")
            )
            w.scene_controller.select_refs(parsed_refs)
            w._vmf_presenter.sync_views(refresh_panel=True)
        else:
            kind_map = {k.value.lower(): k for k in SelectionKind}
            proc_sels: list[Selection] = []
            for r in raw_refs:
                if not isinstance(r, Mapping):
                    continue
                k_raw = str(r.get("kind") or "").lower()
                if k_raw == "block_volume":
                    k_raw = "map_zone"
                sk = kind_map.get(k_raw)
                iid = str(r.get("item_id") or "")
                if sk is not None and iid:
                    proc_sels.append(Selection(sk, iid))
            w.map_editor._multi_selection = proc_sels
            w.map_editor._set_selection(proc_sels[0] if proc_sels else None, preserve_multi=len(proc_sels) > 1)
            if w.viewport_3d is not None:
                w.viewport_3d._multi_selection = list(proc_sels)
                w.viewport_3d._set_selection_3d(proc_sels[0] if proc_sels else None, preserve_multi=len(proc_sels) > 1)
            w._studio_tabs.sync_procedural_selection_ui()

    raw_ref = params.get("ref")
    if isinstance(raw_ref, Mapping) and raw_ref.get("kind") and raw_ref.get("item_id"):
        if is_vmf and be is not None:
            vref = VmfSelectionRef(str(raw_ref["kind"]), str(raw_ref["item_id"]))
            desc = describe_vmf_object(be, vref)
            if desc is None:
                raise ValueError(f"VMF selection ref not found: {vref}")
            focus_xyz = desc.origin
            if raw_refs is None:
                w.scene_controller.select_refs((vref,))
                w._vmf_presenter.sync_views(refresh_panel=True)
        else:
            if str(raw_ref["kind"]).strip().lower() == "convex_brush":
                br = next(
                    (b for b in w.project_controller.state.convex_brushes if b.brush_id == str(raw_ref["item_id"])),
                    None,
                )
                if br is not None:
                    focus_xyz = br.center_xyz
                    if raw_refs is None:
                        sel = Selection.convex_brush(br.brush_id)
                        w.map_editor._set_selection(sel)
                        if w.viewport_3d is not None:
                            w.viewport_3d._set_selection_3d(sel)
            if focus_xyz is None:
                sel_ctx = get_live_context()
                for item in sel_ctx.get("selected_refs") or ():
                    if item.get("item_id") == str(raw_ref["item_id"]):
                        o = item["origin_hu"]
                        focus_xyz = (float(o[0]), float(o[1]), float(o[2]))
                        break
    elif params.get("sector"):
        parsed = parse_minimap_sector_query(str(params["sector"]), world_bounds_xy, default_z=0.0)
        if parsed is None:
            raise ValueError(f"Invalid minimap sector: {params['sector']!r}")
        _, focus_xyz = parsed
    elif params.get("origin_hu") or params.get("target"):
        raw_pt = params.get("origin_hu") or params.get("target")
        if isinstance(raw_pt, (list, tuple)) and len(raw_pt) >= 2:
            fx, fy = float(raw_pt[0]), float(raw_pt[1])
            if len(raw_pt) >= 3:
                fz = float(raw_pt[2])
            elif be is not None and (hit := be.surface.sample_ground(fx, fy)) is not None:
                fz = float(hit.z)
            elif w.project_controller.terrain_result is not None:
                hf = w.project_controller.terrain_result.heightfield
                clx = max(float(hf.min_x_hu) + 1e-3, min(float(hf.max_x_hu) - 1e-3, fx))
                cly = max(float(hf.min_y_hu) + 1e-3, min(float(hf.max_y_hu) - 1e-3, fy))
                fz = float(hf.sample_world(clx, cly))
            else:
                fz = 0.0
            focus_xyz = (fx, fy, fz)

    if bool(params.get("switch_to_3d", False)):
        w.map_editor.set_view_mode(VIEW_3D, user=True)

    if focus_xyz is not None:
        w.map_editor.pan_to_world(focus_xyz[0], focus_xyz[1])
        if w.viewport_3d is not None:
            cam_spec: dict[str, Any] = {"target": list(focus_xyz)}
            for k in ("eye", "eye_hu", "yaw_deg", "yaw", "pitch_deg", "pitch", "distance_hu", "fov_deg", "fov"):
                if k in params and params[k] is not None:
                    cam_spec[k] = params[k]
            apply_camera_pose_to_viewport(w.viewport_3d, cam_spec)

    raw_zc = params.get("z_cutaway")
    if isinstance(raw_zc, Mapping):
        zc_ctrl = w._studio_tabs.z_cutaway_controller
        nxt = zc_ctrl.state
        if "cut_z_hu" in raw_zc and raw_zc["cut_z_hu"] is not None:
            nxt = nxt.with_cut_z(float(raw_zc["cut_z_hu"]), auto_enable=bool(raw_zc.get("enabled", True)))
        elif "enabled" in raw_zc:
            nxt = nxt.with_enabled(bool(raw_zc["enabled"]))
        zc_ctrl.set_state(nxt)

    raw_cg = params.get("collision_ghost")
    if isinstance(raw_cg, Mapping):
        toggle_collision_ghost_on_viewport(
            w,
            enabled=bool(raw_cg.get("enabled", False)),
            origin_hu=raw_cg.get("origin_hu") or (list(focus_xyz) if focus_xyz is not None else None),
            yaw_degrees=float(raw_cg.get("yaw_degrees", 0.0)),
            classname=str(raw_cg.get("classname") or "prop_static"),
        )

    raw_clear_chalk = params.get("clear_chalk_annotations")
    if raw_clear_chalk:
        w.workspace.chalk_annotations.clear(raw_clear_chalk)
        if w.viewport_3d is not None:
            w.viewport_3d.canvas.update()

    ctx = get_live_context()
    ctx["focused_xyz"] = [round(v, 2) for v in focus_xyz] if focus_xyz is not None else None
    return ctx


def prewarm_batch_scaled_mprefabs_vmf(
    window: MainWindow, doc: Any, step_results: Sequence[Mapping[str, Any]]
) -> None:
    prefetcher = getattr(window, "_mprefab_prefetcher", None)
    if prefetcher is None:
        return
    by_id = {m.instance_id: m for m in extract_vmf_mprefabs(doc)}
    gdir = window.session.game_dir
    for step in step_results:
        sc = step.get("scale")
        if sc is None or is_identity_scale(float(sc)):
            continue
        iid = str(step.get("item_id") or (step.get("ref") or {}).get("item_id") or "")
        mp = by_id.get(iid)
        if mp is not None and mp.bundle_path:
            prefetcher.prewarm_scaled_mprefab(mp.bundle_path, float(mp.scale), game_dir=gdir)


def prewarm_batch_scaled_mprefabs_procedural(
    window: MainWindow, state: Any, step_results: Sequence[Mapping[str, Any]]
) -> None:
    prefetcher = getattr(window, "_mprefab_prefetcher", None)
    if prefetcher is None:
        return
    by_id = {m.instance_id: m for m in state.mprefab_instances}
    dmap = {d.asset_id: d for d in state.mprefab_definitions}
    gdir = window.session.game_dir
    for step in step_results:
        sc = step.get("scale")
        if sc is None or is_identity_scale(float(sc)):
            continue
        iid = str(step.get("item_id") or (step.get("ref") or {}).get("item_id") or "")
        mp = by_id.get(iid)
        defn = dmap.get(mp.asset_id) if mp is not None else None
        if mp is not None and defn is not None and defn.bundle_path:
            prefetcher.prewarm_scaled_mprefab(defn.bundle_path, float(mp.scale), game_dir=gdir)


def prewarm_batch_scaled_props_vmf(
    window: MainWindow, backend: Any, step_results: Sequence[Mapping[str, Any]]
) -> None:
    ids: list[str] = []
    for step in step_results:
        sc = step.get("scale")
        if sc is None or is_identity_scale(float(sc)):
            continue
        ref = step.get("ref") or {}
        if ref.get("kind") != "entity":
            continue
        for key in ("created_ids", "scaled_ids"):
            for oid in step.get(key) or ():
                ids.append(str(oid))
    if ids:
        objs = [obj for oid in dict.fromkeys(ids) if (obj := backend.objects.get(oid)) is not None]
        prewarm_vmf_stock_prop_scales(window, objs, source_vmf_path=backend.base_data.source_vmf_path)


def prewarm_batch_scaled_props_procedural(
    window: MainWindow, state: Any, step_results: Sequence[Mapping[str, Any]]
) -> None:
    ids: list[str] = []
    for step in step_results:
        sc = step.get("scale")
        if sc is None or is_identity_scale(float(sc)):
            continue
        ref = step.get("ref") or {}
        if ref.get("kind") != "prop":
            continue
        for key in ("created_ids", "scaled_ids"):
            for pid in step.get(key) or ():
                ids.append(str(pid))
    if ids:
        prewarm_widget_stock_prop_scales(window, state, tuple(dict.fromkeys(ids)))


def live_read_resource(window: MainWindow, uri: str, *, metadata_only: bool = False) -> dict[str, Any]:
    """Serve read-only ``mapire://...`` MCP resources directly from live Studio state."""

    w = window
    p = parse_resource_uri_params(uri)
    base_uri, query = p.base_uri, p.query
    placeables = w.workspace.vmf_editing.placeable_catalog()
    game_dir_s = str(w.session.game_dir) if w.session.game_dir is not None else None
    if metadata_only and base_uri in ("mapire://catalog/entities", "mapire://catalog/props", "mapire://catalog/materials"):
        be = w.scene_controller.vmf_backend if (base_uri == "mapire://catalog/materials" and w.session.is_vmf_overlay_mode) else None
        vmf_mats = tuple(be.surface.triangle_mesh.material_names) if (be is not None and be.surface.triangle_mesh is not None) else ()
        return serialize_live_catalog_metadata(
            base_uri, query=query, game_dir=game_dir_s, placeable_entries=placeables, vmf_materials=vmf_mats
        )
    if base_uri == "mapire://catalog/batch_ops":
        return serialize_batch_ops_catalog(query=query, detail=p.detail, limit=p.limit)
    if base_uri == "mapire://catalog/entities":
        payload = serialize_entities_catalog(
            w.scene_controller.entity_catalog,
            placeable_entries=placeables,
            query=query,
            tags=p.tags,
            detail=p.detail,
            limit=p.limit,
        )
        payload["game_dir"] = game_dir_s
        return payload
    if base_uri == "mapire://catalog/props":
        payload = serialize_props_catalog(
            placeable_entries=placeables,
            query=query,
            tags=p.tags,
            detail=p.detail,
            limit=p.limit,
        )
        payload["game_dir"] = game_dir_s
        return payload
    if base_uri == "mapire://catalog/mprefabs":
        dlg = getattr(w, "_blender_prefabs_dialog", None)
        cached_items = tuple(getattr(dlg, "_items", ())) if dlg is not None else ()
        discovered = [
            {
                "asset_id": it.asset_id,
                "label": it.asset_id,
                "kind": it.definition.kind,
                "source_format": it.source_format,
                "collision_mode": it.collision_mode,
                "collision_solid_count": int(it.convex_solid_count),
                "model_path": it.model_path,
                "bundle_path": str(it.bundle_path),
                "size_hu": [round(float(v), 2) for v in it.size_xyz_hu],
                "vis_blocker_count": it.vis_blocker_count,
            }
            for it in cached_items
        ]
        payload = serialize_mprefabs_catalog(
            w.project_controller.state.mprefab_definitions, discovered_bundles=discovered, query=query
        )
        payload["project_dir"] = str(w.session.project_dir) if w.session.project_dir is not None else None
        return payload
    if base_uri == "mapire://catalog/materials":
        be = w.scene_controller.vmf_backend if w.session.is_vmf_overlay_mode else None
        vmf_mats = tuple(be.surface.triangle_mesh.material_names) if (be is not None and be.surface.triangle_mesh is not None) else ()
        payload = serialize_materials_catalog(
            vmf_materials=vmf_mats,
            query=query,
            tags=p.tags,
            detail=p.detail,
            limit=p.limit,
        )
        payload["game_dir"] = game_dir_s
        return payload
    if base_uri == "mapire://catalog/zones":
        return serialize_zones_catalog(query=query)
    if base_uri == "mapire://scene/check_report":
        is_vmf = w.session.is_vmf_overlay_mode
        rep = build_scene_check_report(
            vmf_backend=w.scene_controller.vmf_backend if is_vmf else None,
            project_state=None if is_vmf else w.project_controller.state,
            terrain_result=None if is_vmf else w.project_controller.terrain_result,
        )
        return filter_check_report(rep, query=query)
    if base_uri == "mapire://scene/topology":
        is_vmf = w.session.is_vmf_overlay_mode and w.scene_controller.vmf_backend is not None
        return build_scene_topology(
            vmf_backend=w.scene_controller.vmf_backend if is_vmf else None,
            project_state=None if is_vmf else w.project_controller.state,
            terrain_result=None if is_vmf else w.project_controller.terrain_result,
            include=p.include,
            query=p.query,
        )
    raise ValueError(f"Unknown Mapire resource URI: {uri!r}")


def live_build_agent_scene_dossier_text(
    window: MainWindow,
    *,
    get_live_context: Callable[[], dict[str, Any]],
    get_bridge_status: Callable[[], dict[str, Any]],
) -> str:
    """Build the copy-pasteable Markdown + JSON Agent Scene Dossier for ``Ctrl+K``."""

    w = window
    ctx = get_live_context()
    hit = ctx.get("crosshair_hit") or {}
    hit_pt = hit.get("hit_hu") or (ctx.get("camera") or {}).get("target_hu") or [0.0, 0.0, 0.0]
    is_vmf = w.session.is_vmf_overlay_mode
    be = w.scene_controller.vmf_backend if is_vmf else None
    tr = w.project_controller.terrain_result
    nearby = collect_nearby_objects(
        (float(hit_pt[0]), float(hit_pt[1])),
        radius_hu=2048.0,
        limit=16,
        vmf_backend=be,
        project_state=None if is_vmf else w.project_controller.state,
        heightfield=tr.heightfield if (not is_vmf and tr is not None) else None,
        bake_status_fn=get_mprefab_bake_status,
        stock_prop_bake_status_fn=get_stock_prop_bake_status,
    )
    rep = build_scene_check_report(
        vmf_backend=be,
        project_state=None if is_vmf else w.project_controller.state,
        terrain_result=None if is_vmf else tr,
    )
    warnings = [iss for iss in rep.get("issues", ()) if iss.get("severity") in ("warning", "error")]
    return format_agent_scene_dossier(
        ctx,
        nearby_objects=nearby,
        check_warnings=warnings,
        bridge_status=get_bridge_status(),
    )


MAX_MCP_FEED_ENTRIES: int = 8


@dataclass(frozen=True)
class McpFeedEntry:
    """Compact record of one live-MCP action rendered in the Studio Mini-Feed."""

    entry_id: int
    revision: int
    tool_name: str
    display_label: str
    elapsed_ms: float
    cache_hit: bool
    outcome: str  # "PASS" | "ROLLBACK" | "LOCKED" | "FAIL"
    focus_bounds_hu: tuple[float, float, float, float, float, float] | None = None
    focus_point_hu: tuple[float, float, float] | None = None
    can_undo_entry: bool = False
    error_code: str = ""


def is_wine_bake_request(
    method: str,
    params: Mapping[str, Any],
    timeout_class: BridgeTimeoutClass,
) -> bool:
    """Return True when *method*/*params* may trigger Wine/studiomdl/VBSP heavy baking."""

    if timeout_class is BridgeTimeoutClass.HEAVY_BAKE_OR_COMPILE:
        return True
    if method in ("import_glb", "place_or_hot_reload_mprefab"):
        return True
    if method == "apply_scene_batch":
        ops = params.get("operations")
        if isinstance(ops, (list, tuple)):
            for op in ops:
                if not isinstance(op, Mapping):
                    continue
                kind = str(op.get("op") or "").strip().lower()
                if kind in ("scale_prop", "scale_mprefab", "place_mprefab", "import_glb"):
                    return True
    return False


def _normalize_bounds6(raw: Any) -> tuple[float, float, float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 6:
        try:
            vals = tuple(float(v) for v in raw)
            if all(math.isfinite(v) for v in vals):
                return vals  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    return None


def _normalize_point3(raw: Any) -> tuple[float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        try:
            vals = (float(raw[0]), float(raw[1]), float(raw[2]))
            if all(math.isfinite(v) for v in vals):
                return vals
        except (TypeError, ValueError):
            return None
    return None


def _extract_feed_label(method: str, params: Mapping[str, Any]) -> str:
    if method == "apply_scene_batch":
        ops = params.get("operations")
        recipes: list[str] = []
        if isinstance(ops, (list, tuple)):
            for op in ops:
                if isinstance(op, Mapping) and str(op.get("op") or "").strip().lower() == "expand_recipe":
                    rec = str(op.get("recipe") or op.get("recipe_name") or "").strip()
                    if rec and rec not in recipes:
                        recipes.append(rec)
        if recipes:
            return ", ".join(recipes[:2])
        summary = str(params.get("summary") or "").strip()
        if summary:
            return summary[:32] + ("…" if len(summary) > 32 else "")
        return "apply_scene_batch"
    if method == "probe_tactics_and_vehicle":
        unit = str(params.get("unit") or params.get("vehicle_id") or "nf_heavy").strip()
        return f"probe:{unit}"
    if method == "run_studio_guardians":
        return "studio_guardians"
    return method


def build_mcp_feed_entry(
    entry_id: int,
    method: str,
    params: Mapping[str, Any],
    reply: Mapping[str, Any],
    *,
    scene_revision: int,
    elapsed_ms: float,
) -> McpFeedEntry:
    """Build a compact ``McpFeedEntry`` from a completed live-bridge RPC reply."""

    data = reply.get("data") if isinstance(reply.get("data"), Mapping) else {}
    ok = bool(reply.get("ok", False))
    err_code = str(reply.get("error_code") or data.get("error_code") or "")

    focus_bounds = _normalize_bounds6(data.get("touched_bounds_hu"))
    focus_point = _normalize_point3(data.get("focus_point_hu") or data.get("origin_hu"))
    cache_hit = bool(data.get("cache_hit") or data.get("unchanged"))
    outcome = "PASS" if ok else ("LOCKED" if err_code == ERR_LOCKED_BY_USER else ("ROLLBACK" if method in WRITE_BRIDGE_METHODS else "FAIL"))

    drive_sim = data.get("drive_sim") if isinstance(data.get("drive_sim"), Mapping) else None
    if drive_sim is not None:
        cache_hit = cache_hit or bool(drive_sim.get("cache_hit"))
        stuck_pt = _normalize_point3(drive_sim.get("stuck_at_hu"))
        final_pt = _normalize_point3(drive_sim.get("final_position_hu"))
        if stuck_pt is not None:
            focus_point = stuck_pt
        elif not bool(drive_sim.get("reached_goal", True)) and final_pt is not None:
            focus_point = final_pt
        if ok and (bool(drive_sim.get("stuck")) or not bool(drive_sim.get("reached_goal", True))):
            outcome = "FAIL"
        samples = drive_sim.get("path_samples_hu")
        if focus_bounds is None and isinstance(samples, (list, tuple)) and samples:
            pts = [p for p in (_normalize_point3(s) for s in samples) if p is not None]
            if pts:
                focus_bounds = (
                    min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts),
                    max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts),
                )

    clearance = data.get("clearance") if isinstance(data.get("clearance"), Mapping) else None
    if clearance is not None:
        chokepoints = clearance.get("chokepoints")
        if isinstance(chokepoints, (list, tuple)):
            blocked = [c for c in chokepoints if isinstance(c, Mapping) and str(c.get("status") or "").upper() == "BLOCKED"]
            marginal = [c for c in chokepoints if isinstance(c, Mapping) and str(c.get("status") or "").upper() == "MARGINAL"]
            chosen = blocked[0] if blocked else (marginal[0] if marginal else (chokepoints[0] if chokepoints else None))
            if isinstance(chosen, Mapping) and focus_point is None:
                focus_point = _normalize_point3(chosen.get("origin_hu"))
            if ok and blocked:
                outcome = "FAIL"

    rev_val = data.get("scene_revision")
    eff_rev = int(rev_val) if isinstance(rev_val, int) else int(scene_revision)
    can_undo = ok and method in ("apply_scene_batch", "place_or_hot_reload_mprefab", "import_glb") and int(data.get("undo_steps_added", 1)) > 0
    return McpFeedEntry(
        entry_id=int(entry_id),
        revision=eff_rev,
        tool_name=str(method),
        display_label=_extract_feed_label(method, params),
        elapsed_ms=max(0.0, float(elapsed_ms)),
        cache_hit=bool(cache_hit),
        outcome=outcome,
        focus_bounds_hu=focus_bounds,
        focus_point_hu=focus_point,
        can_undo_entry=can_undo,
        error_code=err_code,
    )


def compute_focus_camera_target(
    entry: McpFeedEntry,
) -> tuple[float, float, float, float] | None:
    """Compute ``(target_x, target_y, target_z, distance_hu)`` for ``[Kamera hin]``."""

    if entry.focus_point_hu is not None:
        px, py, pz = entry.focus_point_hu
        return (float(px), float(py), float(pz), 920.0)
    if entry.focus_bounds_hu is not None:
        min_x, min_y, min_z, max_x, max_y, max_z = entry.focus_bounds_hu
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        cz = 0.5 * (min_z + max_z)
        diag = math.sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2 + (max_z - min_z) ** 2)
        dist = max(640.0, min(6500.0, diag * 1.45 + 320.0))
        return (float(cx), float(cy), float(cz), float(dist))
    return None


def focus_window_on_feed_entry(window: MainWindow, entry: McpFeedEntry) -> bool:
    """Fly the Studio 3D/2D camera directly onto *entry*'s bounds or stuck/chokepoint point."""

    target = compute_focus_camera_target(entry)
    if target is None:
        return False
    tx, ty, tz, dist = target
    window.map_editor.set_view_mode(VIEW_3D, user=True)
    window.map_editor.pan_to_world(tx, ty)
    vp = window.viewport_3d
    if vp is not None:
        apply_camera_pose_to_viewport(vp, {"target": [tx, ty, tz], "distance_hu": dist, "pitch_deg": 32.0})
        if entry.focus_bounds_hu is not None:
            vp.canvas._collab_overlay_3d.trigger_change_pulse(entry.focus_bounds_hu)
    return True


def load_live_batch_mprefab(window: MainWindow, raw_path: str) -> Any:
    """Resolve and compile/load an ``.mprefab`` or ``.glb`` definition for a live scene batch."""

    resolved = Path(raw_path).expanduser().resolve()
    if resolved.suffix.lower() == ".glb":
        runner = getattr(getattr(window, "_mprefab_window_bridge", None), "glb_runner", None)
        out = window._mprefab_service.compile_glb_to_mprefab(
            resolved,
            game_dir=window.session.game_dir,
            imported_defs=window.project_controller.state.mprefab_definitions,
            compile_runner=getattr(runner, "_compile_runner", None),
        )
        if not out.ok or out.item is None:
            err = ValueError(out.error or f"Failed to import .glb: {resolved}")
            setattr(err, "code", out.error_code or "GLB_IMPORT_ERROR")
            raise err
        return out.item.definition
    return window._mprefab_service.load_bundle_item(
        resolved, imported_defs=window.project_controller.state.mprefab_definitions
    ).definition


def build_chalk_only_batch_reply(
    window: MainWindow,
    *,
    workflow: str,
    summary: str,
    revision_id: str,
    chalk_selector: Any,
    clear_op_count: int,
) -> dict[str, Any]:
    """Execute a chalk-only clear batch and return the canonical receipt."""

    cleared = window.workspace.chalk_annotations.clear(chalk_selector)
    if window.viewport_3d is not None:
        window.viewport_3d.canvas.update()
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "workflow": workflow,
        "summary": summary,
        "scene_revision": int(window.session.scene_revision),
        "revision_id": revision_id,
        "undo_steps_added": 0,
        "operation_count": clear_op_count,
        "applied_op_count": clear_op_count,
        "created_ids": [],
        "modified_ids": [],
        "deleted_ids": [],
        "touched_bounds_hu": None,
        "symmetry_ok": True,
        "vis_splitter_delta": 0,
        "consumed_chalk_ids": cleared,
        "annotations_revision": int(window.workspace.chalk_annotations.annotations_revision),
        "results": [{"step_index": 0, "op": "clear_chalk_annotations", "cleared_ids": cleared}],
    }


def invalidate_viewport_and_pulse_batch(
    window: MainWindow,
    payload: dict[str, Any],
    *,
    summary: str,
    step_count: int,
    consumed_ids: list[str],
) -> dict[str, Any]:
    """Refresh 3D renderers, show status feedback, attach consumed chalk IDs, and pulse bounds."""

    if window.viewport_3d is not None:
        window.viewport_3d.canvas._brush_renderer.invalidate()
        if hasattr(window.viewport_3d.canvas, "_source_details_3d"):
            window.viewport_3d.canvas._source_details_3d.invalidate()
        window.viewport_3d.canvas.update()
    window.statusBar().showMessage(f"Agent batch applied ({step_count} ops): {summary} — Ctrl+Z to undo.", 4000)
    if consumed_ids:
        payload["consumed_chalk_ids"] = consumed_ids
        payload["annotations_revision"] = int(window.workspace.chalk_annotations.annotations_revision)
    if window.viewport_3d is not None and payload.get("touched_bounds_hu"):
        window.viewport_3d.canvas._collab_overlay_3d.trigger_change_pulse(payload["touched_bounds_hu"])
    return payload


def run_live_scene_batch(bridge: Any, params: Mapping[str, Any]) -> dict[str, Any]:
    """Validate, commit (or auto-rollback), guard, simulate I/O, and checkpoint a live Studio batch."""
    w = bridge._win
    operations = params.get("operations")
    summary = str(params.get("summary") or "Agent scene batch").strip() or "Agent scene batch"
    pipe = parse_batch_pipeline_options(params)
    if not isinstance(operations, (list, tuple)) or not operations:
        err = BatchValidationError(0, "batch", "EMPTY_BATCH", "operations must be a non-empty list.")
        if pipe.dry_run:
            return build_dry_run_validation_error_receipt(
                execution_mode="live_gui", workflow=bridge._current_workflow_mode(), summary=summary,
                scene_revision=int(w.session.scene_revision), has_unsaved_changes=bool(w.session.is_dirty),
                error_dict=err.to_dict(),
            )
        raise err
    if pipe.checkpoint_label is not None:
        try:
            validate_checkpoint_label(pipe.checkpoint_label)
        except ValueError as exc:
            err = BatchValidationError(0, "save_checkpoint", "INVALID_CHECKPOINT_LABEL", str(exc))
            if pipe.dry_run:
                return build_dry_run_validation_error_receipt(
                    execution_mode="live_gui", workflow=bridge._current_workflow_mode(), summary=summary,
                    scene_revision=int(w.session.scene_revision), has_unsaved_changes=bool(w.session.is_dirty),
                    error_dict=err.to_dict(),
                )
            raise err from exc
    scene_ops, chalk_selector, clear_op_count = partition_chalk_batch_ops(
        operations, params.get("consume_chalk_annotations", False)
    )
    loaded_mp_defs: dict[str, Any] = {}

    def mprefab_loader(raw_path: str) -> Any:
        defn = load_live_batch_mprefab(w, raw_path)
        loaded_mp_defs[defn.asset_id] = defn
        return defn

    if pipe.dry_run:
        return run_live_scene_batch_dry_run(
            bridge, scene_ops, summary=summary, pipe=pipe, mprefab_loader=mprefab_loader,
            attach_fgd_schema_inputs=bool(params.get("_attach_fgd_schema_inputs", False)),
        )
    if not scene_ops:
        return build_chalk_only_batch_reply(
            w, workflow=bridge._current_workflow_mode(), summary=summary,
            revision_id=bridge._current_revision_id(), chalk_selector=chalk_selector, clear_op_count=clear_op_count,
        )
    auto_promote_res = ensure_vmf_overlay_for_live_batch(bridge, scene_ops, params, dry_run=False)
    before_chalk_cursor = w.workspace.chalk_sync.current_history_cursor()
    spatial_cache = w.session.spatial_probe_cache
    scene_key = str(bridge._current_document_path() or "live_scene")

    def _finish_pipeline(
        out: dict[str, Any], *, is_vmf: bool, be: Any | None, ctrl: Any | None, guard_payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if guard_payload is not None:
            out["guardians"] = compact_guardian_summary(guard_payload, spatial_cache=spatial_cache)
            attach_live_batch_fgd_inputs(out, w, is_vmf=is_vmf, params=params, pipe=pipe)
        if pipe.clearance_probes:
            out["clearance_probes"] = run_batch_clearance_probes(
                vmf_backend=be if is_vmf else None,
                project_state=None if is_vmf else ctrl.state,
                terrain_result=None if is_vmf else ctrl.terrain_result,
                probes=pipe.clearance_probes,
            )
        io_sim: dict[str, Any] | None = None
        if pipe.simulate_io_enabled:
            io_sim = run_post_batch_io_simulation(
                vmf_backend=be if is_vmf else None, project_state=None if is_vmf else ctrl.state, options=pipe
            )
            out["io_simulation"] = io_sim
        can_save, skip_reason = should_save_post_batch_checkpoint(pipe, io_simulation=io_sim)
        if can_save:
            cp_params: dict[str, Any] = {}
            if pipe.checkpoint_label:
                cp_params["checkpoint_label"] = pipe.checkpoint_label
            if pipe.overlay_path:
                cp_params["overlay_path"] = pipe.overlay_path
            cp_res = bridge.save_checkpoint(cp_params)
            out["checkpoint"] = {
                "saved": bool(cp_res.get("ok", True)), "overlay_path": cp_res.get("overlay_path"),
                "checkpoint_path": cp_res.get("checkpoint_path"), "checkpoint_label": cp_res.get("checkpoint_label"),
            }
        elif pipe.save_checkpoint_enabled and skip_reason:
            out["checkpoint"] = {"saved": False, "skipped_reason": skip_reason}
        out["has_unsaved_changes"] = bool(w.session.is_dirty)
        out["last_saved_revision"] = w.session.last_saved_revision
        out["rolled_back"] = False
        return out

    if w.session.is_vmf_overlay_mode and w.scene_controller.vmf_backend is not None:
        be = w.scene_controller.vmf_backend
        before_disp_rev = int(getattr(be, "displacement_revision", 0))
        before_snap = bridge._build_scene_snapshot()
        before_vis, _ = compute_vis_and_symmetry_metrics(vmf_backend=be)
        baseline = capture_pre_batch_guardian_baseline(vmf_backend=be) if pipe.rollback_on_new_leaks_or_splitters else None
        cand_doc, step_results = validate_and_build_vmf_batch(
            be, scene_ops, mirror_axis=w.workspace.vmf_editing.empires.mirror_axis,
            mprefab_loader=mprefab_loader,
            definitions_by_id={d.asset_id: d for d in w.project_controller.state.mprefab_definitions},
            summary=summary,
        )
        guard_payload: dict[str, Any] | None = None
        if pipe.rollback_on_new_leaks_or_splitters and baseline is not None:
            be.apply_overlay(cand_doc, record_history=False, preview_key="mcp_batch_guard")
            guard_payload = run_post_batch_guardians(
                vmf_backend=be, options=pipe, include_fgd_schema=False,
                spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(w.session.scene_revision),
            )
            should_rb, deltas, reasons = evaluate_guardian_rollback(baseline, guard_payload)
            if should_rb:
                rb = build_rollback_receipt(
                    execution_mode="live_gui", workflow="vmf_overlay", summary=summary,
                    scene_revision=int(w.session.scene_revision), has_unsaved_changes=bool(w.session.is_dirty),
                    guardian_payload=guard_payload, deltas=deltas, reasons=reasons, spatial_cache=spatial_cache,
                )
                attach_live_batch_fgd_inputs(rb, w, is_vmf=True, params=params, pipe=pipe)
                be.cancel_overlay_preview()
                return rb
            be.commit_overlay_preview()
            w.scene_controller.notify_vmf_overlay_mutated()
        else:
            be.apply_overlay(cand_doc, record_history=True)
            w.scene_controller.notify_vmf_overlay_mutated()
            if pipe.needs_guardians:
                guard_payload = run_post_batch_guardians(
                    vmf_backend=be, options=pipe, include_fgd_schema=False,
                    spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(w.session.scene_revision),
                )
        consumed_ids = w.workspace.chalk_sync.consume_for_batch(chalk_selector, before_cursor=before_chalk_cursor)
        autoload_batch_mprefabs_for_window(w, loaded_defs=loaded_mp_defs.values(), vmf_instances=cand_doc.mprefab_instances())
        w._vmf_presenter.sync_views(refresh_panel=True)
        w._refresh()
        disp_mutated = int(getattr(be, "displacement_revision", 0)) != before_disp_rev
        terrain_refreshed = sync_live_viewport_after_terrain_mutation(w, is_vmf=True, terrain_mutated=disp_mutated)
        bridge._prewarm_batch_scaled_mprefabs_vmf(cand_doc, step_results)
        bridge._prewarm_batch_scaled_props_vmf(be, step_results)
        out_vmf = bridge._finish_batch_payload("vmf_overlay", summary, step_results, before_snap, before_vis)
        out_vmf["terrain_refreshed"] = terrain_refreshed
        if auto_promote_res is not None:
            out_vmf["auto_promoted"] = True
            out_vmf["promoted_vmf_path"] = auto_promote_res.get("document_path")
        out_vmf = invalidate_viewport_and_pulse_batch(w, out_vmf, summary=summary, step_count=len(step_results), consumed_ids=consumed_ids)
        return _finish_pipeline(out_vmf, is_vmf=True, be=be, ctrl=None, guard_payload=guard_payload)

    ctrl = w.project_controller
    before_terrain = ctrl.terrain_result
    before_strokes = ctrl.state.terrain_settings.sculpt_strokes
    before_snap = bridge._build_scene_snapshot()
    before_vis, _ = compute_vis_and_symmetry_metrics(project_state=ctrl.state)
    baseline = capture_pre_batch_guardian_baseline(project_state=ctrl.state, terrain_result=ctrl.terrain_result) if pipe.rollback_on_new_leaks_or_splitters else None
    compound_cmd, step_results = validate_and_build_procedural_batch(
        ctrl.state, ctrl.terrain_result, scene_ops, mprefab_loader=mprefab_loader, summary=summary,
    )
    guard_payload = None
    if pipe.rollback_on_new_leaks_or_splitters and baseline is not None:
        cand_state = compound_cmd.apply(ctrl.state)
        cand_tr = cand_state.terrain_result if cand_state.terrain_result is not None else ctrl.terrain_result
        guard_payload = run_post_batch_guardians(
            project_state=cand_state, terrain_result=cand_tr, options=pipe, include_fgd_schema=False,
            spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(w.session.scene_revision),
        )
        should_rb, deltas, reasons = evaluate_guardian_rollback(baseline, guard_payload)
        if should_rb:
            rb_p = build_rollback_receipt(
                execution_mode="live_gui", workflow="procedural", summary=summary,
                scene_revision=int(w.session.scene_revision), has_unsaved_changes=bool(w.session.is_dirty),
                guardian_payload=guard_payload, deltas=deltas, reasons=reasons, spatial_cache=spatial_cache,
            )
            return attach_live_batch_fgd_inputs(rb_p, w, is_vmf=False, params=params, pipe=pipe, project_state_override=cand_state)
    ctrl.execute(compound_cmd)
    if ctrl.terrain_generation_pending:
        from core.terrain.generator import generate_terrain as _gen_terrain

        ctrl.replace_terrain(_gen_terrain(ctrl.state))
    terrain_mutated = (ctrl.terrain_result is not before_terrain) or (ctrl.state.terrain_settings.sculpt_strokes != before_strokes)
    if pipe.needs_guardians and guard_payload is None:
        guard_payload = run_post_batch_guardians(
            project_state=ctrl.state, terrain_result=ctrl.terrain_result, options=pipe, include_fgd_schema=False,
            spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(w.session.scene_revision),
        )
    consumed_ids = w.workspace.chalk_sync.consume_for_batch(chalk_selector, before_cursor=before_chalk_cursor)
    autoload_batch_mprefabs_for_window(w, loaded_defs=loaded_mp_defs.values(), procedural_instances=ctrl.state.mprefab_instances)
    w._refresh()
    terrain_refreshed = sync_live_viewport_after_terrain_mutation(w, is_vmf=False, terrain_mutated=terrain_mutated)
    bridge._prewarm_batch_scaled_mprefabs_procedural(ctrl.state, step_results)
    bridge._prewarm_batch_scaled_props_procedural(ctrl.state, step_results)
    out_proc = bridge._finish_batch_payload("procedural", summary, step_results, before_snap, before_vis)
    out_proc["terrain_refreshed"] = terrain_refreshed
    out_proc = invalidate_viewport_and_pulse_batch(w, out_proc, summary=summary, step_count=len(step_results), consumed_ids=consumed_ids)
    return _finish_pipeline(out_proc, is_vmf=False, be=None, ctrl=ctrl, guard_payload=guard_payload)


__all__ = [
    "MAX_MCP_FEED_ENTRIES",
    "McpFeedEntry",
    "build_chalk_only_batch_reply",
    "build_live_bridge_header",
    "build_live_scene_snapshot",
    "build_mcp_feed_entry",
    "compute_focus_camera_target",
    "finish_live_batch_payload",
    "focus_window_on_feed_entry",
    "invalidate_viewport_and_pulse_batch",
    "is_wine_bake_request",
    "live_build_agent_scene_dossier_text",
    "live_focus_or_select",
    "live_read_resource",
    "load_live_batch_mprefab",
    "prewarm_batch_scaled_mprefabs_procedural",
    "prewarm_batch_scaled_mprefabs_vmf",
    "prewarm_batch_scaled_props_procedural",
    "prewarm_batch_scaled_props_vmf",
    "run_live_scene_batch",
]
