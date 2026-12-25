"""Headless MCP tool & resource handlers extracted from :mod:`tools.mcp_router`.

Keeps :mod:`tools.mcp_router` comfortably under the line-count ratchet with zero behavior
change while centralizing stateless headless warm-session handlers and catalog readers.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping

import numpy as np

from core.agent_batch_pipeline import (
    build_dry_run_receipt,
    build_dry_run_validation_error_receipt,
    build_rollback_receipt,
    capture_elevation_slope_snapshot,
    capture_pre_batch_guardian_baseline,
    compact_guardian_summary,
    compute_elevation_slope_deltas,
    evaluate_guardian_rollback,
    parse_batch_pipeline_options,
    procedural_terrain_changed,
    run_batch_clearance_probes,
    run_post_batch_guardians,
    run_post_batch_io_simulation,
    should_save_post_batch_checkpoint,
)
from core.agent_guardians import (
    parse_guardian_tool_kwargs,
    run_studio_guardians_for_procedural,
    run_studio_guardians_for_vmf,
)
from core.agent_procedural_batch import validate_and_build_procedural_batch
from core.agent_scene_batch import BatchValidationError, validate_and_build_vmf_batch
from core.chalk_annotations import partition_chalk_batch_ops
from core.scene.overlay_history import validate_checkpoint_label
from core.scene_snapshot import build_procedural_inventory_snapshot, compute_vis_and_symmetry_metrics
from core.terrain.generator import generate_terrain
from core.agent_resources import (
    build_scene_topology,
    filter_check_report,
    parse_resource_uri_params,
    serialize_batch_ops_catalog,
    serialize_entities_catalog,
    serialize_materials_catalog,
    serialize_mprefabs_catalog,
    serialize_props_catalog,
    serialize_zones_catalog,
)
from core.agent_tactics_probe import build_scene_check_report, probe_tactics_and_vehicle
from core.atomic_io import atomic_write_bytes, prune_temp_capture_dirs
from core.io_logic_simulator import (
    DEFAULT_MAX_EVENTS,
    SimEntitySpec,
    extract_sim_entities_from_overlay_dict,
    extract_sim_entities_from_procedural_state,
    extract_sim_entities_from_vmf_backend,
    simulate_io_logic,
)
from core.live_bridge_protocol import classify_bridge_timeout
from core.scene.vmf_io_types import parse_connection_spec
from source.bsp_entity_patch import (
    BspEntityPatchError,
    parse_bsp_entity_lump,
    patch_bsp_entities,
    read_bsp_raw_lumps,
)
from tools.mcp_catalog_service import (
    read_headless_indexed_catalog,
    resolve_mcp_catalog_index,
)
from tools.mcp_glb_ops import compile_glb_for_headless_batch
from tools.mcp_promote_ops import ensure_vmf_overlay_for_headless_batch
from tools.mcp_query_ops import headless_read_scene_objects, resolve_headless_camera_spec
from tools.mcp_warm_session import WarmMapireSession
from ui.blockout_service import BlockoutGlbService, DEFAULT_GLB_SCALE_PRESET


def headless_export_blockout_glb(session: WarmMapireSession, args: Mapping[str, Any]) -> dict[str, Any]:
    raw_ids = args.get("brush_ids")
    if raw_ids is None:
        raw_ids = args.get("brush_id")
    ids = [
        str(x).strip()
        for x in (raw_ids if isinstance(raw_ids, (list, tuple)) else ([raw_ids] if raw_ids else []))
        if str(x).strip()
    ]
    out_raw = str(args.get("output_path") or "").strip()
    if not ids:
        return {"ok": False, "execution_mode": "headless_warm", "error_code": "MISSING_BRUSH_IDS", "error": "brush_ids is required."}
    if not out_raw:
        return {"ok": False, "execution_mode": "headless_warm", "error_code": "MISSING_OUTPUT_PATH", "error": "output_path is required."}
    sess = session._coordinator.session
    is_vmf = sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None
    brushes = (
        sess.scene_controller.vmf_backend.overlay.convex_brushes
        if is_vmf
        else sess.project_controller.state.convex_brushes
    )
    by_id = {b.brush_id: b for b in brushes}
    selected = [by_id[k] for k in dict.fromkeys(ids) if k in by_id]
    if not selected:
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": "BRUSHES_NOT_FOUND",
            "error": f"No matching ConvexBrush IDs found: {ids!r}",
        }
    res = BlockoutGlbService().export_brushes_to_glb(
        selected,
        Path(out_raw).expanduser().resolve(),
        scale_preset=args.get("scale_preset", DEFAULT_GLB_SCALE_PRESET),
        include_collision_hulls=bool(args.get("include_collision_hulls", True)),
        write_sidecar=bool(args.get("write_sidecar", True)),
    )
    payload = res.to_dict()
    payload.update({"ok": True, "execution_mode": "headless_warm", "workflow": "vmf_overlay" if is_vmf else "procedural"})
    return payload


_CAPTURE_PRESET_SIZES: dict[str, tuple[int, int]] = {"fast_agent": (960, 540), "hd": (1600, 900)}


def headless_capture_live_views(
    session: WarmMapireSession,
    headless_camera: Mapping[str, Any],
    args: Mapping[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    preset_key = str(args.get("preset") or "fast_agent").strip().lower()
    if preset_key not in _CAPTURE_PRESET_SIZES:
        preset_key = "fast_agent"
    def_w, def_h = _CAPTURE_PRESET_SIZES[preset_key]
    pw = max(256, int(def_w if args.get("width") is None else args["width"]))
    ph = max(160, int(def_h if args.get("height") is None else args["height"]))
    if args.get("output_dir"):
        out_root = Path(str(args["output_dir"])).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
    else:
        base_tmp = Path(tempfile.gettempdir()) / "mapire_live_views"
        base_tmp.mkdir(parents=True, exist_ok=True)
        out_root = Path(tempfile.mkdtemp(prefix="headless_", dir=str(base_tmp)))
        prune_temp_capture_dirs(base_tmp, exclude=out_root)

    sess = session._coordinator.session
    is_vmf = bool(sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None)
    be = sess.scene_controller.vmf_backend if is_vmf else None
    raw_cut = args.get("z_cutaway")
    cut_z = (
        float(raw_cut["cut_z_hu"])
        if isinstance(raw_cut, Mapping) and raw_cut.get("enabled") and raw_cut.get("cut_z_hu") is not None
        else None
    )

    cams = list(args.get("cameras") or ())
    if bool(args.get("include_current_view", True)):
        cams.insert(
            0,
            {
                "label": "current_viewport",
                "eye": headless_camera["eye_hu"],
                "target": headless_camera["target_hu"],
                "fov_deg": headless_camera["fov"],
            },
        )

    ren = session._renderer
    gd = sess.game_dir
    if is_vmf and be is not None:
        from tools.mcp_visual_renderer import default_vmf_cameras

        if not cams:
            cams = default_vmf_cameras(be)[:1]
        use_gl = False
        views: list[dict[str, Any]] = []
        for idx, raw_cam in enumerate(cams[:8]):
            cam = resolve_headless_camera_spec(session, raw_cam) if isinstance(raw_cam, Mapping) else {}
            lbl = str(cam.get("label") or f"view_{idx}")
            img, used_gl = ren.render_vmf_view_image(
                be, cam, pw, ph, game_dir=gd, mprefab_service=session._mprefab_service, cutaway_z=cut_z,
            )
            use_gl = use_gl or used_gl
            slug = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in lbl.lower()).strip("_") or f"v{idx}"
            out_png = out_root / f"{idx:02d}_{slug}.png"
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=False, compress_level=6)
            atomic_write_bytes(out_png, buf.getvalue())
            arr = np.asarray(img, dtype=np.float32)
            v_row: dict[str, Any] = {
                "label": lbl,
                "png_path": str(out_png.resolve()),
                "size_px": [int(img.width), int(img.height)],
                "mean_rgb": [round(float(arr[..., c].mean()), 1) for c in range(3)],
                "camera": {k: v for k, v in cam.items() if not str(k).startswith("_")},
            }
            if cam.get("_resolved_from") and cam.get("target") is not None:
                v_row["resolved_from"] = str(cam["_resolved_from"])
                v_row["resolved_target_hu"] = list(cam["target"])
            views.append(v_row)
        return {
            "ok": True,
            "execution_mode": "headless_warm",
            "workflow": "vmf_overlay",
            "scene_revision": int(sess.scene_revision),
            "scene_key": f"vmf:{sess.active_document_path or be.base_data.scene_name}",
            "preset": preset_key,
            "renderer": "opengl_fbo" if use_gl else "software_fallback",
            "output_dir": str(out_root),
            "view_count": len(views),
            "views": views,
            "total_seconds": round(time.perf_counter() - t0, 4),
        }

    state, terrain = session._require_scene()
    pockets = session._collect_pockets(state, terrain.heightfield)
    if not cams:
        cams = session._default_cameras(state, terrain.heightfield, pockets)[:1]

    use_gl = ren._ensure_gl(gd)
    if use_gl:
        ren._sync_gl_scene(state, terrain, gd, session._mprefab_service)
    views = []
    for idx, raw_cam in enumerate(cams[:8]):
        cam = resolve_headless_camera_spec(session, raw_cam) if isinstance(raw_cam, Mapping) else {}
        lbl = str(cam.get("label") or f"view_{idx}")
        img = ren._grab_gl_panel(cam, pw, ph) if use_gl else ren._minimap_panel(state, terrain, pockets, pw, ph)
        slug = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in lbl.lower()).strip("_") or f"v{idx}"
        out_png = out_root / f"{idx:02d}_{slug}.png"
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=False, compress_level=6)
        atomic_write_bytes(out_png, buf.getvalue())
        arr = np.asarray(img, dtype=np.float32)
        v_row = {
            "label": lbl,
            "png_path": str(out_png.resolve()),
            "size_px": [int(img.width), int(img.height)],
            "mean_rgb": [round(float(arr[..., c].mean()), 1) for c in range(3)],
            "camera": {k: v for k, v in cam.items() if not str(k).startswith("_")},
        }
        if cam.get("_resolved_from") and cam.get("target") is not None:
            v_row["resolved_from"] = str(cam["_resolved_from"])
            v_row["resolved_target_hu"] = list(cam["target"])
        views.append(v_row)
    return {
        "ok": True,
        "execution_mode": "headless_warm",
        "workflow": "procedural",
        "preset": preset_key,
        "renderer": "opengl_fbo" if use_gl else "software_fallback",
        "output_dir": str(out_root),
        "view_count": len(views),
        "views": views,
        "total_seconds": round(time.perf_counter() - t0, 4),
    }


def headless_probe_tactics(session: WarmMapireSession, args: Mapping[str, Any]) -> dict[str, Any]:
    sess = session._coordinator.session
    is_vmf = sess.is_vmf_overlay_mode
    if is_vmf and sess.scene_controller.vmf_backend is not None:
        be, st, tr = sess.scene_controller.vmf_backend, None, None
    else:
        st, tr = session._require_scene()
        be = None
    res = probe_tactics_and_vehicle(
        vmf_backend=be,
        project_state=st,
        terrain_result=tr,
        start_xy=args.get("start_xy"),
        goal_xy=args.get("goal_xy"),
        waypoints=args.get("waypoints") or (),
        unit=str(args.get("unit") or args.get("vehicle_id") or "nf_heavy"),
        max_time_s=float(args.get("max_time_s", 90.0)),
        goal_tolerance_hu=float(args.get("goal_tolerance_hu", 160.0)),
        build_probes=args.get("build_probes") or (),
        include_check_report=bool(args.get("include_check_report", True)),
        spatial_cache=sess.spatial_probe_cache,
        force_recompute=bool(args.get("force_recompute", False)),
        scene_revision=sess.scene_revision,
    )
    res["execution_mode"] = "headless_warm"
    return res


def headless_save_checkpoint(session: WarmMapireSession, args: Mapping[str, Any]) -> dict[str, Any]:
    sess = session._coordinator.session
    label = args.get("checkpoint_label")
    raw_path = args.get("overlay_path") or args.get("path")
    target = Path(str(raw_path)).expanduser().resolve() if raw_path else None
    if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
        res = sess.scene_controller.save_checkpoint(path=target, checkpoint_label=str(label) if label else None)
    else:
        res = sess.project_controller.save_checkpoint(path=target, checkpoint_label=str(label) if label else None)
    tok = sess.active_revision_token
    res["execution_mode"] = "headless_warm"
    res["revision_id"] = ":".join(str(getattr(part, "value", part)) for part in tok)
    res["timeout_class"] = classify_bridge_timeout("save_checkpoint", args).value
    return res


def headless_patch_bsp_entities(args: Mapping[str, Any]) -> dict[str, Any]:
    raw_bsp = str(args.get("bsp_path") or "").strip()
    if not raw_bsp:
        return {"ok": False, "execution_mode": "headless_warm", "error_code": "MISSING_BSP_PATH", "error": "bsp_path is required."}
    try:
        res = patch_bsp_entities(
            raw_bsp,
            entity_overrides=args.get("entity_overrides"),
            add_entities=args.get("add_entities"),
            delete_targetnames=args.get("delete_targetnames"),
            vmf_path=args.get("vmf_path"),
            overlay_path=args.get("overlay_path"),
            create_backup=bool(args.get("create_backup", True)),
            output_path=args.get("output_path"),
            strict_targets=bool(args.get("strict_targets", True)),
            dry_run=bool(args.get("dry_run", False)),
        )
        out = res.to_dict()
        out["execution_mode"] = "headless_warm"
        return out
    except BspEntityPatchError as exc:
        out = exc.to_dict()
        out["execution_mode"] = "headless_warm"
        return out


def _sim_entities_from_bsp(bsp_path: Path) -> tuple[SimEntitySpec, ...]:
    _ver, data, lumps = read_bsp_raw_lumps(bsp_path)
    raw_ents = parse_bsp_entity_lump(data[lumps[0][0] : lumps[0][0] + lumps[0][1]])
    specs: list[SimEntitySpec] = []
    for idx, pairs in enumerate(raw_ents):
        cls = next((v for k, v in pairs if k.lower() == "classname"), "").strip()
        if not cls or cls.lower() == "worldspawn":
            continue
        tn = next((v for k, v in pairs if k.lower() == "targetname"), "").strip()
        kvs: list[tuple[str, str]] = []
        conns = []
        for k, v in pairs:
            if "\x1b" in v or (k.lower().startswith("on") and v.count(",") >= 4) or (k.lower() == "playersincount" and ("," in v or "\x1b" in v)):
                parsed = parse_connection_spec(k, v)
                if parsed is not None:
                    conns.append(parsed)
                    continue
            kvs.append((k, v))
        specs.append(SimEntitySpec(f"bsp_{idx:04d}", cls, tn, tuple(kvs), tuple(conns)))
    return tuple(specs)


def headless_simulate_io_logic(session: WarmMapireSession, args: Mapping[str, Any]) -> dict[str, Any]:
    if args.get("entities") is not None:
        ents: Any = args["entities"]
        source_kind = "explicit_entities"
    elif args.get("overlay_path"):
        ov_p = Path(str(args["overlay_path"])).expanduser().resolve()
        ents = extract_sim_entities_from_overlay_dict(json.loads(ov_p.read_text(encoding="utf-8")))
        source_kind = f"overlay_file:{ov_p.name}"
    elif args.get("bsp_path"):
        bsp_p = Path(str(args["bsp_path"])).expanduser().resolve()
        ents = _sim_entities_from_bsp(bsp_p)
        source_kind = f"bsp_file:{bsp_p.name}"
    else:
        sess = session._coordinator.session
        if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
            ents = extract_sim_entities_from_vmf_backend(sess.scene_controller.vmf_backend)
            source_kind = "vmf_overlay_session"
        else:
            ents = extract_sim_entities_from_procedural_state(sess.project_controller.state)
            source_kind = "procedural_session"
    res = simulate_io_logic(
        ents,
        args.get("stimuli"),
        max_events=int(args.get("max_events", DEFAULT_MAX_EVENTS)),
        auto_advance_timers=bool(args.get("auto_advance_timers", True)),
        horizon_sec=float(args["horizon_sec"]) if args.get("horizon_sec") is not None else None,
        assertions=args.get("assertions") or (),
    )
    res["execution_mode"] = "headless_warm"
    res["entity_source"] = source_kind
    return res


def headless_run_studio_guardians(
    session: WarmMapireSession,
    args: Mapping[str, Any],
    *,
    catalog_cache_dir: Path | None = None,
    use_catalog_disk_cache: bool = True,
) -> dict[str, Any]:
    sess = session._coordinator.session
    kwargs = parse_guardian_tool_kwargs(args)
    if kwargs.get("include_fgd_schema", True):
        kwargs["catalog_index"] = resolve_mcp_catalog_index(
            sess.game_dir,
            use_disk_cache=use_catalog_disk_cache,
            cache_dir=catalog_cache_dir,
        )
    if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
        out = run_studio_guardians_for_vmf(sess.scene_controller.vmf_backend, **kwargs)
    else:
        out = run_studio_guardians_for_procedural(
            sess.project_controller.state,
            sess.project_controller.terrain_result,
            **kwargs,
        )
    out["execution_mode"] = "headless_warm"
    return out


def enrich_mprefab_catalog_off_gui(
    session: WarmMapireSession | None,
    payload: dict[str, Any],
    *,
    query: str | None,
    mprefab_service: Any | None = None,
) -> dict[str, Any]:
    """Merge disk-discovered ``.mprefab`` bundles in the MCP worker process (0 Qt main-thread I/O)."""
    raw_pdir = payload.get("project_dir")
    pdir = Path(str(raw_pdir)) if raw_pdir else None
    svc = mprefab_service if mprefab_service is not None else (session._mprefab_service if session is not None else None)
    if svc is None:
        return payload
    scan_dirs = svc.default_scan_dirs(pdir)
    if not scan_dirs:
        return payload
    existing = list(payload.get("mprefabs") or ())
    seen_ids = {str(m.get("asset_id") or "").lower() for m in existing}
    q_norm = (query or "").strip().lower()
    for it in svc.scan_catalog(scan_dirs):
        aid = str(it.asset_id)
        if aid.lower() in seen_ids:
            continue
        entry = {
            "asset_id": aid,
            "label": aid,
            "kind": it.definition.kind,
            "source_format": it.source_format,
            "collision_mode": it.collision_mode,
            "collision_solid_count": int(it.convex_solid_count),
            "model_path": it.model_path,
            "bundle_path": str(it.bundle_path),
            "size_hu": [round(float(v), 2) for v in it.size_xyz_hu],
            "vis_blocker_count": it.vis_blocker_count,
            "loaded_in_scene": False,
        }
        if q_norm and not any(
            q_norm in str(entry[k]).lower()
            for k in ("asset_id", "label", "model_path", "bundle_path", "source_format", "collision_mode")
        ):
            continue
        existing.append(entry)
        seen_ids.add(aid.lower())
    out = dict(payload)
    out["mprefabs"] = existing
    out["count"] = len(existing)
    return out


def read_headless_resource(
    session: WarmMapireSession,
    base_uri: str,
    query: str | None,
    raw_uri: str,
    *,
    catalog_cache_dir: Path | None = None,
    use_catalog_disk_cache: bool = True,
) -> dict[str, Any]:
    coord = session._coordinator
    sess = coord.session
    placeables = coord.vmf_editing.placeable_catalog()
    if base_uri in ("mapire://catalog/entities", "mapire://catalog/props", "mapire://catalog/materials"):
        be = sess.scene_controller.vmf_backend if sess.is_vmf_overlay_mode else None
        vmf_mats = (
            tuple(be.surface.triangle_mesh.material_names)
            if (be is not None and be.surface.triangle_mesh is not None)
            else ()
        )
        return read_headless_indexed_catalog(
            base_uri,
            raw_uri,
            game_dir=sess.game_dir,
            entity_catalog=sess.scene_controller.entity_catalog,
            placeable_entries=placeables,
            vmf_materials=vmf_mats,
            use_disk_cache=use_catalog_disk_cache,
            cache_dir=catalog_cache_dir,
        )
    if base_uri == "mapire://catalog/mprefabs":
        svc = session._mprefab_service
        scan_dirs = svc.default_scan_dirs(sess.project_dir)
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
            for it in svc.scan_catalog(scan_dirs, imported_defs=sess.project_controller.state.mprefab_definitions)
        ]
        return serialize_mprefabs_catalog(
            sess.project_controller.state.mprefab_definitions, discovered_bundles=discovered, query=query
        )
    if base_uri == "mapire://catalog/batch_ops":
        p = parse_resource_uri_params(raw_uri)
        return serialize_batch_ops_catalog(query=p.query, detail=p.detail, limit=p.limit)
    if base_uri == "mapire://catalog/zones":
        return serialize_zones_catalog(query=query)
    if base_uri == "mapire://scene/check_report":
        is_vmf = sess.is_vmf_overlay_mode
        rep = build_scene_check_report(
            vmf_backend=sess.scene_controller.vmf_backend if is_vmf else None,
            project_state=None if is_vmf else sess.project_controller.state,
            terrain_result=None if is_vmf else sess.project_controller.terrain_result,
        )
        return filter_check_report(rep, query=query)
    if base_uri == "mapire://scene/topology":
        p = parse_resource_uri_params(raw_uri)
        is_vmf = sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None
        return build_scene_topology(
            vmf_backend=sess.scene_controller.vmf_backend if is_vmf else None,
            project_state=None if is_vmf else sess.project_controller.state,
            terrain_result=None if is_vmf else sess.project_controller.terrain_result,
            include=p.include,
            query=p.query,
        )
    if base_uri == "mapire://scene/objects":
        return headless_read_scene_objects(session, raw_uri)
    raise ValueError(f"Unknown Mapire resource URI: {raw_uri!r}")


def headless_apply_scene_batch(
    session: WarmMapireSession,
    args: Mapping[str, Any],
    *,
    build_snapshot: Any,
    scene_key: str,
    catalog_cache_dir: Path | None = None,
    use_catalog_disk_cache: bool = True,
    headless_camera: Any = None,
) -> dict[str, Any]:
    """Execute ACID scene batch + optional Stage 5D post-batch pipeline on headless session."""
    coord = session._coordinator
    sess = coord.session
    operations = args.get("operations")
    summary = str(args.get("summary") or "Agent scene batch").strip() or "Agent scene batch"
    pipe = parse_batch_pipeline_options(args)
    workflow_now = "vmf_overlay" if (sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None) else "procedural"
    if not isinstance(operations, (list, tuple)) or not operations:
        err_empty = {
            "ok": False, "execution_mode": "headless_warm",
            "error_code": "BATCH_VALIDATION_FAILED", "error": "operations must be a non-empty list.",
        }
        if pipe.dry_run:
            return build_dry_run_validation_error_receipt(
                execution_mode="headless_warm", workflow=workflow_now, summary=summary,
                scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                error_dict=err_empty,
            )
        return err_empty
    if pipe.checkpoint_label is not None:
        try:
            validate_checkpoint_label(pipe.checkpoint_label)
        except ValueError as exc:
            err_cp = {"ok": False, "execution_mode": "headless_warm", "error_code": "INVALID_CHECKPOINT_LABEL", "error": str(exc)}
            if pipe.dry_run:
                return build_dry_run_validation_error_receipt(
                    execution_mode="headless_warm", workflow=workflow_now, summary=summary,
                    scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                    error_dict=err_cp,
                )
            return err_cp
    scene_ops, chalk_selector, clear_op_count = partition_chalk_batch_ops(
        operations, args.get("consume_chalk_annotations", False)
    )
    if not scene_ops:
        if pipe.dry_run:
            return build_dry_run_receipt(
                execution_mode="headless_warm", workflow=workflow_now, summary=summary,
                scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                last_saved_revision=sess.last_saved_revision, step_results=[], symmetry_ok=True,
                vis_splitter_delta=0,
                elevation_deltas={"source": "none", "changed_samples": 0, "min_dz_hu": 0.0, "max_dz_hu": 0.0, "max_abs_dz_hu": 0.0, "max_slope_before_deg": 0.0, "max_slope_after_deg": 0.0, "max_slope_delta_deg": 0.0},
                save_checkpoint_requested=pipe.save_checkpoint_enabled,
            )
        cleared = coord.chalk_annotations.clear(chalk_selector)
        return {
            "ok": True, "execution_mode": "headless_warm",
            "workflow": "vmf_overlay" if sess.is_vmf_overlay_mode else "procedural",
            "summary": summary, "undo_steps_added": 0, "operation_count": clear_op_count,
            "scene_revision": int(sess.scene_revision), "symmetry_ok": True, "vis_splitter_delta": 0,
            "consumed_chalk_ids": cleared,
            "annotations_revision": int(coord.chalk_annotations.annotations_revision),
            "results": [{"step_index": 0, "op": "clear_chalk_annotations", "cleared_ids": cleared}],
        }
    before_chalk_cursor = coord.chalk_sync.current_history_cursor()

    loaded_mp_defs: dict[str, Any] = {}

    def _load_mp(raw_path: str):
        if str(raw_path).lower().endswith(".glb"):
            defn = compile_glb_for_headless_batch(session, raw_path)
            loaded_mp_defs[defn.asset_id] = defn
            return defn
        resolved = session._resolve_mprefab(raw_path)
        defn = session._mprefab_service.load_bundle_item(
            resolved, imported_defs=sess.project_controller.state.mprefab_definitions
        ).definition
        loaded_mp_defs[defn.asset_id] = defn
        return defn

    needs_snap_cat = any(isinstance(op, Mapping) and (op.get("drop_to_ground") or op.get("verify_hull_free")) for op in scene_ops)
    cat_idx = (
        resolve_mcp_catalog_index(sess.game_dir, use_disk_cache=use_catalog_disk_cache, cache_dir=catalog_cache_dir)
        if (needs_snap_cat or (pipe.needs_guardians and pipe.guardian_kwargs.get("include_fgd_schema", True)))
        else None
    )
    spatial_cache = sess.spatial_probe_cache

    def _attach_post_steps(
        out: dict[str, Any], *, is_vmf: bool, be: Any | None, ctrl: Any | None, guard_payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if guard_payload is not None:
            out["guardians"] = compact_guardian_summary(guard_payload, spatial_cache=spatial_cache)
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
            cp_args: dict[str, Any] = {}
            if pipe.checkpoint_label:
                cp_args["checkpoint_label"] = pipe.checkpoint_label
            if pipe.overlay_path:
                cp_args["overlay_path"] = pipe.overlay_path
            cp_res = headless_save_checkpoint(session, cp_args)
            out["checkpoint"] = {
                "saved": bool(cp_res.get("ok", True)),
                "overlay_path": cp_res.get("overlay_path"),
                "checkpoint_path": cp_res.get("checkpoint_path"),
                "checkpoint_label": cp_res.get("checkpoint_label"),
            }
        elif pipe.save_checkpoint_enabled and skip_reason:
            out["checkpoint"] = {"saved": False, "skipped_reason": skip_reason}
        out["has_unsaved_changes"] = bool(sess.is_dirty)
        out["last_saved_revision"] = sess.last_saved_revision
        out["rolled_back"] = False
        return out

    try:
        auto_promote_res = ensure_vmf_overlay_for_headless_batch(
            session,
            scene_ops,
            args,
            dry_run=pipe.dry_run,
            headless_camera=headless_camera,
        )
        if auto_promote_res is not None:
            scene_key = f"vmf:{auto_promote_res.get('document_path') or 'scene'}"
            before_chalk_cursor = coord.chalk_sync.current_history_cursor()
        if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
            be = sess.scene_controller.vmf_backend
            before_disp_rev = int(getattr(be, "displacement_revision", 0))
            before_snap = build_snapshot()
            before_vis, _ = compute_vis_and_symmetry_metrics(vmf_backend=be)
            before_elev = capture_elevation_slope_snapshot(vmf_backend=be) if pipe.dry_run else None
            baseline = (
                capture_pre_batch_guardian_baseline(vmf_backend=be)
                if (pipe.rollback_on_new_leaks_or_splitters or (pipe.dry_run and pipe.needs_guardians))
                else None
            )
            cand_doc, step_results = validate_and_build_vmf_batch(
                be, scene_ops, mirror_axis=coord.vmf_editing.empires.mirror_axis,
                mprefab_loader=_load_mp, definitions_by_id={d.asset_id: d for d in sess.project_controller.state.mprefab_definitions},
                catalog_index=cat_idx, summary=summary,
            )
            if pipe.dry_run:
                guard_payload: dict[str, Any] | None = None
                guardian_deltas: dict[str, Any] | None = None
                would_rb, rb_reasons = False, []
                probes_out: list[dict[str, Any]] | None = None
                io_sim: dict[str, Any] | None = None
                with be.overlay_dry_run_scope(cand_doc):
                    after_vis, sym_ok = compute_vis_and_symmetry_metrics(vmf_backend=be)
                    after_elev = capture_elevation_slope_snapshot(vmf_backend=be)
                    elev_deltas = compute_elevation_slope_deltas(before_elev or {}, after_elev)
                    after_snap = build_snapshot()
                    if pipe.needs_guardians:
                        guard_payload = run_post_batch_guardians(
                            vmf_backend=be, options=pipe, catalog_index=cat_idx,
                            spatial_cache=None, scene_key=scene_key, scene_revision=int(sess.scene_revision),
                        )
                        if baseline is not None:
                            should_rb, guardian_deltas, rb_reasons = evaluate_guardian_rollback(baseline, guard_payload)
                            would_rb = bool(pipe.rollback_on_new_leaks_or_splitters and should_rb)
                    if pipe.clearance_probes:
                        probes_out = run_batch_clearance_probes(vmf_backend=be, probes=pipe.clearance_probes)
                    if pipe.simulate_io_enabled:
                        io_sim = run_post_batch_io_simulation(vmf_backend=be, options=pipe)
                return build_dry_run_receipt(
                    execution_mode="headless_warm", workflow="vmf_overlay", summary=summary,
                    scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                    last_saved_revision=sess.last_saved_revision, step_results=step_results,
                    symmetry_ok=bool(sym_ok), vis_splitter_delta=int(after_vis - before_vis),
                    elevation_deltas=elev_deltas, guardian_payload=guard_payload,
                    guardian_deltas=guardian_deltas, would_rollback=would_rb, rollback_reasons=rb_reasons,
                    clearance_probes=probes_out, io_simulation=io_sim,
                    save_checkpoint_requested=pipe.save_checkpoint_enabled,
                    before_snapshot=before_snap, after_snapshot=after_snap,
                )
            guard_payload = None
            if pipe.rollback_on_new_leaks_or_splitters and baseline is not None:
                be.apply_overlay(cand_doc, record_history=False, preview_key="mcp_batch_guard")
                guard_payload = run_post_batch_guardians(
                    vmf_backend=be, options=pipe, catalog_index=cat_idx,
                    spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(sess.scene_revision),
                )
                should_rb, deltas, reasons = evaluate_guardian_rollback(baseline, guard_payload)
                if should_rb:
                    be.cancel_overlay_preview()
                    return build_rollback_receipt(
                        execution_mode="headless_warm", workflow="vmf_overlay", summary=summary,
                        scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                        guardian_payload=guard_payload, deltas=deltas, reasons=reasons, spatial_cache=spatial_cache,
                    )
                be.commit_overlay_preview()
                sess.scene_controller.notify_vmf_overlay_mutated()
            else:
                be.apply_overlay(cand_doc, record_history=True)
                sess.scene_controller.notify_vmf_overlay_mutated()
                if pipe.needs_guardians:
                    guard_payload = run_post_batch_guardians(
                        vmf_backend=be, options=pipe, catalog_index=cat_idx,
                        spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(sess.scene_revision),
                    )
            for defn in loaded_mp_defs.values():
                sess.project_controller.register_mprefab_definition(defn)
            consumed_ids = coord.chalk_sync.consume_for_batch(chalk_selector, before_cursor=before_chalk_cursor)
            after_snap = build_snapshot()
            after_vis, sym_ok = compute_vis_and_symmetry_metrics(vmf_backend=be)
            out_vmf: dict[str, Any] = {
                "ok": True, "execution_mode": "headless_warm", "workflow": "vmf_overlay", "summary": summary,
                "undo_steps_added": 1, "operation_count": len(step_results), "scene_revision": int(sess.scene_revision),
                "symmetry_ok": bool(sym_ok), "vis_splitter_delta": int(after_vis - before_vis),
                "terrain_refreshed": int(getattr(be, "displacement_revision", 0)) != before_disp_rev,
                "results": step_results, "_before_snapshot": before_snap, "_after_snapshot": after_snap,
            }
            if consumed_ids:
                out_vmf["consumed_chalk_ids"] = consumed_ids
                out_vmf["annotations_revision"] = int(coord.chalk_annotations.annotations_revision)
            if auto_promote_res is not None:
                out_vmf["auto_promoted"] = True
                out_vmf["promoted_vmf_path"] = auto_promote_res.get("document_path")
            return _attach_post_steps(out_vmf, is_vmf=True, be=be, ctrl=None, guard_payload=guard_payload)

        ctrl = sess.project_controller
        before_terrain = ctrl.terrain_result
        before_strokes = ctrl.state.terrain_settings.sculpt_strokes
        before_snap = build_snapshot()
        before_vis, _ = compute_vis_and_symmetry_metrics(project_state=ctrl.state)
        before_elev = capture_elevation_slope_snapshot(terrain_result=ctrl.terrain_result) if pipe.dry_run else None
        baseline = (
            capture_pre_batch_guardian_baseline(project_state=ctrl.state, terrain_result=ctrl.terrain_result)
            if (pipe.rollback_on_new_leaks_or_splitters or (pipe.dry_run and pipe.needs_guardians))
            else None
        )
        compound_cmd, step_results = validate_and_build_procedural_batch(
            ctrl.state, ctrl.terrain_result, scene_ops, mprefab_loader=_load_mp, catalog_index=cat_idx, summary=summary,
        )
        if pipe.dry_run:
            cand_state = compound_cmd.apply(ctrl.state)
            cand_tr = (
                cand_state.terrain_result
                if (cand_state.terrain_result is not None and cand_state.terrain_result is not ctrl.terrain_result)
                else (
                    generate_terrain(cand_state)
                    if procedural_terrain_changed(ctrl.state, cand_state)
                    else ctrl.terrain_result
                )
            )
            after_vis, sym_ok = compute_vis_and_symmetry_metrics(project_state=cand_state)
            after_elev = capture_elevation_slope_snapshot(terrain_result=cand_tr)
            elev_deltas = compute_elevation_slope_deltas(before_elev or {}, after_elev)
            after_snap = build_procedural_inventory_snapshot(
                cand_state,
                cand_tr.heightfield if cand_tr is not None else None,
                scene_revision=int(sess.scene_revision),
                document_path=str(sess.active_document_path) if sess.active_document_path else None,
            )
            guard_payload = None
            guardian_deltas = None
            would_rb, rb_reasons = False, []
            if pipe.needs_guardians:
                guard_payload = run_post_batch_guardians(
                    project_state=cand_state, terrain_result=cand_tr, options=pipe, catalog_index=cat_idx,
                    spatial_cache=None, scene_key=scene_key, scene_revision=int(sess.scene_revision),
                )
                if baseline is not None:
                    should_rb, guardian_deltas, rb_reasons = evaluate_guardian_rollback(baseline, guard_payload)
                    would_rb = bool(pipe.rollback_on_new_leaks_or_splitters and should_rb)
            probes_out = (
                run_batch_clearance_probes(project_state=cand_state, terrain_result=cand_tr, probes=pipe.clearance_probes)
                if pipe.clearance_probes
                else None
            )
            io_sim = (
                run_post_batch_io_simulation(project_state=cand_state, options=pipe)
                if pipe.simulate_io_enabled
                else None
            )
            return build_dry_run_receipt(
                execution_mode="headless_warm", workflow="procedural", summary=summary,
                scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                last_saved_revision=sess.last_saved_revision, step_results=step_results,
                symmetry_ok=bool(sym_ok), vis_splitter_delta=int(after_vis - before_vis),
                elevation_deltas=elev_deltas, guardian_payload=guard_payload,
                guardian_deltas=guardian_deltas, would_rollback=would_rb, rollback_reasons=rb_reasons,
                clearance_probes=probes_out, io_simulation=io_sim,
                save_checkpoint_requested=pipe.save_checkpoint_enabled,
                before_snapshot=before_snap, after_snapshot=after_snap,
            )
        guard_payload = None
        if pipe.rollback_on_new_leaks_or_splitters and baseline is not None:
            cand_state = compound_cmd.apply(ctrl.state)
            guard_payload = run_post_batch_guardians(
                project_state=cand_state, terrain_result=ctrl.terrain_result, options=pipe, catalog_index=cat_idx,
                spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(sess.scene_revision),
            )
            should_rb, deltas, reasons = evaluate_guardian_rollback(baseline, guard_payload)
            if should_rb:
                return build_rollback_receipt(
                    execution_mode="headless_warm", workflow="procedural", summary=summary,
                    scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                    guardian_payload=guard_payload, deltas=deltas, reasons=reasons, spatial_cache=spatial_cache,
                )
        ctrl.execute(compound_cmd)
        if ctrl.terrain_generation_pending:
            ctrl.replace_terrain(generate_terrain(ctrl.state))
        terrain_mutated = (ctrl.terrain_result is not before_terrain) or (ctrl.state.terrain_settings.sculpt_strokes != before_strokes)
        if pipe.needs_guardians and guard_payload is None:
            guard_payload = run_post_batch_guardians(
                project_state=ctrl.state, terrain_result=ctrl.terrain_result, options=pipe, catalog_index=cat_idx,
                spatial_cache=spatial_cache, scene_key=scene_key, scene_revision=int(sess.scene_revision),
            )
        consumed_ids = coord.chalk_sync.consume_for_batch(chalk_selector, before_cursor=before_chalk_cursor)
        session._renderer.mark_dirty("full")
        after_snap = build_snapshot()
        after_vis, sym_ok = compute_vis_and_symmetry_metrics(project_state=ctrl.state)
        out_proc: dict[str, Any] = {
            "ok": True, "execution_mode": "headless_warm", "workflow": "procedural", "summary": summary,
            "undo_steps_added": 1, "operation_count": len(step_results), "scene_revision": int(sess.scene_revision),
            "symmetry_ok": bool(sym_ok), "vis_splitter_delta": int(after_vis - before_vis),
            "terrain_refreshed": terrain_mutated,
            "results": step_results, "_before_snapshot": before_snap, "_after_snapshot": after_snap,
        }
        if consumed_ids:
            out_proc["consumed_chalk_ids"] = consumed_ids
            out_proc["annotations_revision"] = int(coord.chalk_annotations.annotations_revision)
        return _attach_post_steps(out_proc, is_vmf=False, be=None, ctrl=ctrl, guard_payload=guard_payload)
    except BatchValidationError as berr:
        err = berr.to_dict()
        err["execution_mode"] = "headless_warm"
        if pipe.dry_run:
            return build_dry_run_validation_error_receipt(
                execution_mode="headless_warm", workflow=workflow_now, summary=summary,
                scene_revision=int(sess.scene_revision), has_unsaved_changes=bool(sess.is_dirty),
                error_dict=err,
            )
        return err


__all__ = [
    "enrich_mprefab_catalog_off_gui",
    "headless_apply_scene_batch",
    "headless_capture_live_views",
    "headless_export_blockout_glb",
    "headless_patch_bsp_entities",
    "headless_probe_tactics",
    "headless_run_studio_guardians",
    "headless_save_checkpoint",
    "headless_simulate_io_logic",
    "read_headless_resource",
]
