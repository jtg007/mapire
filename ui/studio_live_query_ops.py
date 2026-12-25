"""Focused Live Studio query, history, and camera-target helpers for ``StudioLiveBridge``.

Keeps ``ui/studio_live_bridge.py``, ``ui/studio_live_bridge_handlers.py``, and
``ui/studio_live_bridge_ops.py`` comfortably below the 1,000-line ratchet while
centralizing Package B live operations (``sample_surface``, ``scene/objects``,
``history``, and ref/sector camera target resolution).

Zero direct ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping

from core.agent_context_selections import safe_sample_heightfield
from core.agent_resources import parse_resource_uri_params
from core.agent_scene_query import query_scene_objects
from core.agent_surface_query import sample_scene_surface
from core.agent_tactics_probe import build_scene_check_report
from core.project_state import ProjectState, generation_inputs
from core.scene.overlay_history import (
    default_sidecar_path,
    list_checkpoint_files,
    load_overlay_sidecar,
    resolve_checkpoint_file,
    validate_checkpoint_label,
)
from core.scene.vmf_object_adapters import describe_vmf_object
from core.scene.vmf_selection import VmfSelectionRef
from core.serialization import load_project, project_to_dict
from core.validation import ensure_valid

from .command_palette_service import parse_minimap_sector_query
from .mprefab_service import invalidate_mprefab_scale_status
from .studio_guardians_ops import collect_live_fgd_schema_inputs

if TYPE_CHECKING:
    from .main_window import MainWindow


def live_sample_surface(
    window: MainWindow,
    params: Mapping[str, Any],
    *,
    world_bounds_xy: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Run exact read-only BVH/HeightField point & raycast queries on the live Studio scene."""
    t0 = time.perf_counter()
    sess = window.session
    is_vmf = bool(sess.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    be = window.scene_controller.vmf_backend if is_vmf else None
    st = None if is_vmf else window.project_controller.state
    tr = None if is_vmf else window.project_controller.terrain_result
    hf = tr.heightfield if tr is not None else None
    try:
        res = sample_scene_surface(
            points_xy=params.get("points_xy") or (),
            rays=params.get("rays") or (),
            vmf_backend=be,
            project_state=st,
            heightfield=hf,
            bounds_xy=world_bounds_xy,
            ref_z=float(params["ref_z"]) if params.get("ref_z") is not None else None,
            include_layers=bool(params.get("include_layers", False)),
            include_water=bool(params.get("include_water", False)),
            respect_visibility_filters=bool(params.get("respect_visibility_filters", True)),
        )
    except ValueError as exc:
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": "INVALID_SURFACE_QUERY",
            "error": str(exc),
        }
    res["execution_mode"] = "live_gui"
    res["scene_revision"] = int(sess.scene_revision)
    res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return res


def live_read_scene_objects(
    window: MainWindow,
    uri: str,
    *,
    world_bounds_xy: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Serve ``mapire://scene/objects?...`` directly from live Studio state."""
    p = parse_resource_uri_params(uri)
    sess = window.session
    is_vmf = bool(sess.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    be = window.scene_controller.vmf_backend if is_vmf else None
    st = None if is_vmf else window.project_controller.state
    tr = None if is_vmf else window.project_controller.terrain_result
    hf = tr.heightfield if tr is not None else None
    res = query_scene_objects(
        vmf_backend=be,
        project_state=st,
        heightfield=hf,
        ids=p.ids,
        classnames=p.classnames,
        kinds=p.kinds,
        query=p.query,
        detail=p.detail,
        limit=p.limit,
        bounds_xy=world_bounds_xy,
    )
    res["execution_mode"] = "live_gui"
    res["scene_revision"] = int(sess.scene_revision)
    return res


_VALID_HISTORY_ACTIONS: frozenset[str] = frozenset(("undo", "redo", "list_checkpoints", "restore_checkpoint"))


@dataclass(frozen=True)
class _RestoreProceduralStateCmd:
    target_state: ProjectState

    def apply(self, state: ProjectState) -> ProjectState:
        return ensure_valid(self.target_state)


def _parse_history_steps(raw: Any) -> int:
    if raw is None:
        return 1
    if isinstance(raw, bool):
        raise ValueError("steps must be an integer between 1 and 10.")
    try:
        steps = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("steps must be an integer between 1 and 10.") from exc
    if steps < 1 or steps > 10:
        raise ValueError(f"steps must be between 1 and 10 (got {steps}).")
    return steps


def _resolve_live_main_checkpoint_path(window: MainWindow, raw_overlay_path: Any) -> Path | None:
    if raw_overlay_path:
        return Path(str(raw_overlay_path)).expanduser().resolve()
    sess = window.session
    if sess.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        sc = window.scene_controller
        if sc.sidecar_path is not None:
            return Path(sc.sidecar_path)
        return default_sidecar_path(sc.vmf_backend.base_data.source_vmf_path)
    return window.project_controller.project_path


def live_history_op(
    window: MainWindow,
    params: Mapping[str, Any],
    *,
    current_revision_id: Callable[[], str],
) -> dict[str, Any]:
    """Execute ``mapire_history`` (undo, redo, list_checkpoints, restore_checkpoint) on live Studio."""
    action = str(params.get("action") or "").strip().lower()
    if action not in _VALID_HISTORY_ACTIONS:
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": "INVALID_HISTORY_ACTION",
            "error": f"Unsupported action {params.get('action')!r}; expected one of {sorted(_VALID_HISTORY_ACTIONS)}.",
        }
    sess = window.session
    is_vmf = bool(sess.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    workflow = "vmf_overlay" if is_vmf else "procedural"

    if action in ("undo", "redo"):
        try:
            steps = _parse_history_steps(params.get("steps", 1))
        except ValueError as exc:
            return {"ok": False, "execution_mode": "live_gui", "error_code": "INVALID_HISTORY_PARAMS", "error": str(exc)}
        if hasattr(window, "_commit_active_sculpt_before_history"):
            window._commit_active_sculpt_before_history()
        before_rev = int(sess.scene_revision)
        applied = 0
        for _ in range(steps):
            if is_vmf:
                ok = window._vmf_presenter.undo_overlay_edit() if action == "undo" else window._vmf_presenter.redo_overlay_edit()
            else:
                ok = window._workspace.undo() if action == "undo" else window._workspace.redo()
            if not ok:
                break
            applied += 1
        if applied > 0:
            window._refresh()
            if not is_vmf and window.project_controller.terrain_generation_pending:
                window._schedule_auto_terrain_update()
            verb = "Undid" if action == "undo" else "Redid"
            window.statusBar().showMessage(f"{verb} {applied} step(s) via MCP.", 3000)
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "action": action,
            "workflow": workflow,
            "steps_requested": steps,
            "steps_applied": applied,
            "before_revision": before_rev,
            "scene_revision": int(sess.scene_revision),
            "revision_id": current_revision_id(),
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "has_unsaved_changes": bool(sess.is_dirty),
            "last_saved_revision": sess.last_saved_revision,
        }

    main_path = _resolve_live_main_checkpoint_path(window, params.get("overlay_path") or params.get("path"))
    if action == "list_checkpoints":
        lbl_flt = str(params.get("checkpoint_label") or "").strip() or None
        cps = list_checkpoint_files(main_path, workflow=workflow, label_filter=lbl_flt) if main_path is not None else []
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "action": "list_checkpoints",
            "workflow": workflow,
            "overlay_path": str(main_path) if main_path is not None else None,
            "checkpoint_count": len(cps),
            "checkpoints": cps,
            "scene_revision": int(sess.scene_revision),
            "revision_id": current_revision_id(),
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "has_unsaved_changes": bool(sess.is_dirty),
        }

    # restore_checkpoint
    raw_label = params.get("checkpoint_label")
    try:
        clean_label = validate_checkpoint_label(str(raw_label or ""))
    except ValueError as exc:
        return {"ok": False, "execution_mode": "live_gui", "error_code": "INVALID_CHECKPOINT_LABEL", "error": str(exc)}
    if main_path is None:
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": "NO_OVERLAY_PATH",
            "error": "No overlay/project path is bound yet; pass overlay_path or save a checkpoint first.",
        }
    cp_path = resolve_checkpoint_file(main_path, clean_label, workflow=workflow)
    if not cp_path.is_file():
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": "CHECKPOINT_NOT_FOUND",
            "error": f"Checkpoint {clean_label!r} not found at {cp_path}.",
            "checkpoint_label": clean_label,
            "checkpoint_path": str(cp_path),
        }
    before_rev = int(sess.scene_revision)
    if is_vmf:
        sc = window.scene_controller
        be = sc.vmf_backend
        assert be is not None
        try:
            doc = load_overlay_sidecar(cp_path)
        except Exception as exc:
            return {"ok": False, "execution_mode": "live_gui", "error_code": "CHECKPOINT_LOAD_FAILED", "error": str(exc)}
        before_hist_rev = int(be.history.current_rev)
        recon = be.replace_overlay(doc, reset_history=False)
        undo_added = 1 if int(be.history.current_rev) != before_hist_rev else 0
        be.prune_quick_hide()
        sc._prune_selection()
        sc.notify_vmf_overlay_mutated()
        window._vmf_presenter.sync_views(refresh_panel=True)
        window._refresh()
        window.statusBar().showMessage(f"Restored checkpoint '{clean_label}' (1 Undo step).", 3500)
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "action": "restore_checkpoint",
            "workflow": "vmf_overlay",
            "checkpoint_label": clean_label,
            "checkpoint_path": str(cp_path),
            "overlay_path": str(main_path),
            "undo_steps_added": undo_added,
            "before_revision": before_rev,
            "scene_revision": int(sess.scene_revision),
            "revision_id": current_revision_id(),
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "has_unsaved_changes": bool(sess.is_dirty),
            "last_saved_revision": sess.last_saved_revision,
            "sha256_matches": bool(recon.sha256_matches),
            "conflict_count": len(recon.conflicts),
            "warnings": [w.message for w in recon.warnings],
        }

    ctrl = window.project_controller
    try:
        loaded = load_project(cp_path)
    except Exception as exc:
        return {"ok": False, "execution_mode": "live_gui", "error_code": "CHECKPOINT_LOAD_FAILED", "error": str(exc)}
    if loaded == ctrl.document_state:
        undo_added = 0
    else:
        target_state = (
            replace(loaded, terrain_result=ctrl.terrain_result)
            if (ctrl.terrain_result is not None and generation_inputs(loaded) == generation_inputs(ctrl.state))
            else loaded
        )
        ctrl.execute(_RestoreProceduralStateCmd(target_state))
        undo_added = 1
    window._refresh()
    if ctrl.terrain_generation_pending:
        window._schedule_auto_terrain_update()
    window.statusBar().showMessage(f"Restored checkpoint '{clean_label}' (1 Undo step).", 3500)
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "action": "restore_checkpoint",
        "workflow": "procedural",
        "checkpoint_label": clean_label,
        "checkpoint_path": str(cp_path),
        "overlay_path": str(main_path),
        "undo_steps_added": undo_added,
        "before_revision": before_rev,
        "scene_revision": int(sess.scene_revision),
        "revision_id": current_revision_id(),
        "can_undo": bool(sess.can_undo),
        "can_redo": bool(sess.can_redo),
        "has_unsaved_changes": bool(sess.is_dirty),
        "last_saved_revision": sess.last_saved_revision,
    }


def resolve_live_camera_spec(
    window: MainWindow,
    cam_spec: Mapping[str, Any],
    *,
    world_bounds_xy: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Resolve optional ``ref: {kind, item_id}`` or ``sector: 'C4'`` camera targets for live capture."""
    out = dict(cam_spec)
    sess = window.session
    is_vmf = bool(sess.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    be = window.scene_controller.vmf_backend if is_vmf else None
    st = None if is_vmf else window.project_controller.state
    tr = None if is_vmf else window.project_controller.terrain_result
    hf = tr.heightfield if tr is not None else None
    if world_bounds_xy is None:
        if be is not None:
            b = be.surface.bounds
            bounds_xy = (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
        elif st is not None:
            hw, hh = 0.5 * float(st.map_width_hu), 0.5 * float(st.map_height_hu)
            bounds_xy = (-hw, hw, -hh, hh)
        else:
            bounds_xy = (-8192.0, 8192.0, -8192.0, 8192.0)
    else:
        bounds_xy = world_bounds_xy

    def _ground_z(gx: float, gy: float) -> float:
        if be is not None:
            hit = be.surface.sample_ground(gx, gy)
            if hit is not None:
                return float(hit.z)
        if hf is not None:
            return float(safe_sample_heightfield(hf, gx, gy))
        return 0.0

    raw_ref = out.get("ref")
    if isinstance(raw_ref, Mapping) and raw_ref.get("kind") and raw_ref.get("item_id"):
        kind = str(raw_ref["kind"]).strip()
        item_id = str(raw_ref["item_id"]).strip()
        tgt: tuple[float, float, float] | None = None
        diag: float | None = None
        if is_vmf and be is not None:
            desc = describe_vmf_object(be, VmfSelectionRef(kind, item_id))
            if desc is not None:
                tgt = (float(desc.origin[0]), float(desc.origin[1]), float(desc.origin[2]))
                bmin, bmax = desc.bounds_min, desc.bounds_max
                diag = math.sqrt((bmax[0] - bmin[0]) ** 2 + (bmax[1] - bmin[1]) ** 2 + (bmax[2] - bmin[2]) ** 2)
        if tgt is None:
            qres = query_scene_objects(
                vmf_backend=be,
                project_state=st,
                heightfield=hf,
                ids=(item_id,),
                kinds=(kind,),
                detail="compact",
                bounds_xy=bounds_xy,
            )
            objs = qres.get("objects") or ()
            if objs and isinstance(objs[0].get("origin_hu"), (list, tuple)) and len(objs[0]["origin_hu"]) >= 3:
                o = objs[0]["origin_hu"]
                tgt = (float(o[0]), float(o[1]), float(o[2]))
                bmin, bmax = objs[0].get("bounds_min_hu"), objs[0].get("bounds_max_hu")
                if isinstance(bmin, (list, tuple)) and isinstance(bmax, (list, tuple)) and len(bmin) >= 3 and len(bmax) >= 3:
                    diag = math.sqrt((float(bmax[0]) - float(bmin[0])) ** 2 + (float(bmax[1]) - float(bmin[1])) ** 2 + (float(bmax[2]) - float(bmin[2])) ** 2)
        if tgt is None:
            raise ValueError(f"Camera target ref not found: {raw_ref!r}")
        out["target"] = [round(tgt[0], 2), round(tgt[1], 2), round(tgt[2], 2)]
        out.setdefault("label", f"{kind}_{item_id}")
        if out.get("eye") is None and out.get("eye_hu") is None:
            def_dist = max(480.0, min(6500.0, (diag * 1.6 + 260.0) if diag is not None else 1200.0))
            out.setdefault("distance_hu", round(def_dist, 1))
            out.setdefault("pitch_deg", 28.0)
            out.setdefault("yaw_deg", 35.0)
        out["_resolved_from"] = f"ref:{kind}:{item_id}"
        return out

    if out.get("sector"):
        parsed = parse_minimap_sector_query(str(out["sector"]), bounds_xy, default_z=0.0)
        if parsed is None:
            raise ValueError(f"Invalid minimap sector in camera spec: {out['sector']!r}")
        sec_code, (sx, sy, _) = parsed
        sz = _ground_z(sx, sy)
        out["target"] = [round(sx, 2), round(sy, 2), round(sz, 2)]
        out.setdefault("label", f"sector_{sec_code.lower()}")
        if out.get("eye") is None and out.get("eye_hu") is None:
            side = max(256.0, bounds_xy[1] - bounds_xy[0], bounds_xy[3] - bounds_xy[2])
            out.setdefault("distance_hu", round(max(2400.0, min(9000.0, side * 0.22)), 1))
            out.setdefault("pitch_deg", 38.0)
            out.setdefault("yaw_deg", 0.0)
        out["_resolved_from"] = f"sector:{sec_code}"
        return out

    raw_orig = out.get("origin_hu")
    if out.get("target") is None and out.get("target_hu") is None and isinstance(raw_orig, (list, tuple)) and len(raw_orig) >= 2:
        ox, oy = float(raw_orig[0]), float(raw_orig[1])
        oz = float(raw_orig[2]) if len(raw_orig) >= 3 else _ground_z(ox, oy)
        out["target"] = [round(ox, 2), round(oy, 2), round(oz, 2)]
    return out


def attach_live_batch_fgd_inputs(
    out: dict[str, Any],
    window: MainWindow,
    *,
    is_vmf: bool,
    params: Mapping[str, Any],
    pipe: Any,
    project_state_override: Any | None = None,
) -> dict[str, Any]:
    """Attach lightweight in-RAM FGD schema inputs onto a live batch receipt for off-GUI verification."""
    if (
        bool(params.get("_attach_fgd_schema_inputs", False))
        and bool(getattr(pipe, "needs_guardians", False))
        and bool(getattr(pipe, "guardian_kwargs", {}).get("include_fgd_schema", True))
        and isinstance(out.get("guardians"), Mapping)
    ):
        out["_batch_fgd_schema_inputs"] = collect_live_fgd_schema_inputs(
            window, is_vmf=is_vmf, project_state_override=project_state_override
        )
    return out


def build_live_audit_and_compile_payload(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Build live check report plus optional zero-disk-I/O in-RAM snapshot for off-GUI compile."""
    sess = window.session
    is_vmf = bool(sess.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    be = window.scene_controller.vmf_backend if is_vmf else None
    rep = build_scene_check_report(
        vmf_backend=be,
        project_state=None if is_vmf else window.project_controller.state,
        terrain_result=None if is_vmf else window.project_controller.terrain_result,
    )
    out: dict[str, Any] = {
        "ok": True,
        "execution_mode": "live_gui",
        "workflow": "vmf_overlay" if is_vmf else "procedural",
        "profile_requested": str(params.get("profile") or "FAST_HDR"),
        "check_report": rep,
        "compile": {"executed": False},
        "ingame_capture": {"executed": False},
    }
    if bool(params.get("_prepare_off_gui_compile", False)):
        gd = str(sess.game_dir) if sess.game_dir is not None else None
        if is_vmf and be is not None:
            vmf_path = str(sess.active_document_path or getattr(be.base_data, "source_vmf_path", "") or "")
            out["_compile_snapshot"] = {
                "workflow": "vmf_overlay",
                "vmf_path": vmf_path,
                "scene_name": str(be.base_data.scene_name),
                "game_dir": gd,
                "overlay_dict": be.overlay.to_dict(),
            }
        else:
            st = window.project_controller.state
            out["_compile_snapshot"] = {
                "workflow": "procedural",
                "map_name": str(st.map_name),
                "game_dir": gd,
                "project_dict": project_to_dict(st),
            }
    return out


def live_register_precompiled_glb_mprefab(
    window: MainWindow,
    params: Mapping[str, Any],
    *,
    place_fn: Callable[[MainWindow, Mapping[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Register/hot-reload an already off-GUI-compiled ``.mprefab`` bundle in Live Studio (0 GUI compile)."""
    bundle_raw = str(params.get("_precompiled_bundle_path") or "").strip()
    if not bundle_raw:
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": "MISSING_PRECOMPILED_BUNDLE",
            "error": "_precompiled_bundle_path is required.",
        }
    bundle_path = Path(bundle_raw).expanduser().resolve()
    if not bundle_path.is_file():
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": "PRECOMPILED_BUNDLE_NOT_FOUND",
            "error": f"Precompiled .mprefab bundle not found: {bundle_path}",
        }
    meta = params.get("_precompiled_meta") if isinstance(params.get("_precompiled_meta"), Mapping) else {}
    ctrl = window.project_controller
    item = window._mprefab_service.load_bundle_item(bundle_path, imported_defs=ctrl.state.mprefab_definitions)
    defn = item.definition
    already = any(d.asset_id == defn.asset_id for d in ctrl.state.mprefab_definitions)
    if already and hasattr(ctrl, "refresh_mprefab_definition"):
        ctrl.refresh_mprefab_definition(defn)
    else:
        ctrl.register_mprefab_definition(defn)
    invalidate_mprefab_scale_status(bundle_path)
    window._on_mprefab_definition_reloaded(defn.asset_id)
    window._refresh()

    out: dict[str, Any] = {
        "ok": True,
        "execution_mode": "live_gui",
        "compiled_off_gui": True,
        "action": "hot_reloaded" if already else "imported",
        "asset_id": defn.asset_id,
        "bundle_path": str(bundle_path),
        "model_path": defn.model_path,
        "source_format": defn.effective_source_format,
        "source_glb_path": defn.source_glb_path or str(meta.get("source_glb_path") or params.get("glb_path") or ""),
        "source_glb_sha256": defn.source_glb_sha256,
        "collision_mode": defn.collision_mode,
        "collision_solid_count": int(defn.collision_solid_count),
        "collision_audit": meta.get("collision_audit"),
        "warnings": list(meta.get("warnings") or ()),
        "size_hu": [round(float(v), 2) for v in defn.size_hu],
        "materials": list(defn.materials),
        "cache_hit": bool(meta.get("cache_hit", False)),
        "compile_seconds": float(meta.get("compile_seconds", 0.0)),
        "invalidated_scale_entries": int(meta.get("invalidated_scale_entries", 0)),
    }

    should_place = bool(params.get("place", False)) or (
        params.get("place") is None and params.get("x") is not None and params.get("y") is not None
    )
    if should_place and place_fn is not None:
        place_params = {
            "mprefab_path": str(bundle_path),
            "x": float(params.get("x", 0.0)),
            "y": float(params.get("y", 0.0)),
            "yaw": float(params.get("yaw", 0.0)),
            "z_offset_hu": float(params.get("z_offset_hu", 0.0)),
            "scale": float(params.get("scale", 1.0)),
            "skin": int(params.get("skin", 0)),
            "carve_pocket": bool(params.get("carve_pocket", True)),
            "mirror": bool(params.get("mirror", True)),
            "instance_id": params.get("instance_id"),
        }
        out["placement"] = place_fn(window, place_params)
    return out


__all__ = [
    "attach_live_batch_fgd_inputs",
    "build_live_audit_and_compile_payload",
    "live_history_op",
    "live_read_scene_objects",
    "live_register_precompiled_glb_mprefab",
    "live_sample_surface",
    "resolve_live_camera_spec",
]
