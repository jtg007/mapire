"""Headless MCP query, history, camera-target, and inline-image helpers for ``MapireMcpRouter``.

Keeps ``tools/mcp_router.py`` (<= 820 lines) and ``tools/mcp_router_headless.py`` (< 1,000 lines)
comfortably within their line-count ratchets while housing Package B workflow boosters.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, replace
import io
import math
from pathlib import Path
import time
from typing import Any, Mapping

from PIL import Image

from core.agent_context_selections import safe_sample_heightfield
from core.agent_resources import parse_resource_uri_params
from core.agent_scene_query import query_scene_objects
from core.agent_surface_query import sample_scene_surface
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
from core.serialization import load_project
from core.terrain.generator import generate_terrain
from core.validation import ensure_valid
from tools.mcp_warm_session import WarmMapireSession
from ui.command_palette_service import parse_minimap_sector_query


def headless_sample_surface(
    session: WarmMapireSession,
    args: Mapping[str, Any],
    *,
    bounds_xy: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Run exact read-only BVH/HeightField point & raycast queries on the headless warm session."""
    t0 = time.perf_counter()
    sess = session._coordinator.session
    is_vmf = bool(sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None)
    if is_vmf:
        be = sess.scene_controller.vmf_backend
        st, hf = None, None
    else:
        be = None
        st = sess.project_controller.state
        tr = sess.project_controller.terrain_result
        if tr is None:
            st, tr = session._require_scene()
        hf = tr.heightfield if tr is not None else None
    try:
        res = sample_scene_surface(
            points_xy=args.get("points_xy") or (),
            rays=args.get("rays") or (),
            vmf_backend=be,
            project_state=st,
            heightfield=hf,
            bounds_xy=bounds_xy,
            ref_z=float(args["ref_z"]) if args.get("ref_z") is not None else None,
            include_layers=bool(args.get("include_layers", False)),
            include_water=bool(args.get("include_water", False)),
            respect_visibility_filters=bool(args.get("respect_visibility_filters", True)),
        )
    except ValueError as exc:
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": "INVALID_SURFACE_QUERY",
            "error": str(exc),
        }
    res["execution_mode"] = "headless_warm"
    res["scene_revision"] = int(sess.scene_revision)
    res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return res


def headless_read_scene_objects(
    session: WarmMapireSession,
    raw_uri: str,
    *,
    bounds_xy: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Serve ``mapire://scene/objects?...`` directly from headless warm session state."""
    p = parse_resource_uri_params(raw_uri)
    sess = session._coordinator.session
    is_vmf = bool(sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None)
    be = sess.scene_controller.vmf_backend if is_vmf else None
    st = None if is_vmf else sess.project_controller.state
    tr = None if is_vmf else sess.project_controller.terrain_result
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
        bounds_xy=bounds_xy,
    )
    res["execution_mode"] = "headless_warm"
    res["scene_revision"] = int(sess.scene_revision)
    return res


_VALID_HISTORY_ACTIONS: frozenset[str] = frozenset(("undo", "redo", "list_checkpoints", "restore_checkpoint"))


@dataclass(frozen=True)
class _RestoreHeadlessProjectCmd:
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


def _headless_revision_id(sess: Any) -> str:
    tok = sess.active_revision_token
    return ":".join(str(getattr(part, "value", part)) for part in tok)


def _resolve_headless_main_checkpoint_path(sess: Any, raw_overlay_path: Any) -> Path | None:
    if raw_overlay_path:
        return Path(str(raw_overlay_path)).expanduser().resolve()
    if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
        sc = sess.scene_controller
        if sc.sidecar_path is not None:
            return Path(sc.sidecar_path)
        return default_sidecar_path(sc.vmf_backend.base_data.source_vmf_path)
    return sess.project_controller.project_path


def headless_history_op(session: WarmMapireSession, args: Mapping[str, Any]) -> dict[str, Any]:
    """Execute ``mapire_history`` (undo, redo, list_checkpoints, restore_checkpoint) on headless session."""
    action = str(args.get("action") or "").strip().lower()
    if action not in _VALID_HISTORY_ACTIONS:
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": "INVALID_HISTORY_ACTION",
            "error": f"Unsupported action {args.get('action')!r}; expected one of {sorted(_VALID_HISTORY_ACTIONS)}.",
        }
    coord = session._coordinator
    sess = coord.session
    is_vmf = bool(sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None)
    workflow = "vmf_overlay" if is_vmf else "procedural"

    if action in ("undo", "redo"):
        try:
            steps = _parse_history_steps(args.get("steps", 1))
        except ValueError as exc:
            return {"ok": False, "execution_mode": "headless_warm", "error_code": "INVALID_HISTORY_PARAMS", "error": str(exc)}
        before_rev = int(sess.scene_revision)
        applied = 0
        for _ in range(steps):
            ok = coord.undo() if action == "undo" else coord.redo()
            if not ok:
                break
            applied += 1
        return {
            "ok": True,
            "execution_mode": "headless_warm",
            "action": action,
            "workflow": workflow,
            "steps_requested": steps,
            "steps_applied": applied,
            "before_revision": before_rev,
            "scene_revision": int(sess.scene_revision),
            "revision_id": _headless_revision_id(sess),
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "has_unsaved_changes": bool(sess.is_dirty),
            "last_saved_revision": sess.last_saved_revision,
        }

    main_path = _resolve_headless_main_checkpoint_path(sess, args.get("overlay_path") or args.get("path"))
    if action == "list_checkpoints":
        lbl_flt = str(args.get("checkpoint_label") or "").strip() or None
        cps = list_checkpoint_files(main_path, workflow=workflow, label_filter=lbl_flt) if main_path is not None else []
        return {
            "ok": True,
            "execution_mode": "headless_warm",
            "action": "list_checkpoints",
            "workflow": workflow,
            "overlay_path": str(main_path) if main_path is not None else None,
            "checkpoint_count": len(cps),
            "checkpoints": cps,
            "scene_revision": int(sess.scene_revision),
            "revision_id": _headless_revision_id(sess),
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "has_unsaved_changes": bool(sess.is_dirty),
        }

    # restore_checkpoint
    raw_label = args.get("checkpoint_label")
    try:
        clean_label = validate_checkpoint_label(str(raw_label or ""))
    except ValueError as exc:
        return {"ok": False, "execution_mode": "headless_warm", "error_code": "INVALID_CHECKPOINT_LABEL", "error": str(exc)}
    if main_path is None:
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": "NO_OVERLAY_PATH",
            "error": "No overlay/project path is bound yet; pass overlay_path or save a checkpoint first.",
        }
    cp_path = resolve_checkpoint_file(main_path, clean_label, workflow=workflow)
    if not cp_path.is_file():
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": "CHECKPOINT_NOT_FOUND",
            "error": f"Checkpoint {clean_label!r} not found at {cp_path}.",
            "checkpoint_label": clean_label,
            "checkpoint_path": str(cp_path),
        }
    before_rev = int(sess.scene_revision)
    if is_vmf:
        sc = sess.scene_controller
        be = sc.vmf_backend
        assert be is not None
        try:
            doc = load_overlay_sidecar(cp_path)
        except Exception as exc:
            return {"ok": False, "execution_mode": "headless_warm", "error_code": "CHECKPOINT_LOAD_FAILED", "error": str(exc)}
        before_hist_rev = int(be.history.current_rev)
        recon = be.replace_overlay(doc, reset_history=False)
        undo_added = 1 if int(be.history.current_rev) != before_hist_rev else 0
        be.prune_quick_hide()
        sc._prune_selection()
        sc.notify_vmf_overlay_mutated()
        return {
            "ok": True,
            "execution_mode": "headless_warm",
            "action": "restore_checkpoint",
            "workflow": "vmf_overlay",
            "checkpoint_label": clean_label,
            "checkpoint_path": str(cp_path),
            "overlay_path": str(main_path),
            "undo_steps_added": undo_added,
            "before_revision": before_rev,
            "scene_revision": int(sess.scene_revision),
            "revision_id": _headless_revision_id(sess),
            "can_undo": bool(sess.can_undo),
            "can_redo": bool(sess.can_redo),
            "has_unsaved_changes": bool(sess.is_dirty),
            "last_saved_revision": sess.last_saved_revision,
            "sha256_matches": bool(recon.sha256_matches),
            "conflict_count": len(recon.conflicts),
            "warnings": [w.message for w in recon.warnings],
        }

    ctrl = sess.project_controller
    try:
        loaded = load_project(cp_path)
    except Exception as exc:
        return {"ok": False, "execution_mode": "headless_warm", "error_code": "CHECKPOINT_LOAD_FAILED", "error": str(exc)}
    if loaded == ctrl.document_state:
        undo_added = 0
    else:
        if ctrl.terrain_result is not None and generation_inputs(loaded) == generation_inputs(ctrl.state):
            target_state = replace(loaded, terrain_result=ctrl.terrain_result)
        else:
            target_state = replace(loaded, terrain_result=generate_terrain(loaded))
        ctrl.execute(_RestoreHeadlessProjectCmd(target_state))
        undo_added = 1
    return {
        "ok": True,
        "execution_mode": "headless_warm",
        "action": "restore_checkpoint",
        "workflow": "procedural",
        "checkpoint_label": clean_label,
        "checkpoint_path": str(cp_path),
        "overlay_path": str(main_path),
        "undo_steps_added": undo_added,
        "before_revision": before_rev,
        "scene_revision": int(sess.scene_revision),
        "revision_id": _headless_revision_id(sess),
        "can_undo": bool(sess.can_undo),
        "can_redo": bool(sess.can_redo),
        "has_unsaved_changes": bool(sess.is_dirty),
        "last_saved_revision": sess.last_saved_revision,
    }


def resolve_headless_camera_spec(
    session: WarmMapireSession,
    cam_spec: Mapping[str, Any],
    *,
    bounds_xy: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Resolve optional ``ref: {kind, item_id}`` or ``sector: 'C4'`` camera targets on headless session."""
    out = dict(cam_spec)
    sess = session._coordinator.session
    is_vmf = bool(sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None)
    be = sess.scene_controller.vmf_backend if is_vmf else None
    st = None if is_vmf else sess.project_controller.state
    tr = None if is_vmf else sess.project_controller.terrain_result
    hf = tr.heightfield if tr is not None else None
    if bounds_xy is None:
        if be is not None:
            b = be.surface.bounds
            eff_bounds = (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
        elif st is not None:
            hw, hh = 0.5 * float(st.map_width_hu), 0.5 * float(st.map_height_hu)
            eff_bounds = (-hw, hw, -hh, hh)
        else:
            eff_bounds = (-8192.0, 8192.0, -8192.0, 8192.0)
    else:
        eff_bounds = bounds_xy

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
                bounds_xy=eff_bounds,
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
        parsed = parse_minimap_sector_query(str(out["sector"]), eff_bounds, default_z=0.0)
        if parsed is None:
            raise ValueError(f"Invalid minimap sector in camera spec: {out['sector']!r}")
        sec_code, (sx, sy, _) = parsed
        sz = _ground_z(sx, sy)
        out["target"] = [round(sx, 2), round(sy, 2), round(sz, 2)]
        out.setdefault("label", f"sector_{sec_code.lower()}")
        if out.get("eye") is None and out.get("eye_hu") is None:
            side = max(256.0, eff_bounds[1] - eff_bounds[0], eff_bounds[3] - eff_bounds[2])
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


def extract_capture_and_image_opts(
    tool_name: str,
    args: dict[str, Any],
) -> tuple[dict[str, Any] | None, Any]:
    """Pop opt-in inline-image controls and batch ``capture_views`` cleanly before dispatch."""
    inline_opts: dict[str, Any] | None = None
    capture_views_opt: Any = None
    if tool_name in ("mapire_capture_live_views", "mapire_render_visual_sheet"):
        ret_inline = bool(args.pop("return_inline_images", False))
        img_fmt = str(args.pop("image_format", "jpeg") or "jpeg").strip().lower()
        if img_fmt == "jpg":
            img_fmt = "jpeg"
        if img_fmt not in ("jpeg", "png"):
            img_fmt = "jpeg"
        raw_q = args.pop("jpeg_quality", 82)
        try:
            q = max(30, min(95, int(raw_q)))
        except (TypeError, ValueError):
            q = 82
        if ret_inline:
            inline_opts = {"image_format": img_fmt, "jpeg_quality": q}
    elif tool_name == "mapire_apply_scene_batch":
        capture_views_opt = args.pop("capture_views", None)
    return inline_opts, capture_views_opt


def encode_image_file_for_mcp(
    png_path: str | Path,
    *,
    image_format: str = "jpeg",
    jpeg_quality: int = 82,
) -> dict[str, Any] | None:
    """Encode a rendered PNG on disk into a compact MCP image block payload."""
    p = Path(png_path)
    if not p.is_file():
        return None
    fmt = "png" if str(image_format or "").strip().lower() == "png" else "jpeg"
    q = max(30, min(95, int(jpeg_quality)))
    if fmt == "png":
        raw = p.read_bytes()
        mime = "image/png"
    else:
        with Image.open(p) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=q, optimize=True)
            raw = buf.getvalue()
        mime = "image/jpeg"
    return {
        "data_b64": base64.b64encode(raw).decode("ascii"),
        "mime_type": mime,
        "byte_length": len(raw),
    }


def attach_inline_images_to_capture_payload(
    payload: dict[str, Any],
    *,
    image_format: str = "jpeg",
    jpeg_quality: int = 82,
) -> dict[str, Any]:
    """Attach internal ``_inline_images`` for changed capture views (skipping hash-gated unchanged views)."""
    if not payload.get("ok", True):
        return payload
    out = dict(payload)
    blocks: list[dict[str, Any]] = []
    eff_fmt = "png" if str(image_format or "").strip().lower() == "png" else "jpeg"
    for view in out.get("views") or ():
        if not isinstance(view, Mapping) or bool(view.get("unchanged")):
            continue
        png_path = view.get("png_path")
        if not png_path:
            continue
        enc = encode_image_file_for_mcp(png_path, image_format=eff_fmt, jpeg_quality=jpeg_quality)
        if enc is not None:
            enc["label"] = str(view.get("label") or view.get("view_id") or "")
            blocks.append(enc)
    out["inline_image_count"] = len(blocks)
    out["inline_image_format"] = eff_fmt
    if blocks:
        out["_inline_images"] = blocks
    return out


def attach_inline_image_to_visual_sheet(
    payload: dict[str, Any],
    *,
    image_format: str = "jpeg",
    jpeg_quality: int = 82,
) -> dict[str, Any]:
    """Attach internal ``_inline_images`` for ``mapire_render_visual_sheet`` output PNG."""
    if not payload.get("ok", True) or not payload.get("output_png"):
        return payload
    out = dict(payload)
    eff_fmt = "png" if str(image_format or "").strip().lower() == "png" else "jpeg"
    enc = encode_image_file_for_mcp(out["output_png"], image_format=eff_fmt, jpeg_quality=jpeg_quality)
    if enc is not None:
        enc["label"] = "visual_sheet"
        out["inline_image_count"] = 1
        out["inline_image_format"] = eff_fmt
        out["_inline_images"] = [enc]
    else:
        out["inline_image_count"] = 0
        out["inline_image_format"] = eff_fmt
    return out


def run_post_batch_capture_views(
    router: Any,
    receipt: dict[str, Any],
    capture_views_opt: Any,
    *,
    execution_mode: str,
    document_path: str | None,
) -> dict[str, Any]:
    """Execute optional 1-call ``capture_views`` right after a committed ``mapire_apply_scene_batch``."""
    if not capture_views_opt:
        return receipt
    out = dict(receipt)
    if out.get("dry_run"):
        out["capture_views"] = {"captured": False, "skipped_reason": "dry_run"}
        return out
    if out.get("rolled_back") or not out.get("ok", True):
        out["capture_views"] = {"captured": False, "skipped_reason": "rolled_back" if out.get("rolled_back") else "batch_failed"}
        return out

    cap_args: dict[str, Any] = dict(capture_views_opt) if isinstance(capture_views_opt, Mapping) else {"include_current_view": True}
    focus_touched = bool(cap_args.pop("focus_touched", False))
    if focus_touched and not cap_args.get("cameras") and isinstance(out.get("touched_bounds_hu"), (list, tuple)) and len(out["touched_bounds_hu"]) == 6:
        b = [float(v) for v in out["touched_bounds_hu"]]
        cx, cy, cz = 0.5 * (b[0] + b[3]), 0.5 * (b[1] + b[4]), 0.5 * (b[2] + b[5])
        diag = math.sqrt((b[3] - b[0]) ** 2 + (b[4] - b[1]) ** 2 + (b[5] - b[2]) ** 2)
        cap_args["cameras"] = [
            {
                "label": "touched_focus",
                "target": [round(cx, 2), round(cy, 2), round(cz, 2)],
                "distance_hu": round(max(640.0, min(6500.0, diag * 1.5 + 320.0)), 1),
                "pitch_deg": 30.0,
                "yaw_deg": 35.0,
            }
        ]
    cap_args.setdefault("execution_mode", execution_mode)
    if document_path is not None:
        cap_args.setdefault("document_path", document_path)
    cap_res = router.call_tool("mapire_capture_live_views", cap_args)
    inline_imgs = cap_res.pop("_inline_images", None) if isinstance(cap_res, dict) else None
    out["capture_views"] = cap_res
    if inline_imgs:
        out["_inline_images"] = inline_imgs
    return out


__all__ = [
    "attach_inline_image_to_visual_sheet",
    "attach_inline_images_to_capture_payload",
    "encode_image_file_for_mcp",
    "extract_capture_and_image_opts",
    "headless_history_op",
    "headless_read_scene_objects",
    "headless_sample_surface",
    "resolve_headless_camera_spec",
    "run_post_batch_capture_views",
]
