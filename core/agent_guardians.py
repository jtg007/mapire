"""Pure-core MCP Guardian orchestrator, Check-Report summary & ACID batch fix (Etappe 4b.4).

Unifies Etappe 4b guardians for both Live Studio GUI and Headless Warm MCP:
- ``mapire_run_studio_guardians``: runs VIS-splitter detection, pre-compile
  ``func_areaportal`` seal checks, instant Live Leak Radar, and Vehicle Clearance/Ramp
  gauge in one typed JSON response.
- ``summarize_guardians_for_check_report``: attaches live guardian diagnostics to
  ``mapire://scene/check_report``.
- ACID ``mapire_apply_scene_batch`` operation ``fix_vis_splitters_to_detail``
  (supports ``target_ids`` or ``"all_flagged"``, strictly 1 Undo step).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Mapping, Sequence

from .catalog_schemas import UnifiedCatalogIndex
from .clearance_gauge import (
    evaluate_clearance_gauge_for_procedural,
    evaluate_clearance_gauge_for_vmf,
)
from .commands import Command
from .fgd_schema_guardian import (
    scan_fgd_schema_for_procedural,
    scan_fgd_schema_for_vmf,
)
from .live_leak_radar import scan_live_leaks_for_procedural, scan_live_leaks_for_vmf
from .project_state import ProjectState
from .scene.overlay import VmfOverlayDocument
from .tracktrain_builder import (
    scan_tracktrain_and_parenting_for_procedural,
    scan_tracktrain_and_parenting_for_vmf,
)
from .vis_and_portal_guardian import (
    build_fix_vis_splitters_procedural,
    build_fix_vis_splitters_vmf,
    scan_areaportal_seals_for_procedural,
    scan_areaportal_seals_for_vmf,
    scan_vis_splitters_for_procedural,
    scan_vis_splitters_for_vmf,
)

GUARDIAN_4B_BATCH_OPS: frozenset[str] = frozenset(
    (
        "fix_vis_splitters_to_detail",
        "fix_vis_splitters_to_func_detail",
    )
)
COMPACT_GUARDIANS_MAX_BYTES: int = 5950


def _normalize_opt_str_list(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        tok = raw.strip()
        return [tok] if tok else None
    if isinstance(raw, (list, tuple)):
        out = [str(v).strip() for v in raw if str(v).strip()]
        return out or None
    return None


def _normalize_target_ids(raw: Any) -> str | list[str]:
    if raw is None:
        return "all_flagged"
    if isinstance(raw, str):
        tok = raw.strip()
        if not tok or tok.lower() in ("all", "all_flagged", "*"):
            return "all_flagged"
        return [tok]
    if isinstance(raw, (list, tuple)):
        out = [str(v).strip() for v in raw if str(v).strip()]
        return out if out else "all_flagged"
    return "all_flagged"


def run_studio_guardians_for_vmf(
    backend: Any,
    *,
    include_vis_splitters: bool = True,
    include_areaportals: bool = True,
    include_leak_radar: bool = True,
    include_clearance: bool = True,
    include_tracktrain: bool = True,
    include_fgd_schema: bool = True,
    catalog_index: UnifiedCatalogIndex | None = None,
    vehicle: str = "nf_heavy",
    brush_ids: Sequence[str] | None = None,
    corridor_origin_hu: Sequence[float] | None = None,
    corridor_yaw_deg: float | None = None,
    corridor_forward_xy: Sequence[float] | None = None,
    build_check_building: str | None = None,
    build_origin_xy: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run all requested Etappe 4b/4c/5A guardians on an active :class:`VmfOverlaySceneBackend`."""
    t0 = time.perf_counter()
    vis_rep = scan_vis_splitters_for_vmf(backend) if include_vis_splitters else None
    ap_rep = scan_areaportal_seals_for_vmf(backend) if include_areaportals else None
    leak_rep = scan_live_leaks_for_vmf(backend) if include_leak_radar else None
    tt_rep = scan_tracktrain_and_parenting_for_vmf(backend) if include_tracktrain else None
    fgd_rep = (
        scan_fgd_schema_for_vmf(backend, catalog_index)
        if (include_fgd_schema and catalog_index is not None)
        else None
    )
    clr_rep = (
        evaluate_clearance_gauge_for_vmf(
            backend,
            vehicle=vehicle,
            brush_ids=brush_ids,
            corridor_origin_hu=corridor_origin_hu,
            corridor_yaw_deg=corridor_yaw_deg,
            corridor_forward_xy=corridor_forward_xy,
            build_check_building=build_check_building,
            build_origin_xy=build_origin_xy,
        )
        if include_clearance
        else None
    )
    return _assemble_guardian_payload(
        workflow="vmf_overlay",
        scene_name=str(backend.base_data.scene_name),
        vis_rep=vis_rep,
        ap_rep=ap_rep,
        leak_rep=leak_rep,
        clr_rep=clr_rep,
        tt_rep=tt_rep,
        fgd_rep=fgd_rep,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def run_studio_guardians_for_procedural(
    state: ProjectState,
    terrain_result: Any | None = None,
    *,
    include_vis_splitters: bool = True,
    include_areaportals: bool = True,
    include_leak_radar: bool = True,
    include_clearance: bool = True,
    include_tracktrain: bool = True,
    include_fgd_schema: bool = True,
    catalog_index: UnifiedCatalogIndex | None = None,
    vehicle: str = "nf_heavy",
    brush_ids: Sequence[str] | None = None,
    corridor_origin_hu: Sequence[float] | None = None,
    corridor_yaw_deg: float | None = None,
    corridor_forward_xy: Sequence[float] | None = None,
    build_check_building: str | None = None,
    build_origin_xy: Sequence[float] | None = None,
    include_procedural_world_hull: bool | None = None,
) -> dict[str, Any]:
    """Run all requested Etappe 4b/4c/5A guardians on a procedural :class:`ProjectState`."""
    t0 = time.perf_counter()
    vis_rep = scan_vis_splitters_for_procedural(state) if include_vis_splitters else None
    ap_rep = scan_areaportal_seals_for_procedural(state) if include_areaportals else None
    leak_rep = (
        scan_live_leaks_for_procedural(
            state,
            terrain_result,
            include_procedural_world_hull=include_procedural_world_hull,
        )
        if include_leak_radar
        else None
    )
    tt_rep = scan_tracktrain_and_parenting_for_procedural(state) if include_tracktrain else None
    fgd_rep = (
        scan_fgd_schema_for_procedural(state, catalog_index)
        if (include_fgd_schema and catalog_index is not None)
        else None
    )
    clr_rep = (
        evaluate_clearance_gauge_for_procedural(
            state,
            terrain_result,
            vehicle=vehicle,
            brush_ids=brush_ids,
            corridor_origin_hu=corridor_origin_hu,
            corridor_yaw_deg=corridor_yaw_deg,
            corridor_forward_xy=corridor_forward_xy,
            build_check_building=build_check_building,
            build_origin_xy=build_origin_xy,
        )
        if include_clearance
        else None
    )
    return _assemble_guardian_payload(
        workflow="procedural",
        scene_name=str(state.map_name),
        vis_rep=vis_rep,
        ap_rep=ap_rep,
        leak_rep=leak_rep,
        clr_rep=clr_rep,
        tt_rep=tt_rep,
        fgd_rep=fgd_rep,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _assemble_guardian_payload(
    *,
    workflow: str,
    scene_name: str,
    vis_rep: Any | None,
    ap_rep: Any | None,
    leak_rep: Any | None,
    clr_rep: Any | None,
    tt_rep: Any | None,
    fgd_rep: Any | None = None,
    elapsed_ms: float,
) -> dict[str, Any]:
    vis_cnt = vis_rep.splitter_count if vis_rep is not None else 0
    ap_leaks = ap_rep.leak_count if ap_rep is not None else 0
    has_leak = bool(leak_rep.has_leak) if leak_rep is not None else False
    leak_code = str(leak_rep.code) if leak_rep is not None else "SEALED_OK"
    seal_verified = bool(leak_rep.seal_verified) if leak_rep is not None else True
    clr_status = clr_rep.overall_status if clr_rep is not None else "PASS"
    tt_cnt = tt_rep.issue_count if tt_rep is not None else 0
    fgd_cnt = fgd_rep.issue_count if fgd_rep is not None else 0
    total_issues = vis_cnt + ap_leaks + (1 if has_leak else 0) + (1 if clr_status == "BLOCKED" else 0) + tt_cnt + fgd_cnt
    return {
        "ok": True,
        "workflow": workflow,
        "scene_name": scene_name,
        "vis_splitters": vis_rep.to_dict() if vis_rep is not None else None,
        "areaportal_seals": ap_rep.to_dict() if ap_rep is not None else None,
        "leak_radar": leak_rep.to_dict() if leak_rep is not None else None,
        "clearance": clr_rep.to_dict() if clr_rep is not None else None,
        "tracktrain_parenting": tt_rep.to_dict() if tt_rep is not None else None,
        "fgd_schema": fgd_rep.to_dict() if fgd_rep is not None else None,
        "summary": {
            "vis_splitter_count": int(vis_cnt),
            "areaportal_leak_count": int(ap_leaks),
            "has_void_leak": has_leak,
            "leak_radar_code": leak_code,
            "seal_verified": seal_verified,
            "clearance_status": clr_status,
            "tracktrain_issue_count": int(tt_cnt),
            "fgd_schema_issue_count": int(fgd_cnt),
            "total_issues": int(total_issues),
        },
        "elapsed_ms": round(float(elapsed_ms), 3),
    }


def parse_guardian_tool_kwargs(params: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize MCP parameters for ``mapire_run_studio_guardians``."""
    return {
        "include_vis_splitters": bool(params.get("include_vis_splitters", True)),
        "include_areaportals": bool(params.get("include_areaportals", True)),
        "include_leak_radar": bool(params.get("include_leak_radar", True)),
        "include_clearance": bool(params.get("include_clearance", True)),
        "include_tracktrain": bool(params.get("include_tracktrain", True)),
        "include_fgd_schema": bool(params.get("include_fgd_schema", True)),
        "vehicle": str(params.get("vehicle") or "nf_heavy"),
        "brush_ids": _normalize_opt_str_list(params.get("brush_ids")),
        "corridor_origin_hu": params.get("corridor_origin_hu"),
        "corridor_yaw_deg": float(params["corridor_yaw_deg"]) if params.get("corridor_yaw_deg") is not None else None,
        "corridor_forward_xy": params.get("corridor_forward_xy"),
        "build_check_building": str(params["build_check_building"]).strip() if params.get("build_check_building") else None,
        "build_origin_xy": params.get("build_origin_xy"),
    }


def summarize_guardians_for_check_report(
    *,
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    terrain_result: Any | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute compact guardian summary & issue rows for ``mapire://scene/check_report``."""
    issues: list[dict[str, Any]] = []
    if vmf_backend is not None:
        vis = scan_vis_splitters_for_vmf(vmf_backend)
        ap = scan_areaportal_seals_for_vmf(vmf_backend)
        leak = scan_live_leaks_for_vmf(vmf_backend)
        tt = scan_tracktrain_and_parenting_for_vmf(vmf_backend)
    elif project_state is not None:
        vis = scan_vis_splitters_for_procedural(project_state)
        ap = scan_areaportal_seals_for_procedural(project_state)
        leak = scan_live_leaks_for_procedural(project_state, terrain_result)
        tt = scan_tracktrain_and_parenting_for_procedural(project_state)
    else:
        return {"vis_splitter_count": 0, "areaportal_leak_count": 0, "has_void_leak": False, "tracktrain_issue_count": 0}, issues

    for vf in vis.findings[:12]:
        issues.append(
            {
                "source": "vis_guardian",
                "code": "VIS_SPLITTER",
                "severity": vf.severity,
                "category": "vis",
                "title": f"VIS splitter: {vf.target_id}",
                "message": vf.reason_summary,
            }
        )
    for af in ap.findings:
        if af.status != "SEALED_OK":
            issues.append(
                {
                    "source": "areaportal_guardian",
                    "code": af.status,
                    "severity": "error",
                    "category": "areaportal",
                    "title": f"{af.classname}: {af.portal_id}",
                    "message": af.message,
                }
            )
    if leak.has_leak:
        issues.append(
            {
                "source": "live_leak_radar",
                "code": leak.code,
                "severity": "error",
                "category": "leak",
                "title": f"Live Leak Radar: {leak.code}",
                "message": leak.message,
            }
        )
    for tf in tt.findings[:12]:
        issues.append(
            {
                "source": "tracktrain_guardian",
                "code": tf.code,
                "severity": tf.severity,
                "category": "tracktrain",
                "title": f"{tf.code}: {tf.entity_id}",
                "message": tf.message,
            }
        )

    summary = {
        "vis_splitter_count": int(vis.splitter_count),
        "protected_sealer_count": int(vis.protected_sealer_count),
        "areaportal_count": int(ap.portal_count),
        "areaportal_leak_count": int(ap.leak_count),
        "has_void_leak": bool(leak.has_leak),
        "leak_code": leak.code,
        "leak_exit_hu": [round(v, 2) for v in leak.leak_exit_hu] if leak.leak_exit_hu is not None else None,
        "tracktrain_issue_count": int(tt.issue_count),
        "total_dynamic_edicts": int(tt.total_dynamic_edicts),
    }
    return summary, issues


# ---------------------------------------------------------------------------
# ACID Batch Operation: fix_vis_splitters_to_detail (1x Ctrl+Z)
# ---------------------------------------------------------------------------


def apply_guardian_4b_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Apply ``fix_vis_splitters_to_detail`` inside a VMF ACID batch (1 Undo step)."""
    if op not in GUARDIAN_4B_BATCH_OPS:
        raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported guardian batch op {op!r}.")
    targets = _normalize_target_ids(step.get("target_ids", step.get("brush_ids", "all_flagged")))
    res = build_fix_vis_splitters_vmf(backend, target_ids=targets, doc_override=doc)
    next_doc = res.next_doc if res.next_doc is not None else doc
    payload = {"step_index": idx, "op": op, **res.to_dict()}
    return next_doc, payload


def apply_guardian_4b_procedural_step(
    cand: ProjectState,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[Command | None, ProjectState, dict[str, Any]]:
    """Apply ``fix_vis_splitters_to_detail`` inside a Procedural ACID batch (1 Undo step)."""
    if op not in GUARDIAN_4B_BATCH_OPS:
        raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported guardian batch op {op!r}.")
    targets = _normalize_target_ids(step.get("target_ids", step.get("brush_ids", "all_flagged")))
    res = build_fix_vis_splitters_procedural(cand, target_ids=targets)
    next_cand = res.command.apply(cand) if res.command is not None else cand
    payload = {"step_index": idx, "op": op, **res.to_dict()}
    return res.command, next_cand, payload


def _round_pos3(raw: Any) -> list[float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        try:
            return [round(float(raw[0]), 1), round(float(raw[1]), 1), round(float(raw[2]), 1)]
        except (TypeError, ValueError):
            return None
    return None


def _clip_msg(raw: Any, max_len: int = 96) -> str:
    s = str(raw or "").strip()
    return (s[: max_len - 1] + "…") if len(s) > max_len else s


def _compact_json_bytes(obj: Mapping[str, Any]) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def format_compact_guardians_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = COMPACT_GUARDIANS_MAX_BYTES,
    max_findings_per_guardian: int = 6,
) -> dict[str, Any]:
    """Compress a studio-guardians payload into a guaranteed ``< 6 KB`` inline summary.

    Preserves status flags, counters, and top findings with ``id`` + ``position_hu`` while
    preventing huge finding lists / leak polylines from spilling into external output files.
    """
    if not payload.get("ok", True):
        return dict(payload)

    summary = dict(payload.get("summary") or {})
    vis = payload.get("vis_splitters") if isinstance(payload.get("vis_splitters"), Mapping) else None
    ap = payload.get("areaportal_seals") if isinstance(payload.get("areaportal_seals"), Mapping) else None
    leak = payload.get("leak_radar") if isinstance(payload.get("leak_radar"), Mapping) else None
    clr = payload.get("clearance") if isinstance(payload.get("clearance"), Mapping) else None
    tt = payload.get("tracktrain_parenting") if isinstance(payload.get("tracktrain_parenting"), Mapping) else None
    fgd = payload.get("fgd_schema") if isinstance(payload.get("fgd_schema"), Mapping) else None

    vis_cnt = int(summary.get("vis_splitter_count", (vis or {}).get("splitter_count", 0)))
    ap_leaks = int(summary.get("areaportal_leak_count", (ap or {}).get("leak_count", 0)))
    has_leak = bool(summary.get("has_void_leak", (leak or {}).get("has_leak", False)))
    clr_status = str(summary.get("clearance_status", (clr or {}).get("overall_status", "PASS")))
    tt_cnt = int(summary.get("tracktrain_issue_count", (tt or {}).get("issue_count", 0)))
    fgd_cnt = int(summary.get("fgd_schema_issue_count", (fgd or {}).get("issue_count", 0)))
    total_issues = int(summary.get("total_issues", vis_cnt + ap_leaks + int(has_leak) + int(clr_status == "BLOCKED") + tt_cnt + fgd_cnt))
    summary.update({
        "vis_splitter_count": vis_cnt,
        "areaportal_leak_count": ap_leaks,
        "has_void_leak": has_leak,
        "clearance_status": clr_status,
        "tracktrain_issue_count": tt_cnt,
        "fgd_schema_issue_count": fgd_cnt,
        "total_issues": total_issues,
    })

    truncated = False
    lim = max(1, int(max_findings_per_guardian))
    top_findings: list[dict[str, Any]] = []

    vis_compact: dict[str, Any] | None = None
    if vis is not None:
        raw_vf = list(vis.get("findings") or ())
        if len(raw_vf) > lim:
            truncated = True
        vf_rows = []
        for f in raw_vf[:lim]:
            pos = _round_pos3(f.get("center_hu"))
            row = {"id": str(f.get("target_id") or f.get("brush_id") or ""), "severity": str(f.get("severity") or "warning"), "position_hu": pos}
            if f.get("reasons"):
                row["reasons"] = list(f["reasons"])[:2]
            vf_rows.append(row)
            top_findings.append({"guardian": "vis_splitters", "id": row["id"], "code": "VIS_SPLITTER", "position_hu": pos})
        vis_compact = {
            "splitter_count": int(vis.get("splitter_count", len(raw_vf))),
            "scanned_worldspawn_count": int(vis.get("scanned_worldspawn_count", 0)),
            "protected_sealer_count": int(vis.get("protected_sealer_count", 0)),
            "findings": vf_rows,
        }

    ap_compact: dict[str, Any] | None = None
    if ap is not None:
        raw_af = [f for f in (ap.get("findings") or ()) if str(f.get("status") or "") != "SEALED_OK"]
        if len(raw_af) > lim:
            truncated = True
        af_rows = []
        for f in raw_af[:lim]:
            pos = _round_pos3(f.get("gap_hint_hu") or f.get("center_hu"))
            row = {"id": str(f.get("portal_id") or ""), "status": str(f.get("status") or ""), "position_hu": pos}
            af_rows.append(row)
            top_findings.append({"guardian": "areaportal_seals", "id": row["id"], "code": row["status"], "position_hu": pos})
        ap_compact = {
            "portal_count": int(ap.get("portal_count", 0)),
            "leak_count": int(ap.get("leak_count", len(raw_af))),
            "all_sealed": bool(ap.get("all_sealed", len(raw_af) == 0)),
            "findings": af_rows,
        }

    leak_compact: dict[str, Any] | None = None
    if leak is not None:
        le = leak.get("leaking_entity") if isinstance(leak.get("leaking_entity"), Mapping) else None
        le_pos = _round_pos3(le.get("origin_hu")) if le is not None else None
        exit_pos = _round_pos3(leak.get("leak_exit_hu"))
        leak_code = str(leak.get("code") or "SEALED_OK")
        seal_verified = bool(leak.get("seal_verified", (not bool(leak.get("has_leak", False))) and leak_code == "SEALED_OK"))
        leak_compact = {
            "has_leak": bool(leak.get("has_leak", False)),
            "seal_verified": seal_verified,
            "code": leak_code,
            "leak_exit_hu": exit_pos,
            "leaking_entity": (
                {"id": str(le.get("entity_id") or ""), "classname": str(le.get("classname") or ""), "position_hu": le_pos}
                if le is not None
                else None
            ),
            "outside_entity_count": int(leak.get("outside_entity_count", 0)),
            "sealing_solid_count": int(leak.get("sealing_solid_count", 0)),
        }
        if not seal_verified and not leak_compact["has_leak"] and leak.get("message"):
            leak_compact["message"] = str(leak.get("message"))[:200]
        if leak_compact["has_leak"]:
            top_findings.insert(0, {
                "guardian": "leak_radar",
                "id": (leak_compact["leaking_entity"]["id"] if leak_compact["leaking_entity"] else "void_leak"),
                "code": leak_compact["code"],
                "position_hu": exit_pos or le_pos,
            })

    clr_compact: dict[str, Any] | None = None
    if clr is not None:
        raw_ch = list(clr.get("chokepoints") or ())
        raw_rp = list(clr.get("ramps") or ())
        bad_ch = [c for c in raw_ch if str(c.get("status") or "").upper() != "PASS"] or raw_ch[:2]
        bad_rp = [r for r in raw_rp if str(r.get("status") or "").upper() != "PASS"]
        if len(bad_ch) > lim or len(bad_rp) > lim:
            truncated = True
        ch_rows = []
        for c in bad_ch[:lim]:
            pos = _round_pos3(c.get("origin_hu"))
            row = {
                "id": str(c.get("chokepoint_id") or ""),
                "status": str(c.get("status") or "PASS"),
                "position_hu": pos,
                "clear_width_hu": c.get("clear_width_hu"),
                "clear_height_hu": c.get("clear_height_hu"),
            }
            ch_rows.append(row)
            if row["status"] != "PASS":
                top_findings.append({"guardian": "clearance", "id": row["id"], "code": f"CHOKEPOINT_{row['status']}", "position_hu": pos})
        rp_rows = []
        for r in bad_rp[:lim]:
            pos = _round_pos3(r.get("center_hu"))
            row = {"id": str(r.get("brush_id") or ""), "status": str(r.get("status") or ""), "position_hu": pos, "slope_deg": r.get("slope_deg")}
            rp_rows.append(row)
            top_findings.append({"guardian": "clearance", "id": row["id"], "code": f"RAMP_{row['status']}", "position_hu": pos})
        prof = clr.get("profile") if isinstance(clr.get("profile"), Mapping) else {}
        clr_compact = {
            "overall_status": str(clr.get("overall_status") or "PASS"),
            "vehicle": str(prof.get("profile_id") or ""),
            "chokepoint_count": int(clr.get("chokepoint_count", len(raw_ch))),
            "ramp_count": int(clr.get("ramp_count", len(raw_rp))),
            "chokepoints": ch_rows,
            "ramps": rp_rows,
        }

    tt_compact: dict[str, Any] | None = None
    if tt is not None:
        raw_tf = list(tt.get("findings") or ())
        if len(raw_tf) > lim:
            truncated = True
        tf_rows = []
        for f in raw_tf[:lim]:
            pos = _round_pos3(f.get("origin_hu"))
            row = {"id": str(f.get("entity_id") or ""), "code": str(f.get("code") or ""), "classname": str(f.get("classname") or ""), "position_hu": pos}
            tf_rows.append(row)
            top_findings.append({"guardian": "tracktrain_parenting", "id": row["id"], "code": row["code"], "position_hu": pos})
        tt_compact = {
            "issue_count": int(tt.get("issue_count", len(raw_tf))),
            "error_count": int(tt.get("error_count", 0)),
            "total_dynamic_edicts": int(tt.get("total_dynamic_edicts", 0)),
            "findings": tf_rows,
        }

    fgd_compact: dict[str, Any] | None = None
    if fgd is not None:
        raw_ff = list(fgd.get("findings") or ())
        if len(raw_ff) > lim:
            truncated = True
        ff_rows = []
        for f in raw_ff[:lim]:
            pos = _round_pos3(f.get("origin_hu"))
            row = {"id": str(f.get("entity_id") or ""), "code": str(f.get("code") or ""), "classname": str(f.get("classname") or ""), "position_hu": pos, "message": _clip_msg(f.get("message"), 72)}
            ff_rows.append(row)
            top_findings.append({"guardian": "fgd_schema", "id": row["id"], "code": row["code"], "position_hu": pos})
        fgd_compact = {
            "issue_count": int(fgd.get("issue_count", len(raw_ff))),
            "checked_entities": int(fgd.get("checked_entities", 0)),
            "findings": ff_rows,
        }

    out: dict[str, Any] = {
        "ok": True,
        **({"execution_mode": payload["execution_mode"]} if "execution_mode" in payload else {}),
        "workflow": payload.get("workflow"),
        "scene_name": payload.get("scene_name"),
        "compact_inline": True,
        "full_report": False,
        "truncated": truncated,
        "status": {
            "sealed_ok": not has_leak,
            "vis_ok": vis_cnt == 0,
            "areaportals_ok": ap_leaks == 0,
            "clearance_ok": clr_status != "BLOCKED",
            "tracktrain_ok": tt_cnt == 0,
            "fgd_schema_ok": fgd_cnt == 0,
            "all_clear": total_issues == 0,
        },
        "summary": summary,
        "top_findings": top_findings[:12],
        "vis_splitters": vis_compact,
        "areaportal_seals": ap_compact,
        "leak_radar": leak_compact,
        "clearance": clr_compact,
        "tracktrain_parenting": tt_compact,
        "fgd_schema": fgd_compact,
        "elapsed_ms": payload.get("elapsed_ms"),
    }

    # Progressive strict byte budget enforcement (< 6,144 bytes guaranteed).
    for cap in (4, 2, 1, 0):
        if _compact_json_bytes(out) <= max_bytes:
            break
        out["truncated"] = True
        for blk_key, list_key in (
            ("fgd_schema", "findings"),
            ("vis_splitters", "findings"),
            ("tracktrain_parenting", "findings"),
            ("areaportal_seals", "findings"),
            ("clearance", "ramps"),
            ("clearance", "chokepoints"),
        ):
            blk = out.get(blk_key)
            if isinstance(blk, dict) and isinstance(blk.get(list_key), list) and len(blk[list_key]) > cap:
                blk[list_key] = blk[list_key][:cap]
        if len(out["top_findings"]) > max(cap * 2, 2):
            out["top_findings"] = out["top_findings"][: max(cap * 2, 2)]
    while out["top_findings"] and _compact_json_bytes(out) > max_bytes:
        out["truncated"] = True
        out["top_findings"].pop()
    return out


__all__ = [
    "COMPACT_GUARDIANS_MAX_BYTES",
    "GUARDIAN_4B_BATCH_OPS",
    "apply_guardian_4b_procedural_step",
    "apply_guardian_4b_vmf_step",
    "format_compact_guardians_payload",
    "parse_guardian_tool_kwargs",
    "run_studio_guardians_for_procedural",
    "run_studio_guardians_for_vmf",
    "summarize_guardians_for_check_report",
]
