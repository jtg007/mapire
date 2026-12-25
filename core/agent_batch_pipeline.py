"""Pure-core 1-call post-batch pipeline orchestrator for ``mapire_apply_scene_batch`` (Stage 5D).

Chains optional ``run_guardians`` (+ ``SpatialProbeCache``), ``rollback_on_new_leaks_or_splitters``,
``simulate_io_scenario``, and atomic ``save_checkpoint`` into one MCP turn.
Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .agent_guardians import (
    parse_guardian_tool_kwargs,
    run_studio_guardians_for_procedural,
    run_studio_guardians_for_vmf,
)
from .catalog_schemas import UnifiedCatalogIndex
from .clearance_gauge import (
    evaluate_clearance_gauge_for_procedural,
    evaluate_clearance_gauge_for_vmf,
)
from .io_logic_simulator import (
    DEFAULT_MAX_EVENTS,
    extract_sim_entities_from_procedural_state,
    extract_sim_entities_from_vmf_backend,
    simulate_io_logic,
)
from .live_leak_radar import scan_live_leaks_for_procedural, scan_live_leaks_for_vmf
from .project_state import ProjectState
from .spatial_probe_cache import SpatialProbeCache
from .vis_and_portal_guardian import (
    scan_areaportal_seals_for_procedural,
    scan_areaportal_seals_for_vmf,
    scan_vis_splitters_for_procedural,
    scan_vis_splitters_for_vmf,
)


@dataclass(frozen=True)
class BatchPipelineOptions:
    """Parsed Stage 5D / 6D post-batch pipeline options on ``mapire_apply_scene_batch``."""

    dry_run: bool = False
    run_guardians: bool = False
    rollback_on_new_leaks_or_splitters: bool = False
    guardian_kwargs: dict[str, Any] = field(default_factory=dict)
    clearance_probes: tuple[dict[str, Any], ...] = ()
    simulate_io_enabled: bool = False
    simulate_io_stimuli: list[dict[str, Any]] | None = None
    simulate_io_assertions: tuple[dict[str, Any], ...] = ()
    simulate_io_max_events: int = DEFAULT_MAX_EVENTS
    simulate_io_auto_advance_timers: bool = True
    simulate_io_horizon_sec: float | None = None
    save_checkpoint_enabled: bool = False
    checkpoint_label: str | None = None
    overlay_path: str | None = None

    @property
    def needs_guardians(self) -> bool:
        return bool(self.run_guardians or self.rollback_on_new_leaks_or_splitters)

    @property
    def active(self) -> bool:
        return bool(
            self.dry_run
            or self.needs_guardians
            or self.clearance_probes
            or self.simulate_io_enabled
            or self.save_checkpoint_enabled
        )


@dataclass(frozen=True)
class PreBatchGuardianBaseline:
    """Pre-batch leak and VIS-splitter counts for delta-based ACID auto-rollback."""

    vis_splitter_count: int = 0
    areaportal_leak_count: int = 0
    has_void_leak: bool = False


def parse_batch_pipeline_options(params: Mapping[str, Any]) -> BatchPipelineOptions:
    """Parse Stage 5D / 6D pipeline flags from ``mapire_apply_scene_batch`` arguments."""
    dry_run = bool(params.get("dry_run", False))
    raw_g = params.get("run_guardians", False)
    rollback = bool(params.get("rollback_on_new_leaks_or_splitters", False))
    run_g = bool(raw_g) or rollback
    g_kwargs = parse_guardian_tool_kwargs(raw_g) if isinstance(raw_g, Mapping) else {}
    if rollback:
        g_kwargs.update({"include_vis_splitters": True, "include_areaportals": True, "include_leak_radar": True})

    raw_cp = params.get("clearance_probes")
    probes: list[dict[str, Any]] = []
    if isinstance(raw_cp, Mapping):
        probes.append(dict(raw_cp))
    elif isinstance(raw_cp, (list, tuple)):
        probes.extend(dict(p) for p in raw_cp if isinstance(p, Mapping))

    raw_io = params.get("simulate_io_scenario")
    sim_enabled, sim_stimuli = False, None
    sim_asrt = [dict(a) for a in (params.get("simulate_io_assertions") or ()) if isinstance(a, Mapping)]
    sim_max_ev, sim_auto_timers, sim_horizon = DEFAULT_MAX_EVENTS, True, None
    if isinstance(raw_io, Mapping):
        sim_enabled = True
        if raw_io.get("stimuli") is not None:
            sim_stimuli = [dict(s) for s in (raw_io.get("stimuli") or ()) if isinstance(s, Mapping)]
        if isinstance(raw_io.get("assertions"), (list, tuple)):
            sim_asrt.extend(dict(a) for a in raw_io["assertions"] if isinstance(a, Mapping))
        if raw_io.get("max_events") is not None:
            sim_max_ev = max(1, int(raw_io["max_events"]))
        if raw_io.get("auto_advance_timers") is not None:
            sim_auto_timers = bool(raw_io["auto_advance_timers"])
        if raw_io.get("horizon_sec") is not None:
            sim_horizon = float(raw_io["horizon_sec"])
    elif isinstance(raw_io, (list, tuple)):
        sim_enabled = True
        sim_stimuli = [dict(s) for s in raw_io if isinstance(s, Mapping)]
    elif raw_io is True:
        sim_enabled = True

    raw_sc = params.get("save_checkpoint", False)
    save_en = bool(raw_sc) if isinstance(raw_sc, bool) else bool(isinstance(raw_sc, str) and raw_sc.strip())
    cp_label = raw_sc.strip() if (isinstance(raw_sc, str) and raw_sc.strip()) else None
    raw_ov = params.get("overlay_path") or params.get("checkpoint_overlay_path")
    return BatchPipelineOptions(
        dry_run=dry_run, run_guardians=run_g, rollback_on_new_leaks_or_splitters=rollback,
        guardian_kwargs=g_kwargs, clearance_probes=tuple(probes),
        simulate_io_enabled=sim_enabled, simulate_io_stimuli=sim_stimuli,
        simulate_io_assertions=tuple(sim_asrt), simulate_io_max_events=sim_max_ev,
        simulate_io_auto_advance_timers=sim_auto_timers, simulate_io_horizon_sec=sim_horizon,
        save_checkpoint_enabled=save_en, checkpoint_label=cp_label,
        overlay_path=str(raw_ov).strip() if raw_ov else None,
    )


def capture_pre_batch_guardian_baseline(
    *, vmf_backend: Any | None = None, project_state: ProjectState | None = None, terrain_result: Any | None = None,
) -> PreBatchGuardianBaseline:
    """Measure pre-batch VIS splitters, areaportal leaks, and void-leak state."""
    if vmf_backend is not None:
        vis, ap, leak = scan_vis_splitters_for_vmf(vmf_backend), scan_areaportal_seals_for_vmf(vmf_backend), scan_live_leaks_for_vmf(vmf_backend)
    elif project_state is not None:
        vis, ap, leak = scan_vis_splitters_for_procedural(project_state), scan_areaportal_seals_for_procedural(project_state), scan_live_leaks_for_procedural(project_state, terrain_result)
    else:
        return PreBatchGuardianBaseline()
    return PreBatchGuardianBaseline(int(vis.splitter_count), int(ap.leak_count), bool(leak.has_leak))


def evaluate_guardian_rollback(
    baseline: PreBatchGuardianBaseline, guardian_payload: Mapping[str, Any],
) -> tuple[bool, dict[str, Any], list[str]]:
    """Return ``(should_rollback, deltas, reasons)`` when new leaks or VIS splitters appear."""
    summary = guardian_payload.get("summary") if isinstance(guardian_payload.get("summary"), Mapping) else {}
    after_vis = int(summary.get("vis_splitter_count", 0))
    after_ap = int(summary.get("areaportal_leak_count", 0))
    after_void = bool(summary.get("has_void_leak", False))
    new_vis = max(0, after_vis - int(baseline.vis_splitter_count))
    new_ap = max(0, after_ap - int(baseline.areaportal_leak_count))
    new_void = bool(after_void and not baseline.has_void_leak)
    reasons: list[str] = []
    if new_vis > 0:
        reasons.append(f"+{new_vis} new VIS splitter brush(es) (before={baseline.vis_splitter_count}, after={after_vis})")
    if new_ap > 0:
        reasons.append(f"+{new_ap} new func_areaportal leak(s) (before={baseline.areaportal_leak_count}, after={after_ap})")
    if new_void:
        reasons.append("New void leak opened by batch (map was sealed before batch)")
    deltas = {
        "new_vis_splitters": new_vis, "new_areaportal_leaks": new_ap, "new_void_leak": new_void,
        "before_vis_splitters": int(baseline.vis_splitter_count), "after_vis_splitters": after_vis,
        "before_areaportal_leaks": int(baseline.areaportal_leak_count), "after_areaportal_leaks": after_ap,
        "before_has_void_leak": bool(baseline.has_void_leak), "after_has_void_leak": after_void,
    }
    return bool(reasons), deltas, reasons


def compact_guardian_summary(
    guardian_payload: Mapping[str, Any], *, spatial_cache: SpatialProbeCache | None = None,
) -> dict[str, Any]:
    """Produce a compact inline guardian receipt suitable for ``mapire_apply_scene_batch``."""
    out: dict[str, Any] = {
        "ok": bool(guardian_payload.get("ok", True)),
        "summary": dict(guardian_payload.get("summary") or {}),
        "elapsed_ms": guardian_payload.get("elapsed_ms"),
    }
    vis = guardian_payload.get("vis_splitters")
    if isinstance(vis, Mapping) and vis.get("findings"):
        out["vis_splitter_ids"] = [str(f.get("target_id") or "") for f in vis["findings"][:8] if f.get("target_id")]
    ap = guardian_payload.get("areaportal_seals")
    if isinstance(ap, Mapping) and ap.get("findings"):
        leaking = [str(f.get("entity_id") or f.get("brush_id") or "") for f in ap["findings"] if f.get("status") != "SEALED"]
        if leaking:
            out["areaportal_leak_ids"] = leaking[:8]
    leak = guardian_payload.get("leak_radar")
    if isinstance(leak, Mapping) and leak.get("has_leak"):
        out["void_leak_entity"] = leak.get("leak_entity_label") or leak.get("leak_entity_classname")
    fgd = guardian_payload.get("fgd_schema")
    if isinstance(fgd, Mapping) and (fgd_items := (fgd.get("findings") or fgd.get("issues"))):
        out["fgd_schema_issues"] = [
            {"code": i.get("code"), "entity_id": i.get("entity_id"), "classname": i.get("classname"), "message": i.get("message") or i.get("detail")}
            for i in fgd_items[:6]
        ]
    if spatial_cache is not None:
        out["spatial_cache"] = spatial_cache.stats()
    return out


def run_post_batch_guardians(
    *, vmf_backend: Any | None = None, project_state: ProjectState | None = None, terrain_result: Any | None = None,
    options: BatchPipelineOptions, catalog_index: UnifiedCatalogIndex | None = None,
    include_fgd_schema: bool = True, spatial_cache: SpatialProbeCache | None = None,
    scene_key: str = "", scene_revision: int = 0,
) -> dict[str, Any]:
    """Run Studio Guardians on the candidate or committed scene with ``SpatialProbeCache`` reuse."""
    kw = dict(options.guardian_kwargs)
    kw["include_fgd_schema"] = bool(include_fgd_schema and kw.get("include_fgd_schema", True) and catalog_index is not None)
    cached_clr: dict[str, Any] | None = None
    clr_key: str | None = None
    clr_bounds: tuple[float, float, float, float, float, float] | None = None
    if spatial_cache is not None and kw.get("include_clearance", True):
        c_orig = kw.get("corridor_origin_hu") or kw.get("build_origin_xy")
        if isinstance(c_orig, (list, tuple)) and len(c_orig) >= 2:
            cx, cy, cz = float(c_orig[0]), float(c_orig[1]), (float(c_orig[2]) if len(c_orig) >= 3 else 0.0)
            clr_bounds = (cx - 256.0, cy - 256.0, cz - 128.0, cx + 256.0, cy + 256.0, cz + 256.0)
            clr_key = f"guardian_clr:{kw.get('vehicle', 'nf_heavy')}:{kw.get('build_check_building') or ''}:{cx:.1f}:{cy:.1f}:{cz:.1f}"
            cached_clr = spatial_cache.get(clr_key, scene_key=scene_key or None)
            if cached_clr is not None:
                kw["include_clearance"] = False
    if vmf_backend is not None:
        payload = run_studio_guardians_for_vmf(vmf_backend, catalog_index=catalog_index, **kw)
    elif project_state is not None:
        payload = run_studio_guardians_for_procedural(project_state, terrain_result, catalog_index=catalog_index, **kw)
    else:
        payload = {"ok": True, "summary": {"vis_splitter_count": 0, "areaportal_leak_count": 0, "has_void_leak": False, "clearance_status": "PASS", "tracktrain_issue_count": 0, "fgd_schema_issue_count": 0, "total_issues": 0}, "elapsed_ms": 0.0}
    if cached_clr is not None:
        payload["clearance"] = cached_clr
        payload.setdefault("summary", {})["clearance_status"] = str(cached_clr.get("overall_status", "PASS"))
    elif spatial_cache is not None and clr_key is not None and clr_bounds is not None and isinstance(payload.get("clearance"), Mapping):
        spatial_cache.put(
            clr_key, probe_kind="guardian_clearance", scene_key=scene_key or str(payload.get("scene_name") or "scene"),
            swept_bounds_hu=clr_bounds, payload=payload["clearance"], computed_revision=int(scene_revision),
        )
    return payload


def run_post_batch_io_simulation(
    *, vmf_backend: Any | None = None, project_state: ProjectState | None = None, options: BatchPipelineOptions,
) -> dict[str, Any]:
    """Run deterministic Source-2013 I/O logic simulation on the committed post-batch scene."""
    ents = (
        extract_sim_entities_from_vmf_backend(vmf_backend) if vmf_backend is not None
        else (extract_sim_entities_from_procedural_state(project_state) if project_state is not None else ())
    )
    raw = simulate_io_logic(
        ents, options.simulate_io_stimuli, max_events=options.simulate_io_max_events,
        auto_advance_timers=options.simulate_io_auto_advance_timers,
        horizon_sec=options.simulate_io_horizon_sec, assertions=options.simulate_io_assertions,
    )
    final_state = raw.get("final_state") if isinstance(raw.get("final_state"), Mapping) else {}
    return {
        "ok": bool(raw.get("ok", True)),
        "all_invariants_ok": bool(raw.get("all_invariants_ok", False)),
        "all_assertions_ok": bool(raw.get("all_assertions_ok", True)),
        "entity_count": int(raw.get("entity_count", 0)),
        "processed_events": int(raw.get("processed_events", 0)),
        "loop_guard_triggered": bool(raw.get("loop_guard_triggered", False)),
        "invariants": raw.get("invariants"),
        "assertions": raw.get("assertions") or [],
        "broken_targets": (raw.get("broken_targets") or [])[:12],
        "runtime_broken_targets": (raw.get("runtime_broken_targets") or [])[:12],
        "warnings": (raw.get("warnings") or [])[:12],
        "final_state": dict(list(final_state.items())[:24]),
    }


def should_save_post_batch_checkpoint(
    options: BatchPipelineOptions, *, io_simulation: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Return ``(can_save, skipped_reason)`` for post-batch atomic checkpoint saving."""
    if not options.save_checkpoint_enabled:
        return False, None
    if io_simulation is not None and not (
        bool(io_simulation.get("all_invariants_ok", False)) and bool(io_simulation.get("all_assertions_ok", True))
    ):
        return False, "io_simulation_failed"
    return True, None


def build_rollback_receipt(
    *, execution_mode: str, workflow: str, summary: str, scene_revision: int,
    has_unsaved_changes: bool, guardian_payload: Mapping[str, Any],
    deltas: Mapping[str, Any], reasons: list[str], spatial_cache: SpatialProbeCache | None = None,
) -> dict[str, Any]:
    """Build structured ACID auto-rollback response when new leaks or VIS splitters occur."""
    return {
        "ok": False, "rolled_back": True, "execution_mode": execution_mode, "workflow": workflow,
        "summary": summary, "error_code": "ROLLBACK_NEW_LEAKS_OR_SPLITTERS",
        "error": "Auto-rolled back batch: " + "; ".join(reasons),
        "undo_steps_added": 0, "scene_revision": int(scene_revision),
        "has_unsaved_changes": bool(has_unsaved_changes),
        "rollback_reasons": list(reasons), "rollback_deltas": dict(deltas),
        "guardians": compact_guardian_summary(guardian_payload, spatial_cache=spatial_cache),
    }


def _hf_max_slope_deg(hf: Any) -> float:
    heights = np.asarray(hf.heights, dtype=np.float64)
    if heights.ndim != 2 or heights.shape[0] < 2 or heights.shape[1] < 2:
        return 0.0
    dx = max(1e-3, float(getattr(hf, "step_x_hu", getattr(hf, "cell_size_hu", 64.0))))
    dy = max(1e-3, float(getattr(hf, "step_y_hu", dx)))
    gy, gx = np.gradient(heights, dy, dx)
    return float(np.degrees(np.arctan(np.hypot(gx, gy))).max())


def capture_elevation_slope_snapshot(
    *, vmf_backend: Any | None = None, terrain_result: Any | None = None,
) -> dict[str, Any]:
    """Capture fast compact elevation & slope arrays for transactional ``dry_run`` delta reporting."""
    if vmf_backend is not None:
        eng = getattr(vmf_backend, "displacement_engine", None)
        if eng is not None and getattr(eng, "has_displacements", False):
            z_arr = np.asarray(eng._verts[eng._disp_vidx, 2], dtype=np.float64).copy()
            norms = np.asarray(eng._normals[eng._disp_vidx, 2], dtype=np.float64)
            nz = np.clip(np.abs(norms), 0.0, 1.0)
            max_slope = float(np.degrees(np.arccos(nz)).max()) if nz.size else 0.0
            return {"kind": "vmf_disp", "z": z_arr, "max_slope_deg": max_slope}
        hf = getattr(getattr(vmf_backend, "surface", None), "primary_heightfield", None)
        if hf is not None:
            return {"kind": "heightfield", "z": np.asarray(hf.heights, dtype=np.float64).ravel().copy(), "max_slope_deg": _hf_max_slope_deg(hf)}
        return {"kind": "none", "z": np.empty(0, dtype=np.float64), "max_slope_deg": 0.0}
    hf = getattr(terrain_result, "heightfield", None) if terrain_result is not None else None
    if hf is not None:
        return {"kind": "heightfield", "z": np.asarray(hf.heights, dtype=np.float64).ravel().copy(), "max_slope_deg": _hf_max_slope_deg(hf)}
    return {"kind": "none", "z": np.empty(0, dtype=np.float64), "max_slope_deg": 0.0}


def compute_elevation_slope_deltas(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Compare pre- and post-dry-run elevation/slope snapshots into compact summary metrics."""
    zb = np.asarray(before.get("z", ()), dtype=np.float64)
    za = np.asarray(after.get("z", ()), dtype=np.float64)
    sb = float(before.get("max_slope_deg", 0.0))
    sa = float(after.get("max_slope_deg", 0.0))
    out: dict[str, Any] = {
        "source": str(after.get("kind") or before.get("kind") or "none"),
        "changed_samples": 0,
        "min_dz_hu": 0.0,
        "max_dz_hu": 0.0,
        "max_abs_dz_hu": 0.0,
        "max_slope_before_deg": round(sb, 2),
        "max_slope_after_deg": round(sa, 2),
        "max_slope_delta_deg": round(sa - sb, 2),
    }
    if zb.size > 0 and zb.shape == za.shape:
        dz = za - zb
        changed = np.abs(dz) >= 1e-3
        out["changed_samples"] = int(np.count_nonzero(changed))
        if out["changed_samples"] > 0:
            cdz = dz[changed]
            out["min_dz_hu"] = round(float(cdz.min()), 2)
            out["max_dz_hu"] = round(float(cdz.max()), 2)
            out["max_abs_dz_hu"] = round(float(np.abs(cdz).max()), 2)
        out["z_range_before_hu"] = [round(float(zb.min()), 2), round(float(zb.max()), 2)]
        out["z_range_after_hu"] = [round(float(za.min()), 2), round(float(za.max()), 2)]
    return out


def procedural_terrain_changed(before: ProjectState, after: ProjectState) -> bool:
    """Return True when a candidate procedural state modified terrain-shaping inputs."""
    return (
        before.terrain_settings != after.terrain_settings
        or before.routes != after.routes
        or before.be_base != after.be_base
        or before.nf_base != after.nf_base
        or before.resources != after.resources
        or before.structures != after.structures
        or before.mprefab_instances != after.mprefab_instances
    )


def run_batch_clearance_probes(
    *, vmf_backend: Any | None = None, project_state: ProjectState | None = None,
    terrain_result: Any | None = None, probes: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Run one or more targeted vehicle/infantry clearance probes on the candidate or committed scene."""
    out: list[dict[str, Any]] = []
    for i, raw in enumerate(probes):
        vehicle = str(raw.get("vehicle") or raw.get("unit") or "nf_heavy").strip() or "nf_heavy"
        origin = raw.get("corridor_origin_hu") or raw.get("origin_hu") or raw.get("origin")
        yaw = raw.get("corridor_yaw_deg") if raw.get("corridor_yaw_deg") is not None else raw.get("yaw_deg")
        fwd = raw.get("corridor_forward_xy") or raw.get("forward_xy")
        bids = raw.get("brush_ids")
        b_kind = raw.get("build_check_building") or raw.get("building")
        b_xy = raw.get("build_origin_xy") or raw.get("origin_xy")
        kw = {
            "vehicle": vehicle,
            "brush_ids": [str(b) for b in bids] if isinstance(bids, (list, tuple)) else None,
            "corridor_origin_hu": [float(v) for v in origin] if isinstance(origin, (list, tuple)) and len(origin) >= 2 else None,
            "corridor_yaw_deg": float(yaw) if yaw is not None else None,
            "corridor_forward_xy": [float(v) for v in fwd] if isinstance(fwd, (list, tuple)) and len(fwd) >= 2 else None,
            "build_check_building": str(b_kind).strip() if b_kind else None,
            "build_origin_xy": [float(v) for v in b_xy] if isinstance(b_xy, (list, tuple)) and len(b_xy) >= 2 else None,
        }
        if vmf_backend is not None:
            rep = evaluate_clearance_gauge_for_vmf(vmf_backend, **kw)
        elif project_state is not None:
            rep = evaluate_clearance_gauge_for_procedural(project_state, terrain_result, **kw)
        else:
            continue
        rep_d = rep.to_dict()
        chokes = rep_d.get("chokepoints") or []
        ramps = rep_d.get("ramps") or []
        entry: dict[str, Any] = {
            "probe_index": i,
            "label": str(raw.get("label") or f"probe_{i}"),
            "vehicle": rep.profile.profile_id,
            "overall_status": rep_d.get("overall_status", "PASS"),
            "too_steep_ramp_count": int(rep_d.get("too_steep_ramp_count", 0)),
            "narrow_chokepoint_count": int(rep_d.get("narrow_chokepoint_count", 0)),
            "chokepoints": chokes[:4],
            "too_steep_ramps": [r for r in ramps if r.get("status") == "TOO_STEEP"][:4],
        }
        if rep_d.get("build_site") is not None:
            entry["build_site"] = rep_d["build_site"]
        out.append(entry)
    return out


def build_dry_run_validation_error_receipt(
    *, execution_mode: str, workflow: str, summary: str,
    scene_revision: int, has_unsaved_changes: bool, error_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a structured dry-run receipt capturing validation failures with guaranteed zero mutation."""
    err_item = dict(error_dict)
    out = dict(err_item)
    out.update({
        "ok": False,
        "dry_run": True,
        "dry_run_rolled_back": True,
        "rolled_back": True,
        "execution_mode": execution_mode,
        "workflow": workflow,
        "summary": summary,
        "undo_steps_added": 0,
        "scene_revision": int(scene_revision),
        "has_unsaved_changes": bool(has_unsaved_changes),
        "validation_errors": [err_item],
    })
    return out


def build_dry_run_receipt(
    *, execution_mode: str, workflow: str, summary: str,
    scene_revision: int, has_unsaved_changes: bool, last_saved_revision: int | None,
    step_results: list[dict[str, Any]], symmetry_ok: bool, vis_splitter_delta: int,
    elevation_deltas: Mapping[str, Any],
    guardian_payload: Mapping[str, Any] | None = None,
    guardian_deltas: Mapping[str, Any] | None = None,
    would_rollback: bool = False,
    rollback_reasons: Sequence[str] = (),
    clearance_probes: list[dict[str, Any]] | None = None,
    io_simulation: Mapping[str, Any] | None = None,
    save_checkpoint_requested: bool = False,
    before_snapshot: Any | None = None,
    after_snapshot: Any | None = None,
) -> dict[str, Any]:
    """Build transactional ``dry_run=True`` receipt guaranteed to have rolled back 100% of mutations."""
    out: dict[str, Any] = {
        "ok": not bool(would_rollback),
        "dry_run": True,
        "dry_run_rolled_back": True,
        "rolled_back": True,
        "would_rollback": bool(would_rollback),
        "execution_mode": execution_mode,
        "workflow": workflow,
        "summary": summary,
        "undo_steps_added": 0,
        "operation_count": len(step_results),
        "scene_revision": int(scene_revision),
        "has_unsaved_changes": bool(has_unsaved_changes),
        "last_saved_revision": last_saved_revision,
        "symmetry_ok": bool(symmetry_ok),
        "vis_splitter_delta": int(vis_splitter_delta),
        "validation_errors": [],
        "elevation_deltas": dict(elevation_deltas),
        "results": step_results,
    }
    if would_rollback:
        out["error_code"] = "ROLLBACK_NEW_LEAKS_OR_SPLITTERS"
        out["error"] = "Dry-run would roll back: " + "; ".join(rollback_reasons)
        out["rollback_reasons"] = list(rollback_reasons)
    if guardian_payload is not None:
        out["guardians"] = compact_guardian_summary(guardian_payload, spatial_cache=None)
    if guardian_deltas is not None:
        out["guardian_deltas"] = dict(guardian_deltas)
    if clearance_probes is not None:
        out["clearance_probes"] = clearance_probes
    if io_simulation is not None:
        out["io_simulation"] = dict(io_simulation)
    if save_checkpoint_requested:
        out["checkpoint"] = {"saved": False, "skipped_reason": "dry_run"}
    if before_snapshot is not None:
        out["_before_snapshot"] = before_snapshot
    if after_snapshot is not None:
        out["_after_snapshot"] = after_snapshot
    return out


__all__ = [
    "BatchPipelineOptions", "PreBatchGuardianBaseline", "build_dry_run_receipt",
    "build_dry_run_validation_error_receipt", "build_rollback_receipt",
    "capture_elevation_slope_snapshot", "capture_pre_batch_guardian_baseline",
    "compact_guardian_summary", "compute_elevation_slope_deltas",
    "evaluate_guardian_rollback", "parse_batch_pipeline_options",
    "procedural_terrain_changed", "run_batch_clearance_probes",
    "run_post_batch_guardians", "run_post_batch_io_simulation",
    "should_save_post_batch_checkpoint",
]
