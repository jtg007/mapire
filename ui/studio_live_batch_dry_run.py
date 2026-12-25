"""Transactional ``dry_run=True`` live-Studio batch evaluator (Etappe 6D).

Executes the full batch + optional guardians, ``clearance_probes``, and
``simulate_io_scenario`` on the active Live Studio scene and guarantees 100%
zero-residue rollback: ``scene_revision``, ``is_dirty``, undo history, viewport,
chalk annotations, and ``SpatialProbeCache`` remain untouched.

Zero ``source.*``, ``tools.*``, ``srctools``, or ``mapire_native`` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from core.agent_batch_pipeline import (
    BatchPipelineOptions,
    build_dry_run_receipt,
    build_dry_run_validation_error_receipt,
    capture_elevation_slope_snapshot,
    capture_pre_batch_guardian_baseline,
    compute_elevation_slope_deltas,
    evaluate_guardian_rollback,
    procedural_terrain_changed,
    run_batch_clearance_probes,
    run_post_batch_guardians,
    run_post_batch_io_simulation,
)
from core.agent_procedural_batch import validate_and_build_procedural_batch
from core.agent_scene_batch import BatchValidationError, validate_and_build_vmf_batch
from core.seamless_live_workflow import (
    find_vmf_only_batch_ops,
    format_vmf_overlay_required_hint,
)
from core.scene_snapshot import (
    build_procedural_inventory_snapshot,
    compute_vis_and_symmetry_metrics,
    diff_inventory_snapshots,
)
from core.terrain.generator import generate_terrain

from .studio_guardians_ops import collect_live_fgd_schema_inputs


def _attach_diff_ids(receipt: dict[str, Any], before_snap: Any, after_snap: Any) -> dict[str, Any]:
    added, modified, removed_ids, touched = diff_inventory_snapshots(before_snap, after_snap)
    receipt["created_ids"] = [str(it.get("id") or "") for it in added if it.get("id")]
    receipt["modified_ids"] = [str(it.get("id") or "") for it in modified if it.get("id")]
    receipt["deleted_ids"] = [rid.split(":", 1)[1] if ":" in rid else rid for rid in removed_ids]
    receipt["touched_bounds_hu"] = [round(float(v), 2) for v in touched] if touched is not None else None
    receipt.pop("_before_snapshot", None)
    receipt.pop("_after_snapshot", None)
    return receipt


def run_live_scene_batch_dry_run(
    bridge: Any,
    scene_ops: Sequence[Mapping[str, Any]],
    *,
    summary: str,
    pipe: BatchPipelineOptions,
    mprefab_loader: Callable[[str], Any],
    attach_fgd_schema_inputs: bool = False,
) -> dict[str, Any]:
    """Run ``mapire_apply_scene_batch(dry_run=True)`` in ``live_gui`` with guaranteed rollback."""
    w = bridge._win
    sess = w.session
    workflow = "vmf_overlay" if (sess.is_vmf_overlay_mode and w.scene_controller.vmf_backend is not None) else "procedural"
    scene_rev = int(sess.scene_revision)
    is_dirty = bool(sess.is_dirty)
    last_saved = sess.last_saved_revision
    scene_key = str(bridge._current_document_path() or "live_scene")

    if not scene_ops:
        return build_dry_run_receipt(
            execution_mode="live_gui",
            workflow=workflow,
            summary=summary,
            scene_revision=scene_rev,
            has_unsaved_changes=is_dirty,
            last_saved_revision=last_saved,
            step_results=[],
            symmetry_ok=True,
            vis_splitter_delta=0,
            elevation_deltas={"source": "none", "changed_samples": 0, "min_dz_hu": 0.0, "max_dz_hu": 0.0, "max_abs_dz_hu": 0.0, "max_slope_before_deg": 0.0, "max_slope_after_deg": 0.0, "max_slope_delta_deg": 0.0},
            save_checkpoint_requested=pipe.save_checkpoint_enabled,
        )

    try:
        if workflow == "vmf_overlay":
            be = w.scene_controller.vmf_backend
            before_snap = bridge._build_scene_snapshot()
            before_vis, _ = compute_vis_and_symmetry_metrics(vmf_backend=be)
            before_elev = capture_elevation_slope_snapshot(vmf_backend=be)
            baseline = capture_pre_batch_guardian_baseline(vmf_backend=be) if pipe.needs_guardians else None
            cand_doc, step_results = validate_and_build_vmf_batch(
                be,
                scene_ops,
                mirror_axis=w.workspace.vmf_editing.empires.mirror_axis,
                mprefab_loader=mprefab_loader,
                definitions_by_id={d.asset_id: d for d in w.project_controller.state.mprefab_definitions},
                summary=summary,
            )
            guard_payload: dict[str, Any] | None = None
            guardian_deltas: dict[str, Any] | None = None
            would_rb, rb_reasons = False, []
            probes_out: list[dict[str, Any]] | None = None
            io_sim: dict[str, Any] | None = None
            fgd_inputs: dict[str, Any] | None = None
            with be.overlay_dry_run_scope(cand_doc):
                after_vis, sym_ok = compute_vis_and_symmetry_metrics(vmf_backend=be)
                after_elev = capture_elevation_slope_snapshot(vmf_backend=be)
                elev_deltas = compute_elevation_slope_deltas(before_elev, after_elev)
                after_snap = bridge._build_scene_snapshot()
                if pipe.needs_guardians:
                    guard_payload = run_post_batch_guardians(
                        vmf_backend=be,
                        options=pipe,
                        include_fgd_schema=False,
                        spatial_cache=None,
                        scene_key=scene_key,
                        scene_revision=scene_rev,
                    )
                    if attach_fgd_schema_inputs and pipe.guardian_kwargs.get("include_fgd_schema", True):
                        fgd_inputs = collect_live_fgd_schema_inputs(w, is_vmf=True)
                    if baseline is not None:
                        should_rb, guardian_deltas, rb_reasons = evaluate_guardian_rollback(baseline, guard_payload)
                        would_rb = bool(pipe.rollback_on_new_leaks_or_splitters and should_rb)
                if pipe.clearance_probes:
                    probes_out = run_batch_clearance_probes(vmf_backend=be, probes=pipe.clearance_probes)
                if pipe.simulate_io_enabled:
                    io_sim = run_post_batch_io_simulation(vmf_backend=be, options=pipe)
            receipt = build_dry_run_receipt(
                execution_mode="live_gui",
                workflow="vmf_overlay",
                summary=summary,
                scene_revision=int(sess.scene_revision),
                has_unsaved_changes=bool(sess.is_dirty),
                last_saved_revision=last_saved,
                step_results=step_results,
                symmetry_ok=bool(sym_ok),
                vis_splitter_delta=int(after_vis - before_vis),
                elevation_deltas=elev_deltas,
                guardian_payload=guard_payload,
                guardian_deltas=guardian_deltas,
                would_rollback=would_rb,
                rollback_reasons=rb_reasons,
                clearance_probes=probes_out,
                io_simulation=io_sim,
                save_checkpoint_requested=pipe.save_checkpoint_enabled,
            )
            if fgd_inputs is not None:
                receipt["_batch_fgd_schema_inputs"] = fgd_inputs
            receipt["revision_id"] = bridge._current_revision_id()
            return _attach_diff_ids(receipt, before_snap, after_snap)

        vmf_ops = find_vmf_only_batch_ops(scene_ops)
        if vmf_ops:
            first_idx, first_op = vmf_ops[0]
            raise BatchValidationError(
                first_idx,
                first_op,
                "VMF_OVERLAY_REQUIRED",
                format_vmf_overlay_required_hint(first_op),
            )
        ctrl = w.project_controller
        before_snap = bridge._build_scene_snapshot()
        before_vis, _ = compute_vis_and_symmetry_metrics(project_state=ctrl.state)
        before_elev = capture_elevation_slope_snapshot(terrain_result=ctrl.terrain_result)
        baseline = (
            capture_pre_batch_guardian_baseline(project_state=ctrl.state, terrain_result=ctrl.terrain_result)
            if pipe.needs_guardians
            else None
        )
        compound_cmd, step_results = validate_and_build_procedural_batch(
            ctrl.state,
            ctrl.terrain_result,
            scene_ops,
            mprefab_loader=mprefab_loader,
            summary=summary,
        )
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
        elev_deltas = compute_elevation_slope_deltas(before_elev, after_elev)
        after_snap = build_procedural_inventory_snapshot(
            cand_state,
            cand_tr.heightfield if cand_tr is not None else None,
            scene_revision=scene_rev,
            document_path=bridge._current_document_path(),
        )
        guard_payload = None
        guardian_deltas = None
        would_rb, rb_reasons = False, []
        if pipe.needs_guardians:
            guard_payload = run_post_batch_guardians(
                project_state=cand_state,
                terrain_result=cand_tr,
                options=pipe,
                include_fgd_schema=False,
                spatial_cache=None,
                scene_key=scene_key,
                scene_revision=scene_rev,
            )
            if baseline is not None:
                should_rb, guardian_deltas, rb_reasons = evaluate_guardian_rollback(baseline, guard_payload)
                would_rb = bool(pipe.rollback_on_new_leaks_or_splitters and should_rb)
        fgd_inputs_proc = (
            collect_live_fgd_schema_inputs(w, is_vmf=False, project_state_override=cand_state)
            if (pipe.needs_guardians and attach_fgd_schema_inputs and pipe.guardian_kwargs.get("include_fgd_schema", True))
            else None
        )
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
        receipt = build_dry_run_receipt(
            execution_mode="live_gui",
            workflow="procedural",
            summary=summary,
            scene_revision=int(sess.scene_revision),
            has_unsaved_changes=bool(sess.is_dirty),
            last_saved_revision=last_saved,
            step_results=step_results,
            symmetry_ok=bool(sym_ok),
            vis_splitter_delta=int(after_vis - before_vis),
            elevation_deltas=elev_deltas,
            guardian_payload=guard_payload,
            guardian_deltas=guardian_deltas,
            would_rollback=would_rb,
            rollback_reasons=rb_reasons,
            clearance_probes=probes_out,
            io_simulation=io_sim,
            save_checkpoint_requested=pipe.save_checkpoint_enabled,
        )
        if fgd_inputs_proc is not None:
            receipt["_batch_fgd_schema_inputs"] = fgd_inputs_proc
        receipt["revision_id"] = bridge._current_revision_id()
        return _attach_diff_ids(receipt, before_snap, after_snap)
    except BatchValidationError as berr:
        return build_dry_run_validation_error_receipt(
            execution_mode="live_gui",
            workflow=workflow,
            summary=summary,
            scene_revision=int(sess.scene_revision),
            has_unsaved_changes=bool(sess.is_dirty),
            error_dict=berr.to_dict(),
        )


__all__ = ["run_live_scene_batch_dry_run"]
