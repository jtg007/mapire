"""Off-GUI Live/Headless parity helpers for Mapire MCP (Paket C2).

Provides:
- Off-GUI FGD schema guardian attachment for live ``mapire_apply_scene_batch(..., run_guardians=True)``
- Off-GUI isolated VBSP/VVIS/VRAD compilation for live ``mapire_audit_and_compile(run_compile=True)``
- Headless ``vmf_overlay`` default cameras & visual contact-sheet delegation
- Live pre-send argument preparation keeping ``tools/mcp_router.py`` well under 820 lines
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from core import generate_terrain
from core.fgd_schema_guardian import scan_fgd_schema_for_entities
from core.scene.overlay import VmfOverlayDocument
from core.serialization import project_from_dict
from tools.mcp_catalog_service import (
    inject_batch_snap_bounds_off_gui,
    resolve_mcp_catalog_index,
)
from tools.mcp_glb_ops import precompile_live_glb_args_off_gui
from tools.mcp_query_ops import resolve_headless_camera_spec
from tools.mcp_visual_renderer import compute_effective_vmf_bounds, default_vmf_cameras

if TYPE_CHECKING:
    from tools.mcp_warm_session import WarmMapireSession


def prepare_live_tool_args_off_gui(
    name: str,
    args: Mapping[str, Any],
    *,
    delta_tracker: Any,
    summary_only: bool,
    full_snap: bool,
    focus_bounds: Any,
    focus_radius: Any,
    game_dir: str | Path | None = None,
    use_disk_cache: bool = True,
    cache_dir: Path | None = None,
    mprefab_service: Any | None = None,
    repo_root: Path | None = None,
    glb_compile_runner: Any = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Attach off-GUI transport hints, pre-resolved snap bounds, GLB precompile & parity flags before TCP send."""
    live_args = dict(args)
    if name in ("mapire_get_live_context", "mapire_get_scene_and_pockets"):
        if summary_only:
            live_args["_compact_summary_only"] = True
            live_args["_include_geometry_lists"] = False
        else:
            live_args["_include_inventory"] = True
            live_args["_include_geometry_lists"] = bool(
                full_snap or focus_bounds is not None or focus_radius is not None
            )
            if delta_tracker.active_scene_key:
                live_args["_cached_scene_key"] = delta_tracker.active_scene_key
                live_args["_cached_revisions"] = delta_tracker.cached_revisions_for(
                    delta_tracker.active_scene_key
                )
    elif name == "mapire_run_studio_guardians":
        live_args["_attach_fgd_schema_inputs"] = True
    elif name == "mapire_apply_scene_batch":
        if isinstance(live_args.get("operations"), (list, tuple)):
            live_args["operations"] = inject_batch_snap_bounds_off_gui(
                live_args["operations"],
                game_dir=game_dir,
                use_disk_cache=use_disk_cache,
                cache_dir=cache_dir,
            )
        if live_args.get("run_guardians") or live_args.get("rollback_on_new_leaks_or_splitters"):
            live_args["_attach_fgd_schema_inputs"] = True
    elif name == "mapire_audit_and_compile":
        if live_args.get("run_compile") or live_args.get("capture_ingame"):
            live_args["_prepare_off_gui_compile"] = True
    if mprefab_service is not None and name in (
        "mapire_import_glb",
        "mapire_place_or_hot_reload_mprefab",
        "mapire_apply_scene_batch",
    ):
        live_args, early_resp = precompile_live_glb_args_off_gui(
            name,
            live_args,
            mprefab_service=mprefab_service,
            game_dir=game_dir,
            repo_root=repo_root,
            compile_runner=glb_compile_runner,
        )
        if early_resp is not None:
            return live_args, early_resp
    return live_args, None


def attach_fgd_schema_to_live_batch_receipt(
    raw_res: dict[str, Any],
    *,
    game_dir: str | Path | None = None,
    use_disk_cache: bool = True,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run off-GUI FGD schema validation on live batch receipts and merge into ``guardians``."""
    raw_ents = raw_res.pop("_batch_fgd_schema_inputs", None)
    if not isinstance(raw_ents, Mapping):
        return raw_res
    guard = raw_res.get("guardians")
    if not isinstance(guard, Mapping):
        return raw_res

    index = resolve_mcp_catalog_index(
        raw_ents.get("game_dir") or game_dir,
        use_disk_cache=use_disk_cache,
        cache_dir=cache_dir,
    )
    rep = scan_fgd_schema_for_entities(
        index,
        point_entities=raw_ents.get("point_entities") or (),
        brush_entities=raw_ents.get("brush_entities") or (),
    )
    out = dict(raw_res)
    g_out = dict(guard)
    summ = dict(g_out.get("summary") or {})
    prev_fgd = int(summ.get("fgd_schema_issue_count", 0))
    summ["fgd_schema_issue_count"] = int(rep.issue_count)
    summ["total_issues"] = int(summ.get("total_issues", 0)) - prev_fgd + int(rep.issue_count)
    g_out["summary"] = summ
    rep_dict = rep.to_dict()
    fgd_items = rep_dict.get("findings") or rep_dict.get("issues") or ()
    if fgd_items:
        g_out["fgd_schema_issues"] = [
            {
                "code": i.get("code"),
                "entity_id": i.get("entity_id"),
                "classname": i.get("classname"),
                "message": i.get("message") or i.get("detail"),
            }
            for i in fgd_items[:6]
        ]
    out["guardians"] = g_out
    return out


def _resolve_compile_profile(profile: str) -> Any:
    from source.compiler import CompileProfile

    prof_map = {
        "fast_hdr": CompileProfile.QUICK_HDR,
        "quick_hdr": CompileProfile.QUICK_HDR,
        "fast_draft": CompileProfile.FAST_DRAFT,
        "final_hdr": CompileProfile.FINAL_HDR,
    }
    key = str(profile or "FAST_HDR").strip().lower().replace("-", "_").replace(" ", "_")
    return prof_map.get(key, CompileProfile.QUICK_HDR)


def _measure_bsp_dict(bsp: Path | None, succeeded: bool) -> dict[str, Any] | None:
    if not (succeeded and bsp is not None and bsp.is_file()):
        return None
    from source.bsp_budget import measure_bsp

    rep = measure_bsp(bsp)
    return {
        "ok": rep.ok,
        "warnings": list(rep.warnings()),
        "usages": {
            u.name: {"used": u.used, "limit": u.limit, "share": round(u.share, 4)} for u in rep.usages
        },
    }


def compile_vmf_coordinator_isolated(
    coord: Any,
    *,
    profile: str = "FAST_HDR",
    run_compile: bool = True,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Run VMF guardian summary + optional isolated VBSP/VVIS/VRAD compile on a ``WorkspaceCoordinator``."""
    from core.agent_guardians import run_studio_guardians_for_vmf

    be = coord.session.scene_controller.vmf_backend
    if be is None:
        raise ValueError("No active VMF scene loaded.")

    cprof = _resolve_compile_profile(profile)
    coord.set_compile_profile(cprof)
    guardians = run_studio_guardians_for_vmf(be, include_clearance=False)
    b = be.surface.bounds
    result: dict[str, Any] = {
        "ok": True,
        "workflow": "vmf_overlay",
        "scene_name": be.base_data.scene_name,
        "profile_requested": profile,
        "compile_profile": cprof.value,
        "effective_bounds_hu": {
            "min_hu": [round(float(b.min_x), 2), round(float(b.min_y), 2), round(float(b.min_z), 2)],
            "max_hu": [round(float(b.max_x), 2), round(float(b.max_y), 2), round(float(b.max_z), 2)],
        },
        "guardians": guardians["summary"],
        "leak_radar": guardians["leak_radar"],
        "compile": {"executed": False},
        "ingame_capture": {"executed": False},
    }
    if not run_compile:
        return result

    gd = coord.session.game_dir
    vbsp = coord.find_vbsp_executable(gd)
    if gd is None or vbsp is None:
        result["compile"] = {
            "executed": False,
            "error": "Empires game directory or VBSP compiler executable not found.",
        }
        return result

    stage = Path(output_dir).expanduser().resolve() if output_dir else Path(tempfile.mkdtemp(prefix="mapire_mcp_vmf_compile_"))
    stage.mkdir(parents=True, exist_ok=True)
    prep = coord.vmf_editing.prepare_compile(compiler_executable=vbsp, game_dir=gd, staging_base_dir=stage)
    if not prep.success or prep.job is None:
        result["compile"] = {"executed": False, "error_code": prep.error_code, "error": prep.error_message}
        return result

    executed, summary = coord.execute_compile_job(prep.job)
    cr = executed.compile_result
    bsp = cr.output_bsp_path
    bsp_m = _measure_bsp_dict(bsp, bool(summary.succeeded))
    lin_candidates = list(stage.rglob("*.lin"))
    stdout_low = str(cr.stdout or "").lower()
    perf = cr.performance_report
    vvis_ran = bool(
        (perf is not None and getattr(perf.vvis, "vvis_ran", False))
        or "portalclusters" in stdout_low
        or "numportals" in stdout_low
    )
    vrad_ran = bool(
        "buildfacelights" in stdout_low
        or "transfers" in stdout_low
        or "vrad" in stdout_low
    )
    result["compile"] = {
        "executed": True,
        "succeeded": bool(summary.succeeded),
        "stage": cr.stage.value,
        "return_code": cr.return_code,
        "staging_dir": str(stage),
        "bsp_path": str(bsp) if bsp else None,
        "leak_pointfile_present": bool(cr.leak_pointfile_path or lin_candidates),
        "lighting_requested": bool(prep.job.lighting_request is not None),
        "vvis_ran": vvis_ran,
        "vrad_ran": vrad_ran,
        "status_message": summary.status_message,
        "error_headline": summary.error_headline,
        "diagnostics": [{"code": d.code, "severity": d.severity.value, "message": d.message} for d in cr.diagnostics],
        "bsp_budget": bsp_m,
    }
    return result


def run_off_gui_compile_for_live_audit(
    raw_res: dict[str, Any],
    args: Mapping[str, Any],
    *,
    fallback_game_dir: str | Path | None = None,
    coordinator_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute isolated VBSP/VVIS/VRAD compile off-GUI from a live Studio snapshot (0 GUI freeze)."""
    snapshot = raw_res.pop("_compile_snapshot", None)
    run_compile = bool(args.get("run_compile", False))
    capture_ingame = bool(args.get("capture_ingame", False))
    if not (run_compile or capture_ingame):
        return raw_res
    if not isinstance(snapshot, Mapping):
        return raw_res

    from ui.workspace_coordinator import WorkspaceCoordinator

    out = dict(raw_res)
    profile = str(args.get("profile") or out.get("profile_requested") or "FAST_HDR")
    output_dir = args.get("output_dir")
    wf = str(snapshot.get("workflow") or out.get("workflow") or "procedural")
    gd_raw = snapshot.get("game_dir") or fallback_game_dir

    coord = coordinator_factory() if coordinator_factory is not None else WorkspaceCoordinator()
    if gd_raw:
        coord.set_game_dir(Path(str(gd_raw)))

    if wf == "vmf_overlay":
        vmf_raw = str(snapshot.get("vmf_path") or "").strip()
        vmf_path = Path(vmf_raw).expanduser().resolve() if vmf_raw else None
        if vmf_path is None or not vmf_path.is_file():
            out["compile"] = {
                "executed": False,
                "error_code": "VMF_SOURCE_NOT_FOUND",
                "error": f"Base VMF file not found for off-GUI compile: {vmf_raw!r}",
            }
            out["compile_executed_off_gui"] = True
            return out
        loaded = coord.vmf_editing.open_scene(vmf_path, load_sidecar=False, build_preview_package=False)
        ov_dict = snapshot.get("overlay_dict")
        if isinstance(ov_dict, Mapping):
            doc = VmfOverlayDocument.from_dict(dict(ov_dict))
            loaded.backend.apply_overlay(doc, record_history=False)
        comp = compile_vmf_coordinator_isolated(
            coord,
            profile=profile,
            run_compile=True,
            output_dir=str(output_dir) if output_dir else None,
        )
        out["compile_profile"] = comp["compile_profile"]
        out["effective_bounds_hu"] = comp["effective_bounds_hu"]
        out["guardians"] = comp["guardians"]
        out["leak_radar"] = comp["leak_radar"]
        out["compile"] = comp["compile"]
        out["compile_executed_off_gui"] = True
        return out

    proj_dict = snapshot.get("project_dict")
    if not isinstance(proj_dict, Mapping):
        out["compile"] = {
            "executed": False,
            "error_code": "PROJECT_SNAPSHOT_MISSING",
            "error": "Live Studio did not provide a procedural project snapshot for off-GUI compile.",
        }
        out["compile_executed_off_gui"] = True
        return out

    state = project_from_dict(dict(proj_dict))
    terrain = generate_terrain(state)
    coord.new_project(replace(state, terrain_result=terrain))
    cprof = _resolve_compile_profile(profile)
    coord.set_compile_profile(cprof)
    out["compile_profile"] = cprof.value
    out["compile_executed_off_gui"] = True

    gd = coord.session.game_dir
    vbsp = coord.find_vbsp_executable(gd)
    if gd is None or vbsp is None:
        out["compile"] = {
            "executed": False,
            "error": "Empires game directory or VBSP compiler executable not found.",
        }
        return out

    stage = Path(str(output_dir)).expanduser().resolve() if output_dir else Path(tempfile.mkdtemp(prefix="mapire_mcp_live_compile_"))
    stage.mkdir(parents=True, exist_ok=True)
    prep = coord.prepare_compile(starter=True, compiler_executable=vbsp, game_dir=gd, staging_base_dir=stage)
    if not prep.success or prep.job is None:
        out["compile"] = {"executed": False, "error_code": prep.error_code, "error": prep.error_message}
        return out

    executed, summary = coord.execute_compile_job(prep.job)
    bsp = executed.compile_result.output_bsp_path
    out["compile"] = {
        "executed": True,
        "succeeded": bool(summary.succeeded),
        "staging_dir": str(stage),
        "bsp_path": str(bsp) if bsp else None,
        "status_message": summary.status_message,
        "error_headline": summary.error_headline,
        "bsp_budget": _measure_bsp_dict(bsp, bool(summary.succeeded)),
    }
    if capture_ingame and summary.succeeded and bsp is not None and bsp.is_file():
        try:
            from tools import capture_map_views as cmv

            proj_file = stage / f"{state.map_name}.json"
            coord.project_controller.save(proj_file)
            shots = cmv.capture(
                gd.parent, [bsp], {bsp.stem: cmv.default_views(proj_file)}, stage / "ingame_shots", timeout=150.0
            )
            out["ingame_capture"] = {"executed": True, "succeeded": True, "screenshots": [str(p) for p in shots]}
        except Exception as exc:
            out["ingame_capture"] = {"executed": True, "succeeded": False, "error": str(exc)}
    return out


def render_headless_vmf_visual_sheet(
    session: WarmMapireSession,
    *,
    output_png: str,
    cameras: Sequence[dict[str, Any]] | None = None,
    panel_width: int = 800,
    panel_height: int = 450,
) -> dict[str, Any]:
    """Render a 2x2 visual contact sheet for an active headless ``vmf_overlay`` scene."""
    be = session._coordinator.session.scene_controller.vmf_backend
    if be is None:
        raise ValueError("No active VMF scene loaded.")
    if cameras:
        cams = [
            resolve_headless_camera_spec(session, c) if isinstance(c, Mapping) else c
            for c in cameras
        ]
    else:
        cams = default_vmf_cameras(be)
    out = Path(output_png).expanduser()
    resolved = out.resolve() if out.is_absolute() else (session._repo_root / out).resolve()
    res = session._renderer.render_vmf_contact_sheet(
        be,
        cams,
        resolved,
        game_dir=session._coordinator.session.game_dir,
        mprefab_service=session._mprefab_service,
        panel_width=panel_width,
        panel_height=panel_height,
    )
    res["execution_mode"] = "headless_warm"
    res["hot_reloaded_modules"] = []
    return res


__all__ = [
    "attach_fgd_schema_to_live_batch_receipt",
    "compile_vmf_coordinator_isolated",
    "compute_effective_vmf_bounds",
    "default_vmf_cameras",
    "prepare_live_tool_args_off_gui",
    "render_headless_vmf_visual_sheet",
    "run_off_gui_compile_for_live_audit",
]
