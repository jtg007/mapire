"""Seamless live ``procedural -> vmf_overlay`` auto-promotion & batch guard for Mapire Studio.

Pure Qt UI helper paired with :mod:`ui.studio_live_bridge`, :mod:`ui.studio_live_bridge_ops`,
and :mod:`ui.studio_live_bridge_handlers`. Zero ``source.*``, ``tools.*``, ``srctools``,
or ``mapire_native`` imports; all VMF export/load I/O routes through ``window.workspace``
and ``window.open_workspace_file``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from core import SymmetryMode, TerrainStyle, generate_terrain
from core.agent_scene_batch import BatchValidationError
from core.atomic_io import safe_unlink
from core.seamless_live_workflow import (
    CLEAN_CANVAS_DEFAULT_BASE_Z_HU,
    CLEAN_CANVAS_GEOLOGY_PROFILE,
    DEFAULT_PROMOTE_MAP_SIZE_HU,
    build_clean_canvas_state,
    find_vmf_only_batch_ops,
    format_vmf_overlay_required_hint,
    is_clean_canvas_profile,
    normalize_load_or_generate_params,
    normalize_target_mode,
    prepare_procedural_state_for_promote,
    resolve_promote_vmf_path,
)
from core.structural_grid_guard import DEFAULT_BLANK_VMF_GRID_HU, normalize_structural_grid_hu

from .studio_live_bridge_ops import (
    apply_camera_pose_to_viewport,
    live_load_or_generate,
    read_live_camera_dict,
)

if TYPE_CHECKING:
    from .main_window import MainWindow

_ARCH_STYLE_MAP: dict[str, TerrainStyle] = {s.value.lower(): s for s in TerrainStyle}
_SYM_MODE_MAP: dict[str, SymmetryMode] = {
    "off": SymmetryMode.OFF, "none": SymmetryMode.OFF,
    "point_180": SymmetryMode.POINT_180, "point": SymmetryMode.POINT_180,
    "mirror_x": SymmetryMode.MIRROR_X, "mirror_y": SymmetryMode.MIRROR_Y,
    "quad_xy": SymmetryMode.QUAD_XY, "quad": SymmetryMode.QUAD_XY,
}


def _build_clean_canvas_from_params(params: Mapping[str, Any]) -> Any:
    arch_raw = str(params.get("archetype") or "mountain_fortress").strip().lower().replace("-", "_").replace(" ", "_")
    style = _ARCH_STYLE_MAP.get(arch_raw, TerrainStyle.MOUNTAIN_FORTRESS)
    sym_raw = str(params.get("symmetry_mode") or "point_180").strip().lower().replace("-", "_").replace(" ", "_")
    sym = _SYM_MODE_MAP.get(sym_raw, SymmetryMode.POINT_180)
    return build_clean_canvas_state(
        seed=int(params.get("seed", 42)),
        width_hu=float(params.get("width_hu", DEFAULT_PROMOTE_MAP_SIZE_HU)),
        height_hu=float(params.get("height_hu", DEFAULT_PROMOTE_MAP_SIZE_HU)),
        base_z_hu=float(params.get("base_z_hu", CLEAN_CANVAS_DEFAULT_BASE_Z_HU)),
        symmetry_mode=sym,
        map_name=str(params["map_name"]).strip() if params.get("map_name") else None,
        style=style,
        atmosphere=str(params["atmosphere"]).strip() if params.get("atmosphere") else None,
    )


def capture_live_viewport_camera_state(window: MainWindow) -> dict[str, Any] | None:
    """Snapshot the live 3D camera pose and active 3D view flag before a live mode switch."""
    vp = window.viewport_3d
    if vp is None:
        return None
    cam = vp.camera
    zs = max(0.05, float(getattr(vp.canvas, "z_scale", 1.0)))
    return {
        "was_3d_active": bool(window.map_stack.currentWidget() is vp),
        "target_hu": [float(cam.target_x), float(cam.target_y), float(cam.target_z) / zs],
        "yaw_deg": float(cam.yaw_deg) % 360.0,
        "pitch_deg": float(cam.pitch_deg),
        "distance_hu": float(cam.distance_hu),
        "fov_deg": float(cam.fov_deg),
    }


def restore_live_viewport_camera_state(
    window: MainWindow,
    saved_cam: Mapping[str, Any] | None,
    *,
    z_offset_hu: float = 0.0,
) -> bool:
    """Restore a captured 3D camera pose onto the live viewport (shifted by ``+z_offset_hu``)."""
    if saved_cam is None:
        return False
    vp = window.viewport_3d
    if vp is None:
        return False
    if bool(saved_cam.get("was_3d_active", False)) and window.map_stack.currentWidget() is not vp:
        window.map_stack.setCurrentWidget(vp)
    tgt = saved_cam.get("target_hu") or [0.0, 0.0, 0.0]
    shifted_target = [
        float(tgt[0]),
        float(tgt[1]),
        float(tgt[2]) + float(z_offset_hu),
    ]
    apply_camera_pose_to_viewport(
        vp,
        {
            "target": shifted_target,
            "yaw_deg": float(saved_cam.get("yaw_deg", vp.camera.yaw_deg)),
            "pitch_deg": float(saved_cam.get("pitch_deg", vp.camera.pitch_deg)),
            "distance_hu": float(saved_cam.get("distance_hu", vp.camera.distance_hu)),
            "fov_deg": float(saved_cam.get("fov_deg", vp.camera.fov_deg)),
        },
    )
    return True


def live_promote_to_vmf_overlay(
    window: MainWindow,
    params: Mapping[str, Any] | None = None,
    *,
    saved_camera: Mapping[str, Any] | None = None,
    mode_label: str = "promoted",
) -> dict[str, Any]:
    """Export the active procedural Studio project to VMF and switch live to ``vmf_overlay``."""
    t0 = time.perf_counter()
    p = params if isinstance(params, Mapping) else {}
    if p.get("game_dir"):
        window.workspace.set_game_dir(Path(str(p["game_dir"])))

    clean_canvas = bool(p.get("clean_canvas", False)) or is_clean_canvas_profile(p.get("geology_profile"))
    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None and not clean_canvas:
        be = window.scene_controller.vmf_backend
        b = be.surface.bounds
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "mode": "already_vmf_overlay",
            "workflow": "vmf_overlay",
            "promoted": False,
            "map_name": be.base_data.scene_name,
            "document_path": str(window.session.active_document_path) if window.session.active_document_path else None,
            "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
            "camera_preserved": True,
            "camera_z_offset_applied_hu": 0.0,
            "camera": read_live_camera_dict(window),
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    preserve_cam = bool(p.get("preserve_camera", True))
    cam_snap = (
        dict(saved_camera)
        if saved_camera is not None
        else (capture_live_viewport_camera_state(window) if preserve_cam else None)
    )

    if clean_canvas:
        if window.session.is_vmf_overlay_mode:
            window.close_vmf_scene(check_dirty=False)
        cc_state = _build_clean_canvas_from_params(p)
        cc_tr = generate_terrain(cc_state)
        window.workspace.new_project(replace(cc_state, terrain_result=cc_tr))
    else:
        ctrl = window.project_controller
        prepared_state, state_changed = prepare_procedural_state_for_promote(
            ctrl.state,
            map_name=str(p["map_name"]).strip() if p.get("map_name") else None,
        )
        if state_changed:
            gen_tr = generate_terrain(prepared_state)
            window.workspace.new_project(replace(prepared_state, terrain_result=gen_tr))
        elif (
            ctrl.terrain_result is None
            or ctrl.terrain_generation_pending
            or ctrl.state.terrain_result is not ctrl.terrain_result
        ):
            ctrl.replace_terrain(generate_terrain(ctrl.state))

    active_state = window.project_controller.state
    z_offset_hu = float(getattr(active_state, "export_z_offset_hu", 0.0))
    strip_auto = bool(p.get("strip_auto_dressing", False))
    bare_terrain = bool(p.get("bare_terrain", False))
    populate_structures = bool(p.get("populate_structures", True)) and not strip_auto and not bare_terrain and not clean_canvas

    target = resolve_promote_vmf_path(
        p.get("map_name") or active_state.map_name,
        export_vmf_path=p.get("export_vmf_path"),
        saves_root=p.get("saves_root"),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    window.workspace.export_starter_vmf(
        target,
        overwrite=True,
        populate_structures=populate_structures,
        stage_game_assets=False,
    )
    stale_ov = target.with_suffix(".mapire.json")
    if stale_ov.is_file() and not bool(p.get("preserve_sidecar", False)):
        safe_unlink(stale_ov, ignore_errors=True)

    ok = window.open_workspace_file(target, interactive_bsp=False, check_dirty=False)
    if not ok:
        raise ValueError(f"Studio could not open promoted VMF: {target}")
    if window._vmf_presenter.io_running:
        window._vmf_presenter.wait_for_io()

    cam_restored = False
    if preserve_cam and cam_snap is not None:
        cam_restored = restore_live_viewport_camera_state(window, cam_snap, z_offset_hu=z_offset_hu)

    be = window.scene_controller.vmf_backend
    if be is None:
        raise RuntimeError(f"VMF backend unavailable after promoting to {target}")
    b = be.surface.bounds
    window.statusBar().showMessage(f"Live VMF Overlay ready: {target.name}", 4000)
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "mode": str(mode_label),
        "workflow": "vmf_overlay",
        "promoted": True,
        "populate_structures": populate_structures,
        "strip_auto_dressing": strip_auto or bare_terrain or clean_canvas,
        "clean_canvas": clean_canvas,
        "map_name": be.base_data.scene_name,
        "document_path": str(window.session.active_document_path or target),
        "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
        "camera_preserved": cam_restored,
        "camera_z_offset_applied_hu": round(z_offset_hu, 2) if cam_restored else 0.0,
        "camera": read_live_camera_dict(window),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def ensure_vmf_overlay_for_live_batch(
    bridge: Any,
    scene_ops: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    dry_run: bool = False,
) -> dict[str, Any] | None:
    """Auto-promote live Studio to ``vmf_overlay`` when a batch contains VMF-only ops."""
    window = bridge._win
    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        return None
    vmf_ops = find_vmf_only_batch_ops(scene_ops)
    if not vmf_ops:
        return None
    first_idx, first_op = vmf_ops[0]
    auto_promote = bool(params.get("auto_promote_vmf", True))
    if dry_run or not auto_promote:
        raise BatchValidationError(
            first_idx,
            first_op,
            "VMF_OVERLAY_REQUIRED",
            format_vmf_overlay_required_hint(first_op),
        )
    promote_params: dict[str, Any] = {
        "strip_auto_dressing": bool(params.get("strip_auto_dressing", False)),
        "preserve_camera": bool(params.get("preserve_camera", True)),
    }
    for key in ("export_vmf_path", "saves_root", "map_name", "populate_structures", "bare_terrain"):
        if params.get(key) is not None:
            promote_params[key] = params[key]
    res = live_promote_to_vmf_overlay(window, promote_params, mode_label="auto_promoted")
    bridge._on_session_changed(window.session)
    return res


def live_create_blank_vmf(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Create a persistent empty Hammer-void ``.vmf`` on disk and open it live in Studio."""
    t0 = time.perf_counter()
    p = params if isinstance(params, Mapping) else {}
    if p.get("game_dir"):
        window.workspace.set_game_dir(Path(str(p["game_dir"])))

    target = resolve_promote_vmf_path(
        p.get("map_name") or "emp_blank_map",
        export_vmf_path=p.get("export_vmf_path"),
        saves_root=p.get("saves_root"),
    )
    grid_hu = (
        normalize_structural_grid_hu(p["structural_grid_hu"])
        if "structural_grid_hu" in p
        else DEFAULT_BLANK_VMF_GRID_HU
    )
    raw_sky = p.get("skyname") or p.get("atmosphere")
    skyname = str(raw_sky).strip() if raw_sky and str(raw_sky).strip().lower() not in ("default", "auto") else None
    # Validate & write BEFORE closing any active scene so FileExistsError/ValueError leaves active scene intact.
    written = window.workspace.create_blank_vmf_file(
        target,
        skyname=skyname,
        structural_grid_hu=grid_hu,
        overwrite=bool(p.get("overwrite", False)),
        write_initial_sidecar=True,
    )
    if window.session.is_vmf_overlay_mode:
        window.close_vmf_scene(check_dirty=False)
    ok = window.open_workspace_file(written.vmf_path, interactive_bsp=False, check_dirty=False)
    if not ok:
        raise ValueError(f"Studio could not open blank VMF: {written.vmf_path}")
    if window._vmf_presenter.io_running:
        window._vmf_presenter.wait_for_io()

    be = window.scene_controller.vmf_backend
    if be is None:
        raise RuntimeError(f"VMF backend unavailable after opening blank VMF {written.vmf_path}")
    b = be.surface.bounds
    window.statusBar().showMessage(f"Live Blank VMF ready: {written.vmf_path.name}", 4000)
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "mode": "blank_vmf",
        "workflow": "vmf_overlay",
        "blank_vmf": True,
        "promoted": False,
        "structural_grid_hu": be.overlay.structural_grid_hu,
        "map_name": be.base_data.scene_name,
        "document_path": str(window.session.active_document_path or written.vmf_path),
        "sidecar_path": str(written.sidecar_path) if written.sidecar_path else None,
        "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
        "sealing_solid_count": 0,
        "entity_count": 0,
        "camera": read_live_camera_dict(window),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def live_load_or_generate_seamless(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Handle ``mapire_load_or_generate`` in live Studio with ``target_mode='vmf_overlay'`` default."""
    p = normalize_load_or_generate_params(params)
    if bool(p.get("blank_vmf", False)) and not p.get("project_path"):
        return live_create_blank_vmf(window, p)
    promote_current = bool(p.get("promote_current", False))
    clean_canvas = bool(p.get("clean_canvas", False)) or is_clean_canvas_profile(p.get("geology_profile"))
    proj_path = p.get("project_path")
    has_export_path = bool(p.get("export_vmf_path"))

    if clean_canvas and not proj_path:
        raw_tm = p.get("target_mode")
        if raw_tm is not None and normalize_target_mode(raw_tm) == "procedural" and not has_export_path:
            if window.session.is_vmf_overlay_mode:
                window.close_vmf_scene(check_dirty=False)
            cc_state = _build_clean_canvas_from_params(p)
            cc_tr = generate_terrain(cc_state)
            window.workspace.new_project(replace(cc_state, terrain_result=cc_tr))
            window._refresh()
            return {
                "ok": True,
                "execution_mode": "live_gui",
                "mode": "generated",
                "workflow": "procedural",
                "clean_canvas": True,
                "geology_profile": CLEAN_CANVAS_GEOLOGY_PROFILE,
                "map_name": cc_state.map_name,
                "map_size_hu": [float(cc_state.map_width_hu), float(cc_state.map_height_hu)],
            }
        res = live_promote_to_vmf_overlay(window, {**p, "clean_canvas": True}, mode_label="clean_canvas")
        res["geology_profile"] = CLEAN_CANVAS_GEOLOGY_PROFILE
        return res

    if promote_current and not proj_path:
        return live_promote_to_vmf_overlay(window, p, mode_label="promoted")

    if proj_path:
        res = live_load_or_generate(window, p)
        want_promote = promote_current or (
            p.get("target_mode") is not None and normalize_target_mode(p.get("target_mode")) == "vmf_overlay"
        )
        if want_promote and not window.session.is_vmf_overlay_mode:
            return live_promote_to_vmf_overlay(window, p, mode_label="loaded_and_promoted")
        return res

    # Generating a new map in live Studio: default target_mode is 'vmf_overlay'.
    raw_tm = p.get("target_mode")
    eff_target = "vmf_overlay" if (has_export_path or promote_current) else normalize_target_mode(raw_tm, default="vmf_overlay")
    preserve_cam = bool(p.get("preserve_camera", True))
    saved_cam = capture_live_viewport_camera_state(window) if (eff_target == "vmf_overlay" and preserve_cam) else None

    # Strip export_vmf_path for the procedural build step so live_promote_to_vmf_overlay owns VMF export + camera restore.
    gen_params = dict(p)
    gen_params.pop("export_vmf_path", None)
    if bool(p.get("strip_auto_dressing", False)):
        gen_params["populate_structures"] = False
    gen_res = live_load_or_generate(window, gen_params)
    if eff_target != "vmf_overlay":
        return gen_res
    promo_res = live_promote_to_vmf_overlay(
        window,
        p,
        saved_camera=saved_cam,
        mode_label="generated_and_loaded",
    )
    if p.get("geology_profile"):
        promo_res["geology_profile"] = str(p["geology_profile"])
    return promo_res


def sync_live_viewport_after_terrain_mutation(
    window: MainWindow,
    *,
    is_vmf: bool,
    terrain_mutated: bool,
) -> bool:
    """Guarantee immediate 3D OpenGL terrain VBO invalidation & redraw after live terrain edits."""
    if not terrain_mutated:
        return False
    vp = window.viewport_3d
    if is_vmf:
        be = window.scene_controller.vmf_backend
        if vp is not None and be is not None:
            canvas = vp.canvas
            disp_rev = int(getattr(be, "displacement_revision", be.surface.terrain_revision))
            canvas._scene_disp_revision = disp_rev
            canvas._shadow_map.mark_dirty()
            if getattr(canvas, "_vmf_has_textured_base", False):
                disp_eng = getattr(be, "displacement_engine", None)
                if disp_eng is not None and not disp_eng._dirty_all_sides and not disp_eng._dirty_side_ids:
                    disp_eng._dirty_all_sides = True
                canvas._pending_vmf_disp_refresh = True
            else:
                canvas._pending_colored["scene_mesh"] = canvas._triangle_mesh_to_colored(
                    be.surface.triangle_mesh
                )
            canvas._mark_dirty_and_update()
        window.map_editor.update()
        return True

    window.session.invalidate_viewport_3d_sync()
    if vp is not None:
        window._sync_viewport_3d_scene()
        vp.canvas._shadow_map.mark_dirty()
        vp.canvas._mark_dirty_and_update()
    window.map_editor.refresh()
    return True


__all__ = [
    "capture_live_viewport_camera_state",
    "ensure_vmf_overlay_for_live_batch",
    "live_load_or_generate_seamless",
    "live_promote_to_vmf_overlay",
    "restore_live_viewport_camera_state",
    "sync_live_viewport_after_terrain_mutation",
]
