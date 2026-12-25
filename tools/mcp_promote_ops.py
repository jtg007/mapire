"""Headless MCP auto-promote helpers matching ``ui/studio_live_promote_ops.py`` (Mapire 3.1).

Keeps ``tools/mcp_warm_session.py`` and ``tools/mcp_router_headless.py`` comfortably under
their line-count ratchets while giving headless warm RAM 1:1 parity for ``promote_current``,
``target_mode="vmf_overlay"``, and ``auto_promote_vmf``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Mapping, MutableMapping, Sequence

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

if TYPE_CHECKING:
    from tools.mcp_warm_session import WarmMapireSession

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


def headless_promote_to_vmf_overlay(
    session: WarmMapireSession,
    params: Mapping[str, Any] | None = None,
    *,
    headless_camera: MutableMapping[str, Any] | None = None,
    mode_label: str = "promoted",
) -> dict[str, Any]:
    """Export the active headless procedural project to VMF and open it in ``vmf_overlay``."""
    t0 = time.perf_counter()
    p = params if isinstance(params, Mapping) else {}
    coord = session._coordinator
    sess = coord.session
    if p.get("game_dir"):
        coord.set_game_dir(Path(str(p["game_dir"])))
        session._prewarm_vpk()

    clean_canvas = bool(p.get("clean_canvas", False)) or is_clean_canvas_profile(p.get("geology_profile"))
    if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None and not clean_canvas:
        be = sess.scene_controller.vmf_backend
        b = be.surface.bounds
        return {
            "ok": True,
            "execution_mode": "headless_warm",
            "mode": "already_vmf_overlay",
            "workflow": "vmf_overlay",
            "promoted": False,
            "map_name": be.base_data.scene_name,
            "document_path": str(sess.active_document_path) if sess.active_document_path else None,
            "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
            "camera_preserved": True,
            "camera_z_offset_applied_hu": 0.0,
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    if clean_canvas:
        if sess.is_vmf_overlay_mode:
            coord.vmf_editing.close_scene()
        cc_state = _build_clean_canvas_from_params(p)
        cc_tr = generate_terrain(cc_state)
        coord.new_project(replace(cc_state, terrain_result=cc_tr))
    else:
        ctrl = coord.project_controller
        prepared_state, state_changed = prepare_procedural_state_for_promote(
            ctrl.state,
            map_name=str(p["map_name"]).strip() if p.get("map_name") else None,
        )
        if state_changed:
            gen_tr = generate_terrain(prepared_state)
            coord.new_project(replace(prepared_state, terrain_result=gen_tr))
        elif (
            ctrl.terrain_result is None
            or ctrl.terrain_generation_pending
            or ctrl.state.terrain_result is not ctrl.terrain_result
        ):
            ctrl.replace_terrain(generate_terrain(ctrl.state))

    active_state = coord.project_controller.state
    z_offset_hu = float(getattr(active_state, "export_z_offset_hu", 0.0))
    strip_auto = bool(p.get("strip_auto_dressing", False))
    bare_terrain = bool(p.get("bare_terrain", False))
    populate_structures = bool(p.get("populate_structures", True)) and not strip_auto and not bare_terrain and not clean_canvas

    target = resolve_promote_vmf_path(
        p.get("map_name") or active_state.map_name,
        export_vmf_path=p.get("export_vmf_path"),
        saves_root=p.get("saves_root"),
        repo_root=session._repo_root,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    coord.export_starter_vmf(
        target,
        overwrite=True,
        populate_structures=populate_structures,
        stage_game_assets=False,
    )
    stale_ov = target.with_suffix(".mapire.json")
    if stale_ov.is_file() and not bool(p.get("preserve_sidecar", False)):
        safe_unlink(stale_ov, ignore_errors=True)

    loaded = coord.vmf_editing.open_scene(target, build_preview_package=False)
    be = loaded.backend
    b = be.surface.bounds
    cam_preserved = False
    if headless_camera is not None and bool(p.get("preserve_camera", True)):
        for k in ("eye_hu", "target_hu"):
            vec = headless_camera.get(k)
            if isinstance(vec, list) and len(vec) >= 3:
                headless_camera[k] = [round(float(vec[0]), 2), round(float(vec[1]), 2), round(float(vec[2]) + z_offset_hu, 2)]
        cam_preserved = True

    return {
        "ok": True,
        "execution_mode": "headless_warm",
        "mode": str(mode_label),
        "workflow": "vmf_overlay",
        "promoted": True,
        "populate_structures": populate_structures,
        "strip_auto_dressing": strip_auto or bare_terrain or clean_canvas,
        "clean_canvas": clean_canvas,
        "map_name": be.base_data.scene_name,
        "document_path": str(target),
        "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
        "camera_preserved": cam_preserved,
        "camera_z_offset_applied_hu": round(z_offset_hu, 2) if cam_preserved else 0.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def ensure_vmf_overlay_for_headless_batch(
    session: WarmMapireSession,
    scene_ops: Sequence[Mapping[str, Any]],
    args: Mapping[str, Any],
    *,
    dry_run: bool = False,
    headless_camera: MutableMapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Auto-promote headless warm RAM to ``vmf_overlay`` when a batch contains VMF-only ops."""
    sess = session._coordinator.session
    if sess.is_vmf_overlay_mode and sess.scene_controller.vmf_backend is not None:
        return None
    vmf_ops = find_vmf_only_batch_ops(scene_ops)
    if not vmf_ops:
        return None
    first_idx, first_op = vmf_ops[0]
    auto_promote = bool(args.get("auto_promote_vmf", True))
    if dry_run or not auto_promote:
        raise BatchValidationError(
            first_idx,
            first_op,
            "VMF_OVERLAY_REQUIRED",
            format_vmf_overlay_required_hint(first_op),
        )
    promote_params: dict[str, Any] = {
        "strip_auto_dressing": bool(args.get("strip_auto_dressing", False)),
        "preserve_camera": bool(args.get("preserve_camera", True)),
    }
    for key in ("export_vmf_path", "saves_root", "map_name", "populate_structures", "bare_terrain"):
        if args.get(key) is not None:
            promote_params[key] = args[key]
    return headless_promote_to_vmf_overlay(
        session,
        promote_params,
        headless_camera=headless_camera,
        mode_label="auto_promoted",
    )


def headless_create_blank_vmf(
    session: WarmMapireSession,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a persistent empty Hammer-void ``.vmf`` on disk and open it in headless ``vmf_overlay``."""
    t0 = time.perf_counter()
    p = params if isinstance(params, Mapping) else {}
    coord = session._coordinator
    sess = coord.session
    if p.get("game_dir"):
        coord.set_game_dir(Path(str(p["game_dir"])))
        session._prewarm_vpk()

    target = resolve_promote_vmf_path(
        p.get("map_name") or "emp_blank_map",
        export_vmf_path=p.get("export_vmf_path"),
        saves_root=p.get("saves_root"),
        repo_root=session._repo_root,
    )
    grid_hu = (
        normalize_structural_grid_hu(p["structural_grid_hu"])
        if "structural_grid_hu" in p
        else DEFAULT_BLANK_VMF_GRID_HU
    )
    raw_sky = p.get("skyname") or p.get("atmosphere")
    skyname = str(raw_sky).strip() if raw_sky and str(raw_sky).strip().lower() not in ("default", "auto") else None
    overwrite = bool(p.get("overwrite", False))
    # Validate & write BEFORE closing any active scene so FileExistsError/ValueError leaves active scene intact.
    written = coord.create_blank_vmf_file(
        target,
        skyname=skyname,
        structural_grid_hu=grid_hu,
        overwrite=overwrite,
        write_initial_sidecar=True,
    )
    if sess.is_vmf_overlay_mode:
        coord.vmf_editing.close_scene()
    loaded = coord.vmf_editing.open_scene(
        written.vmf_path,
        load_sidecar=True,
        build_preview_package=False,
    )
    be = loaded.backend
    b = be.surface.bounds
    return {
        "ok": True,
        "execution_mode": "headless_warm",
        "mode": "blank_vmf",
        "workflow": "vmf_overlay",
        "blank_vmf": True,
        "promoted": False,
        "structural_grid_hu": be.overlay.structural_grid_hu,
        "map_name": be.base_data.scene_name,
        "document_path": str(target),
        "sidecar_path": str(loaded.sidecar_path),
        "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
        "sealing_solid_count": 0,
        "entity_count": 0,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def headless_load_or_generate_seamless(
    session: WarmMapireSession,
    args: Mapping[str, Any],
    *,
    headless_camera: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Handle ``mapire_load_or_generate`` in headless warm RAM with promote & target_mode support."""
    p = normalize_load_or_generate_params(args)
    if bool(p.pop("blank_vmf", False)) and not p.get("project_path"):
        return headless_create_blank_vmf(session, p)
    p.pop("structural_grid_hu", None)
    p.pop("overwrite", None)
    promote_current = bool(p.pop("promote_current", False))
    raw_tm = p.pop("target_mode", None)
    saves_root = p.pop("saves_root", None)
    strip_auto = bool(p.pop("strip_auto_dressing", False))
    clean_canvas = bool(p.pop("clean_canvas", False)) or is_clean_canvas_profile(p.get("geology_profile"))
    base_z_hu = p.pop("base_z_hu", CLEAN_CANVAS_DEFAULT_BASE_Z_HU)
    atmosphere = p.pop("atmosphere", None)
    preserve_cam = bool(p.pop("preserve_camera", True))
    preserve_sidecar = bool(p.pop("preserve_sidecar", False))
    proj_path = p.get("project_path")

    if clean_canvas and not proj_path:
        res = headless_promote_to_vmf_overlay(
            session,
            {
                **p,
                "clean_canvas": True,
                "base_z_hu": base_z_hu,
                "atmosphere": atmosphere,
                "saves_root": saves_root,
                "strip_auto_dressing": True,
                "preserve_camera": preserve_cam,
                "preserve_sidecar": preserve_sidecar,
            },
            headless_camera=headless_camera,
            mode_label="clean_canvas",
        )
        res["geology_profile"] = CLEAN_CANVAS_GEOLOGY_PROFILE
        return res

    if promote_current and not proj_path:
        return headless_promote_to_vmf_overlay(
            session,
            {
                **p,
                "saves_root": saves_root,
                "strip_auto_dressing": strip_auto,
                "preserve_camera": preserve_cam,
                "preserve_sidecar": preserve_sidecar,
            },
            headless_camera=headless_camera,
            mode_label="promoted",
        )

    want_vmf = bool(p.get("export_vmf_path")) or promote_current or (
        raw_tm is not None and normalize_target_mode(raw_tm) == "vmf_overlay"
    )
    if strip_auto:
        p["populate_structures"] = False
    if want_vmf and not p.get("export_vmf_path") and not proj_path:
        # Generate into procedural RAM first, then promote deterministically into saves/<stem>/<stem>.vmf.
        res = session.load_or_generate(**p)
        promo = headless_promote_to_vmf_overlay(
            session,
            {
                **p,
                "saves_root": saves_root,
                "strip_auto_dressing": strip_auto,
                "preserve_camera": preserve_cam,
                "preserve_sidecar": preserve_sidecar,
            },
            headless_camera=headless_camera,
            mode_label="generated_and_loaded",
        )
        if p.get("geology_profile"):
            promo["geology_profile"] = str(p["geology_profile"])
        return promo

    res = session.load_or_generate(**p)
    res.setdefault("execution_mode", "headless_warm")
    if want_vmf and not session._coordinator.session.is_vmf_overlay_mode:
        return headless_promote_to_vmf_overlay(
            session,
            {
                **p,
                "saves_root": saves_root,
                "strip_auto_dressing": strip_auto,
                "preserve_camera": preserve_cam,
                "preserve_sidecar": preserve_sidecar,
            },
            headless_camera=headless_camera,
            mode_label="loaded_and_promoted" if proj_path else "generated_and_loaded",
        )
    return res


def headless_audit_and_compile_vmf(
    session: WarmMapireSession,
    *,
    profile: str = "FAST_HDR",
    run_compile: bool = False,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Audit and optionally run real VBSP/VVIS/VRAD compile for an active headless VMF overlay scene."""
    from tools.mcp_parity_ops import compile_vmf_coordinator_isolated

    return compile_vmf_coordinator_isolated(
        session._coordinator,
        profile=profile,
        run_compile=run_compile,
        output_dir=output_dir,
    )


__all__ = [
    "ensure_vmf_overlay_for_headless_batch",
    "headless_audit_and_compile_vmf",
    "headless_create_blank_vmf",
    "headless_load_or_generate_seamless",
    "headless_promote_to_vmf_overlay",
]
