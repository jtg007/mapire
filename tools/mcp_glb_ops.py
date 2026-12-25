"""Headless MCP Direct ``.glb`` import, collision audit, hot-reload & batch-loader helpers.

Keeps ``tools/mcp_warm_session.py`` and ``tools/mcp_router.py`` strictly under the 1,000-line
ratchet while giving headless warm MCP 1:1 parity with Live Studio GUI for Direct ``.glb``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ui.mprefab_service import DEFAULT_GLB_SCALE_PRESET, MprefabLibraryService, invalidate_mprefab_scale_status

if TYPE_CHECKING:
    from tools.mcp_warm_session import WarmMapireSession

_GLB_BATCH_PATH_KEYS: tuple[str, ...] = ("glb_path", "mprefab_path", "bundle_path", "path")


def resolve_glb_or_mprefab_path(session: WarmMapireSession, raw: str) -> Path:
    """Resolve an absolute or repo-relative ``.glb`` / ``.mprefab`` path."""

    p = Path(raw).expanduser()
    if p.is_absolute() and p.exists():
        return p.resolve()
    cand = (session._repo_root / p).resolve()
    if cand.exists():
        return cand
    return session._resolve_mprefab(raw)


def compile_glb_for_headless_batch(
    session: WarmMapireSession,
    raw_path: str,
    *,
    compile_runner: Any = None,
) -> Any:
    """Compile a ``.glb`` path into an :class:`MprefabDefinition` for headless scene batches."""

    resolved = resolve_glb_or_mprefab_path(session, raw_path)
    sess = session._coordinator.session
    outcome = session._mprefab_service.compile_glb_to_mprefab(
        resolved,
        game_dir=sess.game_dir,
        imported_defs=sess.project_controller.state.mprefab_definitions,
        compile_runner=compile_runner,
    )
    if not outcome.ok or outcome.item is None:
        err = ValueError(outcome.error or f"Failed to compile .glb: {resolved}")
        setattr(err, "code", outcome.error_code or "GLB_IMPORT_ERROR")
        raise err
    return outcome.item.definition


def headless_import_glb(
    session: WarmMapireSession,
    args: Mapping[str, Any],
    *,
    compile_runner: Any = None,
) -> dict[str, Any]:
    """Execute ``mapire_import_glb`` against a headless :class:`WarmMapireSession`."""

    raw_glb = str(args.get("glb_path") or args.get("path") or "").strip()
    if not raw_glb:
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": "MISSING_GLB_PATH",
            "error": "glb_path is required.",
        }
    try:
        glb_path = resolve_glb_or_mprefab_path(session, raw_glb)
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": "GLB_FILE_NOT_FOUND",
            "error": str(exc),
        }

    scale_preset = args.get("scale_preset", DEFAULT_GLB_SCALE_PRESET)
    collision_mode = str(args.get("collision_mode") or "auto")
    asset_id = args.get("asset_id")

    if bool(args.get("audit_only", False)):
        try:
            rep = session._mprefab_service.inspect_glb(
                glb_path,
                asset_id=str(asset_id) if asset_id else None,
                scale_preset=scale_preset,
                collision_mode=collision_mode,
            )
        except Exception as exc:
            return {
                "ok": False,
                "execution_mode": "headless_warm",
                "audit_only": True,
                "error_code": str(getattr(exc, "code", "GLB_PARSE_ERROR")),
                "error": str(exc),
            }
        return {
            "ok": rep.collision_ok,
            "execution_mode": "headless_warm",
            "audit_only": True,
            "inspection": rep.to_dict(),
            **(
                {
                    "error_code": rep.collision_error_code,
                    "error": rep.collision_error_message,
                    "issues": list(rep.collision_issues),
                }
                if not rep.collision_ok
                else {}
            ),
        }

    sess = session._coordinator.session
    ctrl = sess.project_controller
    outcome = session._mprefab_service.compile_glb_to_mprefab(
        glb_path,
        asset_id=str(asset_id) if asset_id else None,
        output_path=args.get("output_path"),
        cache_root=args.get("cache_root"),
        scale_preset=scale_preset,
        collision_mode=collision_mode,
        kind=str(args.get("kind") or "auto"),
        surfaceprop=str(args.get("surfaceprop") or "concrete"),
        max_texture_px=int(args.get("max_texture_px", 1024)),
        force_rebuild=bool(args.get("force_rebuild", False)),
        game_dir=sess.game_dir,
        studiomdl_executable=args.get("studiomdl_executable"),
        imported_defs=ctrl.state.mprefab_definitions,
        compile_runner=compile_runner,
    )
    if not outcome.ok or outcome.item is None or outcome.bundle_path is None:
        return {
            "ok": False,
            "execution_mode": "headless_warm",
            "error_code": outcome.error_code or "GLB_IMPORT_ERROR",
            "error": outcome.error or "Failed to import .glb",
            "issues": list(outcome.issues),
        }

    defn = outcome.item.definition
    already = any(d.asset_id == defn.asset_id for d in ctrl.state.mprefab_definitions)
    if already and hasattr(ctrl, "refresh_mprefab_definition"):
        ctrl.refresh_mprefab_definition(defn)
    else:
        ctrl.register_mprefab_definition(defn)
    invalidate_mprefab_scale_status(outcome.bundle_path)
    session._renderer.stage_mprefab_model(
        outcome.bundle_path,
        defn.model_path,
        skin=0,
        mprefab_service=session._mprefab_service,
        force=True,
    )
    session._renderer.mark_dirty("mprefab")

    out: dict[str, Any] = {
        "ok": True,
        "execution_mode": "headless_warm",
        "action": "hot_reloaded" if already else "imported",
        "asset_id": defn.asset_id,
        "bundle_path": str(outcome.bundle_path),
        "model_path": defn.model_path,
        "source_format": defn.effective_source_format,
        "source_glb_path": defn.source_glb_path or str(glb_path),
        "source_glb_sha256": defn.source_glb_sha256,
        "collision_mode": defn.collision_mode,
        "collision_solid_count": int(defn.collision_solid_count),
        "collision_audit": outcome.collision_summary,
        "warnings": list(outcome.warnings),
        "size_hu": [round(float(v), 2) for v in defn.size_hu],
        "materials": list(defn.materials),
        "cache_hit": bool(outcome.cache_hit),
        "compile_seconds": round(float(outcome.compile_seconds), 4),
        "invalidated_scale_entries": int(outcome.invalidated_scale_entries),
    }

    should_place = bool(args.get("place", False)) or (
        args.get("place") is None and args.get("x") is not None and args.get("y") is not None
    )
    if should_place:
        placement = session.place_or_hot_reload_mprefab(
            mprefab_path=str(outcome.bundle_path),
            x=float(args.get("x", 0.0)),
            y=float(args.get("y", 0.0)),
            yaw=float(args.get("yaw", 0.0)),
            z_offset_hu=float(args.get("z_offset_hu", 0.0)),
            scale=float(args.get("scale", 1.0)),
            skin=int(args.get("skin", 0)),
            carve_pocket=bool(args.get("carve_pocket", True)),
            mirror=bool(args.get("mirror", True)),
            instance_id=args.get("instance_id"),
        )
        placement.setdefault("execution_mode", "headless_warm")
        out["placement"] = placement
    return out


def _resolve_live_glb_path(raw: str, *, repo_root: Path | None = None) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    if repo_root is not None:
        cand = (repo_root / p).resolve()
        if cand.exists():
            return cand
    return p.resolve()


def _compile_single_glb_off_gui(
    mprefab_service: MprefabLibraryService,
    glb_path: Path,
    params: Mapping[str, Any],
    *,
    game_dir: Path | None,
    compile_runner: Any = None,
) -> tuple[Any | None, dict[str, Any] | None]:
    if not glb_path.is_file():
        return None, {
            "ok": False,
            "execution_mode": "live_gui",
            "compiled_off_gui": True,
            "error_code": "GLB_FILE_NOT_FOUND",
            "error": f".glb file not found: {glb_path}",
        }
    outcome = mprefab_service.compile_glb_to_mprefab(
        glb_path,
        asset_id=str(params["asset_id"]) if params.get("asset_id") else None,
        output_path=params.get("output_path"),
        cache_root=params.get("cache_root"),
        scale_preset=params.get("scale_preset", DEFAULT_GLB_SCALE_PRESET),
        collision_mode=str(params.get("collision_mode") or "auto"),
        kind=str(params.get("kind") or "auto"),
        surfaceprop=str(params.get("surfaceprop") or "concrete"),
        max_texture_px=int(params.get("max_texture_px", 1024)),
        force_rebuild=bool(params.get("force_rebuild", False)),
        game_dir=game_dir,
        studiomdl_executable=params.get("studiomdl_executable"),
        imported_defs=(),
        compile_runner=compile_runner,
    )
    if not outcome.ok or outcome.item is None or outcome.bundle_path is None:
        return None, {
            "ok": False,
            "execution_mode": "live_gui",
            "compiled_off_gui": True,
            "error_code": outcome.error_code or "GLB_IMPORT_ERROR",
            "error": outcome.error or "Failed to import .glb",
            "issues": list(outcome.issues),
        }
    return outcome, None


def precompile_live_glb_args_off_gui(
    name: str,
    live_args: dict[str, Any],
    *,
    mprefab_service: MprefabLibraryService,
    game_dir: str | Path | None = None,
    repo_root: Path | None = None,
    compile_runner: Any = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compile ``.glb`` inputs off-GUI in the MCP worker so Live Studio never runs StudioMDL on the GUI thread.

    Returns ``(updated_live_args, early_response)``. When ``early_response`` is not ``None``,
    the router returns it immediately without sending a blocking compile request to Studio.
    """
    gd_path = Path(str(game_dir)).expanduser().resolve() if game_dir else None

    if name == "mapire_import_glb":
        raw_glb = str(live_args.get("glb_path") or live_args.get("path") or "").strip()
        if not raw_glb:
            return live_args, {
                "ok": False,
                "execution_mode": "live_gui",
                "compiled_off_gui": True,
                "error_code": "MISSING_GLB_PATH",
                "error": "glb_path is required.",
            }
        glb_path = _resolve_live_glb_path(raw_glb, repo_root=repo_root)
        if bool(live_args.get("audit_only", False)):
            if not glb_path.is_file():
                return live_args, {
                    "ok": False,
                    "execution_mode": "live_gui",
                    "audit_only": True,
                    "audited_off_gui": True,
                    "error_code": "GLB_FILE_NOT_FOUND",
                    "error": f".glb file not found: {glb_path}",
                }
            try:
                rep = mprefab_service.inspect_glb(
                    glb_path,
                    asset_id=str(live_args["asset_id"]) if live_args.get("asset_id") else None,
                    scale_preset=live_args.get("scale_preset", DEFAULT_GLB_SCALE_PRESET),
                    collision_mode=str(live_args.get("collision_mode") or "auto"),
                )
            except Exception as exc:
                return live_args, {
                    "ok": False,
                    "execution_mode": "live_gui",
                    "audit_only": True,
                    "audited_off_gui": True,
                    "error_code": str(getattr(exc, "code", "GLB_PARSE_ERROR")),
                    "error": str(exc),
                }
            return live_args, {
                "ok": rep.collision_ok,
                "execution_mode": "live_gui",
                "audit_only": True,
                "audited_off_gui": True,
                "inspection": rep.to_dict(),
                **(
                    {
                        "error_code": rep.collision_error_code,
                        "error": rep.collision_error_message,
                        "issues": list(rep.collision_issues),
                    }
                    if not rep.collision_ok
                    else {}
                ),
            }

        outcome, err = _compile_single_glb_off_gui(
            mprefab_service, glb_path, live_args, game_dir=gd_path, compile_runner=compile_runner
        )
        if err is not None or outcome is None:
            return live_args, err
        updated = dict(live_args)
        updated["_precompiled_bundle_path"] = str(outcome.bundle_path)
        updated["_precompiled_meta"] = {
            "source_glb_path": str(glb_path),
            "collision_audit": outcome.collision_summary,
            "warnings": list(outcome.warnings),
            "cache_hit": bool(outcome.cache_hit),
            "compile_seconds": round(float(outcome.compile_seconds), 4),
            "invalidated_scale_entries": int(outcome.invalidated_scale_entries),
        }
        return updated, None

    if name == "mapire_place_or_hot_reload_mprefab":
        raw_mp = str(live_args.get("mprefab_path") or "").strip()
        if not raw_mp.lower().endswith(".glb"):
            return live_args, None
        glb_path = _resolve_live_glb_path(raw_mp, repo_root=repo_root)
        outcome, err = _compile_single_glb_off_gui(
            mprefab_service, glb_path, live_args, game_dir=gd_path, compile_runner=compile_runner
        )
        if err is not None or outcome is None:
            return live_args, err
        updated = dict(live_args)
        updated["mprefab_path"] = str(outcome.bundle_path)
        updated["_compiled_off_gui"] = True
        return updated, None

    if name == "mapire_apply_scene_batch" and isinstance(live_args.get("operations"), (list, tuple)):
        raw_ops = live_args["operations"]
        compiled_cache: dict[str, str] = {}
        new_ops: list[Any] = []
        any_glb = False
        is_dry_run = bool(live_args.get("dry_run", False))
        for idx, raw_op in enumerate(raw_ops):
            if not isinstance(raw_op, Mapping):
                new_ops.append(raw_op)
                continue
            op_copy = dict(raw_op)
            containers: list[dict[str, Any]] = [op_copy]
            if isinstance(op_copy.get("params"), Mapping):
                op_copy["params"] = dict(op_copy["params"])
                containers.append(op_copy["params"])
            for box in containers:
                for key in _GLB_BATCH_PATH_KEYS:
                    val = box.get(key)
                    if isinstance(val, str) and val.strip().lower().endswith(".glb"):
                        any_glb = True
                        glb_path = _resolve_live_glb_path(val.strip(), repo_root=repo_root)
                        ckey = str(glb_path)
                        if ckey not in compiled_cache:
                            outcome, err = _compile_single_glb_off_gui(
                                mprefab_service, glb_path, box, game_dir=gd_path, compile_runner=compile_runner
                            )
                            if err is not None or outcome is None:
                                batch_err: dict[str, Any] = {
                                    "ok": False,
                                    "execution_mode": "live_gui",
                                    "compiled_off_gui": True,
                                    "step_index": idx,
                                    "op": str(op_copy.get("op") or op_copy.get("type") or "batch"),
                                    "error_code": (err or {}).get("error_code", "GLB_IMPORT_ERROR"),
                                    "error": (err or {}).get("error", f"Failed to compile .glb: {glb_path}"),
                                    "issues": list((err or {}).get("issues") or ()),
                                }
                                if is_dry_run:
                                    batch_err.update(
                                        {
                                            "dry_run": True,
                                            "dry_run_rolled_back": True,
                                            "rolled_back": True,
                                            "undo_steps_added": 0,
                                            "validation_errors": [dict(batch_err)],
                                        }
                                    )
                                return live_args, batch_err
                            compiled_cache[ckey] = str(outcome.bundle_path)
                        box[key] = compiled_cache[ckey]
            new_ops.append(op_copy)
        if any_glb:
            updated = dict(live_args)
            updated["operations"] = new_ops
            updated["_compiled_off_gui"] = True
            return updated, None
    return live_args, None


__all__ = [
    "compile_glb_for_headless_batch",
    "headless_import_glb",
    "precompile_live_glb_args_off_gui",
    "resolve_glb_or_mprefab_path",
]
