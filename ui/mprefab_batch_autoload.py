"""Live 3D viewport ``.mprefab`` autoloader for committed scene batches (Mapire 3.2 Etappe 7A).

Ensures that any unregistered ``.mprefab`` bundle placed via ``mapire_apply_scene_batch``
is immediately registered on ``ProjectController`` AND has its StudioMDL mesh + VTF/VMT
textures decoded and staged into ``GLViewport3D`` under ``MPREFAB_GL_SCOPE`` so the 3D
viewport renders real 3D geometry immediately instead of beige OBB fallback boxes.

Zero direct ``source.*`` or ``tools.*`` imports (routes strictly through
``window._mprefab_service`` and ``window._mprefab_prefetcher``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from core.mprefab import MprefabDefinition, VmfMprefabInstance
from .mprefab_service import MPREFAB_GL_SCOPE


def _norm_mdl(path: str) -> str:
    return str(path or "").strip().replace("\\", "/").lstrip("/").lower()


def _register_definitions(controller: Any, defs: Iterable[MprefabDefinition]) -> int:
    if controller is None:
        return 0
    existing = {d.asset_id: d for d in getattr(controller.state, "mprefab_definitions", ())}
    added = 0
    for defn in defs:
        cur = existing.get(defn.asset_id)
        if cur is None or cur.bundle_path != defn.bundle_path or cur.model_path != defn.model_path:
            controller.register_mprefab_definition(defn)
            existing[defn.asset_id] = defn
            added += 1
    return added


def autoload_batch_mprefabs_for_window(
    window: Any,
    *,
    loaded_defs: Iterable[MprefabDefinition] = (),
    vmf_instances: Sequence[VmfMprefabInstance] = (),
    procedural_instances: Sequence[Any] = (),
    max_texture_px: int = 512,
) -> dict[str, int]:
    """Register newly loaded ``.mprefab`` definitions and immediately stage their GL meshes.

    In VMF-overlay mode the dormant procedural ``ProjectController`` is intentionally NOT
    mutated so ``confirm_discard_if_dirty`` never flags false unsaved procedural changes.
    """
    defs_list = list(loaded_defs)
    is_vmf_mode = bool(getattr(getattr(window, "session", None), "is_vmf_overlay_mode", False))
    registered = (
        0
        if is_vmf_mode
        else _register_definitions(getattr(window, "project_controller", None), defs_list)
    )
    service = getattr(window, "_mprefab_service", None)
    prefetcher = getattr(window, "_mprefab_prefetcher", None)
    vp = getattr(window, "viewport_3d", None)
    canvas = getattr(vp, "canvas", None) if vp is not None else None
    if service is None or canvas is None:
        return {"registered_definitions": registered, "staged_models": 0}

    ctrl = getattr(window, "project_controller", None)
    all_defs = {d.asset_id: d for d in getattr(getattr(ctrl, "state", None), "mprefab_definitions", ())}
    for d in defs_list:
        all_defs[d.asset_id] = d

    targets: list[tuple[str, str, int]] = []
    seen: set[tuple[str, int]] = set()

    def _collect(bundle_path: str, model_path: str, skin: int) -> None:
        norm = _norm_mdl(model_path)
        skin_i = max(0, int(skin))
        if not bundle_path or not norm or (norm, skin_i) in seen:
            return
        seen.add((norm, skin_i))
        targets.append((bundle_path, norm, skin_i))

    for inst in vmf_instances:
        bpath = str(getattr(inst, "bundle_path", "") or "")
        if not bpath and inst.asset_id in all_defs:
            bpath = str(all_defs[inst.asset_id].bundle_path or "")
        _collect(bpath, inst.model_path, getattr(inst, "skin", 0))
    for inst in procedural_instances:
        defn = all_defs.get(getattr(inst, "asset_id", ""))
        if defn is not None:
            _collect(str(defn.bundle_path or ""), defn.model_path, getattr(inst, "skin", 0))
    for d in defs_list:
        _collect(str(d.bundle_path or ""), d.model_path, 0)

    staged = 0
    for bpath, norm_mdl, skin_i in targets:
        if canvas.has_cached_prop_model(norm_mdl, skin_i, scope=MPREFAB_GL_SCOPE):
            continue
        bp = Path(bpath).expanduser()
        if not bp.exists():
            continue
        parsed = None
        if prefetcher is not None:
            known, cached = prefetcher.cached_entry(bp, norm_mdl, skin_i)
            if known and cached is not None:
                parsed = cached
        if parsed is None:
            parsed = service.load_parsed_model(bp, model_path=norm_mdl, skin=skin_i, max_texture_px=max_texture_px)
            if parsed is not None and prefetcher is not None and hasattr(prefetcher, "_cache"):
                prefetcher._cache[prefetcher._cache_key(bp, norm_mdl, skin_i)] = parsed
        if parsed is not None:
            canvas.stage_parsed_prop_model(norm_mdl, parsed, skin=skin_i, scope=MPREFAB_GL_SCOPE, force_replace=False)
            staged += 1

    if staged > 0 and hasattr(canvas, "refresh_mprefab_render"):
        canvas.refresh_mprefab_render()
    return {"registered_definitions": registered, "staged_models": staged}


__all__ = ["autoload_batch_mprefabs_for_window"]
