"""Pure-core ACID batch builders for VIS-Helper volumes (Blank VMF Stage 1C).

Exposes ``place_vis_helper`` (alias ``add_vis_helper``) and ``delete_vis_helper`` on
``VmfOverlayDocument.vis_helper_volumes`` (``vis_blocker``, ``hint_plane``, and
``func_viscluster``) with Source safe-coordinate checks and optional mirror symmetry.

Pure Python — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping

from .scene.overlay import VmfOverlayDocument
from .scene.vmf_symmetry import mirror_xy_points
from .scene.vmf_vis_helpers import VmfVisHelperVolume

VIS_HELPER_BATCH_OPS: frozenset[str] = frozenset(
    (
        "place_vis_helper",
        "add_vis_helper",
        "delete_vis_helper",
    )
)


def _next_vis_helper_id(existing: tuple[VmfVisHelperVolume, ...], kind: str) -> str:
    prefix = f"vis_{kind}_"
    used = {v.volume_id for v in existing}
    idx = 1
    while f"{prefix}{idx:04d}" in used:
        idx += 1
    return f"{prefix}{idx:04d}"


def _upsert_vis_helper(
    existing: tuple[VmfVisHelperVolume, ...],
    vol: VmfVisHelperVolume,
) -> tuple[VmfVisHelperVolume, ...]:
    kept = [v for v in existing if v.volume_id != vol.volume_id]
    kept.append(vol)
    kept.sort(key=lambda v: v.volume_id)
    return tuple(kept)


def apply_vis_helper_vmf_step(
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    mirror_axis: Any | None = None,
    step_ids: dict[str, str] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
    check_safe_coord: Callable[[int, str, float, float, float], None],
    resolve_ref_token: Callable[[str, Mapping[str, str]], str],
    vec3_fn: Callable[..., tuple[float, float, float]],
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Apply ``place_vis_helper`` / ``delete_vis_helper`` onto *doc*."""
    if op in ("place_vis_helper", "add_vis_helper"):
        kind = str(step.get("kind") or "").strip().lower()
        if kind not in ("vis_blocker", "hint_plane", "func_viscluster"):
            raise fail_fn(
                idx,
                op,
                "INVALID_VIS_HELPER_KIND",
                f"place_vis_helper requires kind in ('vis_blocker', 'hint_plane', 'func_viscluster'), got {kind!r}.",
            )
        bmin = vec3_fn(step.get("bounds_min"), idx, op, "bounds_min")
        bmax = vec3_fn(step.get("bounds_max"), idx, op, "bounds_max")
        check_safe_coord(idx, op, *bmin)
        check_safe_coord(idx, op, *bmax)
        vid = str(step.get("volume_id") or step.get("id") or "").strip() or _next_vis_helper_id(doc.vis_helper_volumes, kind)
        label = str(step.get("label") or "").strip()
        clearance = float(step.get("clearance_hu", 0.0))
        try:
            vol = VmfVisHelperVolume(
                volume_id=vid,
                kind=kind,  # type: ignore[arg-type]
                bounds_min=bmin,
                bounds_max=bmax,
                label=label,
                clearance_hu=clearance,
            )
        except ValueError as exc:
            raise fail_fn(idx, op, "INVALID_VIS_HELPER", str(exc)) from exc

        vols = _upsert_vis_helper(doc.vis_helper_volumes, vol)
        created = [vol.volume_id]
        if bool(step.get("mirror", False)) and mirror_axis is not None and getattr(mirror_axis, "enabled", False):
            corners = (
                (vol.bounds_min[0], vol.bounds_min[1]),
                (vol.bounds_max[0], vol.bounds_min[1]),
                (vol.bounds_max[0], vol.bounds_max[1]),
                (vol.bounds_min[0], vol.bounds_max[1]),
            )
            m_pts = mirror_xy_points(corners, mirror_axis)
            m_bmin = (min(p[0] for p in m_pts), min(p[1] for p in m_pts), vol.bounds_min[2])
            m_bmax = (max(p[0] for p in m_pts), max(p[1] for p in m_pts), vol.bounds_max[2])
            m_vid = f"{vol.volume_id}_mirror"
            m_vol = VmfVisHelperVolume(
                volume_id=m_vid,
                kind=vol.kind,
                bounds_min=m_bmin,
                bounds_max=m_bmax,
                label=(f"{vol.label} (Mirror)" if vol.label else ""),
                clearance_hu=vol.clearance_hu,
            )
            vols = _upsert_vis_helper(vols, m_vol)
            created.append(m_vol.volume_id)

        if step_ids is not None:
            step_ids[f"$step_{idx}"] = vol.volume_id
        return replace(doc, vis_helper_volumes=vols), {
            "step_index": idx,
            "op": op,
            "volume_id": vol.volume_id,
            "kind": vol.kind,
            "created_ids": created,
            "bounds_min": list(vol.bounds_min),
            "bounds_max": list(vol.bounds_max),
        }

    if op == "delete_vis_helper":
        raw_ids = step.get("volume_ids")
        if isinstance(raw_ids, (list, tuple)):
            drop_ids = [resolve_ref_token(str(x), step_ids or {}) for x in raw_ids if str(x).strip()]
        else:
            one = resolve_ref_token(str(step.get("volume_id") or step.get("item_id") or step.get("id") or ""), step_ids or {})
            drop_ids = [one] if one else []
        if not drop_ids:
            raise fail_fn(idx, op, "MISSING_ID", "delete_vis_helper requires 'volume_id' or 'volume_ids'.")
        existing_ids = {v.volume_id for v in doc.vis_helper_volumes}
        missing = [vid for vid in drop_ids if vid not in existing_ids]
        if missing:
            raise fail_fn(idx, op, "NOT_FOUND", f"VIS helper volume(s) not found: {missing}")
        drop_set = set(drop_ids)
        kept = tuple(v for v in doc.vis_helper_volumes if v.volume_id not in drop_set)
        return replace(doc, vis_helper_volumes=kept), {
            "step_index": idx,
            "op": op,
            "deleted_ids": drop_ids,
        }

    raise fail_fn(idx, op, "UNKNOWN_OP", f"Unsupported VIS helper op {op!r}.")


__all__ = [
    "VIS_HELPER_BATCH_OPS",
    "apply_vis_helper_vmf_step",
]
