"""Atomic 1-Undo VMF overlay batch operations and single-KV reset helpers (VMF 1a/1c).

Pure Python only — strictly free of Qt, OpenGL, ``srctools``, ``source/``, ``ui/``,
and ``tools/``. Every batch operation mutates a single immutable
:class:`core.scene.overlay.VmfOverlayDocument` snapshot and commits it via
``backend.apply_overlay(..., record_history=True)`` so Ctrl+Z / Ctrl+Y reverts or
reapplies the entire batch atomically in one history step.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
import random
from typing import Mapping, Sequence

from ..stock_prop_scaling import (
    StockPropScaleError,
    is_identity_prop_scale,
    validate_scalable_stock_prop,
    validate_stock_prop_scale,
)
from .interfaces import SceneObject
from .overlay import AddedEntity, VmfOverlayDocument
from .vmf_prefabs import commander_ground_clearance_hu
from .vmf_backend import VmfOverlaySceneBackend

_STRUCTURAL_DUPLICATE_KEYS = frozenset(("classname", "origin", "angles", "id", "hammerid", "model"))


@dataclass(frozen=True)
class VmfBatchResult:
    """Immutable outcome of a single atomic VMF overlay batch operation."""

    changed_count: int
    affected_ids: tuple[str, ...]
    skipped_count: int = 0
    description: str = ""

    @property
    def changed(self) -> bool:
        return self.changed_count > 0


def _dedupe_editable_objects(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
) -> tuple[list[SceneObject], int]:
    """Resolve unique editable active objects in deterministic input order."""

    seen: set[str] = set()
    editable: list[SceneObject] = []
    skipped = 0
    for raw_id in object_ids:
        oid = str(raw_id)
        if not oid or oid in seen:
            continue
        seen.add(oid)
        obj = backend.objects.get(oid)
        if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
            skipped += 1
            continue
        editable.append(obj)
    return editable, skipped


def _apply_kv_to_doc(
    doc: VmfOverlayDocument,
    obj: SceneObject,
    values: Mapping[str, str],
) -> VmfOverlayDocument:
    if not values:
        return doc
    clean = {str(k): str(v) for k, v in values.items() if str(k).strip()}
    if not clean:
        return doc
    if obj.hammer_id is not None:
        return doc.with_entity_set_kv(obj.hammer_id, clean)
    existing = next((e for e in doc.added_entities if e.entity_id == obj.object_id), None)
    if existing is None:
        return doc
    merged = existing.keyvalues_dict()
    new_model = existing.model
    for k, v in clean.items():
        if k.lower() == "model":
            new_model = v
        else:
            # Replace any case-insensitive prior entry cleanly
            for old_k in list(merged.keys()):
                if old_k.lower() == k.lower() and old_k != k:
                    del merged[old_k]
            merged[k] = v
    return doc.with_added_entity(
        replace(existing, model=new_model, keyvalues=tuple(sorted(merged.items())))
    )


def _apply_transform_to_doc(
    doc: VmfOverlayDocument,
    obj: SceneObject,
    *,
    origin: tuple[float, float, float] | None = None,
    angles: tuple[float, float, float] | None = None,
) -> VmfOverlayDocument:
    new_origin = origin if origin is not None else obj.origin
    new_angles = angles if angles is not None else obj.angles
    if obj.hammer_id is not None:
        return doc.with_entity_move(obj.hammer_id, origin=new_origin, angles=new_angles)
    existing = next((e for e in doc.added_entities if e.entity_id == obj.object_id), None)
    if existing is None:
        return doc
    return doc.with_added_entity(replace(existing, origin=new_origin, angles=new_angles))


def reset_object_kv(
    backend: VmfOverlaySceneBackend,
    object_id: str,
    key: str,
    *,
    record_history: bool = True,
) -> SceneObject | None:
    """Reset one single keyvalue back to base VMF (or remove it from an added entity) in 1 Undo step."""

    obj = backend.objects.get(object_id)
    clean_key = str(key).strip()
    if obj is None or obj.locked or obj.origin_layer == "procedural_zone" or not clean_key:
        return None

    doc = backend.overlay
    if obj.hammer_id is not None:
        nxt = doc.without_entity_kv(obj.hammer_id, (clean_key,))
        if nxt == doc:
            return None
    else:
        existing = next((e for e in doc.added_entities if e.entity_id == object_id), None)
        if existing is None:
            return None
        kl = clean_key.lower()
        if kl == "model":
            if not existing.model:
                return None
            nxt = doc.with_added_entity(replace(existing, model=""))
        else:
            kept_kvs = tuple((k, v) for k, v in existing.keyvalues if str(k).lower() != kl)
            if len(kept_kvs) == len(existing.keyvalues):
                return None
            nxt = doc.with_added_entity(replace(existing, keyvalues=kept_kvs))

    backend.apply_overlay(nxt, record_history=record_history)
    return backend.objects.get(object_id)


def duplicate_objects(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    *,
    offset_xy: tuple[float, float] = (64.0, 64.0),
    ground_snap: bool = True,
    record_history: bool = True,
) -> VmfBatchResult:
    """Atomically duplicate selected base/added entities into new overlay entities (1 Undo step)."""

    targets, skipped = _dedupe_editable_objects(backend, object_ids)
    if not targets:
        return VmfBatchResult(0, (), skipped, "No editable entities selected to duplicate.")

    doc = backend.overlay
    created_ids: list[str] = []
    dx, dy = float(offset_xy[0]), float(offset_xy[1])

    for obj in targets:
        nx = float(obj.origin[0]) + dx
        ny = float(obj.origin[1]) + dy
        nz = float(obj.origin[2])
        if ground_snap:
            src_hit = backend.surface.sample_ground(obj.origin[0], obj.origin[1], ref_z=obj.origin[2])
            z_off = 0.0
            if src_hit is not None:
                delta = float(obj.origin[2]) - float(src_hit.z)
                if -128.0 <= delta <= 128.0:
                    z_off = delta
            dst_hit = backend.surface.sample_ground(nx, ny, ref_z=nz)
            if dst_hit is not None:
                nz = float(dst_hit.z) + z_off

        clean_kvs: list[tuple[str, str]] = []
        for k, v in obj.kv:
            ks = str(k)
            kl = ks.lower()
            if kl.startswith("_mapire_") or kl in _STRUCTURAL_DUPLICATE_KEYS:
                continue
            clean_kvs.append((ks, str(v)))
        clean_kvs.sort(key=lambda pair: pair[0].lower())

        new_id = doc.next_added_entity_id()
        ent = AddedEntity(
            entity_id=new_id,
            classname=obj.classname,
            origin=(nx, ny, nz),
            angles=(float(obj.angles[0]), float(obj.angles[1]), float(obj.angles[2])),
            model=str(obj.model or ""),
            keyvalues=tuple(clean_kvs),
            kind=obj.kind,
            scale=float(getattr(obj, "scale", 1.0)),
        )
        doc = doc.with_added_entity(ent)
        created_ids.append(new_id)

    backend.apply_overlay(doc, record_history=record_history)
    n = len(created_ids)
    return VmfBatchResult(
        changed_count=n,
        affected_ids=tuple(created_ids),
        skipped_count=skipped,
        description=f"Duplicated {n} VMF entit{'y' if n == 1 else 'ies'} (Ctrl+Z undoes)",
    )


def delete_objects(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    *,
    record_history: bool = True,
) -> VmfBatchResult:
    """Atomically delete selected base/added entities in 1 Undo step."""

    targets, skipped = _dedupe_editable_objects(backend, object_ids)
    if not targets:
        return VmfBatchResult(0, (), skipped, "No editable entities selected to delete.")

    doc = backend.overlay
    deleted_ids: list[str] = []
    for obj in targets:
        if obj.hammer_id is not None:
            doc = doc.with_entity_delete(obj.hammer_id)
        else:
            doc = doc.without_added_entity(obj.object_id)
        deleted_ids.append(obj.object_id)

    if doc == backend.overlay:
        return VmfBatchResult(0, (), skipped, "Nothing changed.")

    backend.apply_overlay(doc, record_history=record_history)
    n = len(deleted_ids)
    return VmfBatchResult(
        changed_count=n,
        affected_ids=tuple(deleted_ids),
        skipped_count=skipped,
        description=f"Deleted {n} VMF entit{'y' if n == 1 else 'ies'} in overlay (Ctrl+Z undoes)",
    )


def set_kv_batch(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    values: Mapping[str, str],
    *,
    record_history: bool = True,
) -> VmfBatchResult:
    """Atomically apply one or more keyvalues across all selected editable entities (1 Undo step)."""

    clean = {str(k).strip(): str(v) for k, v in values.items() if str(k).strip()}
    if not clean:
        return VmfBatchResult(0, (), 0, "No keyvalues specified.")

    targets, skipped = _dedupe_editable_objects(backend, object_ids)
    if not targets:
        return VmfBatchResult(0, (), skipped, "No editable entities selected.")

    doc = backend.overlay
    affected: list[str] = []
    for obj in targets:
        nxt = _apply_kv_to_doc(doc, obj, clean)
        if nxt != doc:
            doc = nxt
            affected.append(obj.object_id)

    if not affected:
        return VmfBatchResult(0, (), skipped, "Selected entities already have these values.")

    backend.apply_overlay(doc, record_history=record_history)
    keys_txt = ", ".join(sorted(clean.keys()))
    n = len(affected)
    return VmfBatchResult(
        changed_count=n,
        affected_ids=tuple(affected),
        skipped_count=skipped,
        description=f"Updated {keys_txt} on {n} entit{'y' if n == 1 else 'ies'} (Ctrl+Z undoes)",
    )


def swap_model_batch(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    new_model: str,
    *,
    skin: int | None = None,
    apply_foliage_flags: bool = False,
    record_history: bool = True,
) -> VmfBatchResult:
    """Atomically swap the StudioMDL ``model`` (and optional skin/foliage flags) on selected entities."""

    norm = str(new_model).strip().replace("\\", "/")
    if not norm:
        return VmfBatchResult(0, (), 0, "Model path must not be empty.")
    patch: dict[str, str] = {"model": norm}
    if skin is not None:
        patch["skin"] = str(int(skin))
    if apply_foliage_flags:
        patch["disableselfshadowing"] = "1"
        patch["ignorenormals"] = "1"
    res = set_kv_batch(backend, object_ids, patch, record_history=record_history)
    if not res.changed:
        return res
    n = res.changed_count
    return replace(
        res,
        description=f"Swapped model to '{norm}' on {n} entit{'y' if n == 1 else 'ies'} (Ctrl+Z undoes)",
    )


def randomize_yaw_batch(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    *,
    seed: int | None = None,
    step_deg: float = 0.0,
    record_history: bool = True,
) -> VmfBatchResult:
    """Deterministically randomize Yaw (preserving Pitch/Roll) across selected entities in 1 Undo step."""

    targets, skipped = _dedupe_editable_objects(backend, object_ids)
    if not targets:
        return VmfBatchResult(0, (), skipped, "No editable entities selected.")

    if seed is None:
        sig = f"{backend.objects.overlay_revision}|" + ",".join(sorted(o.object_id for o in targets))
        eff_seed = int.from_bytes(hashlib.blake2b(sig.encode("utf-8"), digest_size=8).digest(), "little")
    else:
        eff_seed = int(seed)

    rng = random.Random(eff_seed)
    step = float(step_deg) if step_deg and float(step_deg) > 0.0 else 0.0

    doc = backend.overlay
    affected: list[str] = []
    for obj in sorted(targets, key=lambda o: o.object_id):
        yaw = rng.uniform(0.0, 360.0)
        if step > 0.0:
            yaw = (round(yaw / step) * step) % 360.0
        yaw = round(yaw, 1)
        new_angles = (float(obj.angles[0]), float(yaw), float(obj.angles[2]))
        doc = _apply_transform_to_doc(doc, obj, angles=new_angles)
        affected.append(obj.object_id)

    backend.apply_overlay(doc, record_history=record_history)
    n = len(affected)
    return VmfBatchResult(
        changed_count=n,
        affected_ids=tuple(affected),
        skipped_count=skipped,
        description=f"Randomized Yaw on {n} entit{'y' if n == 1 else 'ies'} (Ctrl+Z undoes)",
    )


def snap_to_ground_batch(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    *,
    z_offset_hu: float = 0.0,
    preserve_offset: bool = False,
    record_history: bool = True,
) -> VmfBatchResult:
    """Atomically snap all selected entities vertically onto the 3D VMF surface (1 Undo step)."""

    targets, skipped = _dedupe_editable_objects(backend, object_ids)
    if not targets:
        return VmfBatchResult(0, (), skipped, "No editable entities selected.")

    doc = backend.overlay
    affected: list[str] = []
    no_surface = 0
    for obj in targets:
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        hit = backend.surface.sample_ground(ox, oy, ref_z=oz)
        if hit is None:
            no_surface += 1
            continue
        min_clearance = commander_ground_clearance_hu(obj.classname)
        eff_offset = float(z_offset_hu)
        if preserve_offset and obj.hammer_id is not None:
            base_obj = backend.base_object_by_hammer_id(obj.hammer_id)
            if base_obj is not None:
                base_hit = backend.surface.sample_ground(
                    base_obj.origin[0], base_obj.origin[1], ref_z=base_obj.origin[2]
                )
                if base_hit is not None:
                    delta = float(base_obj.origin[2]) - float(base_hit.z)
                    max_preserve = 192.0 if min_clearance > 0.0 else 128.0
                    if -128.0 <= delta <= max_preserve:
                        eff_offset += delta
        if min_clearance > 0.0 and eff_offset < min_clearance:
            eff_offset = min_clearance
        new_origin = (ox, oy, round(float(hit.z) + eff_offset, 2))
        doc = _apply_transform_to_doc(doc, obj, origin=new_origin)
        affected.append(obj.object_id)

    if not affected:
        return VmfBatchResult(0, (), skipped + no_surface, "No surface found beneath selected entities.")

    backend.apply_overlay(doc, record_history=record_history)
    n = len(affected)
    return VmfBatchResult(
        changed_count=n,
        affected_ids=tuple(affected),
        skipped_count=skipped + no_surface,
        description=f"Snapped {n} entit{'y' if n == 1 else 'ies'} to ground (Ctrl+Z undoes)",
    )


def source_angles_up_vector(angles: tuple[float, float, float]) -> tuple[float, float, float]:
    """Compute the Source Engine local ``+Z`` Up vector for Euler ``(pitch, yaw, roll)`` degrees."""

    p = math.radians(float(angles[0]))
    y = math.radians(float(angles[1]))
    r = math.radians(float(angles[2]))
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    sr, cr = math.sin(r), math.cos(r)
    return (
        cr * sp * cy + sr * sy,
        cr * sp * sy - sr * cy,
        cr * cp,
    )


def align_angles_to_normal(
    yaw_deg: float,
    normal: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Compute Source Engine ``(pitch, yaw, roll)`` tilting ``+Z`` to *normal* while keeping *yaw_deg*."""

    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nlen < 1e-6:
        return (0.0, float(yaw_deg), 0.0)
    ux, uy, uz = nx / nlen, ny / nlen, nz / nlen
    if uz < 0.0:
        ux, uy, uz = -ux, -uy, -uz

    yaw_rad = math.radians(float(yaw_deg))
    hx, hy, hz = math.cos(yaw_rad), math.sin(yaw_rad), 0.0

    # Project horizontal heading onto the tangent plane orthogonal to Up
    dot_hu = hx * ux + hy * uy + hz * uz
    fx, fy, fz = hx - dot_hu * ux, hy - dot_hu * uy, hz - dot_hu * uz
    flen = math.sqrt(fx * fx + fy * fy + fz * fz)
    if flen < 1e-6:
        # Degenerate vertical wall: pick orthogonal fallback
        fx, fy, fz = -uy, ux, 0.0
        flen = math.sqrt(fx * fx + fy * fy + fz * fz)
        if flen < 1e-6:
            return (0.0, float(yaw_deg), 0.0)
    fx, fy, fz = fx / flen, fy / flen, fz / flen

    # Left = Up x Forward (right-handed basis with Forward x Left = Up)
    lx = uy * fz - uz * fy
    ly = uz * fx - ux * fz
    lz = ux * fy - uy * fx

    horiz = math.hypot(fx, fy)
    pitch = math.degrees(math.atan2(-fz, horiz))
    out_yaw = math.degrees(math.atan2(fy, fx))
    roll = math.degrees(math.atan2(lz, uz)) if horiz > 1e-6 else 0.0

    return (round(pitch, 2), round(out_yaw % 360.0, 2), round(roll, 2))


def align_to_surface_normal_batch(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    *,
    snap_ground: bool = False,
    record_history: bool = True,
) -> VmfBatchResult:
    """Atomically align selected entities' Pitch/Yaw/Roll to the local 3D surface normal (1 Undo step)."""

    targets, skipped = _dedupe_editable_objects(backend, object_ids)
    if not targets:
        return VmfBatchResult(0, (), skipped, "No editable entities selected.")

    from .transform_gizmo import align_entity_to_surface_normal
    from .vmf_lights import format_source_light_pitch_kv, is_directional_light_classname

    doc = backend.overlay
    affected: list[str] = []
    no_surface = 0
    for obj in targets:
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        hit = backend.surface.sample_ground(ox, oy, ref_z=oz)
        if hit is None:
            no_surface += 1
            continue
        is_dir_light = is_directional_light_classname(obj.classname)
        new_angles = (
            align_entity_to_surface_normal(hit.normal, classname=obj.classname, current_yaw_deg=float(obj.angles[1]))
            if is_dir_light
            else align_angles_to_normal(float(obj.angles[1]), hit.normal)
        )
        new_origin = (ox, oy, round(float(hit.z), 2)) if snap_ground else None
        doc = _apply_transform_to_doc(doc, obj, origin=new_origin, angles=new_angles)
        if is_dir_light:
            doc = _apply_kv_to_doc(doc, obj, {"pitch": format_source_light_pitch_kv(new_angles)})
        affected.append(obj.object_id)

    if not affected:
        return VmfBatchResult(0, (), skipped + no_surface, "No surface normal found beneath selected entities.")

    backend.apply_overlay(doc, record_history=record_history)
    n = len(affected)
    return VmfBatchResult(
        changed_count=n,
        affected_ids=tuple(affected),
        skipped_count=skipped + no_surface,
        description=f"Aligned {n} entit{'y' if n == 1 else 'ies'} to surface normal (Ctrl+Z undoes)",
    )


def build_scale_object_overlay(
    doc: VmfOverlayDocument,
    obj: SceneObject,
    scale: float,
    *,
    strict_grid: bool = False,
) -> VmfOverlayDocument:
    """Validate and apply a non-destructive uniform ``scale`` patch onto *doc* without mutating ``model``."""

    q_scale = validate_scalable_stock_prop(
        obj.classname,
        obj.model,
        scale,
        kv=obj.kv,
        require_model=True,
        strict_grid=strict_grid,
    )
    if obj.hammer_id is not None:
        return doc.with_entity_scale(obj.hammer_id, q_scale)
    existing = next((e for e in doc.added_entities if e.entity_id == obj.object_id), None)
    if existing is None:
        return doc
    if abs(float(existing.scale) - q_scale) < 1e-6:
        return doc
    return doc.with_added_entity(replace(existing, scale=q_scale))


def scale_objects_in_overlay(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    scale: float,
    *,
    strict_grid: bool = False,
    strict_targets: bool = False,
    record_history: bool = True,
    preview_key: str | None = None,
) -> VmfBatchResult:
    """Atomically apply uniform ``0.05``-grid stock-prop ``scale`` across selected ``prop_static`` entities."""

    q_scale = validate_stock_prop_scale(scale, strict_grid=strict_grid)
    targets, skipped = _dedupe_editable_objects(backend, object_ids)
    if strict_targets and skipped > 0:
        raise StockPropScaleError(
            "UNSCALABLE_TARGET",
            "One or more target entity IDs are missing, locked, or procedural-zone generated.",
        )
    if not targets:
        return VmfBatchResult(0, (), skipped, "No editable prop_static entities selected.")

    doc = backend.overlay
    affected: list[str] = []
    for obj in targets:
        cl = str(obj.classname or "").strip().lower()
        if not strict_targets and cl != "prop_static":
            skipped += 1
            continue
        nxt = build_scale_object_overlay(doc, obj, q_scale, strict_grid=strict_grid)
        if nxt != doc:
            doc = nxt
            affected.append(obj.object_id)

    if not affected:
        return VmfBatchResult(0, (), skipped, f"Selected prop(s) already at {q_scale:.2f}×.")

    eff_key = preview_key if preview_key is not None else "scale_props"
    backend.apply_overlay(doc, record_history=record_history, preview_key=eff_key)
    n = len(affected)
    tag = "reset to 1.00×" if is_identity_prop_scale(q_scale) else f"scaled to {q_scale:.2f}×"
    return VmfBatchResult(
        changed_count=n,
        affected_ids=tuple(affected),
        skipped_count=skipped,
        description=f"Prop {tag} on {n} entit{'y' if n == 1 else 'ies'} (Ctrl+Z undoes)",
    )


__all__ = [
    "VmfBatchResult",
    "align_angles_to_normal",
    "align_to_surface_normal_batch",
    "build_scale_object_overlay",
    "delete_objects",
    "duplicate_objects",
    "randomize_yaw_batch",
    "reset_object_kv",
    "scale_objects_in_overlay",
    "set_kv_batch",
    "snap_to_ground_batch",
    "source_angles_up_vector",
    "swap_model_batch",
]
