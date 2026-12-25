"""Pure-core Blender ``.mprefab`` placement, hot-reload sync, and VMF displacement cliff-pocket carving.

Unlocks full ``.mprefab`` parity in non-destructive VMF/BSP mode:
- Places :class:`VmfMprefabInstance` entries into ``VmfOverlayDocument.prefab_instances``
  with optional VMF symmetry-axis mirroring and ``BE <-> NF`` counterpart model swaps.
- Rotates / updates placed VMF ``.mprefab`` instances and synchronizes bounds/VIS/zones on
  ``.blend`` hot-reload without losing placement transforms.
- Carves a smooth C2 quintic flat pad + U-shaped cliff pocket directly into VMF displacements
  via ``VmfDisplacementEngine`` (persisted as non-destructive ``displacement_deltas`` in 1 Undo).

Pure Core + stdlib only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import TYPE_CHECKING, Mapping, Sequence

from ..mprefab import (
    MprefabDefinition,
    VmfMprefabInstance,
    extract_vmf_mprefabs,
    next_vmf_mprefab_id,
    quantize_mprefab_scale,
    resolve_mprefab_counterpart_asset_id,
    scale_bounds_hu,
    upsert_vmf_mprefab,
)
from ..terrain.prefab_pocket import PrefabPocketSpec
from .vmf_balance_audit import VmfMirrorAxis
from .vmf_structures import sample_grounded_origin
from .vmf_symmetry import (
    mirror_angles_3d,
    mirror_point_and_yaw,
    resolve_mirrored_mprefab_asset_id,
)

if TYPE_CHECKING:
    from .overlay import VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend


def place_vmf_mprefab_in_overlay(
    backend: VmfOverlaySceneBackend,
    definition: MprefabDefinition,
    origin_xyz: tuple[float, float, float],
    *,
    yaw_degrees: float = 0.0,
    z_offset_hu: float = 0.0,
    scale: float = 1.0,
    ground_snap: bool = True,
    mirror_axis: VmfMirrorAxis | None = None,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
    skin: int = 0,
) -> tuple[VmfOverlayDocument, tuple[VmfMprefabInstance, ...]]:
    """Build an updated overlay with one placed ``.mprefab`` (+ optional mirrored counterpart)."""
    tx, ty, tz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    if ground_snap:
        gx, gy, gz = sample_grounded_origin(backend.surface, tx, ty, fallback_z=tz)
        origin = (gx, gy, gz + float(z_offset_hu))
    else:
        origin = (tx, ty, tz + float(z_offset_hu))

    doc = backend.overlay
    yaw = float(yaw_degrees) % 360.0
    q_scale = quantize_mprefab_scale(scale)
    primary = VmfMprefabInstance.from_definition(
        next_vmf_mprefab_id(doc),
        definition,
        origin,
        yaw_degrees=yaw,
        scale=q_scale,
        skin=skin,
    )
    doc = upsert_vmf_mprefab(doc, primary)
    placed: list[VmfMprefabInstance] = [primary]

    if mirror_axis is not None and mirror_axis.enabled:
        mx, my, _ = mirror_point_and_yaw(origin[0], origin[1], yaw, mirror_axis)
        if math.hypot(mx - origin[0], my - origin[1]) >= 24.0:
            def_map = dict(definitions_by_id or {})
            def_map.setdefault(definition.asset_id, definition)
            partner_id = resolve_mirrored_mprefab_asset_id(
                definition.asset_id,
                def_map,
                axis=mirror_axis,
                explicit_counterpart=definition.counterpart_asset_id,
            )
            partner_def = def_map.get(partner_id, definition)
            mgx, mgy, mgz = sample_grounded_origin(backend.surface, mx, my, fallback_z=origin[2] - float(z_offset_hu))
            mang = mirror_angles_3d((0.0, yaw, 0.0), mirror_axis)
            partner = replace(
                VmfMprefabInstance.from_definition(
                    next_vmf_mprefab_id(doc),
                    partner_def,
                    (mgx, mgy, mgz + float(z_offset_hu)),
                    yaw_degrees=mang[1],
                    scale=q_scale,
                    skin=skin,
                ),
                angles=mang,
            )
            doc = upsert_vmf_mprefab(doc, partner)
            placed.append(partner)

    return doc, tuple(placed)


def scale_vmf_mprefabs_in_overlay(
    overlay: VmfOverlayDocument,
    instance_ids: Sequence[str],
    scale: float,
) -> tuple[VmfOverlayDocument, tuple[VmfMprefabInstance, ...]]:
    """Quantize and apply *scale* to one or more placed ``VmfMprefabInstance`` entries."""
    wanted = {str(iid) for iid in instance_ids if iid}
    if not wanted:
        return overlay, ()
    q_scale = quantize_mprefab_scale(scale)
    doc = overlay
    updated: list[VmfMprefabInstance] = []
    for mp in extract_vmf_mprefabs(overlay):
        if mp.instance_id not in wanted:
            continue
        nxt = replace(mp, scale=q_scale)
        doc = upsert_vmf_mprefab(doc, nxt)
        updated.append(nxt)
    return doc, tuple(updated)


def rotate_vmf_mprefab_in_overlay(
    overlay: VmfOverlayDocument,
    instance_id: str,
    delta_yaw_deg: float,
) -> tuple[VmfOverlayDocument, VmfMprefabInstance | None]:
    """Rotate one placed ``VmfMprefabInstance`` by *delta_yaw_deg* around Z."""
    target = next((m for m in extract_vmf_mprefabs(overlay) if m.instance_id == instance_id), None)
    if target is None:
        return overlay, None
    new_yaw = (float(target.angles[1]) + float(delta_yaw_deg)) % 360.0
    updated = replace(target, angles=(target.angles[0], new_yaw, target.angles[2]))
    return upsert_vmf_mprefab(overlay, updated), updated


def refresh_vmf_mprefabs_from_definition(
    overlay: VmfOverlayDocument,
    definition: MprefabDefinition,
) -> tuple[VmfOverlayDocument, int]:
    """Update all placed VMF ``.mprefab`` instances matching *definition* after ``.blend`` hot-reload."""
    doc = overlay
    updated_count = 0
    for inst in extract_vmf_mprefabs(overlay):
        if inst.asset_id != definition.asset_id:
            continue
        refreshed = replace(
            inst,
            bundle_path=definition.bundle_path or inst.bundle_path,
            model_path=definition.model_path or inst.model_path,
            bounds_min_hu=definition.bounds_min_hu,
            bounds_max_hu=definition.bounds_max_hu,
            vis_blockers=definition.vis_blockers,
            zones=definition.zones,
        )
        if refreshed != inst:
            doc = upsert_vmf_mprefab(doc, refreshed)
            updated_count += 1
    return doc, updated_count


def refresh_vmf_mprefabs_in_backend(
    backend: VmfOverlaySceneBackend,
    definition: MprefabDefinition,
) -> int:
    """Hot-reload placed VMF ``.mprefab`` metadata/VIS/zones across all history snapshots without pushing Undo."""
    _nxt, current_count = refresh_vmf_mprefabs_from_definition(backend.overlay, definition)
    changed = backend.rewrite_overlay_snapshots(
        lambda doc: refresh_vmf_mprefabs_from_definition(doc, definition)[0]
    )
    if not changed:
        return 0
    return current_count


def build_vmf_mprefab_pocket_spec(
    instance: VmfMprefabInstance,
    *,
    pad_margin_hu: float = 36.0,
    skirt_hu: float | None = None,
    front_apron_hu: float | None = None,
    back_wall_run_hu: float | None = None,
) -> PrefabPocketSpec:
    """Construct a deterministic :class:`PrefabPocketSpec` anchored to a placed VMF ``.mprefab``."""
    sc = float(getattr(instance, "scale", 1.0))
    bmin, bmax = scale_bounds_hu(instance.bounds_min_hu, instance.bounds_max_hu, sc)
    margin = max(0.0, float(pad_margin_hu) * sc)
    half_len = max(32.0 * min(1.0, sc), 0.5 * (float(bmax[0]) - float(bmin[0])) + margin)
    half_wid = max(32.0 * min(1.0, sc), 0.5 * (float(bmax[1]) - float(bmin[1])) + margin)
    rad = math.radians(float(instance.angles[1]) % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
    cx = float(instance.origin[0]) + lcx * c - lcy * s
    cy = float(instance.origin[1]) + lcx * s + lcy * c
    floor_z = float(instance.origin[2]) + min(0.0, float(bmin[2]))
    span = max(half_len, half_wid)
    eff_skirt = max(128.0, float(skirt_hu)) if skirt_hu is not None else max(128.0, min(1024.0, span * 0.95))
    eff_front = max(eff_skirt, float(front_apron_hu)) if front_apron_hu is not None else max(eff_skirt * 1.15, 224.0 * min(1.0, sc))
    eff_back = max(96.0, float(back_wall_run_hu)) if back_wall_run_hu is not None else max(96.0, eff_skirt * 0.72)
    return PrefabPocketSpec(
        center_x=cx,
        center_y=cy,
        yaw_degrees=float(instance.angles[1]) % 360.0,
        half_length_hu=half_len,
        half_width_hu=half_wid,
        floor_z_hu=floor_z,
        skirt_hu=eff_skirt,
        front_apron_hu=eff_front,
        back_wall_run_hu=eff_back,
        strength=1.0,
    )


def carve_vmf_mprefab_cliff_pocket(
    backend: VmfOverlaySceneBackend,
    instance_id: str,
    *,
    pad_margin_hu: float = 36.0,
    skirt_hu: float | None = None,
    record_history: bool = True,
) -> int:
    """Carve a flat Z=0 pad + U-shaped cliff pocket into VMF displacements around *instance_id*."""
    inst = next((m for m in extract_vmf_mprefabs(backend.overlay) if m.instance_id == instance_id), None)
    if inst is None:
        return 0
    spec = build_vmf_mprefab_pocket_spec(inst, pad_margin_hu=pad_margin_hu, skirt_hu=skirt_hu)
    return backend.carve_cliff_pocket(spec, record_history=record_history)


__all__ = [
    "build_vmf_mprefab_pocket_spec",
    "carve_vmf_mprefab_cliff_pocket",
    "place_vmf_mprefab_in_overlay",
    "refresh_vmf_mprefabs_from_definition",
    "refresh_vmf_mprefabs_in_backend",
    "rotate_vmf_mprefab_in_overlay",
    "scale_vmf_mprefabs_in_overlay",
]
