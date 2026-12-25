"""Automatic prop & entity re-grounding on VMF displacement sculpt commits (VMF 3a).

Pure Python + NumPy — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.

After a VMF displacement sculpt changes vertex Z heights, every non-logical editable
base/override/added prop or gameplay entity inside the modified XY AABB whose original
position rested on a modified displacement surface is shifted vertically onto the new
surface while preserving its exact pre-sculpt local Z offset. Both the displacement
deltas and the entity ``move`` overrides / added-entity origin updates are committed
atomically onto a single immutable :class:`VmfOverlayDocument` snapshot so one Ctrl+Z
reverts both terrain and props together.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .interfaces import SceneObject, SurfaceHit, SurfaceQuery
from .overlay import VmfOverlayDocument
from .vmf_query import is_logical_entity

if TYPE_CHECKING:
    from .vmf_backend import VmfOverlaySceneBackend

DEFAULT_REGROUND_MAX_OFFSET_HU: float = 192.0
DEFAULT_REGROUND_PAD_HU: float = 64.0
DEFAULT_REGROUND_MIN_DELTA_Z_HU: float = 1e-2

_NON_REGROUNDABLE_CLASSES: frozenset[str] = frozenset(
    (
        "sky_camera",
        "worldspawn",
        "emp_info_params",
        "emp_info_map_overview",
        "light_environment",
        "env_fog_controller",
        "env_sun",
        "env_tonemap_controller",
        "shadow_control",
        "water_lod_control",
    )
)


@dataclass(frozen=True)
class VmfRegroundTarget:
    """Pre-sculpt ground association captured for one editable VMF object."""

    object_id: str
    hammer_id: int | None
    origin: tuple[float, float, float]
    old_surface_z: float
    source_side_id: int | None
    local_z_offset: float


@dataclass(frozen=True)
class VmfRegroundResult:
    """Outcome summary of automatic prop/entity re-grounding during a displacement commit."""

    regrounded_count: int = 0
    affected_ids: tuple[str, ...] = ()
    changed_xy_aabb: tuple[float, float, float, float] | None = None

    @property
    def changed(self) -> bool:
        return self.regrounded_count > 0


def is_regroundable_object(obj: SceneObject) -> bool:
    """Return True if *obj* is an editable physical prop or gameplay entity eligible for auto re-grounding."""

    if obj.locked or obj.origin_layer == "procedural_zone":
        return False
    cl = obj.classname.strip().lower()
    if cl in _NON_REGROUNDABLE_CLASSES:
        return False
    if is_logical_entity(obj):
        return False
    return True


def _sample_displacement_hit(
    surface: SurfaceQuery,
    x: float,
    y: float,
    *,
    ref_z: float,
    preferred_side_id: int | None = None,
) -> SurfaceHit | None:
    """Sample the matching displacement layer at ``(x, y)`` (avoiding unrelated brush roofs above)."""

    layers = surface.sample_layers_at(x, y)
    if not layers:
        return None
    pref_sid = SurfaceHit.normalize_side_id(preferred_side_id)
    if pref_sid is not None:
        exact = [
            hit
            for hit in layers
            if hit.surface_kind == "displacement" and SurfaceHit.resolve_valid_side_id(hit) == pref_sid
        ]
        if exact:
            return min(exact, key=lambda h: abs(h.z - ref_z))
    disp_layers = [hit for hit in layers if hit.surface_kind == "displacement"]
    if disp_layers:
        return min(disp_layers, key=lambda h: abs(h.z - ref_z))
    return surface.sample_ground(x, y, ref_z=ref_z)


def capture_reground_targets(
    backend: VmfOverlaySceneBackend,
    changed_xy_aabb: tuple[float, float, float, float],
    modified_side_ids: frozenset[int],
    *,
    max_offset_hu: float = DEFAULT_REGROUND_MAX_OFFSET_HU,
) -> tuple[VmfRegroundTarget, ...]:
    """Capture pre-sculpt local Z offsets for all eligible entities inside *changed_xy_aabb*.

    Must be called while ``backend.surface`` still reflects the pre-sculpt terrain geometry.
    """

    min_x, min_y, max_x, max_y = (
        float(changed_xy_aabb[0]),
        float(changed_xy_aabb[1]),
        float(changed_xy_aabb[2]),
        float(changed_xy_aabb[3]),
    )
    if min_x > max_x:
        min_x, max_x = max_x, min_x
    if min_y > max_y:
        min_y, max_y = max_y, min_y

    surface = backend.surface
    limit_off = abs(float(max_offset_hu))
    targets: list[VmfRegroundTarget] = []

    for obj in sorted(backend.objects.active_objects(), key=lambda o: o.object_id):
        if not is_regroundable_object(obj):
            continue
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        if not (min_x <= ox <= max_x and min_y <= oy <= max_y):
            continue
        hit = surface.sample_ground(ox, oy, ref_z=oz)
        if hit is None or hit.surface_kind != "displacement":
            continue
        hit_sid = SurfaceHit.resolve_valid_side_id(hit)
        if modified_side_ids and hit_sid is not None and hit_sid not in modified_side_ids:
            continue
        local_off = oz - float(hit.z)
        eff_limit = limit_off
        if obj.bounds_min is not None:
            eff_limit = max(eff_limit, abs(float(obj.bounds_min[2])) + 32.0)
        if abs(local_off) > eff_limit:
            continue
        targets.append(
            VmfRegroundTarget(
                object_id=obj.object_id,
                hammer_id=obj.hammer_id,
                origin=(ox, oy, oz),
                old_surface_z=float(hit.z),
                source_side_id=hit_sid,
                local_z_offset=float(local_off),
            )
        )
    return tuple(targets)


def apply_reground_targets_to_overlay(
    doc: VmfOverlayDocument,
    targets: tuple[VmfRegroundTarget, ...],
    new_surface: SurfaceQuery,
    *,
    min_delta_z_hu: float = DEFAULT_REGROUND_MIN_DELTA_Z_HU,
) -> tuple[VmfOverlayDocument, tuple[str, ...]]:
    """Patch *doc* with updated Z origins for all targets whose underlying displacement moved."""

    if not targets:
        return doc, ()

    added_by_id = {ent.entity_id: ent for ent in doc.added_entities}
    nxt = doc
    affected: list[str] = []
    eps = max(1e-4, float(min_delta_z_hu))

    for target in targets:
        ox, oy, _oz = target.origin
        new_hit = _sample_displacement_hit(
            new_surface,
            ox,
            oy,
            ref_z=target.old_surface_z,
            preferred_side_id=target.source_side_id,
        )
        if new_hit is None:
            continue
        if abs(float(new_hit.z) - target.old_surface_z) < eps:
            continue
        new_z = round(float(new_hit.z) + target.local_z_offset, 3)
        new_origin = (ox, oy, new_z)
        if target.hammer_id is not None:
            nxt = nxt.with_entity_move(target.hammer_id, origin=new_origin)
            affected.append(target.object_id)
        else:
            existing = added_by_id.get(target.object_id)
            if existing is None:
                continue
            updated_ent = replace(existing, origin=new_origin)
            added_by_id[target.object_id] = updated_ent
            nxt = nxt.with_added_entity(updated_ent)
            affected.append(target.object_id)

    return nxt, tuple(affected)


def commit_displacement_preview_with_reground(
    backend: VmfOverlaySceneBackend,
    *,
    reground_objects: bool = True,
    pad_hu: float = DEFAULT_REGROUND_PAD_HU,
    max_offset_hu: float = DEFAULT_REGROUND_MAX_OFFSET_HU,
) -> tuple[bool, VmfRegroundResult]:
    """Commit pending displacement deltas + optional auto-regrounding in one atomic Undo step."""

    engine = backend.displacement_engine
    deltas = engine.to_overlay_deltas()
    if deltas == backend.overlay.displacement_deltas:
        return False, VmfRegroundResult()

    change_info = engine.pending_z_change_info(pad_hu=pad_hu)
    changed_aabb: tuple[float, float, float, float] | None = None
    targets: tuple[VmfRegroundTarget, ...] = ()
    if reground_objects and change_info is not None:
        changed_aabb, modified_side_ids = change_info
        targets = capture_reground_targets(
            backend,
            changed_aabb,
            modified_side_ids,
            max_offset_hu=max_offset_hu,
        )

    # Rebuild the 3D BVH/surface from the newly sculpted mesh BEFORE computing re-grounded Zs
    backend._applied_disp_deltas = deltas
    engine.mark_committed()
    backend._rebuild_surface_from_displacements(
        backend.overlay.face_material_overrides,
        changed_xy_aabb=(change_info[0] if change_info is not None else None),
        z_changed=(change_info is not None),
    )

    nxt = backend.overlay.with_displacement_deltas(deltas)
    affected_ids: tuple[str, ...] = ()
    if targets:
        nxt, affected_ids = apply_reground_targets_to_overlay(nxt, targets, backend.surface)

    backend._history.push(nxt)
    backend._compile_overlay(nxt)
    return True, VmfRegroundResult(
        regrounded_count=len(affected_ids),
        affected_ids=affected_ids,
        changed_xy_aabb=changed_aabb,
    )


def preview_displacement_stroke_on_backend(
    backend: VmfOverlaySceneBackend,
    mode: str,
    points: tuple[tuple[float, float], ...],
    *,
    radius_hu: float,
    strength: float,
    target_z: float | None = None,
    falloff: str = "soft",
) -> bool:
    """Restore committed deltas and preview a polyline stroke (ramp/cliff/roughen) without pushing undo."""

    engine = backend.displacement_engine
    if not engine.has_displacements or not points:
        return False
    engine.load_overlay_deltas(backend._applied_disp_deltas)
    changed = engine.apply_stroke_points(
        mode,
        points,
        radius_hu=radius_hu,
        strength=strength,
        target_z=target_z,
        falloff=falloff,
    )
    backend._live_disp_revision += 1
    return changed


def clear_displacement_alpha_deltas(
    backend: VmfOverlaySceneBackend,
    *,
    record_history: bool = True,
) -> bool:
    """Reset only displacement blend-alpha deltas back to base VMF while preserving height sculpts."""

    engine = backend.displacement_engine
    if not engine.has_displacements:
        return False
    if not engine.clear_alpha_deltas():
        return False
    deltas = engine.to_overlay_deltas()
    if deltas == backend.overlay.displacement_deltas:
        return False
    nxt = backend.overlay.with_displacement_deltas(deltas)
    backend.apply_overlay(nxt, record_history=record_history)
    return True


def has_displacement_alpha_deltas(overlay: VmfOverlayDocument | None) -> bool:
    """Return True if *overlay* contains any non-empty displacement blend-alpha delta entries."""

    if overlay is None or not overlay.displacement_deltas:
        return False
    return any(
        isinstance(entry, dict) and bool(entry.get("d_alpha"))
        for entry in overlay.displacement_deltas
    )


__all__ = [
    "DEFAULT_REGROUND_MAX_OFFSET_HU",
    "DEFAULT_REGROUND_MIN_DELTA_Z_HU",
    "DEFAULT_REGROUND_PAD_HU",
    "VmfRegroundResult",
    "VmfRegroundTarget",
    "apply_reground_targets_to_overlay",
    "capture_reground_targets",
    "clear_displacement_alpha_deltas",
    "commit_displacement_preview_with_reground",
    "has_displacement_alpha_deltas",
    "is_regroundable_object",
    "preview_displacement_stroke_on_backend",
]
