"""Pure-core intra-batch BVH synchronization & placement helpers (Mapire 3.2 Etappe 7A).

Keeps :mod:`core.agent_scene_batch` lean while guaranteeing that terrain mutations
(``sculpt_*``, ``carve_*``, ``erode_*``, ``stitch_*``, ``expand_recipe``) immediately
refit ``CompositeBVH`` incrementally for subsequent placement/snapping/overlay steps in
the SAME ACID batch transaction without rebuilding static brush BVHs on every step.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from typing import Any, Mapping

from .scene.bvh_composite import CompositeBVH, displacement_z_deltas_changed
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_displacements import VmfDisplacementEngine
from .scene.vmf_surface_store import MeshSurfaceQuery
from .symmetry_transform import (
    SymmetryTransformMode,
    resolve_step_symmetry_mode,
    symmetry_mode_to_axis,
)


class CandidateBackendView:
    """Read-only proxy presenting live intra-batch ``surface`` & ``overlay`` to batch helpers."""

    def __init__(self, backend: Any, surface: Any, overlay: VmfOverlayDocument) -> None:
        self._backend = backend
        self.surface = surface
        self.overlay = overlay

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)


def resolve_step_axis_and_mode(
    raw_op: Mapping[str, Any],
    fallback_axis: Any | None,
) -> tuple[SymmetryTransformMode, Any | None]:
    """Resolve effective ``(symmetry_mode, VmfMirrorAxis | None)`` for one batch step."""
    mode = resolve_step_symmetry_mode(raw_op, fallback_axis=fallback_axis)
    if mode == "none":
        return "none", None
    cx = float(getattr(fallback_axis, "center_x", 0.0)) if fallback_axis is not None else 0.0
    cy = float(getattr(fallback_axis, "center_y", 0.0)) if fallback_axis is not None else 0.0
    swap = bool(getattr(fallback_axis, "swap_faction", True)) if fallback_axis is not None else True
    return mode, symmetry_mode_to_axis(mode, center_x=cx, center_y=cy, swap_faction=swap)


def should_ground_snap_placement(
    raw_op: Mapping[str, Any],
    *,
    default_when_zero_z: bool = True,
) -> bool:
    """Decide whether pre-snap ``sample_grounded_origin`` should run without clobbering explicit Z."""
    if "ground_snap" in raw_op and raw_op["ground_snap"] is not None:
        return bool(raw_op["ground_snap"])
    if "drop_to_ground" in raw_op and raw_op["drop_to_ground"] is not None:
        return False
    if not default_when_zero_z:
        return False
    raw_orig = raw_op.get("origin") if raw_op.get("origin") is not None else raw_op.get("origin_hu")
    if isinstance(raw_orig, Mapping):
        if "z" not in raw_orig or raw_orig.get("z") is None:
            return True
        return abs(float(raw_orig["z"])) <= 1e-6
    if isinstance(raw_orig, (list, tuple)):
        if len(raw_orig) < 3 or raw_orig[2] is None:
            return True
        return abs(float(raw_orig[2])) <= 1e-6
    return True


def sync_candidate_surface_after_step(
    backend: Any,
    cur_surface: Any,
    prev_doc: VmfOverlayDocument,
    next_doc: VmfOverlayDocument,
    *,
    rebuilt_surface: Any | None = None,
) -> Any:
    """Incrementally refit ``CompositeBVH`` immediately after any intra-batch terrain Z mutation."""
    if rebuilt_surface is not None:
        return rebuilt_surface
    if next_doc.displacement_deltas == prev_doc.displacement_deltas:
        return cur_surface
    if not displacement_z_deltas_changed(prev_doc.displacement_deltas, next_doc.displacement_deltas):
        return cur_surface
    patches = getattr(backend.base_data, "displacement_patches", ())
    if not patches:
        return cur_surface
    scratch = VmfDisplacementEngine(backend.base_data.mesh, patches)
    scratch.load_overlay_deltas(next_doc.displacement_deltas)
    mesh = scratch.current_mesh()
    cur_bvh = cur_surface.bvh
    bvh = cur_bvh.with_updated_displacements(mesh) if isinstance(cur_bvh, CompositeBVH) else CompositeBVH.from_mesh(mesh)
    bounds = bvh.bounds if bvh.triangle_count > 0 else cur_surface.bounds
    return MeshSurfaceQuery(
        bvh,  # type: ignore[arg-type]
        bounds,
        cur_surface.primary_heightfield,
        revision=cur_surface.terrain_revision + 1,
        display_mesh=None,
    )


__all__ = [
    "CandidateBackendView",
    "resolve_step_axis_and_mode",
    "should_ground_snap_placement",
    "sync_candidate_surface_after_step",
]
