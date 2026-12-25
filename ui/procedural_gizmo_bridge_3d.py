"""Procedural 3D Transform Gizmo bridge for props, Blender ``.mprefab``s, structures, and starters.

Resolves the active procedural selection (both in ``Select`` mode and immediately after placing
a prop/prefab/structure in ``Prop`` / ``Structure`` mode), renders 60-FPS live GPU ghost
previews during X/Y/Z move and Yaw ring rotation drags, and commits 1 atomic Undo step on
release via ``ProjectController``.

Pure Qt presentation delegate — zero ``source.*``, ``srctools``, or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

from core import Faction, Point2D, SymmetryMode, mirror_structures
from core.convex_brush_commands import MoveConvexBrush, RotateConvexBrush
from core.scene.transform_gizmo import GizmoHandle

from .ghost_gizmo_3d import build_starter_drag_ghosts, prop_ghost_box_dims
from .mprefab_service import MPREFAB_GL_SCOPE, mprefab_placement_poses, resolve_mprefab_ground_z
from .mprefab_viewport_bridge import _poses_to_ghosts_and_mesh
from .prop_brush_tool import PropToolMode
from .structure_tool import build_structure_ghost_mesh
from .tools import EditorTool, Selection, SelectionKind

# Procedural map objects support X/Y/Z translation, XY ground slide, and Yaw (Z-axis) rotation.
# Keeping XY only (dropping overlapping XZ/YZ floating plates) keeps the 3D viewport sleek & clutter-free.
PROCEDURAL_GIZMO_HANDLES: frozenset[GizmoHandle] = frozenset(
    ("x", "y", "z", "xy", "rot_z")
)

_PREVIEW_TINT_RGB: tuple[float, float, float] = (0.48, 0.76, 0.98)


@dataclass(frozen=True)
class ProceduralGizmoTarget:
    """Resolved procedural 3D gizmo anchor and starting transform baseline."""

    selection: Selection
    origin_xyz: tuple[float, float, float]
    angles_pyr: tuple[float, float, float]
    start_x: float
    start_y: float
    start_z_offset_hu: float
    pivot_lift_hu: float
    label: str


def _sample_ground_z(field: Any, x: float, y: float) -> float:
    if field is None:
        return 0.0
    hx = field.world_width_hu * 0.5
    hy = field.world_height_hu * 0.5
    return float(field.sample_world(max(-hx, min(hx, float(x))), max(-hy, min(hy, float(y)))))


def _is_procedural_canvas(canvas: Any) -> bool:
    be = getattr(canvas, "_scene_backend", None)
    return be is None or bool(be.capabilities.supports_procedural_generation)


def _tool_allows_procedural_gizmo(viewport: Any, tool: EditorTool | None, sel: Selection) -> bool:
    if tool is EditorTool.SELECT:
        return sel.kind in (
            SelectionKind.PROP,
            SelectionKind.MPREFAB,
            SelectionKind.STRUCTURE,
            SelectionKind.STARTER_BUILDING,
            SelectionKind.CONVEX_BRUSH,
        )
    if tool is EditorTool.PROP:
        if viewport._mprefab_3d.is_placing:
            if viewport._prop_snap_3d.line_mode and viewport._prop_snap_3d.line_start is not None:
                return False
            return sel.kind in (SelectionKind.MPREFAB, SelectionKind.PROP)
        if viewport.tool_options_bar.prop_tool_mode is PropToolMode.PLACE:
            return sel.kind in (SelectionKind.PROP, SelectionKind.MPREFAB)
        return False
    if tool is EditorTool.STRUCTURE:
        return sel.kind is SelectionKind.STRUCTURE
    return False


def resolve_procedural_gizmo_target(canvas: Any) -> ProceduralGizmoTarget | None:
    """Resolve the active procedural gizmo target for ``canvas``, or ``None`` if unavailable."""
    if not _is_procedural_canvas(canvas):
        return None
    viewport = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if viewport is None or not hasattr(viewport, "controller") or not hasattr(viewport, "selection"):
        return None
    if getattr(viewport, "_drag_selection", None) is not None:
        return None
    multi = getattr(viewport, "_multi_selection", ())
    if len(multi) > 1:
        return None
    sel: Selection | None = viewport.selection
    if sel is None:
        return None
    tool = getattr(canvas, "_edit_tool", None)
    if not _tool_allows_procedural_gizmo(viewport, tool, sel):
        return None

    state = viewport.controller.draft_state
    terrain = getattr(viewport, "_terrain", None)
    field = terrain.heightfield if terrain is not None else None

    if sel.kind is SelectionKind.PROP:
        try:
            prop = viewport.controller.prop(sel.object_id)
        except StopIteration:
            return None
        gz = _sample_ground_z(field, prop.x, prop.y)
        lift = 14.0
        z_off = float(prop.z_offset_hu)
        return ProceduralGizmoTarget(
            selection=sel,
            origin_xyz=(float(prop.x), float(prop.y), gz + z_off + lift),
            angles_pyr=(0.0, float(prop.yaw_degrees) % 360.0, 0.0),
            start_x=float(prop.x),
            start_y=float(prop.y),
            start_z_offset_hu=z_off,
            pivot_lift_hu=lift,
            label=prop.prop_id,
        )

    if sel.kind is SelectionKind.MPREFAB:
        inst = next((m for m in state.mprefab_instances if m.instance_id == sel.object_id), None)
        defn = next((d for d in state.mprefab_definitions if inst is not None and d.asset_id == inst.asset_id), None)
        if inst is None or defn is None:
            return None
        gz = resolve_mprefab_ground_z(field, inst.x, inst.y, inst.z_offset_hu)
        lift = 18.0
        return ProceduralGizmoTarget(
            selection=sel,
            origin_xyz=(float(inst.x), float(inst.y), gz + lift),
            angles_pyr=(0.0, float(inst.yaw_degrees) % 360.0, 0.0),
            start_x=float(inst.x),
            start_y=float(inst.y),
            start_z_offset_hu=float(inst.z_offset_hu),
            pivot_lift_hu=lift,
            label=inst.asset_id,
        )

    if sel.kind is SelectionKind.STRUCTURE:
        try:
            struct = viewport.controller.structure(sel.object_id)
        except StopIteration:
            return None
        gz = _sample_ground_z(field, struct.x, struct.y)
        lift = 18.0
        z_off = float(struct.z_offset_hu)
        return ProceduralGizmoTarget(
            selection=sel,
            origin_xyz=(float(struct.x), float(struct.y), gz + z_off + lift),
            angles_pyr=(0.0, float(struct.yaw_degrees) % 360.0, 0.0),
            start_x=float(struct.x),
            start_y=float(struct.y),
            start_z_offset_hu=z_off,
            pivot_lift_hu=lift,
            label=struct.structure_id,
        )

    if sel.kind is SelectionKind.STARTER_BUILDING:
        box = viewport._ghost_gizmo_3d.starter_box(sel.object_id)
        if box is None:
            return None
        lift = 20.0
        return ProceduralGizmoTarget(
            selection=sel,
            origin_xyz=(float(box.x), float(box.y), float(box.z) + lift),
            angles_pyr=(0.0, float(box.yaw_degrees) % 360.0, 0.0),
            start_x=float(box.x),
            start_y=float(box.y),
            start_z_offset_hu=float(box.z_offset_hu),
            pivot_lift_hu=lift,
            label=box.label,
        )

    if sel.kind is SelectionKind.CONVEX_BRUSH:
        brush = next((b for b in state.convex_brushes if b.brush_id == sel.object_id), None)
        if brush is None:
            return None
        cx, cy, cz = brush.center_xyz
        return ProceduralGizmoTarget(
            selection=sel,
            origin_xyz=(float(cx), float(cy), float(cz)),
            angles_pyr=(0.0, 0.0, 0.0),
            start_x=float(cx),
            start_y=float(cy),
            start_z_offset_hu=float(cz),
            pivot_lift_hu=0.0,
            label=brush.label or brush.brush_id,
        )
    return None


def _compute_new_pose(
    viewport: Any,
    target: ProceduralGizmoTarget,
    handle: GizmoHandle,
    new_origin: tuple[float, float, float],
    new_angles: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Compute clamped ``(x, y, z_offset_hu, yaw_deg)`` preserving terrain slope follow on XY drags."""
    pt = viewport._limit_world(Point2D(float(new_origin[0]), float(new_origin[1])))
    if handle in ("z", "xz", "yz"):
        dz = float(new_origin[2]) - float(target.origin_xyz[2])
        new_z_off = target.start_z_offset_hu + dz
    else:
        new_z_off = target.start_z_offset_hu
    new_yaw = float(new_angles[1]) % 360.0
    return float(pt.x), float(pt.y), float(new_z_off), new_yaw


def preview_procedural_gizmo_drag(
    canvas: Any,
    target: ProceduralGizmoTarget,
    handle: GizmoHandle,
    new_origin: tuple[float, float, float],
    new_angles: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Render live 60-FPS ghost preview during a procedural gizmo drag; return visual pivot XYZ."""
    viewport = canvas.parentWidget()
    if viewport is None or not hasattr(viewport, "controller"):
        return new_origin
    terrain = getattr(viewport, "_terrain", None)
    field = terrain.heightfield if terrain is not None else None
    if field is None:
        return new_origin

    nx, ny, nz_off, nyaw = _compute_new_pose(viewport, target, handle, new_origin, new_angles)
    sel = target.selection
    state = viewport.controller.draft_state
    water_z = terrain.water_level_hu if terrain is not None else None
    gz = _sample_ground_z(field, nx, ny)
    visual_pivot = (nx, ny, gz + nz_off + target.pivot_lift_hu)

    if sel.kind is SelectionKind.PROP:
        try:
            prop = viewport.controller.prop(sel.object_id)
        except StopIteration:
            return visual_pivot
        mesh = viewport._ghost_gizmo_3d._build_prop_ghosts_overlay(
            viewport,
            field,
            Point2D(nx, ny),
            kind_id=prop.kind_id,
            variant=prop.variant,
            yaw_degrees=nyaw,
            z_offset_hu=nz_off,
            model_path=prop.model_path,
            symmetry_mode=SymmetryMode.OFF,
            tint_rgb=_PREVIEW_TINT_RGB,
            line_thickness_hu=3.5,
        )
        canvas.set_tool_overlay_mesh(mesh)
        return visual_pivot

    if sel.kind is SelectionKind.MPREFAB:
        inst = next((m for m in state.mprefab_instances if m.instance_id == sel.object_id), None)
        if inst is None:
            return visual_pivot
        has_cached = lambda mp, sk: canvas.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE)
        poses = mprefab_placement_poses(
            state,
            field,
            inst.asset_id,
            nx,
            ny,
            nyaw,
            nz_off,
            viewport.symmetry_mode,
            counterpart_asset_id=inst.counterpart_asset_id,
            skin=inst.skin,
            scale=float(getattr(inst, "scale", 1.0)),
        )
        ghosts, mesh = _poses_to_ghosts_and_mesh(
            poses, field, has_cached_fn=has_cached, z_scale=canvas.z_scale, water_level_hu=water_z
        )
        viewport._mprefab_3d.active_ghosts = ghosts
        canvas.set_tool_overlay_mesh(mesh)
        return visual_pivot

    if sel.kind is SelectionKind.STRUCTURE:
        try:
            struct = viewport.controller.structure(sel.object_id)
        except StopIteration:
            return visual_pivot
        ghosts = mirror_structures(
            replace(struct, x=nx, y=ny, yaw_degrees=nyaw, z_offset_hu=nz_off),
            viewport.symmetry_mode,
        )
        canvas.set_tool_overlay_mesh(build_structure_ghost_mesh(ghosts, field, water_level_hu=water_z))
        return visual_pivot

    if sel.kind is SelectionKind.STARTER_BUILDING:
        box = viewport._ghost_gizmo_3d.starter_box(sel.object_id)
        if box is None:
            return visual_pivot
        ghosts = build_starter_drag_ghosts(
            box,
            Point2D(nx, ny),
            field,
            state=state,
            symmetry_mode=viewport.symmetry_mode,
            yaw_override=nyaw,
            z_offset_override=nz_off,
            partner_model_path=viewport._ghost_gizmo_3d._partner_model_path(box),
        )
        viewport._ghost_gizmo_3d.set_active_ghosts(ghosts)
        canvas.set_tool_overlay_mesh(None)
        nf_lift = 104.0 if (box.faction is Faction.NF and box.kind.value == "commander") else 0.0
        return (nx, ny, gz + nf_lift + nz_off + target.pivot_lift_hu)

    if sel.kind is SelectionKind.CONVEX_BRUSH:
        brush = next((b for b in state.convex_brushes if b.brush_id == sel.object_id), None)
        if brush is None:
            return new_origin
        dx = float(new_origin[0]) - float(target.origin_xyz[0])
        dy = float(new_origin[1]) - float(target.origin_xyz[1])
        dz = float(new_origin[2]) - float(target.origin_xyz[2])
        dyaw = ((float(new_angles[1]) - float(target.angles_pyr[1]) + 180.0) % 360.0) - 180.0
        moved = brush.rotated((0.0, dyaw, 0.0), texture_lock=True) if abs(dyaw) > 1e-2 else brush
        if abs(dx) > 1e-3 or abs(dy) > 1e-3 or abs(dz) > 1e-3:
            moved = moved.translated(dx, dy, dz, texture_lock=True)
        import numpy as np
        from .mesh_3d import ColoredMesh

        geom = moved.geometry()
        canvas.set_tool_overlay_mesh(
            ColoredMesh(
                vertices=geom.vertices.astype(np.float32, copy=False),
                normals=geom.normals.astype(np.float32, copy=False),
                colors=np.broadcast_to(np.array(_PREVIEW_TINT_RGB, dtype=np.float32), geom.vertices.shape).copy(),
                indices=geom.indices.astype(np.uint32, copy=False),
            )
        )
        return moved.center_xyz

    return visual_pivot


def commit_procedural_gizmo_drag(
    canvas: Any,
    target: ProceduralGizmoTarget,
    handle: GizmoHandle,
    new_origin: tuple[float, float, float],
    new_angles: tuple[float, float, float],
) -> bool:
    """Commit the completed procedural gizmo transform as 1 single atomic Undo step."""
    viewport = canvas.parentWidget()
    if viewport is None or not hasattr(viewport, "controller"):
        return False
    clear_procedural_gizmo_preview(canvas)
    nx, ny, nz_off, nyaw = _compute_new_pose(viewport, target, handle, new_origin, new_angles)
    sel = target.selection
    changed = (
        abs(nx - target.start_x) > 1e-3
        or abs(ny - target.start_y) > 1e-3
        or abs(nz_off - target.start_z_offset_hu) > 1e-3
        or abs(((nyaw - target.angles_pyr[1] + 180.0) % 360.0) - 180.0) > 1e-2
    )
    if not changed:
        viewport._refresh_tool_overlay()
        return False

    ok = False
    if sel.kind is SelectionKind.PROP:
        try:
            prop = viewport.controller.prop(sel.object_id)
        except StopIteration:
            return False
        updated = replace(prop, x=nx, y=ny, yaw_degrees=nyaw, z_offset_hu=nz_off)
        ok = bool(viewport._try(lambda: viewport.controller.update_prop(updated)))
    elif sel.kind is SelectionKind.MPREFAB:
        inst = next((m for m in viewport.controller.draft_state.mprefab_instances if m.instance_id == sel.object_id), None)
        if inst is None:
            return False
        updated = replace(inst, x=nx, y=ny, yaw_degrees=nyaw, z_offset_hu=nz_off)
        ok = bool(
            viewport._try(
                lambda: viewport.controller.update_mprefab_instance(updated, symmetry_mode=viewport.symmetry_mode)
            )
        )
    elif sel.kind is SelectionKind.STRUCTURE:
        try:
            struct = viewport.controller.structure(sel.object_id)
        except StopIteration:
            return False
        updated = replace(struct, x=nx, y=ny, yaw_degrees=nyaw, z_offset_hu=nz_off)
        ok = bool(
            viewport._try(
                lambda: viewport.controller.update_structure(updated, symmetry_mode=viewport.symmetry_mode)
            )
        )
    elif sel.kind is SelectionKind.STARTER_BUILDING:
        box = viewport._ghost_gizmo_3d.starter_box(sel.object_id)
        if box is None:
            return False
        ok = bool(
            viewport._try(
                lambda: viewport.controller.update_starter_building(
                    box.faction,
                    box.kind,
                    x=nx,
                    y=ny,
                    yaw_degrees=nyaw,
                    z_offset_hu=nz_off,
                    symmetry_mode=viewport.symmetry_mode,
                )
            )
        )
    elif sel.kind is SelectionKind.CONVEX_BRUSH:
        dx = float(new_origin[0]) - float(target.origin_xyz[0])
        dy = float(new_origin[1]) - float(target.origin_xyz[1])
        dz = float(new_origin[2]) - float(target.origin_xyz[2])
        dyaw = ((float(new_angles[1]) - float(target.angles_pyr[1]) + 180.0) % 360.0) - 180.0
        if handle == "rot_z" and abs(dyaw) > 1e-2:
            ok = bool(
                viewport._try(
                    lambda: viewport.controller.execute(
                        RotateConvexBrush(sel.object_id, (0.0, dyaw, 0.0), texture_lock=True)
                    )
                )
            )
        elif abs(dx) > 1e-3 or abs(dy) > 1e-3 or abs(dz) > 1e-3:
            ok = bool(
                viewport._try(
                    lambda: viewport.controller.execute(
                        MoveConvexBrush(sel.object_id, dx, dy, dz, texture_lock=True)
                    )
                )
            )
        if ok and hasattr(canvas, "_brush_renderer"):
            canvas._brush_renderer.invalidate()

    if ok:
        if hasattr(viewport, "_sync_prop_options"):
            viewport._sync_prop_options()
        verb = f"yaw {nyaw:.0f}°" if handle == "rot_z" else f"({nx:.0f}, {ny:.0f}, z {nz_off:+.0f})"
        viewport._emit_status(f"Transformed {target.label}: {verb}. Ctrl+Z undoes.")
    viewport._refresh_tool_overlay()
    return ok


def clear_procedural_gizmo_preview(canvas: Any) -> None:
    """Clear live procedural gizmo drag ghosts without disturbing committed scene objects."""
    viewport = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if viewport is None:
        return
    if hasattr(viewport, "_ghost_gizmo_3d"):
        viewport._ghost_gizmo_3d.clear_ghosts()
    if hasattr(viewport, "_mprefab_3d"):
        viewport._mprefab_3d.clear_ghosts()
    if hasattr(viewport, "_refresh_tool_overlay"):
        viewport._refresh_tool_overlay()


__all__ = [
    "PROCEDURAL_GIZMO_HANDLES",
    "ProceduralGizmoTarget",
    "clear_procedural_gizmo_preview",
    "commit_procedural_gizmo_drag",
    "preview_procedural_gizmo_drag",
    "resolve_procedural_gizmo_target",
]
