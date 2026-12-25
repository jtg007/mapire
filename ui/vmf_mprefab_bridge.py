"""2D & 3D VMF-mode rendering, live hover ghost, and async model prefetching for Blender ``.mprefab``.

Unlocks StudioMDL 3D rendering, live placement ghosts (including VMF symmetry-axis mirror
and BE <-> NF counterpart swaps), crisp 2D rotated footprints, and background prefetching for
placed :class:`VmfMprefabInstance` items in non-destructive VMF/BSP mode.

Strictly zero ``source.*`` or ``tools.*`` imports and zero synchronous disk I/O in mouseMoveEvent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from core import (
    MprefabDefinition,
    Point2D,
    VmfMprefabInstance,
    quantize_mprefab_scale,
    scale_bounds_hu,
)
from core.scene import (
    VmfMirrorAxis,
    VmfSelectionRef,
    mirror_point_and_yaw,
    resolve_mirrored_mprefab_asset_id,
    sample_grounded_origin,
)

from .ghost_gizmo_3d import GhostInstance3D, build_obb_wireframe_mesh
from .mesh_3d import ColoredMesh
from .mprefab_service import (
    MPREFAB_GL_SCOPE,
    MprefabGhostPose,
    make_mprefab_prop_instance,
    mprefab_footprint_corners_2d,
)
from .mprefab_viewport_bridge import (
    MprefabPlacementState,
    _append_solid_obb_tris,
    _pose_box_center_and_dims,
    _tint_for_asset_id,
)

_VMF_MPREFAB_BODY_RGB: tuple[float, float, float] = (0.76, 0.64, 0.44)
_VMF_MPREFAB_SEL_RGB: tuple[float, float, float] = (0.28, 0.92, 0.96)


def _vmf_ghost_poses(
    backend: Any,
    definitions: Sequence[MprefabDefinition],
    placement: MprefabPlacementState,
    hover_xyz: tuple[float, float, float],
    mirror_axis: VmfMirrorAxis | None = None,
) -> tuple[MprefabGhostPose, ...]:
    if not placement.active_asset_id:
        return ()
    def_map = {d.asset_id: d for d in definitions}
    defn = def_map.get(placement.active_asset_id)
    if defn is None:
        return ()
    hx, hy, hz = float(hover_xyz[0]), float(hover_xyz[1]), float(hover_xyz[2])
    z0 = hz + float(placement.z_offset_hu)
    yaw = float(placement.yaw_degrees) % 360.0
    q_scale = quantize_mprefab_scale(getattr(placement, "scale", 1.0))
    bmin_s, bmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, q_scale)
    poses: list[MprefabGhostPose] = [
        MprefabGhostPose(
            asset_id=defn.asset_id,
            model_path=defn.model_path,
            skin=0,
            x=hx,
            y=hy,
            z=z0,
            yaw_degrees=yaw,
            bounds_min_hu=bmin_s,
            bounds_max_hu=bmax_s,
            scale=q_scale,
            is_mirror=False,
            is_counterpart_swap=False,
        )
    ]
    if mirror_axis is not None and mirror_axis.enabled:
        mx, my, myaw = mirror_point_and_yaw(hx, hy, yaw, mirror_axis)
        if math.hypot(mx - hx, my - hy) >= 24.0:
            partner_id = resolve_mirrored_mprefab_asset_id(
                defn.asset_id,
                def_map,
                axis=mirror_axis,
                explicit_counterpart=defn.counterpart_asset_id,
            )
            pdef = def_map.get(partner_id, defn)
            pbmin_s, pbmax_s = scale_bounds_hu(pdef.bounds_min_hu, pdef.bounds_max_hu, q_scale)
            mgx, mgy, mgz = sample_grounded_origin(backend.surface, mx, my, fallback_z=hz)
            poses.append(
                MprefabGhostPose(
                    asset_id=pdef.asset_id,
                    model_path=pdef.model_path,
                    skin=0,
                    x=mgx,
                    y=mgy,
                    z=mgz + float(placement.z_offset_hu),
                    yaw_degrees=myaw,
                    bounds_min_hu=pbmin_s,
                    bounds_max_hu=pbmax_s,
                    scale=q_scale,
                    is_mirror=True,
                    is_counterpart_swap=(pdef.asset_id != defn.asset_id),
                )
            )
    return tuple(poses)


def build_vmf_mprefab_placed_render_3d(
    backend: Any,
    *,
    selected_id: str | None = None,
    has_cached_fn: Callable[[str, int], bool] | None = None,
) -> tuple[dict[str, list[Any]], ColoredMesh | None]:
    """Build 3D StudioMDL groups + uncached OBB fallbacks + selection highlight for VMF ``.mprefab`` items."""
    ov = getattr(backend, "overlay", None)
    qh = getattr(backend, "quick_hide_state", None)
    raw_instances: tuple[VmfMprefabInstance, ...] = ov.mprefab_instances() if ov is not None else ()
    instances = tuple(
        i for i in raw_instances if qh is None or not qh.is_ref_hidden(VmfSelectionRef("mprefab", i.instance_id))
    )
    if not instances:
        return {}, None

    groups: dict[str, list[Any]] = {}
    chunks: list[np.ndarray] = []
    for inst in instances:
        ox, oy, oz = float(inst.origin[0]), float(inst.origin[1]), float(inst.origin[2])
        yaw = float(inst.angles[1])
        sc = float(getattr(inst, "scale", 1.0))
        bmin_s = inst.scaled_bounds_min_hu
        bmax_s = inst.scaled_bounds_max_hu
        prop_inst = make_mprefab_prop_instance(
            inst.model_path,
            ox,
            oy,
            oz,
            yaw_degrees=yaw,
            scale=sc,
            skin=inst.skin,
            footprint_radius_hu=max(16.0, 0.5 * math.hypot(bmax_s[0] - bmin_s[0], bmax_s[1] - bmin_s[1])),
        )
        groups.setdefault(inst.model_path, []).append(prop_inst)
        is_sel = selected_id is not None and inst.instance_id == selected_id
        is_cached = bool(has_cached_fn(inst.model_path, int(inst.skin))) if has_cached_fn is not None else False
        if not is_cached:
            rgb = (
                _VMF_MPREFAB_SEL_RGB
                if is_sel
                else (
                    _tint_for_asset_id(inst.asset_id, is_mirror=False)
                    if (inst.asset_id.startswith("be_") or inst.asset_id.startswith("nf_"))
                    else _VMF_MPREFAB_BODY_RGB
                )
            )
            _append_solid_obb_tris(chunks, ox, oy, oz, yaw, bmin_s, bmax_s, rgb)
        if is_sel:
            wcx, wcy, z0, hl, hw, h = _pose_box_center_and_dims(
                ox, oy, oz, yaw, bmin_s, bmax_s
            )
            sel_item = GhostInstance3D(
                model_path=inst.model_path,
                x=wcx,
                y=wcy,
                z=z0,
                yaw_degrees=yaw,
                skin=inst.skin,
                tint_rgb=_VMF_MPREFAB_SEL_RGB,
                alpha=0.8,
                half_length_hu=hl + 4.0,
                half_width_hu=hw + 4.0,
                height_hu=h + 4.0,
                show_yaw_arrow=True,
            )
            wire = build_obb_wireframe_mesh(
                (sel_item,),
                line_thickness_hu=max(2.2, min(4.2, min(hl, hw) * 0.032)),
                include_yaw_arrow=True,
                override_rgb=_VMF_MPREFAB_SEL_RGB,
            )
            if wire is not None and wire.vertex_count > 0:
                chunks.append(wire.vertices)

    if not chunks:
        return groups, None
    verts = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
    return groups, ColoredMesh(verts, int(verts.shape[0]))


def build_vmf_mprefab_hover_ghost_3d(
    backend: Any,
    definitions: Sequence[MprefabDefinition],
    placement: MprefabPlacementState,
    hover_xyz: tuple[float, float, float] | None,
    mirror_axis: VmfMirrorAxis | None = None,
    *,
    has_cached_fn: Callable[[str, int], bool] | None = None,
) -> tuple[tuple[GhostInstance3D, ...], ColoredMesh | None]:
    """Build 3D StudioMDL hover ghost(s) + OBB wireframe overlay in VMF mode (**0 disk I/O**)."""
    if backend is None or hover_xyz is None or not placement.active_asset_id:
        return (), None
    poses = _vmf_ghost_poses(backend, definitions, placement, hover_xyz, mirror_axis)
    if not poses:
        return (), None

    ghosts: list[GhostInstance3D] = []
    chunks: list[np.ndarray] = []
    for pose in poses:
        tint = _tint_for_asset_id(pose.asset_id, is_mirror=pose.is_mirror)
        is_cached = bool(has_cached_fn(pose.model_path, pose.skin)) if has_cached_fn is not None else False
        wcx, wcy, z0, hl, hw, h = _pose_box_center_and_dims(
            pose.x, pose.y, pose.z, pose.yaw_degrees, pose.bounds_min_hu, pose.bounds_max_hu
        )
        wire_item = GhostInstance3D(
            model_path=pose.model_path,
            x=wcx,
            y=wcy,
            z=z0,
            yaw_degrees=pose.yaw_degrees,
            scale=float(getattr(pose, "scale", 1.0)),
            skin=pose.skin,
            tint_rgb=tint,
            alpha=0.48 if pose.is_mirror else 0.68,
            half_length_hu=hl,
            half_width_hu=hw,
            height_hu=h,
            is_symmetry_mirror=pose.is_mirror,
            show_yaw_arrow=True,
        )
        if is_cached:
            ghosts.append(replace(wire_item, x=pose.x, y=pose.y, z=pose.z))
        else:
            _append_solid_obb_tris(
                chunks, pose.x, pose.y, pose.z, pose.yaw_degrees, pose.bounds_min_hu, pose.bounds_max_hu, tint
            )
        wire = build_obb_wireframe_mesh(
            (wire_item,),
            line_thickness_hu=max(2.0, min(4.0, min(hl, hw) * 0.032)),
            include_yaw_arrow=True,
            override_rgb=tint,
        )
        if wire is not None and wire.vertex_count > 0:
            chunks.append(wire.vertices)

    mesh = (
        ColoredMesh(np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32), sum(c.shape[0] for c in chunks))
        if chunks
        else None
    )
    return tuple(ghosts), mesh


def draw_vmf_mprefabs_2d(
    painter: QPainter,
    transform: Any,
    backend: Any,
    definitions: Sequence[MprefabDefinition] = (),
    *,
    selected_id: str | None = None,
    placement: MprefabPlacementState | None = None,
    hover_world: Point2D | None = None,
    mirror_axis: VmfMirrorAxis | None = None,
    max_z: float | None = None,
) -> None:
    """Render visible placed VMF ``.mprefab`` footprints + active 2D placement hover ghosts."""
    ov = getattr(backend, "overlay", None)
    qh = getattr(backend, "quick_hide_state", None)
    cut_z = float(max_z) if max_z is not None else None
    raw_instances: tuple[VmfMprefabInstance, ...] = ov.mprefab_instances() if ov is not None else ()
    instances = tuple(
        i
        for i in raw_instances
        if (qh is None or not qh.is_ref_hidden(VmfSelectionRef("mprefab", i.instance_id)))
        and (cut_z is None or min(float(i.origin[2]), float(i.origin[2]) + float(i.scaled_bounds_min_hu[2])) <= cut_z)
    )
    ghosts: tuple[MprefabGhostPose, ...] = ()
    if placement is not None and placement.active_asset_id and hover_world is not None and backend is not None:
        hit = backend.surface.sample_ground(float(hover_world.x), float(hover_world.y))
        hz = float(hit.z) if hit is not None else float(backend.surface.bounds.min_z)
        ghosts = _vmf_ghost_poses(
            backend, definitions, placement, (float(hover_world.x), float(hover_world.y), hz), mirror_axis
        )
    if not instances and not ghosts:
        return

    def _to_screen(x: float, y: float) -> QPointF:
        sc = transform.world_to_screen(Point2D(x, y))
        return QPointF(sc.x, sc.y)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    for inst in instances:
        corners, tip = mprefab_footprint_corners_2d(
            inst.origin[0], inst.origin[1], inst.angles[1], inst.scaled_bounds_min_hu, inst.scaled_bounds_max_hu
        )
        poly = QPolygonF([_to_screen(cx, cy) for cx, cy in corners])
        is_sel = selected_id is not None and inst.instance_id == selected_id
        if inst.asset_id.startswith("be_"):
            base_col = QColor("#4ea3ff")
        elif inst.asset_id.startswith("nf_"):
            base_col = QColor("#ff6767")
        else:
            base_col = QColor("#e0b86b")
        stroke = QColor("#48f0f8") if is_sel else base_col
        fill = QColor(stroke if is_sel else base_col)
        fill.setAlpha(95 if is_sel else 68)
        painter.setPen(QPen(stroke, 2.2 if is_sel else 1.5))
        painter.setBrush(QBrush(fill))
        painter.drawPolygon(poly)

        c_pt = _to_screen(inst.origin[0], inst.origin[1])
        painter.setPen(QPen(QColor("#ffd95a"), 1.6))
        painter.drawLine(c_pt, _to_screen(tip[0], tip[1]))

        if is_sel:
            font = QFont("Sans", 8)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#f1f5f9"))
            painter.drawText(QPointF(c_pt.x() + 8.0, c_pt.y() - 8.0), f"{inst.asset_id} ({inst.instance_id})")

    for pose in ghosts:
        corners, tip = mprefab_footprint_corners_2d(
            pose.x, pose.y, pose.yaw_degrees, pose.bounds_min_hu, pose.bounds_max_hu
        )
        poly = QPolygonF([_to_screen(cx, cy) for cx, cy in corners])
        col = (
            QColor("#4ea3ff")
            if pose.asset_id.startswith("be_")
            else (
                QColor("#ff6767")
                if pose.asset_id.startswith("nf_")
                else (QColor("#eab308") if pose.is_mirror else QColor("#38bdf8"))
            )
        )
        fill = QColor(col)
        fill.setAlpha(45 if pose.is_mirror else 65)
        painter.setPen(QPen(col, 1.8, Qt.PenStyle.DashLine))
        painter.setBrush(QBrush(fill))
        painter.drawPolygon(poly)
        painter.setPen(QPen(QColor("#fde047"), 1.5))
        painter.drawLine(_to_screen(pose.x, pose.y), _to_screen(tip[0], tip[1]))

    painter.restore()


def prefetch_vmf_mprefabs(
    prefetcher: Any,
    backend: Any,
    definitions: Sequence[MprefabDefinition] = (),
    *,
    canvas: Any = None,
) -> int:
    """Schedule off-main-thread StudioMDL decoding for all VMF placed ``.mprefab`` bundles & definitions."""
    if prefetcher is None:
        return 0
    started = 0
    ov = getattr(backend, "overlay", None)
    if ov is not None:
        for inst in ov.mprefab_instances():
            if inst.bundle_path and inst.model_path:
                if prefetcher.request_prefetch(inst.bundle_path, inst.model_path, skin=inst.skin, canvas=canvas):
                    started += 1
    for defn in definitions:
        if prefetcher.prefetch_definition(defn, skin=0, canvas=canvas):
            started += 1
    return started


__all__ = [
    "MPREFAB_GL_SCOPE",
    "build_vmf_mprefab_hover_ghost_3d",
    "build_vmf_mprefab_placed_render_3d",
    "draw_vmf_mprefabs_2d",
    "prefetch_vmf_mprefabs",
]
