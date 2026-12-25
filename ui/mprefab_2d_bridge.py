"""2D canvas & minimap rendering, hit-testing, and signal wiring for ``.mprefab`` assets.

Behavior-neutral structural extraction from ``ui/mprefab_viewport_bridge.py`` to keep
both modules well under their 1,000-line ratchets with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from core import Point2D, ProjectState, mprefab_world_obb_tuple, quantize_mprefab_scale, scale_bounds_hu

from .mprefab_scale_worker import prewarm_widget_mprefab_scales
from .mprefab_service import (
    MprefabGhostPose,
    mprefab_footprint_corners_2d,
    mprefab_placement_poses,
)
from .tools import EditorTool, Selection, SelectionKind


def hit_test_mprefab_2d(
    state: ProjectState,
    world_pt: Point2D,
    *,
    pad_hu: float = 32.0,
) -> Selection | None:
    """Return ``Selection.mprefab(...)`` if ``world_pt`` hits a placed ``.mprefab`` OBB."""

    if not state.mprefab_instances:
        return None
    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    best_id: str | None = None
    best_dist = math.inf
    px, py = float(world_pt.x), float(world_pt.y)
    for inst in state.mprefab_instances:
        defn = def_map.get(inst.asset_id)
        if defn is None:
            continue
        _lbl, cx, cy, c, s, hx, hy, _rad, _z0, _z1 = mprefab_world_obb_tuple(
            inst.instance_id,
            defn.bounds_min_hu,
            defn.bounds_max_hu,
            (inst.x, inst.y, 0.0),
            inst.yaw_degrees,
            scale=float(getattr(inst, "scale", 1.0)),
        )
        dx, dy = px - cx, py - cy
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        if abs(lx) <= hx + pad_hu and abs(ly) <= hy + pad_hu:
            dist = math.hypot(dx, dy)
            if dist < best_dist:
                best_dist = dist
                best_id = inst.instance_id
    return Selection.mprefab(best_id) if best_id is not None else None


def draw_mprefabs_2d(
    painter: QPainter,
    state: ProjectState,
    world_to_screen: Callable[[float, float], QPointF],
    *,
    selected_ids: set[str] | frozenset[str] = frozenset(),
    hovered_id: str | None = None,
    ghost_poses: Sequence[MprefabGhostPose] = (),
) -> None:
    """Render placed ``.mprefab`` rotated footprints and live placement ghosts in the 2D editor."""

    if not state.mprefab_instances and not ghost_poses:
        return
    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    for inst in state.mprefab_instances:
        defn = def_map.get(inst.asset_id)
        if defn is None:
            continue
        bmin_s, bmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, float(getattr(inst, "scale", 1.0)))
        corners, tip = mprefab_footprint_corners_2d(
            inst.x, inst.y, inst.yaw_degrees, bmin_s, bmax_s
        )
        poly = QPolygonF([world_to_screen(cx, cy) for cx, cy in corners])
        is_sel = inst.instance_id in selected_ids
        is_hov = inst.instance_id == hovered_id
        if inst.asset_id.startswith("be_"):
            base_col = QColor("#4ea3ff")
        elif inst.asset_id.startswith("nf_"):
            base_col = QColor("#ff6767")
        else:
            base_col = QColor("#e0b86b")
        stroke = QColor("#48f0f8") if is_sel else (QColor("#f8fafc") if is_hov else base_col)
        fill = QColor(stroke if is_sel else base_col)
        fill.setAlpha(95 if is_sel else 68)
        painter.setPen(QPen(stroke, 2.2 if is_sel else 1.5))
        painter.setBrush(QBrush(fill))
        painter.drawPolygon(poly)

        center_s = world_to_screen(inst.x, inst.y)
        tip_s = world_to_screen(tip[0], tip[1])
        painter.setPen(QPen(QColor("#ffd95a"), 1.6))
        painter.drawLine(center_s, tip_s)

        if is_sel or is_hov:
            font = QFont("Sans", 8)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#f1f5f9"))
            painter.drawText(QPointF(center_s.x() + 8.0, center_s.y() - 8.0), inst.asset_id)

    for pose in ghost_poses:
        corners, tip = mprefab_footprint_corners_2d(
            pose.x, pose.y, pose.yaw_degrees, pose.bounds_min_hu, pose.bounds_max_hu
        )
        poly = QPolygonF([world_to_screen(cx, cy) for cx, cy in corners])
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
        painter.drawLine(world_to_screen(pose.x, pose.y), world_to_screen(tip[0], tip[1]))

    painter.restore()


def draw_mprefabs_minimap(
    painter: QPainter,
    state: ProjectState,
    world_to_mini: Callable[[float, float], QPointF],
) -> None:
    """Draw placed ``.mprefab`` rotated footprints on ``MinimapPreviewWidget``."""

    if not state.mprefab_instances:
        return
    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    painter.save()
    for inst in state.mprefab_instances:
        defn = def_map.get(inst.asset_id)
        if defn is None:
            continue
        bmin_s, bmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, float(getattr(inst, "scale", 1.0)))
        corners, _ = mprefab_footprint_corners_2d(
            inst.x, inst.y, inst.yaw_degrees, bmin_s, bmax_s
        )
        poly = QPolygonF([world_to_mini(cx, cy) for cx, cy in corners])
        fill_col = (
            QColor(78, 163, 255, 190)
            if inst.asset_id.startswith("be_")
            else QColor(255, 103, 103, 190)
            if inst.asset_id.startswith("nf_")
            else QColor(224, 184, 107, 190)
        )
        painter.setPen(QPen(QColor(18, 22, 26, 220), 1.0))
        painter.setBrush(QBrush(fill_col))
        painter.drawPolygon(poly)
    painter.restore()


def bind_mprefab_2d_signals(editor: Any, bridge_cls: type[Any]) -> None:
    """Wire ``SelectionContextBar`` inline editor & ``MprefabPlacementChip`` signals to 2D ``MapEditor``."""
    bar = editor.tool_options_bar
    sel_bar = bar.selection_bar
    chip = bar.mprefab_placement_chip
    helper = bridge_cls()

    def _upd(**kw: Any) -> None:
        if editor._try(lambda: helper.handle_inline_update(editor.controller, editor.selection, editor.symmetry_mode, **kw)):
            editor._sync_prop_options()
            editor.update()

    sel_bar.mprefab_yaw_changed.connect(lambda y: _upd(yaw_degrees=y))
    sel_bar.mprefab_z_offset_changed.connect(lambda z: _upd(z_offset_hu=z))
    sel_bar.mprefab_solid_toggled.connect(lambda v: _upd(solid=v))
    sel_bar.mprefab_vis_toggled.connect(lambda v: _upd(emit_vis_blockers=v))
    sel_bar.mprefab_zones_toggled.connect(lambda v: _upd(emit_zones=v))

    def _preview_scale_2d(val: float) -> None:
        sel = editor.selection
        if sel is None or sel.kind is not SelectionKind.MPREFAB:
            return
        editor._try(
            lambda: editor.controller.preview_mprefab_scale(
                (sel.object_id,), val, symmetry_mode=editor.symmetry_mode
            )
        )
        editor.update()

    def _commit_scale_2d(val: float) -> None:
        sel = editor.selection
        if sel is None or sel.kind is not SelectionKind.MPREFAB:
            return
        if editor._try(
            lambda: editor.controller.commit_mprefab_scale_preview(
                (sel.object_id,), val, symmetry_mode=editor.symmetry_mode
            )
        ):
            prewarm_widget_mprefab_scales(editor, editor.controller.state, (sel.object_id,))
            editor._sync_prop_options()
            editor.update()

    def _cancel_scale_2d() -> None:
        if editor.controller.cancel_mprefab_scale_preview():
            editor._sync_prop_options()
            editor.update()

    sel_bar.mprefab_scale_previewed.connect(_preview_scale_2d)
    sel_bar.mprefab_scale_committed.connect(_commit_scale_2d)
    sel_bar.mprefab_scale_cancelled.connect(_cancel_scale_2d)

    def _carve_pocket_2d() -> None:
        sel = editor.selection
        if sel is None or sel.kind is not SelectionKind.MPREFAB:
            return
        n = editor._try_result(lambda: editor.controller.carve_mprefab_cliff_pocket(sel.object_id, symmetry_mode=editor.symmetry_mode))
        if n:
            editor.message.emit(f"Carved cliff pocket & flattened Z=0 pad ({n} slot{'s' if n != 1 else ''}). Ctrl+Z undoes.")
            editor.refresh()

    sel_bar.mprefab_carve_pocket_requested.connect(_carve_pocket_2d)
    chip.yaw_changed.connect(lambda y: (setattr(editor._mprefab_placement, "yaw_degrees", float(y)), editor.update()))
    chip.z_offset_changed.connect(lambda z: (setattr(editor._mprefab_placement, "z_offset_hu", float(z)), editor.update()))
    chip.scale_changed.connect(lambda s: (setattr(editor._mprefab_placement, "scale", quantize_mprefab_scale(s)), editor.update()))
    chip.cancel_requested.connect(editor.cancel_mprefab_placement)


def draw_map_editor_mprefabs_2d(editor: Any, painter: QPainter) -> None:
    """Render placed ``.mprefab`` footprints + active 2D hover/drag ghosts inside ``MapEditor``."""
    state = editor.controller.draft_state
    field = editor.controller.terrain_result.heightfield if editor.controller.terrain_result is not None else None
    ghosts: tuple[MprefabGhostPose, ...] = ()
    if editor.current_tool is EditorTool.PROP and editor._mprefab_placement.active_asset_id and editor._hover_world is not None:
        snapped = editor._snap_world(editor._hover_world)
        ghosts = mprefab_placement_poses(
            state,
            field,
            editor._mprefab_placement.active_asset_id,
            snapped.x,
            snapped.y,
            editor._mprefab_placement.yaw_degrees,
            editor._mprefab_placement.z_offset_hu,
            editor.symmetry_mode,
            scale=float(getattr(editor._mprefab_placement, "scale", 1.0)),
        )
    if not state.mprefab_instances and not ghosts:
        return
    sel_ids = {
        s.object_id
        for s in ((editor.selection,) if editor.selection is not None else ()) + tuple(editor._multi_selection)
        if s.kind is SelectionKind.MPREFAB
    }
    hov_id = (
        editor._hover_selection.object_id
        if (editor._hover_selection is not None and editor._hover_selection.kind is SelectionKind.MPREFAB)
        else None
    )
    draw_mprefabs_2d(
        painter,
        state,
        lambda x, y: QPointF(*((sc := editor.transform.world_to_screen(Point2D(x, y))).x, sc.y)),
        selected_ids=sel_ids,
        hovered_id=hov_id,
        ghost_poses=ghosts,
    )


def handle_mprefab_key_step_2d(editor: Any, delta: int) -> bool:
    """Handle ``[`` / ``]`` rotation for active ``.mprefab`` placement or selected ``.mprefab`` in 2D."""
    if editor.current_tool is EditorTool.PROP and editor._mprefab_placement.active_asset_id:
        editor._mprefab_placement.yaw_degrees = editor.tool_options_bar.mprefab_placement_chip.nudge_yaw(delta * 15.0)
        editor.update()
        return True
    if editor._is_vmf_mode() and editor.current_tool is EditorTool.SELECT and getattr(editor, "_vmf_selected_mprefab_id", None):
        editor.vmf_mprefab_rotate_requested.emit(str(editor._vmf_selected_mprefab_id), float(delta) * 15.0)
        return True
    if editor.current_tool is EditorTool.SELECT and editor.selection is not None and editor.selection.kind is SelectionKind.MPREFAB:
        mp_sels = tuple(s for s in (editor._multi_selection or [editor.selection]) if s.kind is SelectionKind.MPREFAB)
        if editor._try(lambda: editor.controller.rotate_mprefab_selections(mp_sels, delta * 15.0, symmetry_mode=editor.symmetry_mode)):
            editor.status_message.emit(f"Rotated prefab by {delta * 15:+.0f}°.")
            editor._sync_prop_options()
            editor.update()
        return True
    return False


__all__ = [
    "bind_mprefab_2d_signals",
    "draw_map_editor_mprefabs_2d",
    "draw_mprefabs_2d",
    "draw_mprefabs_minimap",
    "handle_mprefab_key_step_2d",
    "hit_test_mprefab_2d",
]
