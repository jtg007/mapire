"""3D/2D Smart Prop Snap, Vertical Stacking, Flush Edge Alignment, Line-Row Builder & Snap Menu.

Provides:
- :class:`SnapMenuButton`: Studio top-bar dropdown button shared by 2D ``MapEditor`` and 3D
  ``TerrainViewport3D`` with all 9 Hammer power-of-2 grid steps (``Off / 4 / 8 / 16★ / 32 / 64 /
  128 / 256 / 512 HU``), Smart Object Snap mode toggle, and ``Hold Ctrl = Freehand`` hint.
- :class:`PropSnapController3D`: Zero-disk-I/O 3D smart stacking (top face + center magnet),
  flush edge-to-edge & 90° corner snapping (side face + ground proximity magnet), live glowing
  contact-face overlay, 2-click Line/Row batch placement, Select+Drag stacking, and quick keys
  (``R`` ±90°, ``T`` match yaw, ``PgUp``/``PgDn`` Z-nudge, ``Ctrl`` live freehand bypass).

Works identically for both Blender ``.mprefab`` assets and standard Empires/HL2 ``ManualProp``s.
Zero ``source.*``, ``srctools``, or ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from core import (
    DEFAULT_SNAP_GRID_HU,
    HeightField,
    ManualProp,
    Point2D,
    PropSnapBox,
    PropSnapSolution,
    Quad3D,
    SNAP_STEPS_HU,
    SNAP_STEP_SPECS,
    SnapHitKind,
    SnapLinePose,
    SnapMode,
    build_snap_line_poses,
    resolve_smart_prop_snap,
    scale_bounds_hu,
)

from .ghost_gizmo_3d import GhostInstance3D, _append_beam_segment, build_obb_wireframe_mesh
from .mesh_3d import ColoredMesh, build_brush_ring_mesh
from .mprefab_service import MPREFAB_GL_SCOPE, mprefab_placement_poses, resolve_mprefab_ground_z
from .mprefab_viewport_bridge import _poses_to_ghosts_and_mesh, build_mprefab_selection_overlay_3d
from .stock_prop_scale_worker import prewarm_widget_stock_prop_scales
from .tools import EditorTool, Selection, SelectionKind
from .viewport_header_style import StudioDropdownButton

_STACK_GLOW_RGB: tuple[float, float, float] = (0.20, 0.96, 1.00)
_EDGE_GLOW_RGB: tuple[float, float, float] = (1.00, 0.78, 0.24)
_LINE_GLOW_RGB: tuple[float, float, float] = (0.34, 0.94, 0.56)

_PROP_DEFAULT_BOUNDS_BY_KIND: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "crate": ((-32.0, -32.0, 0.0), (32.0, 32.0, 64.0)),
    "barrel": ((-18.0, -18.0, 0.0), (18.0, 18.0, 48.0)),
    "barricade": ((-64.0, -24.0, 0.0), (64.0, 24.0, 56.0)),
    "sandbag": ((-48.0, -20.0, 0.0), (48.0, 20.0, 40.0)),
    "rock_medium": ((-48.0, -48.0, 0.0), (48.0, 48.0, 64.0)),
    "rock_large": ((-96.0, -96.0, 0.0), (96.0, 96.0, 128.0)),
    "cliff_rock": ((-120.0, -120.0, 0.0), (120.0, 120.0, 180.0)),
    "tree": ((-48.0, -48.0, 0.0), (48.0, 48.0, 240.0)),
    "tree_small": ((-36.0, -36.0, 0.0), (36.0, 36.0, 140.0)),
    "bush": ((-32.0, -32.0, 0.0), (32.0, 32.0, 48.0)),
}

_SNAP_MODE_LABELS: tuple[tuple[SnapMode, str, str], ...] = (
    (SnapMode.SMART, "Auto: Stack + Edge", "Automatically stack on top and snap flush edge-to-edge / 90° corners."),
    (SnapMode.STACK_ONLY, "Stack Only (Top Surface)", "Automatically stack on top of props; disable side-to-side magnet."),
    (SnapMode.GRID_ONLY, "Grid Only (No Object Snap)", "Use only Hammer grid snap; disable prop stacking and edge magnets."),
)


def is_ctrl_freehand_active(modifiers: Any = None) -> bool:
    """Return True while Ctrl is held so both Grid Snap and Smart Object Snap bypass cleanly."""

    mods = modifiers if modifiers is not None else QApplication.keyboardModifiers()
    return bool(mods & Qt.KeyboardModifier.ControlModifier)


# ------------------------------------------------------------------ Unified Top-Bar Snap Menu Button


class SnapMenuButton(StudioDropdownButton):
    """Compact 28px Studio dropdown button for Hammer grid steps + Smart Prop Snap mode."""

    grid_changed = Signal(float)
    snap_mode_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._grid_hu: float = DEFAULT_SNAP_GRID_HU
        self._snap_mode: SnapMode = SnapMode.SMART
        self._syncing: bool = False

        self.setCheckable(True)
        self.snap_menu = QMenu(self)
        self.grid_actions: dict[float, QAction] = {}
        self.mode_actions: dict[SnapMode, QAction] = {}

        grid_hdr = QAction("GRID SNAP (HAMMER UNITS)", self.snap_menu)
        grid_hdr.setEnabled(False)
        self.snap_menu.addAction(grid_hdr)

        grid_group = QActionGroup(self.snap_menu)
        grid_group.setExclusive(True)
        for spec in SNAP_STEP_SPECS:
            act = QAction(spec.menu_label, self.snap_menu)
            act.setCheckable(True)
            act.setToolTip(spec.hint)
            act.setStatusTip(spec.hint)
            act.triggered.connect(lambda checked, g=spec.grid_hu: self._on_grid_action(g) if checked else None)
            grid_group.addAction(act)
            self.snap_menu.addAction(act)
            self.grid_actions[spec.grid_hu] = act

        self.snap_menu.addSeparator()
        mode_hdr = QAction("3D PROP SNAP & STACKING", self.snap_menu)
        mode_hdr.setEnabled(False)
        self.snap_menu.addAction(mode_hdr)

        mode_group = QActionGroup(self.snap_menu)
        mode_group.setExclusive(True)
        for mode, label, tip in _SNAP_MODE_LABELS:
            act = QAction(label, self.snap_menu)
            act.setCheckable(True)
            act.setToolTip(tip)
            act.setStatusTip(tip)
            act.triggered.connect(lambda checked, m=mode: self._on_mode_action(m) if checked else None)
            mode_group.addAction(act)
            self.snap_menu.addAction(act)
            self.mode_actions[mode] = act

        self.snap_menu.addSeparator()
        hint_act = QAction("Hold Ctrl = Freehand (temporarily off)", self.snap_menu)
        hint_act.setEnabled(False)
        self.snap_menu.addAction(hint_act)

        self.setMenu(self.snap_menu)
        self._refresh_visuals()

    @property
    def snap_grid_hu(self) -> float:
        return self._grid_hu

    @property
    def snap_mode(self) -> SnapMode:
        return self._snap_mode

    def set_snap_grid(self, grid_hu: float) -> None:
        self._grid_hu = max(0.0, float(grid_hu))
        self._refresh_visuals()

    def set_snap_mode(self, mode: SnapMode) -> None:
        self._snap_mode = mode
        self._refresh_visuals()

    def cycle_grid(self) -> float:
        idx = next((i for i, v in enumerate(SNAP_STEPS_HU) if abs(v - self._grid_hu) < 0.5), 0)
        nxt = SNAP_STEPS_HU[(idx + 1) % len(SNAP_STEPS_HU)]
        self.set_snap_grid(nxt)
        self.grid_changed.emit(nxt)
        return nxt

    def _on_grid_action(self, grid_hu: float) -> None:
        if self._syncing:
            return
        self._grid_hu = float(grid_hu)
        self._refresh_visuals()
        self.grid_changed.emit(self._grid_hu)

    def _on_mode_action(self, mode: SnapMode) -> None:
        if self._syncing:
            return
        self._snap_mode = mode
        self._refresh_visuals()
        self.snap_mode_changed.emit(self._snap_mode)

    def _refresh_visuals(self) -> None:
        self._syncing = True
        try:
            for g, act in self.grid_actions.items():
                act.setChecked(abs(g - self._grid_hu) < 0.5)
            for m, act in self.mode_actions.items():
                act.setChecked(m is self._snap_mode)
            if self._grid_hu > 0.0:
                self.setText(f"Snap: {self._grid_hu:.0f}")
                self.setChecked(True)
            elif self._snap_mode is not SnapMode.GRID_ONLY:
                self.setText("Snap: Auto")
                self.setChecked(True)
            else:
                self.setText("Snap: Off")
                self.setChecked(False)
            mode_txt = {
                SnapMode.SMART: "Auto Stack + Edge",
                SnapMode.STACK_ONLY: "Stack Only",
                SnapMode.GRID_ONLY: "Grid Only",
            }[self._snap_mode]
            grid_txt = "Off" if self._grid_hu <= 0.0 else f"{self._grid_hu:.0f} HU"
            self.setToolTip(
                f"Grid: {grid_txt} · 3D Object Snap: {mode_txt}\n"
                "Click to choose Hammer grid step (4–512 HU) or stacking mode. Hold Ctrl for instant freehand."
            )
        finally:
            self._syncing = False


# ------------------------------------------------------------------ 3D Snap Target Collection & Glow


def _fallback_prop_bounds(kind_id: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return _PROP_DEFAULT_BOUNDS_BY_KIND.get(kind_id, ((-36.0, -36.0, 0.0), (36.0, 36.0, 72.0)))


def _manual_prop_bounds_3d(
    canvas: Any,
    kind_id: str,
    model_path: str | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if model_path:
        cached = canvas.cached_prop_model_bounds(model_path, 0)
        if cached is not None:
            return cached
    return _fallback_prop_bounds(kind_id)


def collect_snap_targets_3d(viewport: Any, field: HeightField | None) -> tuple[PropSnapBox, ...]:
    """Collect oriented 3D snap boxes for placed mprefabs, manual props, and structures (**0 disk I/O**)."""

    targets: list[PropSnapBox] = []
    # 1) Placed Blender .mprefab instances (exact rotated OBBs already computed in RAM)
    for box in viewport.canvas._mprefab_3d.pick_boxes:
        targets.append(
            PropSnapBox(
                target_id=f"mprefab:{box.instance_id}",
                label=box.asset_id,
                kind="mprefab",
                x=float(box.x),
                y=float(box.y),
                world_z=float(box.z),
                yaw_degrees=float(box.yaw_degrees),
                bounds_min_hu=box.bounds_min_hu,
                bounds_max_hu=box.bounds_max_hu,
            )
        )
    state = viewport.controller.draft_state
    # 2) Placed ManualProps (exact StudioMDL bounds from RAM cache when loaded, else kind fallback)
    for prop in state.manual_props:
        bmin, bmax = _manual_prop_bounds_3d(viewport.canvas, prop.kind_id, prop.model_path)
        gz = resolve_mprefab_ground_z(field, prop.x, prop.y, prop.z_offset_hu)
        targets.append(
            PropSnapBox(
                target_id=f"prop:{prop.prop_id}",
                label=prop.kind_id,
                kind="prop",
                x=float(prop.x),
                y=float(prop.y),
                world_z=gz,
                yaw_degrees=float(prop.yaw_degrees),
                bounds_min_hu=bmin,
                bounds_max_hu=bmax,
            )
        )
    # 3) Placed Structures (bunkers, walls, bridges, ramps — exact footprint & height)
    for st in state.structures:
        gz = resolve_mprefab_ground_z(field, st.x, st.y, 0.0)
        hl = max(16.0, float(st.length_hu) * 0.5)
        hw = max(16.0, float(st.width_hu) * 0.5)
        hh = max(16.0, float(st.height_hu))
        targets.append(
            PropSnapBox(
                target_id=f"structure:{st.structure_id}",
                label=st.kind.value,
                kind="structure",
                x=float(st.x),
                y=float(st.y),
                world_z=gz,
                yaw_degrees=float(st.yaw_degrees),
                bounds_min_hu=(-hl, -hw, 0.0),
                bounds_max_hu=(hl, hw, hh),
            )
        )
    return tuple(targets)


def build_snap_contact_mesh(solution: PropSnapSolution | None) -> ColoredMesh | None:
    """Build a crisp glowing 3D frame on the snapped target face (cyan=stack, gold=flush edge)."""

    if solution is None or solution.contact_quad_world is None:
        return None
    q: Quad3D = solution.contact_quad_world
    rgb = (
        _STACK_GLOW_RGB
        if solution.hit_kind in (SnapHitKind.STACK_TOP, SnapHitKind.STACK_CENTER)
        else _EDGE_GLOW_RGB
    )
    chunks: list[np.ndarray] = []
    thick = 6.5
    for i in range(4):
        _append_beam_segment(chunks, q[i], q[(i + 1) % 4], thick, rgb)
    if solution.hit_kind is SnapHitKind.STACK_CENTER:
        cx = sum(p[0] for p in q) * 0.25
        cy = sum(p[1] for p in q) * 0.25
        cz = sum(p[2] for p in q) * 0.25 + 2.0
        span = 14.0
        _append_beam_segment(chunks, (cx - span, cy, cz), (cx + span, cy, cz), 5.0, rgb)
        _append_beam_segment(chunks, (cx, cy - span, cz), (cx, cy + span, cz), 5.0, rgb)
    if not chunks:
        return None
    verts = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
    return ColoredMesh(verts, int(verts.shape[0]))


def _merge_colored_meshes(*meshes: ColoredMesh | None) -> ColoredMesh | None:
    valid = [m.vertices for m in meshes if m is not None and m.vertex_count > 0]
    if not valid:
        return None
    if len(valid) == 1:
        v = np.ascontiguousarray(valid[0], dtype=np.float32)
        return ColoredMesh(v, int(v.shape[0]))
    v = np.ascontiguousarray(np.concatenate(valid, axis=0), dtype=np.float32)
    return ColoredMesh(v, int(v.shape[0]))


# ------------------------------------------------------------------ 3D Smart Snap Controller


class PropSnapController3D:
    """Stateful 3D smart-snap, vertical stacking, line-row builder, and quick-key controller."""

    def __init__(self) -> None:
        self.snap_mode: SnapMode = SnapMode.SMART
        self.line_mode: bool = False
        self.line_start: tuple[Point2D, float, float] | None = None
        self.last_ray: tuple[np.ndarray, np.ndarray] | None = None
        self.last_solution: PropSnapSolution | None = None

    def set_snap_mode(self, mode: SnapMode) -> None:
        self.snap_mode = mode

    def set_line_mode(self, enabled: bool) -> None:
        self.line_mode = bool(enabled)
        if not self.line_mode:
            self.line_start = None

    def cancel_line(self) -> bool:
        if self.line_start is None:
            return False
        self.line_start = None
        return True

    def update_pointer_ray(self, canvas: Any, pos: QPointF) -> None:
        if canvas.width() > 1 and canvas.height() > 1:
            self.last_ray = canvas.camera.ray_from_screen(pos.x(), pos.y(), canvas.width(), canvas.height())
        else:
            self.last_ray = None

    def _terrain_ray_distance(self, canvas: Any, field: HeightField | None, raw_xy: Point2D) -> float:
        if self.last_ray is None or field is None:
            return math.inf
        origin, direction = self.last_ray
        gz = resolve_mprefab_ground_z(field, raw_xy.x, raw_xy.y, 0.0)
        pt = np.array([raw_xy.x, raw_xy.y, gz * canvas.z_scale], dtype=np.float64)
        dist = float((pt - origin) @ direction)
        return dist if dist > 0.0 else math.inf

    def _terrain_z_fn(self, field: HeightField | None) -> Callable[[float, float], float]:
        return lambda x, y: resolve_mprefab_ground_z(field, x, y, 0.0)

    def resolve_for_bounds(
        self,
        viewport: Any,
        field: HeightField | None,
        raw_xy: Point2D,
        *,
        bounds_min_hu: tuple[float, float, float],
        bounds_max_hu: tuple[float, float, float],
        manual_yaw_degrees: float,
        manual_z_offset_hu: float,
        exclude_ids: tuple[str, ...] = (),
        ctrl_bypass: bool | None = None,
    ) -> PropSnapSolution:
        """Resolve smart 3D snap (Ctrl-Free > Stack/Edge > Grid) for any placed or dragged prop."""

        bypass = is_ctrl_freehand_active() if ctrl_bypass is None else bool(ctrl_bypass)
        targets = () if (bypass or self.snap_mode is SnapMode.GRID_ONLY) else collect_snap_targets_3d(viewport, field)
        ray_o = self.last_ray[0] if self.last_ray is not None else None
        ray_d = self.last_ray[1] if self.last_ray is not None else None
        sol = resolve_smart_prop_snap(
            raw_xy,
            terrain_z_fn=self._terrain_z_fn(field),
            src_bounds_min_hu=bounds_min_hu,
            src_bounds_max_hu=bounds_max_hu,
            manual_yaw_degrees=manual_yaw_degrees,
            manual_z_offset_hu=manual_z_offset_hu,
            grid_hu=viewport.snap_grid_hu,
            snap_mode=self.snap_mode,
            ctrl_bypass=bypass,
            targets=targets,
            exclude_ids=exclude_ids,
            ray_origin_world=ray_o,
            ray_direction_world=ray_d,
            z_scale=viewport.canvas.z_scale,
            terrain_ray_distance=self._terrain_ray_distance(viewport.canvas, field, raw_xy),
        )
        clamped = viewport._limit_world(Point2D(sol.x, sol.y))
        if clamped.x != sol.x or clamped.y != sol.y:
            gz = resolve_mprefab_ground_z(field, clamped.x, clamped.y, 0.0)
            sol = replace(sol, x=clamped.x, y=clamped.y, z_offset_hu=sol.world_z - gz)
        self.last_solution = sol
        return sol

    # ------------------------------------------------------------ .mprefab 3D Overlay & Placement

    def _active_mprefab_def(self, viewport: Any) -> Any:
        aid = viewport._mprefab_3d.placement.active_asset_id
        if not aid:
            return None
        return next((d for d in viewport.controller.draft_state.mprefab_definitions if d.asset_id == aid), None)

    def build_mprefab_overlay_3d(
        self,
        viewport: Any,
        field: HeightField | None,
    ) -> tuple[bool, ColoredMesh | None]:
        """Build smart-snapped .mprefab hover, line-row, drag, or selection 3D overlay (0 disk I/O)."""

        bridge = viewport._mprefab_3d
        bridge.active_ghosts = ()
        self.last_solution = None
        state = viewport.controller.draft_state
        water_z = viewport._terrain.water_level_hu if viewport._terrain is not None else None
        has_cached = lambda mp, sk: viewport.canvas.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE)

        # 1) Select+Drag of an existing .mprefab with full live Stack + Flush Edge snapping!
        drag_sel = viewport._drag_selection
        if drag_sel is not None and drag_sel.kind is SelectionKind.MPREFAB and viewport._drag_current_world is not None:
            inst = next((m for m in state.mprefab_instances if m.instance_id == drag_sel.object_id), None)
            defn = next((d for d in state.mprefab_definitions if inst is not None and d.asset_id == inst.asset_id), None)
            if inst is None or defn is None:
                return True, None
            inst_scale = float(getattr(inst, "scale", 1.0))
            bmin_s, bmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, inst_scale)
            sol = self.resolve_for_bounds(
                viewport,
                field,
                viewport._drag_current_world,
                bounds_min_hu=bmin_s,
                bounds_max_hu=bmax_s,
                manual_yaw_degrees=inst.yaw_degrees,
                manual_z_offset_hu=inst.z_offset_hu,
                exclude_ids=(f"mprefab:{inst.instance_id}",),
            )
            poses = mprefab_placement_poses(
                state,
                field,
                inst.asset_id,
                sol.x,
                sol.y,
                sol.yaw_degrees,
                sol.z_offset_hu,
                viewport.symmetry_mode,
                counterpart_asset_id=inst.counterpart_asset_id,
                skin=inst.skin,
                scale=inst_scale,
            )
            ghosts, mesh = _poses_to_ghosts_and_mesh(
                poses, field, has_cached_fn=has_cached, z_scale=viewport.canvas.z_scale, water_level_hu=water_z
            )
            bridge.active_ghosts = ghosts
            return True, _merge_colored_meshes(mesh, build_snap_contact_mesh(sol))

        # 2) Active .mprefab placement (single smart-snap OR 2-click Line/Row batch preview!)
        if bridge.is_placing and viewport.current_tool is EditorTool.PROP:
            defn = self._active_mprefab_def(viewport)
            hover = viewport._hover_world
            if defn is None or hover is None:
                return True, None
            place_scale = float(getattr(bridge.placement, "scale", 1.0))
            pbmin_s, pbmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, place_scale)
            sol = self.resolve_for_bounds(
                viewport,
                field,
                hover,
                bounds_min_hu=pbmin_s,
                bounds_max_hu=pbmax_s,
                manual_yaw_degrees=bridge.placement.yaw_degrees,
                manual_z_offset_hu=bridge.placement.z_offset_hu,
            )
            if self.line_mode and self.line_start is not None:
                start_xy, start_wz, start_yaw = self.line_start
                line_poses = build_snap_line_poses(
                    start_xy,
                    Point2D(sol.x, sol.y),
                    start_world_z=start_wz,
                    terrain_z_fn=self._terrain_z_fn(field),
                    bounds_min_hu=pbmin_s,
                    bounds_max_hu=pbmax_s,
                    base_yaw_degrees=start_yaw,
                    ctrl_bypass=sol.ctrl_bypassed,
                )
                all_poses = []
                for lp in line_poses:
                    all_poses.extend(
                        mprefab_placement_poses(
                            state,
                            field,
                            defn.asset_id,
                            lp.x,
                            lp.y,
                            lp.yaw_degrees,
                            lp.z_offset_hu,
                            viewport.symmetry_mode,
                            scale=place_scale,
                        )
                    )
                ghosts, mesh = _poses_to_ghosts_and_mesh(
                    tuple(all_poses), field, has_cached_fn=has_cached, z_scale=viewport.canvas.z_scale, water_level_hu=water_z
                )
                bridge.active_ghosts = ghosts
                self.last_solution = replace(sol, hud_badge=f"Line: {len(line_poses)}× {defn.asset_id} ({line_poses[0].yaw_degrees:.0f}°)")
                return True, mesh

            poses = mprefab_placement_poses(
                state,
                field,
                defn.asset_id,
                sol.x,
                sol.y,
                sol.yaw_degrees,
                sol.z_offset_hu,
                viewport.symmetry_mode,
                scale=place_scale,
            )
            ghosts, mesh = _poses_to_ghosts_and_mesh(
                poses, field, has_cached_fn=has_cached, z_scale=viewport.canvas.z_scale, water_level_hu=water_z
            )
            bridge.active_ghosts = ghosts
            return True, _merge_colored_meshes(mesh, build_snap_contact_mesh(sol))

        # 3) Selection highlight for selected .mprefab(s)
        if viewport.current_tool is EditorTool.SELECT:
            active_sels = viewport._active_selections_3d()
            if any(s.kind is SelectionKind.MPREFAB for s in active_sels):
                return True, build_mprefab_selection_overlay_3d(state, field, active_sels)

        return False, None

    def handle_press_mprefab_3d(self, viewport: Any, raw_xy: Point2D, modifiers: Any) -> bool:
        """Handle 3D click while placing a Blender .mprefab (single smart-snap or Line/Row)."""

        bridge = viewport._mprefab_3d
        if not bridge.is_placing:
            return False
        defn = self._active_mprefab_def(viewport)
        if defn is None:
            return False
        field = viewport._terrain.heightfield if viewport._terrain is not None else None
        bypass = is_ctrl_freehand_active(modifiers)
        place_scale = float(getattr(bridge.placement, "scale", 1.0))
        pbmin_s, pbmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, place_scale)
        sol = self.resolve_for_bounds(
            viewport,
            field,
            raw_xy,
            bounds_min_hu=pbmin_s,
            bounds_max_hu=pbmax_s,
            manual_yaw_degrees=bridge.placement.yaw_degrees,
            manual_z_offset_hu=bridge.placement.z_offset_hu,
            ctrl_bypass=bypass,
        )
        if self.line_mode:
            if self.line_start is None:
                self.line_start = (Point2D(sol.x, sol.y), sol.world_z, sol.yaw_degrees)
                viewport._emit_status(f"Line start set ({defn.asset_id}) — move mouse & click end point (Esc cancels).")
                viewport._refresh_tool_overlay()
                viewport.context_changed.emit()
                return True
            start_xy, start_wz, start_yaw = self.line_start
            self.line_start = None
            poses: tuple[SnapLinePose, ...] = build_snap_line_poses(
                start_xy,
                Point2D(sol.x, sol.y),
                start_world_z=start_wz,
                terrain_z_fn=self._terrain_z_fn(field),
                bounds_min_hu=pbmin_s,
                bounds_max_hu=pbmax_s,
                base_yaw_degrees=start_yaw,
                ctrl_bypass=bypass,
            )
            placed = viewport._try_result(
                lambda: viewport.controller.add_mprefab_instances_batch(
                    defn.asset_id,
                    tuple((p.x, p.y, p.yaw_degrees, p.z_offset_hu) for p in poses),
                    scale=place_scale,
                    symmetry_mode=viewport.symmetry_mode,
                )
            )
            if placed:
                viewport._emit_status(
                    f"Placed {len(placed)}× {defn.asset_id} row in 3D ({poses[0].yaw_degrees:.0f}°). Ctrl+Z undoes."
                )
                viewport._refresh_tool_overlay()
                viewport.context_changed.emit()
            return True

        inst = viewport._try_result(
            lambda: viewport.controller.add_mprefab_instance(
                defn.asset_id,
                sol.x,
                sol.y,
                yaw_degrees=sol.yaw_degrees,
                z_offset_hu=sol.z_offset_hu,
                scale=place_scale,
                symmetry_mode=viewport.symmetry_mode,
            )
        )
        if inst is not None:
            viewport._set_selection_3d(Selection.mprefab(inst.instance_id))
            note = f" [{sol.hud_badge}]" if sol.hud_badge else ""
            viewport._emit_status(f"Placed {inst.asset_id} (yaw {inst.yaw_degrees:.0f}°){note}. Drag gizmo to move/rotate · R +90° · Ctrl free.")
            viewport._refresh_tool_overlay()
            viewport.context_changed.emit()
        return True

    # ------------------------------------------------------------ Standard ManualProp Smart Snap

    def resolve_manual_prop_3d(
        self,
        viewport: Any,
        field: HeightField | None,
        raw_xy: Point2D,
        *,
        kind_id: str,
        model_path: str | None,
        manual_yaw: float,
        manual_z: float,
        scale: float = 1.0,
        exclude_prop_id: str | None = None,
        ctrl_bypass: bool | None = None,
    ) -> PropSnapSolution:
        bmin, bmax = _manual_prop_bounds_3d(viewport.canvas, kind_id, model_path)
        bmin, bmax = scale_bounds_hu(bmin, bmax, float(scale))
        return self.resolve_for_bounds(
            viewport,
            field,
            raw_xy,
            bounds_min_hu=bmin,
            bounds_max_hu=bmax,
            manual_yaw_degrees=manual_yaw,
            manual_z_offset_hu=manual_z,
            exclude_ids=(f"prop:{exclude_prop_id}",) if exclude_prop_id else (),
            ctrl_bypass=ctrl_bypass,
        )

    def build_manual_prop_hover_overlay_3d(
        self,
        viewport: Any,
        field: HeightField,
        hover: Point2D,
    ) -> ColoredMesh | None:
        """Build smart-snapped/stacked 3D hover ghost + contact glow for standard ManualProp."""

        bar = viewport.tool_options_bar
        prop_scale = float(getattr(bar, "prop_scale", 1.0))
        sol = self.resolve_manual_prop_3d(
            viewport,
            field,
            hover,
            kind_id=bar.prop_kind_id,
            model_path=bar.prop_model_path,
            manual_yaw=bar.prop_yaw_degrees,
            manual_z=bar.prop_z_offset_hu,
            scale=prop_scale,
        )
        mesh = viewport._ghost_gizmo_3d._build_prop_ghosts_overlay(
            viewport,
            field,
            Point2D(sol.x, sol.y),
            kind_id=bar.prop_kind_id,
            variant=bar.prop_variant,
            yaw_degrees=sol.yaw_degrees,
            z_offset_hu=sol.z_offset_hu,
            model_path=bar.prop_model_path,
            symmetry_mode=viewport.symmetry_mode,
            scale=prop_scale,
            tint_rgb=(0.38, 0.90, 0.56),
            line_thickness_hu=7.0,
        )
        return _merge_colored_meshes(mesh, build_snap_contact_mesh(sol))

    def build_manual_prop_drag_overlay_3d(
        self,
        viewport: Any,
        field: HeightField,
        sel: Selection,
        raw_dest: Point2D,
    ) -> ColoredMesh | None:
        """Build smart-snapped/stacked 3D drag ghost + contact glow while moving a ManualProp."""

        try:
            prop = viewport.controller.prop(sel.object_id)
        except StopIteration:
            return None
        prop_scale = float(getattr(prop, "scale", 1.0))
        sol = self.resolve_manual_prop_3d(
            viewport,
            field,
            raw_dest,
            kind_id=prop.kind_id,
            model_path=getattr(prop, "model_path", None),
            manual_yaw=prop.yaw_degrees,
            manual_z=prop.z_offset_hu,
            scale=prop_scale,
            exclude_prop_id=prop.prop_id,
        )
        from core import SymmetryMode

        mesh = viewport._ghost_gizmo_3d._build_prop_ghosts_overlay(
            viewport,
            field,
            Point2D(sol.x, sol.y),
            kind_id=prop.kind_id,
            variant=prop.variant,
            yaw_degrees=sol.yaw_degrees,
            z_offset_hu=sol.z_offset_hu,
            model_path=getattr(prop, "model_path", None),
            symmetry_mode=SymmetryMode.OFF,
            scale=prop_scale,
            tint_rgb=(0.42, 0.92, 0.84),
            line_thickness_hu=7.5,
        )
        return _merge_colored_meshes(mesh, build_snap_contact_mesh(sol))

    def place_manual_prop_3d(self, viewport: Any, raw_xy: Point2D, modifiers: Any) -> bool:
        """Place a standard Empires/HL2 ManualProp with Smart Stacking & Edge Snapping."""

        bar = viewport.tool_options_bar
        field = viewport._terrain.heightfield if viewport._terrain is not None else None
        prop_scale = float(getattr(bar, "prop_scale", 1.0))
        sol = self.resolve_manual_prop_3d(
            viewport,
            field,
            raw_xy,
            kind_id=bar.prop_kind_id,
            model_path=bar.prop_model_path,
            manual_yaw=bar.prop_yaw_degrees,
            manual_z=bar.prop_z_offset_hu,
            scale=prop_scale,
            ctrl_bypass=is_ctrl_freehand_active(modifiers),
        )
        prop = viewport._try_result(
            lambda: viewport.controller.add_manual_prop(
                bar.prop_kind_id,
                sol.x,
                sol.y,
                yaw_degrees=sol.yaw_degrees,
                variant=bar.prop_variant,
                z_offset_hu=sol.z_offset_hu,
                model_path=bar.prop_model_path,
                scale=prop_scale,
                symmetry_mode=viewport.symmetry_mode,
            )
        )
        if prop is not None:
            prewarm_widget_stock_prop_scales(viewport, viewport.controller.state, (prop.prop_id,))
            viewport.toggle_buttons["props"].setChecked(True)
            viewport._set_selection_3d(Selection.prop(prop.prop_id))
            note = f" [{sol.hud_badge}]" if sol.hud_badge else ""
            viewport._emit_status(f"Placed {prop.prop_id} ({bar.prop_kind_id}, yaw {sol.yaw_degrees:.0f}°){note}. R +90° · Ctrl free.")
            return True
        return False

    def commit_single_drag_3d(
        self,
        viewport: Any,
        sel: Selection,
        raw_dest_xy: Point2D,
        modifiers: Any,
    ) -> bool:
        """Commit a smart-snapped/stacked Select+Drag for one .mprefab or ManualProp in 1 Undo step."""

        field = viewport._terrain.heightfield if viewport._terrain is not None else None
        bypass = is_ctrl_freehand_active(modifiers)
        state = viewport.controller.draft_state
        if sel.kind is SelectionKind.MPREFAB:
            inst = next((m for m in state.mprefab_instances if m.instance_id == sel.object_id), None)
            defn = next((d for d in state.mprefab_definitions if inst is not None and d.asset_id == inst.asset_id), None)
            if inst is None or defn is None:
                return False
            sol = self.resolve_for_bounds(
                viewport,
                field,
                raw_dest_xy,
                bounds_min_hu=defn.bounds_min_hu,
                bounds_max_hu=defn.bounds_max_hu,
                manual_yaw_degrees=inst.yaw_degrees,
                manual_z_offset_hu=inst.z_offset_hu,
                exclude_ids=(f"mprefab:{inst.instance_id}",),
                ctrl_bypass=bypass,
            )
            updated = replace(inst, x=sol.x, y=sol.y, yaw_degrees=sol.yaw_degrees, z_offset_hu=sol.z_offset_hu)
            if updated == inst:
                return True
            if viewport._try(lambda: viewport.controller.update_mprefab_instance(updated, symmetry_mode=viewport.symmetry_mode)):
                note = f" [{sol.hud_badge}]" if sol.hud_badge else ""
                viewport._emit_status(f"Moved {inst.asset_id}{note}. Ctrl+Z undoes.")
            return True
        if sel.kind is SelectionKind.PROP:
            try:
                prop = viewport.controller.prop(sel.object_id)
            except StopIteration:
                return False
            sol = self.resolve_manual_prop_3d(
                viewport,
                field,
                raw_dest_xy,
                kind_id=prop.kind_id,
                model_path=prop.model_path,
                manual_yaw=prop.yaw_degrees,
                manual_z=prop.z_offset_hu,
                exclude_prop_id=prop.prop_id,
                ctrl_bypass=bypass,
            )
            updated = replace(prop, x=sol.x, y=sol.y, yaw_degrees=sol.yaw_degrees, z_offset_hu=sol.z_offset_hu)
            if updated == prop:
                return True
            if viewport._try(lambda: viewport.controller.update_prop(updated)):
                note = f" [{sol.hud_badge}]" if sol.hud_badge else ""
                viewport._emit_status(f"Moved {prop.prop_id}{note}. Ctrl+Z undoes.")
            return True
        return False

    # ------------------------------------------------------------ Quick Ergonomic Keys (R / T / PgUp / PgDn)

    def handle_quick_key_3d(self, viewport: Any, key: int, modifiers: Any) -> bool:
        """Handle R (±90°), T (match hovered yaw), and PgUp/PgDn (Z-offset) in 3D."""

        if modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            return False
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)

        # R / Shift+R -> crisp ±90° rotation (ideal for walls & 90° L-corners!)
        if key == int(Qt.Key.Key_R):
            delta = -90.0 if shift else 90.0
            if viewport._mprefab_3d.is_placing and viewport.current_tool is EditorTool.PROP:
                new_yaw = viewport.tool_options_bar.mprefab_placement_chip.nudge_yaw(delta)
                viewport._mprefab_3d.placement.yaw_degrees = new_yaw
                viewport._refresh_tool_overlay()
                viewport.context_changed.emit()
                return True
            if viewport.current_tool is EditorTool.PROP:
                viewport.tool_options_bar.rotate_prop_yaw(delta)
                viewport._refresh_tool_overlay()
                return True
            if viewport.current_tool is EditorTool.STRUCTURE:
                viewport.tool_options_bar.rotate_structure_yaw(delta)
                viewport._refresh_tool_overlay()
                return True
            if viewport.current_tool is EditorTool.SELECT:
                sels = viewport._active_selections_3d()
                mp_sels = tuple(s for s in sels if s.kind is SelectionKind.MPREFAB)
                if mp_sels:
                    viewport._try(lambda: viewport.controller.rotate_mprefab_selections(mp_sels, delta, symmetry_mode=viewport.symmetry_mode))
                    viewport._sync_prop_options()
                    viewport._refresh_tool_overlay()
                    return True
                prop_sels = tuple(s for s in sels if s.kind is SelectionKind.PROP)
                if prop_sels:
                    viewport._try(lambda: viewport.controller.rotate_prop_selections(prop_sels, delta))
                    viewport._sync_prop_options()
                    viewport._refresh_tool_overlay()
                    return True

        # T -> Match yaw of hovered/snapped target prop!
        if key == int(Qt.Key.Key_T) and self.last_solution is not None and self.last_solution.target_id:
            target_yaw = self.last_solution.yaw_degrees
            if viewport._mprefab_3d.is_placing and viewport.current_tool is EditorTool.PROP:
                viewport._mprefab_3d.placement.yaw_degrees = target_yaw
                viewport.tool_options_bar.mprefab_placement_chip.set_active_prefab(
                    viewport._mprefab_3d.placement.active_asset_id, yaw_degrees=target_yaw
                )
                viewport._emit_status(f"Matched orientation ({target_yaw:.0f}°) from {self.last_solution.target_label}.")
                viewport._refresh_tool_overlay()
                return True
            if viewport.current_tool is EditorTool.PROP:
                bar = viewport.tool_options_bar
                bar.set_prop_values(bar.prop_kind_id, bar.prop_variant, target_yaw, bar.prop_z_offset_hu)
                viewport._emit_status(f"Matched orientation ({target_yaw:.0f}°).")
                viewport._refresh_tool_overlay()
                return True

        # PgUp / PgDn -> vertical Z-offset step (±16 HU, or Shift ±4 HU)
        if key in (int(Qt.Key.Key_PageUp), int(Qt.Key.Key_PageDown)):
            dz = (4.0 if shift else 16.0) * (1.0 if key == int(Qt.Key.Key_PageUp) else -1.0)
            if viewport._mprefab_3d.is_placing and viewport.current_tool is EditorTool.PROP:
                new_z = viewport.tool_options_bar.mprefab_placement_chip.nudge_z_offset(dz)
                viewport._mprefab_3d.placement.z_offset_hu = new_z
                viewport._refresh_tool_overlay()
                return True
            if viewport.current_tool is EditorTool.SELECT and viewport.selection is not None and viewport.selection.kind is SelectionKind.MPREFAB:
                inst = next((m for m in viewport.controller.draft_state.mprefab_instances if m.instance_id == viewport.selection.object_id), None)
                if inst is not None:
                    updated = replace(inst, z_offset_hu=float(inst.z_offset_hu) + dz)
                    viewport._try(lambda: viewport.controller.update_mprefab_instance(updated, symmetry_mode=viewport.symmetry_mode))
                    viewport._sync_prop_options()
                    viewport._refresh_tool_overlay()
                    return True
            if viewport.current_tool is EditorTool.SELECT and viewport.selection is not None and viewport.selection.kind is SelectionKind.PROP:
                prop = next((p for p in viewport.controller.draft_state.manual_props if p.prop_id == viewport.selection.object_id), None)
                if prop is not None:
                    updated = replace(prop, z_offset_hu=float(prop.z_offset_hu) + dz)
                    viewport._try(lambda: viewport.controller.update_prop(updated))
                    viewport._sync_prop_options()
                    viewport._refresh_tool_overlay()
                    return True
        return False


__all__ = [
    "PropSnapController3D",
    "SnapMenuButton",
    "build_snap_contact_mesh",
    "collect_snap_targets_3d",
    "is_ctrl_freehand_active",
]
