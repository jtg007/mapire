"""3D sculpt gesture controller and brush-overlay builders extracted from ``ui/viewport_3d.py``.

Owns both:
- :class:`SculptController3D` — procedural 3D terrain sculpt gesture state, live preview
  throttling, stroke building, context-bar formatting, and 3D brush/ramp overlay meshes.
- :class:`VmfSculptSession3D` — VMF-overlay displacement sculpt session state and 3D
  surface brush/block-box overlay mesh builders.

Imports zero ``source.*`` or ``tools.*`` modules.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import time
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from core import (
    HeightField,
    Point2D,
    SculptFalloff,
    SculptKind,
    SculptStroke,
    TerrainResult,
    apply_sculpt_strokes,
    measure_ramp_metrics_on_field,
    plateau_target_height_hu,
    symmetric_points,
)
from core.scene import SceneBackend

from .map_layers import SymmetryMode, probe_terrain_at
from .mesh_3d import ColoredMesh, build_brush_ring_mesh, build_polyline_ribbon_mesh
from .prop_brush_tool import (
    build_sculpt_strokes_symmetric,
    ramp_grade_label,
    ramp_grade_rgb,
)
from .tools import EditorTool


SCULPT_BRUSH_COLORS_RGB: dict[SculptKind, tuple[float, float, float]] = {
    SculptKind.RAISE: (0.96, 0.64, 0.30),
    SculptKind.LOWER: (1.0, 0.42, 0.42),
    SculptKind.FLATTEN: (0.38, 0.78, 0.96),
    SculptKind.SMOOTH: (0.56, 0.90, 0.48),
    SculptKind.PLATEAU: (0.72, 0.57, 1.0),
    SculptKind.RAMP: (0.27, 0.83, 0.51),
    SculptKind.ROUGHEN: (0.91, 0.72, 0.43),
    SculptKind.CLIFF: (0.85, 0.47, 0.34),
}

_SCULPT_MODE_VERBS: dict[SculptKind, str] = {
    SculptKind.RAISE: "raise",
    SculptKind.LOWER: "lower",
    SculptKind.FLATTEN: "flatten",
    SculptKind.SMOOTH: "smooth",
    SculptKind.PLATEAU: "build a flat plateau on",
    SculptKind.ROUGHEN: "add micro-relief to",
    SculptKind.CLIFF: "carve a cliff escarpment along",
}


def compute_strokes_aabb(
    strokes: Sequence[SculptStroke],
    *,
    pad_hu: float = 128.0,
) -> tuple[float, float, float, float] | None:
    """Return ``(min_x, min_y, max_x, max_y)`` covering every stroke expanded by ``radius_hu + pad_hu``."""

    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf
    extra = float(pad_hu)
    for stroke in strokes:
        if not stroke.points:
            continue
        expand = max(0.0, float(stroke.radius_hu)) + extra
        xs = [float(p.x) for p in stroke.points]
        ys = [float(p.y) for p in stroke.points]
        min_x = min(min_x, min(xs) - expand)
        min_y = min(min_y, min(ys) - expand)
        max_x = max(max_x, max(xs) + expand)
        max_y = max(max_y, max(ys) + expand)
    if not math.isfinite(min_x):
        return None
    return (min_x, min_y, max_x, max_y)


class SculptController3D(QObject):
    """Procedural 3D terrain sculpt gesture controller and live preview updater."""

    preview_ready = Signal(object)  # HeightField

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        get_terrain: Callable[[], TerrainResult | None],
        get_options: Callable[[], Any],
        get_symmetry_mode: Callable[[], SymmetryMode],
    ) -> None:
        super().__init__(parent)
        self._get_terrain = get_terrain
        self._get_options = get_options
        self._get_symmetry_mode = get_symmetry_mode

        self.points: list[Point2D] | None = None
        self.target_height_hu: float | None = None
        self.working_values: np.ndarray | None = None
        self.applied_count: int = 0
        self.preview_heightfield: HeightField | None = None
        self.last_affected_aabb: tuple[float, float, float, float] | None = None
        self.needs_overlay_refresh: bool = False
        self._last_preview_ts: float = 0.0
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self.flush_preview)

    @property
    def is_active(self) -> bool:
        return self.points is not None

    def build_strokes(
        self,
        points: list[Point2D],
        target_height_hu: float | None,
    ) -> tuple[SculptStroke, ...]:
        opts = self._get_options()
        return build_sculpt_strokes_symmetric(
            opts.sculpt_kind,
            points,
            opts.sculpt_radius_hu,
            opts.sculpt_strength,
            target_height_hu,
            self._get_symmetry_mode(),
            falloff=opts.sculpt_falloff,
        )

    def begin_stroke(self, world: Point2D) -> bool:
        """Start a procedural 3D sculpt gesture. Returns False when no terrain exists."""

        terrain = self._get_terrain()
        if terrain is None:
            return False
        opts = self._get_options()
        target_h: float | None = None
        if opts.sculpt_kind is SculptKind.FLATTEN:
            probe = probe_terrain_at(terrain, world.x, world.y)
            target_h = probe.z_hu if probe is not None else 0.0
        elif opts.sculpt_kind is SculptKind.PLATEAU:
            probe = probe_terrain_at(terrain, world.x, world.y)
            ground_z = probe.z_hu if probe is not None else 0.0
            target_h = plateau_target_height_hu(
                ground_z,
                opts.sculpt_strength,
                water_level_hu=terrain.water_level_hu,
            )
        self.preview_timer.stop()
        self.points = [world]
        self.target_height_hu = target_h
        self.working_values = None
        self.applied_count = 0
        self.preview_heightfield = None
        self.last_affected_aabb = None
        self.needs_overlay_refresh = False
        self._last_preview_ts = 0.0
        if opts.sculpt_kind not in (SculptKind.RAMP, SculptKind.CLIFF):
            self.schedule_preview()
        return True

    def update_stroke(self, world: Point2D) -> tuple[bool, bool]:
        """Advance an active procedural sculpt gesture.

        Returns ``(handled, emit_context_changed)``.
        """

        if self.points is None:
            self.needs_overlay_refresh = False
            return (False, False)
        self.needs_overlay_refresh = True
        opts = self._get_options()
        if opts.sculpt_kind is SculptKind.RAMP:
            if len(self.points) == 1:
                self.points.append(world)
            else:
                self.points[1] = world
            self.schedule_preview()
            return (True, True)
        last = self.points[-1]
        min_step = max(40.0, opts.sculpt_radius_hu * 0.14)
        if math.hypot(world.x - last.x, world.y - last.y) >= min_step:
            self.points.append(world)
            self.schedule_preview()
        return (True, False)

    def schedule_preview(self) -> None:
        terrain = self._get_terrain()
        if terrain is None or not self.points:
            return
        now = time.monotonic()
        if self._last_preview_ts > 0.0 and (now - self._last_preview_ts) < 0.015:
            if not self.preview_timer.isActive():
                self.preview_timer.start(16)
            return
        self.flush_preview()

    def flush_preview(self) -> HeightField | None:
        terrain = self._get_terrain()
        if terrain is None or not self.points:
            return None
        self._last_preview_ts = time.monotonic()
        hf = terrain.heightfield
        strokes = self.build_strokes(self.points, self.target_height_hu)
        new_vals = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, strokes)
        cur_aabb = compute_strokes_aabb(strokes)
        prev_aabb = self.last_affected_aabb
        if cur_aabb is not None and prev_aabb is not None:
            self.last_affected_aabb = (
                min(prev_aabb[0], cur_aabb[0]),
                min(prev_aabb[1], cur_aabb[1]),
                max(prev_aabb[2], cur_aabb[2]),
                max(prev_aabb[3], cur_aabb[3]),
            )
        elif cur_aabb is not None:
            self.last_affected_aabb = cur_aabb
        preview_hf = HeightField(
            values=new_vals,
            world_width_hu=hf.world_width_hu,
            world_height_hu=hf.world_height_hu,
            grid_width=hf.grid_width,
            grid_height=hf.grid_height,
            origin_x_hu=hf.origin_x_hu,
            origin_y_hu=hf.origin_y_hu,
            unsculpted_values=hf.unsculpted_values,
        )
        self.preview_heightfield = preview_hf
        self.needs_overlay_refresh = False
        self.preview_ready.emit(preview_hf)
        return preview_hf

    def finish_stroke(self) -> tuple[tuple[SculptStroke, ...] | None, str | None]:
        """Finalize an active sculpt stroke and clear gesture state.

        Returns ``(strokes, error_status)``. If no sculpt stroke was active, returns
        ``(None, None)``.
        """

        if self.points is None:
            return (None, None)
        self.preview_timer.stop()
        points = self.points
        target_h = self.target_height_hu
        self.points = None
        self.target_height_hu = None
        self.working_values = None
        self.applied_count = 0
        self.preview_heightfield = None
        self.last_affected_aabb = None
        self.needs_overlay_refresh = False
        opts = self._get_options()
        if opts.sculpt_kind in (SculptKind.RAMP, SculptKind.CLIFF) and len(points) < 2:
            return ((), "Drag along the desired line to shape a ramp or cliff.")
        return (self.build_strokes(points, target_h), None)

    def cancel(self) -> bool:
        """Cancel an active procedural sculpt gesture. Returns True if one was active."""

        self.preview_timer.stop()
        had_preview = self.points is not None or self.preview_heightfield is not None
        self.points = None
        self.target_height_hu = None
        self.working_values = None
        self.applied_count = 0
        self.preview_heightfield = None
        self.last_affected_aabb = None
        self.needs_overlay_refresh = False
        return had_preview


def format_sculpt_context_html(
    tool: EditorTool,
    kind: SculptKind,
    radius_hu: float,
    *,
    points: list[Point2D] | None,
    terrain: TerrainResult | None,
    cam_hint: str,
    gesture: bool,
) -> tuple[EditorTool, str, bool]:
    """Return ``(tool, html, active_gesture)`` for the 3D viewport context banner."""

    if kind is SculptKind.RAMP:
        if points and len(points) >= 2 and terrain is not None:
            metrics = measure_ramp_metrics_on_field(terrain.heightfield, points[0], points[-1])
            return (
                tool,
                f"<b>3D Ramp A→B:</b> {ramp_grade_label(metrics)} · Release to grade · <b>Esc</b> cancel",
                True,
            )
        return (
            tool,
            f"<b>Click A and drag to B</b> to grade a tank-drivable ramp (width {radius_hu * 2:.0f}) · Green ≤20°, Yellow 20–28°, Red &gt;28° · {cam_hint}",
            gesture,
        )
    mode_verb = _SCULPT_MODE_VERBS.get(kind, "sculpt")
    return (
        tool,
        f"<b>Left-drag</b> to <b>{mode_verb}</b> terrain (size {radius_hu:.0f}) · <b>[ / ]</b> size · {cam_hint}",
        gesture,
    )


def build_sculpt_overlay_mesh_3d(
    field: HeightField,
    *,
    hover: Point2D,
    radius_hu: float,
    kind: SculptKind,
    symmetry_mode: SymmetryMode,
    water_level_hu: float | None,
    points: list[Point2D] | None,
    terrain: TerrainResult | None,
    falloff: SculptFalloff = SculptFalloff.SOFT,
    z_scale: float = 1.0,
) -> tuple[ColoredMesh, str | None]:
    """Build the 3D sculpt brush ring or ramp ribbon mesh plus optional HUD hint text."""

    inv_z = 1.0 / max(1.0, float(z_scale))
    if kind is SculptKind.RAMP and points and len(points) >= 2 and terrain is not None:
        a_pt, b_pt = points[0], points[-1]
        metrics = measure_ramp_metrics_on_field(terrain.heightfield, a_pt, b_pt)
        rgb = ramp_grade_rgb(metrics.grade_class)
        mesh = build_polyline_ribbon_mesh(
            field,
            ((a_pt.x, a_pt.y), (b_pt.x, b_pt.y)),
            rgb,
            half_width_hu=max(48.0, radius_hu * 0.56),
            z_offset_hu=26.0 * inv_z,
        )
        return (mesh, f"3D Ramp A→B: {ramp_grade_label(metrics)}")
    rgb = SCULPT_BRUSH_COLORS_RGB.get(kind, (0.96, 0.64, 0.30))
    if falloff is SculptFalloff.SHARP:
        plateau_cap_frac = 0.84
    elif falloff is SculptFalloff.LINEAR:
        plateau_cap_frac = 0.72
    else:
        plateau_cap_frac = 0.62
    rings: list[tuple[float, float, float, tuple[float, float, float]]] = [(hover.x, hover.y, radius_hu, rgb)]
    if kind is SculptKind.PLATEAU:
        rings.append((hover.x, hover.y, radius_hu * plateau_cap_frac, (0.86, 0.76, 1.0)))
    dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
    for mp in symmetric_points(hover, symmetry_mode):
        rings.append((mp.x, mp.y, radius_hu, dim))
        if kind is SculptKind.PLATEAU:
            rings.append((mp.x, mp.y, radius_hu * plateau_cap_frac, dim))
    return (build_brush_ring_mesh(field, tuple(rings), min_z_hu=water_level_hu, z_scale=z_scale), None)


class VmfSculptSession3D:
    """State holder for live VMF-overlay displacement sculpting inside ``_GLCanvas3D``."""

    def __init__(self) -> None:
        self.active: bool = False
        self.mode: str = "raise"
        self.radius: float = 1024.0
        self.strength: float = 96.0
        self.target_z: float | None = None
        self.last_xy: tuple[float, float] | None = None

    def begin(
        self,
        hit_xyz: tuple[float, float, float],
        *,
        mode: str,
        radius: float,
        strength: float,
    ) -> tuple[str, float, float, float, float, float | None]:
        """Start a VMF displacement sculpt stroke and return the initial dab payload."""

        if mode == "plateau":
            target_z: float | None = float(hit_xyz[2] + max(48.0, strength * 1.5))
        elif mode == "flatten":
            target_z = float(hit_xyz[2])
        else:
            target_z = None
        self.active = True
        self.mode = mode
        self.radius = radius
        self.strength = strength
        self.target_z = target_z
        self.last_xy = (hit_xyz[0], hit_xyz[1])
        dab_str = strength * 0.45 if mode in ("raise", "lower", "alpha_raise", "alpha_lower") else strength
        return (mode, hit_xyz[0], hit_xyz[1], radius, dab_str, target_z)

    def drag(
        self,
        hit_xyz: tuple[float, float, float],
    ) -> tuple[str, float, float, float, float, float | None] | None:
        """Advance an active VMF sculpt stroke; returns a dab payload when step threshold is met."""

        if not self.active:
            return None
        step = max(24.0, self.radius * 0.22)
        lx, ly = self.last_xy or (hit_xyz[0] + step * 2.0, hit_xyz[1])
        if math.hypot(hit_xyz[0] - lx, hit_xyz[1] - ly) < step:
            return None
        self.last_xy = (hit_xyz[0], hit_xyz[1])
        dab_str = (
            self.strength * 0.35
            if self.mode in ("raise", "lower", "alpha_raise", "alpha_lower")
            else self.strength
        )
        return (self.mode, hit_xyz[0], hit_xyz[1], self.radius, dab_str, self.target_z)

    def reset(self) -> bool:
        """Clear VMF sculpt state. Returns True if a stroke was active."""

        was_active = self.active
        self.active = False
        self.last_xy = None
        self.target_z = None
        return was_active


def build_vmf_brush_overlay_mesh(
    backend: SceneBackend | None,
    *,
    edit_tool: EditorTool,
    hover_xyz: tuple[float, float, float] | None,
    block_box_start_xyz: tuple[float, float, float] | None,
    block_box_curr_xyz: tuple[float, float, float] | None,
    brush_params: tuple[str, float, float, float],
    walkability_params: tuple[str, float, bool],
    append_aabb_box: Callable[
        [list[np.ndarray], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
        None,
    ],
) -> ColoredMesh | None:
    """Build the 3D VMF-overlay brush ring or block-box preview mesh."""

    if backend is None or backend.capabilities.supports_procedural_generation:
        return None
    if edit_tool is EditorTool.WALKABILITY_ZONE and block_box_start_xyz is not None:
        p0 = block_box_start_xyz
        p1 = block_box_curr_xyz or p0
        _wmode, _wrad, full_h = walkability_params
        b = backend.surface.bounds
        lo_x, hi_x = min(p0[0], p1[0]), max(p0[0], p1[0])
        lo_y, hi_y = min(p0[1], p1[1]), max(p0[1], p1[1])
        if (hi_x - lo_x) < 16.0:
            cx = 0.5 * (lo_x + hi_x)
            lo_x, hi_x = cx - 8.0, cx + 8.0
        if (hi_y - lo_y) < 16.0:
            cy = 0.5 * (lo_y + hi_y)
            lo_y, hi_y = cy - 8.0, cy + 8.0
        z0 = float(b.min_z) - 32.0 if full_h else (float(p0[2]) - 16.0)
        z1 = max(float(b.max_z) + 128.0, float(p0[2]) + 512.0)
        chunks: list[np.ndarray] = []
        append_aabb_box(chunks, (lo_x, lo_y, z0), (hi_x, hi_y, z1), (0.98, 0.36, 0.58))
        stacked = np.vstack(chunks)
        return ColoredMesh(stacked, int(stacked.shape[0]))
    if (
        hover_xyz is None
        or edit_tool
        not in (
            EditorTool.SCULPT,
            EditorTool.WALKABILITY_ZONE,
            EditorTool.BUILD_PLOT,
            EditorTool.BE_BASE,
            EditorTool.NF_BASE,
            EditorTool.RESOURCE,
        )
    ):
        return None
    mode, radius, _strength, plot_r = brush_params
    if edit_tool is EditorTool.WALKABILITY_ZONE:
        wmode, wrad, _full_h = walkability_params
        cx, cy, cz = hover_xyz
        if wmode == "block":
            band = max(14.0, wrad * 0.05)
            z_ring = cz + 18.0
            cr, cg, cb = (0.96, 0.34, 0.56)
            outer = ((cx - wrad, cy - wrad), (cx + wrad, cy - wrad), (cx + wrad, cy + wrad), (cx - wrad, cy + wrad))
            ri = max(8.0, wrad - band)
            inner = ((cx - ri, cy - ri), (cx + ri, cy - ri), (cx + ri, cy + ri), (cx - ri, cy + ri))
            rows_sq: list[tuple[float, ...]] = []
            for i in range(4):
                j = (i + 1) % 4
                a0 = (inner[i][0], inner[i][1], z_ring)
                a1 = (outer[i][0], outer[i][1], z_ring)
                b1 = (outer[j][0], outer[j][1], z_ring)
                b0 = (inner[j][0], inner[j][1], z_ring)
                for tri in ((a0, a1, b1), (a0, b1, b0)):
                    for pt in tri:
                        rows_sq.append((pt[0], pt[1], pt[2], 0.0, 0.0, 1.0, cr, cg, cb))
            arr = np.asarray(rows_sq, dtype=np.float32)
            return ColoredMesh(arr, int(arr.shape[0]))
        r = wrad
        rgb = (0.30, 0.79, 0.94)
    elif edit_tool is EditorTool.SCULPT:
        r = radius
        rgb = (
            (0.95, 0.56, 0.24)
            if mode == "raise"
            else (0.36, 0.66, 0.98)
            if mode == "lower"
            else (0.46, 0.90, 0.64)
            if mode == "flatten"
            else (0.86, 0.80, 0.42)
            if mode == "smooth"
            else (0.88, 0.54, 0.96)
        )
    elif edit_tool is EditorTool.BUILD_PLOT:
        r = plot_r
        rgb = (0.36, 0.84, 0.96)
    elif edit_tool is EditorTool.BE_BASE:
        r = 420.0
        rgb = (0.30, 0.64, 1.0)
    elif edit_tool is EditorTool.NF_BASE:
        r = 420.0
        rgb = (1.0, 0.38, 0.38)
    else:
        r = 220.0
        rgb = (0.38, 0.88, 0.60)
    cx, cy, cz = hover_xyz
    segs = 32
    band = max(14.0, r * 0.045)
    r_in = max(8.0, r - band)
    r_out = r + band
    rows: list[tuple[float, ...]] = []
    pts_in: list[tuple[float, float, float]] = []
    pts_out: list[tuple[float, float, float]] = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        ca, sa = math.cos(ang), math.sin(ang)
        ix, iy = cx + ca * r_in, cy + sa * r_in
        ox, oy = cx + ca * r_out, cy + sa * r_out
        hi = backend.surface.sample_ground(ox, oy, ref_z=cz)
        z_ring = (float(hi.z) if hi is not None else cz) + 20.0
        pts_in.append((ix, iy, z_ring))
        pts_out.append((ox, oy, z_ring))
    cr, cg, cb = rgb
    for i in range(segs):
        j = (i + 1) % segs
        a0, a1, b1, b0 = pts_in[i], pts_out[i], pts_out[j], pts_in[j]
        for tri in ((a0, a1, b1), (a0, b1, b0)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, cr, cg, cb))
    arr = np.asarray(rows, dtype=np.float32)
    return ColoredMesh(arr, int(arr.shape[0]))


__all__ = [
    "SCULPT_BRUSH_COLORS_RGB",
    "SculptController3D",
    "VmfSculptSession3D",
    "build_sculpt_overlay_mesh_3d",
    "build_vmf_brush_overlay_mesh",
    "compute_strokes_aabb",
    "format_sculpt_context_html",
]
