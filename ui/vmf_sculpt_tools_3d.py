"""3D VMF sculpt/paint gesture & overlay helpers for full brush parity (VMF 3b/3c).

Extracted into a focused < 1,000-line module with zero ``source.*`` or ``tools.*`` imports
so both ``ui/viewport_3d.py`` (<= 7,350) and ``ui/sculpt_controller_3d.py`` (< 1,000) stay
strictly below their line-count ratchets.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from core import Point2D, RAMP_DECK_WIDTH_FRACTION, TexturePaintMode, map_zone_spec
from core.scene import SceneBackend, SurfaceHit, measure_vmf_ramp_metrics
from PySide6.QtCore import Qt

from .mesh_3d import ColoredMesh
from .prop_brush_tool import ramp_grade_label, ramp_grade_rgb
from .sculpt_controller_3d import build_vmf_brush_overlay_mesh
from .tools import EditorTool
from .vmf_route_edit_2d import vmf_paint_mode_from_bar
from .vmf_viewport_3d_controller import pick_vmf_non_entity_3d

_POLYLINE_SCULPT_MODES = frozenset(("ramp", "cliff", "roughen"))


class VmfSculpt3DSessionController:
    """Manages 3D VMF displacement sculpt & ``TEXTURE_PAINT`` gestures (dab & polyline modes)."""

    def __init__(self) -> None:
        self.active: bool = False
        self.mode: str = "raise"
        self.radius: float = 1024.0
        self.strength: float = 96.0
        self.falloff: str = "soft"
        self.target_z: float | None = None
        self.last_xy: tuple[float, float] | None = None
        self.points: list[tuple[float, float]] = []

    def begin(
        self,
        hit_xyz: tuple[float, float, float],
        *,
        mode: str,
        radius: float,
        strength: float,
        falloff: str = "soft",
    ) -> tuple[str, tuple[Any, ...]] | None:
        """Start a 3D VMF sculpt/paint gesture.

        Returns ``('dab', (mode, x, y, radius, strength, target_z, falloff))`` for dab modes,
        ``('stroke', (mode, points, radius, strength, target_z, falloff))`` for immediate polyline
        preview (``roughen``), or ``None`` for 2-point gestures awaiting drag (``ramp``/``cliff``).
        """
        m = str(mode).strip().lower()
        if m == "plateau":
            target_z: float | None = float(hit_xyz[2] + max(48.0, float(strength) * 1.5))
        elif m == "flatten":
            target_z = float(hit_xyz[2])
        else:
            target_z = None

        self.active = True
        self.mode = m
        self.radius = float(radius)
        self.strength = float(strength)
        self.falloff = str(falloff or "soft").strip().lower()
        self.target_z = target_z
        self.last_xy = (float(hit_xyz[0]), float(hit_xyz[1]))
        self.points = [(float(hit_xyz[0]), float(hit_xyz[1]))]

        if m in ("ramp", "cliff"):
            return None
        if m == "roughen":
            return ("stroke", (m, tuple(self.points), self.radius, self.strength, self.target_z, self.falloff))
        dab_str = self.strength * 0.45 if m in ("raise", "lower", "alpha_raise", "alpha_lower") else self.strength
        return ("dab", (m, hit_xyz[0], hit_xyz[1], self.radius, dab_str, self.target_z, self.falloff))

    def drag(self, hit_xyz: tuple[float, float, float]) -> tuple[str, tuple[Any, ...]] | None:
        """Advance an active 3D VMF sculpt/paint gesture."""
        if not self.active:
            return None
        px, py = float(hit_xyz[0]), float(hit_xyz[1])
        if self.mode == "ramp":
            if len(self.points) == 1:
                self.points.append((px, py))
            else:
                self.points[1] = (px, py)
            self.last_xy = (px, py)
            if math.hypot(self.points[1][0] - self.points[0][0], self.points[1][1] - self.points[0][1]) < 16.0:
                return None
            return ("stroke", (self.mode, tuple(self.points), self.radius, self.strength, self.target_z, self.falloff))

        step = max(24.0, self.radius * 0.22)
        lx, ly = self.last_xy or (px + step * 2.0, py)
        if math.hypot(px - lx, py - ly) < step:
            return None
        self.last_xy = (px, py)
        self.points.append((px, py))
        if self.mode in ("cliff", "roughen"):
            if self.mode == "cliff" and len(self.points) < 2:
                return None
            return ("stroke", (self.mode, tuple(self.points), self.radius, self.strength, self.target_z, self.falloff))

        dab_str = (
            self.strength * 0.35
            if self.mode in ("raise", "lower", "alpha_raise", "alpha_lower")
            else self.strength
        )
        return ("dab", (self.mode, px, py, self.radius, dab_str, self.target_z, self.falloff))

    def reset(self) -> bool:
        was = self.active
        self.active = False
        self.last_xy = None
        self.target_z = None
        self.points.clear()
        return was


def resolve_vmf_3d_brush_spec(bar: Any, tool: EditorTool) -> tuple[str, float, float, str]:
    """Return ``(mode, radius_hu, strength, falloff)`` for 3D VMF sculpt or ``TEXTURE_PAINT``."""
    if tool is EditorTool.TEXTURE_PAINT:
        return (
            vmf_paint_mode_from_bar(bar),
            float(bar.texture_paint_radius_hu),
            float(bar.texture_paint_strength * 100.0),
            "soft",
        )
    return (
        str(bar.vmf_sculpt_mode),
        float(bar.sculpt_radius_hu),
        float(bar.vmf_sculpt_strength),
        str(bar.sculpt_falloff.value),
    )


def build_vmf_3d_overlay_with_parity(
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
    sculpt_session: VmfSculpt3DSessionController | None = None,
    paint_mode: str = "alpha_raise",
    paint_radius_hu: float = 768.0,
    zone_rgb: tuple[float, float, float] = (0.98, 0.36, 0.58),
    vmf_poly_points: Sequence[tuple[float, float, float]] = (),
    draw_shape: str = "box",
    prop_spray_radius_hu: float | None = None,
    structure_preview: tuple[float, float, float, float] | None = None,
) -> tuple[ColoredMesh | None, str | None]:
    """Build 3D VMF brush ring, ramp/cliff polyline ribbon, or paint brush ring + optional HUD text."""
    if backend is None or backend.capabilities.supports_procedural_generation:
        return None, None

    # 1) Live 3D Ramp A->B ribbon with tank climbability grade color
    if (
        edit_tool is EditorTool.SCULPT
        and sculpt_session is not None
        and sculpt_session.active
        and sculpt_session.mode == "ramp"
        and len(sculpt_session.points) >= 2
    ):
        a_xy, b_xy = sculpt_session.points[0], sculpt_session.points[-1]
        metrics = measure_vmf_ramp_metrics(backend.surface, a_xy, b_xy)
        rgb = ramp_grade_rgb(metrics.grade_class)
        mesh = _build_surface_ribbon_3d(
            backend, (a_xy, b_xy), rgb, half_width_hu=max(48.0, sculpt_session.radius * RAMP_DECK_WIDTH_FRACTION)
        )
        return mesh, f"3D VMF Ramp A→B: {ramp_grade_label(metrics)}"

    # 2) Live 3D Cliff directed polyline ribbon
    if (
        edit_tool is EditorTool.SCULPT
        and sculpt_session is not None
        and sculpt_session.active
        and sculpt_session.mode == "cliff"
        and len(sculpt_session.points) >= 2
    ):
        mesh = _build_surface_ribbon_3d(
            backend, sculpt_session.points, (0.85, 0.47, 0.34), half_width_hu=max(32.0, sculpt_session.radius * 0.22)
        )
        return mesh, "3D VMF Cliff escarpment · Release to commit"

    # 3) TEXTURE_PAINT brush ring on 3D VMF surface
    if edit_tool is EditorTool.TEXTURE_PAINT and hover_xyz is not None:
        rgb_map = {
            "alpha_raise": (0.77, 0.55, 1.0),
            "alpha_lower": (0.42, 0.92, 0.84),
            "alpha_reset": (0.62, 0.68, 0.74),
        }
        rgb = rgb_map.get(paint_mode, (0.77, 0.55, 1.0))
        return _build_surface_ring_3d(backend, hover_xyz, float(paint_radius_hu), rgb), None

    # 3b) PROP spray-cluster radius ring on 3D VMF surface
    if edit_tool is EditorTool.PROP and hover_xyz is not None and prop_spray_radius_hu is not None:
        return _build_surface_ring_3d(backend, hover_xyz, float(prop_spray_radius_hu), (0.36, 0.78, 0.45)), None

    # 3c) STRUCTURE / func_instance rotated footprint ribbon on 3D VMF surface
    if edit_tool is EditorTool.STRUCTURE and hover_xyz is not None and structure_preview is not None:
        l_hu, w_hu, _h_hu, yaw_deg = structure_preview
        return _build_rotated_footprint_ring_3d(backend, hover_xyz, l_hu, w_hu, yaw_deg, (0.42, 0.92, 0.84)), None

    # 4) Delegate remaining VMF tools to existing builder
    mesh = build_vmf_brush_overlay_mesh(
        backend,
        edit_tool=edit_tool,
        hover_xyz=hover_xyz,
        block_box_start_xyz=block_box_start_xyz,
        block_box_curr_xyz=block_box_curr_xyz,
        brush_params=brush_params,
        walkability_params=walkability_params,
        append_aabb_box=append_aabb_box,
        zone_rgb=zone_rgb,
        vmf_poly_points=vmf_poly_points,
        draw_shape=draw_shape,
    )
    return mesh, None


def _build_surface_ring_3d(
    backend: SceneBackend,
    center_xyz: tuple[float, float, float],
    radius_hu: float,
    rgb: tuple[float, float, float],
) -> ColoredMesh:
    cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    r = max(24.0, float(radius_hu))
    segs = 32
    band = max(14.0, r * 0.045)
    r_in = max(8.0, r - band)
    r_out = r + band
    pts_in: list[tuple[float, float, float]] = []
    pts_out: list[tuple[float, float, float]] = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        ca, sa = math.cos(ang), math.sin(ang)
        ox, oy = cx + ca * r_out, cy + sa * r_out
        hi = backend.surface.sample_ground(ox, oy, ref_z=cz)
        z_ring = (float(hi.z) if hi is not None else cz) + 20.0
        pts_in.append((cx + ca * r_in, cy + sa * r_in, z_ring))
        pts_out.append((ox, oy, z_ring))
    cr, cg, cb = rgb
    rows: list[tuple[float, ...]] = []
    for i in range(segs):
        j = (i + 1) % segs
        a0, a1, b1, b0 = pts_in[i], pts_out[i], pts_out[j], pts_in[j]
        for tri in ((a0, a1, b1), (a0, b1, b0)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, cr, cg, cb))
    arr = np.asarray(rows, dtype=np.float32)
    return ColoredMesh(arr, int(arr.shape[0]))


def _build_rotated_footprint_ring_3d(
    backend: SceneBackend,
    center_xyz: tuple[float, float, float],
    length_hu: float,
    width_hu: float,
    yaw_degrees: float,
    rgb: tuple[float, float, float],
) -> ColoredMesh:
    """Build a surface-following rotated rectangular perimeter + forward arrow for VMF Structure preview."""
    cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    hl = max(24.0, 0.5 * float(length_hu))
    hw = max(24.0, 0.5 * float(width_hu))
    rad = math.radians(float(yaw_degrees))
    c, s = math.cos(rad), math.sin(rad)

    def _world_pt(lx: float, ly: float) -> tuple[float, float, float]:
        wx, wy = cx + lx * c - ly * s, cy + lx * s + ly * c
        hi = backend.surface.sample_ground(wx, wy, ref_z=cz)
        return (wx, wy, (float(hi.z) if hi is not None else cz) + 22.0)

    outer = (_world_pt(-hl, -hw), _world_pt(hl, -hw), _world_pt(hl, hw), _world_pt(-hl, hw))
    band = max(12.0, min(hl, hw) * 0.12)
    il, iw = max(8.0, hl - band), max(8.0, hw - band)
    inner = (_world_pt(-il, -iw), _world_pt(il, -iw), _world_pt(il, iw), _world_pt(-il, iw))
    cr, cg, cb = rgb
    rows: list[tuple[float, ...]] = []
    for i in range(4):
        j = (i + 1) % 4
        a0, a1, b1, b0 = inner[i], outer[i], outer[j], inner[j]
        for tri in ((a0, a1, b1), (a0, b1, b0)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, cr, cg, cb))
    # Forward-facing indicator stripe along +X local axis
    f0, f1 = _world_pt(0.0, -band * 0.4), _world_pt(hl + band * 1.4, -band * 0.4)
    f2, f3 = _world_pt(hl + band * 1.4, band * 0.4), _world_pt(0.0, band * 0.4)
    for tri in ((f0, f1, f2), (f0, f2, f3)):
        for p in tri:
            rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, 1.0, 0.90, 0.43))
    arr = np.asarray(rows, dtype=np.float32)
    return ColoredMesh(arr, int(arr.shape[0]))


def _build_surface_ribbon_3d(
    backend: SceneBackend,
    points_xy: Sequence[tuple[float, float]],
    rgb: tuple[float, float, float],
    *,
    half_width_hu: float = 96.0,
) -> ColoredMesh | None:
    if len(points_xy) < 2:
        return None
    cr, cg, cb = rgb
    hw = max(16.0, float(half_width_hu))
    rows: list[tuple[float, ...]] = []
    for i in range(len(points_xy) - 1):
        ax, ay = float(points_xy[i][0]), float(points_xy[i][1])
        bx, by = float(points_xy[i + 1][0]), float(points_xy[i + 1][1])
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 1.0:
            continue
        nx, ny = -(by - ay) / seg_len, (bx - ax) / seg_len
        steps = max(2, min(20, int(math.ceil(seg_len / 192.0))))
        for s in range(steps):
            t0, t1 = s / float(steps), (s + 1) / float(steps)
            p0x, p0y = ax + (bx - ax) * t0, ay + (by - ay) * t0
            p1x, p1y = ax + (bx - ax) * t1, ay + (by - ay) * t1
            h0 = backend.surface.sample_ground(p0x, p0y)
            h1 = backend.surface.sample_ground(p1x, p1y)
            z0 = (float(h0.z) if h0 is not None else backend.surface.bounds.min_z) + 24.0
            z1 = (float(h1.z) if h1 is not None else backend.surface.bounds.min_z) + 24.0
            a0 = (p0x - nx * hw, p0y - ny * hw, z0)
            a1 = (p0x + nx * hw, p0y + ny * hw, z0)
            b1 = (p1x + nx * hw, p1y + ny * hw, z1)
            b0 = (p1x - nx * hw, p1y - ny * hw, z1)
            for tri in ((a0, a1, b1), (a0, b1, b0)):
                for v in tri:
                    rows.append((v[0], v[1], v[2], 0.0, 0.0, 1.0, cr, cg, cb))
    if not rows:
        return None
    arr = np.asarray(rows, dtype=np.float32)
    return ColoredMesh(arr, int(arr.shape[0]))


def _build_rotated_footprint_ring_3d(
    backend: SceneBackend,
    center_xyz: tuple[float, float, float],
    length_hu: float,
    width_hu: float,
    yaw_degrees: float,
    rgb: tuple[float, float, float],
) -> ColoredMesh:
    """Build a surface-following rotated rectangular perimeter + forward arrow for VMF Structure preview."""
    cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    hl = max(24.0, 0.5 * float(length_hu))
    hw = max(24.0, 0.5 * float(width_hu))
    rad = math.radians(float(yaw_degrees))
    c, s = math.cos(rad), math.sin(rad)

    def _world_pt(lx: float, ly: float) -> tuple[float, float, float]:
        wx, wy = cx + lx * c - ly * s, cy + lx * s + ly * c
        hi = backend.surface.sample_ground(wx, wy, ref_z=cz)
        return (wx, wy, (float(hi.z) if hi is not None else cz) + 22.0)

    outer = (_world_pt(-hl, -hw), _world_pt(hl, -hw), _world_pt(hl, hw), _world_pt(-hl, hw))
    band = max(12.0, min(hl, hw) * 0.12)
    il, iw = max(8.0, hl - band), max(8.0, hw - band)
    inner = (_world_pt(-il, -iw), _world_pt(il, -iw), _world_pt(il, iw), _world_pt(-il, iw))
    cr, cg, cb = rgb
    rows: list[tuple[float, ...]] = []
    for i in range(4):
        j = (i + 1) % 4
        a0, a1, b1, b0 = inner[i], outer[i], outer[j], inner[j]
        for tri in ((a0, a1, b1), (a0, b1, b0)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, cr, cg, cb))
    # Forward-facing indicator stripe along +X local axis
    f0, f1 = _world_pt(0.0, -band * 0.4), _world_pt(hl + band * 1.4, -band * 0.4)
    f2, f3 = _world_pt(hl + band * 1.4, band * 0.4), _world_pt(0.0, band * 0.4)
    for tri in ((f0, f1, f2), (f0, f2, f3)):
        for p in tri:
            rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, 1.0, 0.90, 0.43))
    arr = np.asarray(rows, dtype=np.float32)
    return ColoredMesh(arr, int(arr.shape[0]))


def format_vmf_paint_context_html(tool: EditorTool, bar: Any, *, cam_hint: str, gesture: bool) -> tuple[EditorTool, str, bool]:
    mode_name = {
        TexturePaintMode.CLIFF_ROCK: "Blend + (Layer 2)",
        TexturePaintMode.GRASS_FLOOR: "Blend − (Layer 1)",
        TexturePaintMode.ERASE_PAINT: "Restore Base Alpha",
    }.get(bar.texture_paint_mode, "Blend + (Layer 2)")
    r = float(bar.texture_paint_radius_hu)
    tail = f" · {cam_hint}" if cam_hint else ""
    return (
        tool,
        f"<b>VMF Blend Paint · {mode_name}:</b> Left-drag on displacements (size {r:.0f}) · <b>Auto-Slope</b> fills cliffs · <b>[ / ]</b> size{tail}",
        gesture,
    )


def update_vmf_canvas_overlay_3d(canvas: Any, viewport_cls: type) -> None:
    """Update the 3D VMF brush/zone/ramp/paint tool overlay mesh on *canvas*."""
    parent = canvas.parentWidget()
    zone_rgb, vmf_poly, draw_shape, paint_mode, paint_r = (0.98, 0.36, 0.58), (), "box", "alpha_raise", 768.0
    prop_spray_r: float | None = None
    struct_preview: tuple[float, float, float, float] | None = None
    if isinstance(parent, viewport_cls):
        bar = parent.tool_options_bar
        zone_rgb = map_zone_spec(bar.walkability_zone_kind).color_rgb
        vmf_poly = tuple(parent._map_zone_3d.vmf_poly_points)
        draw_shape = bar.walkability_draw_shape
        paint_mode, paint_r = vmf_paint_mode_from_bar(bar), float(bar.texture_paint_radius_hu)
        strip = getattr(bar, "vmf_options_strip", None)
        if strip is not None:
            if strip.prop_mode == "spray":
                prop_spray_r = float(strip.spray_radius_hu)
            if strip.structure_mode == "structure":
                l_hu, w_hu, h_hu = strip.structure_dims_hu
                struct_preview = (l_hu, w_hu, h_hu, float(strip.structure_yaw_degrees))
            elif strip.structure_mode == "instance":
                struct_preview = (128.0, 128.0, 128.0, float(strip.structure_yaw_degrees))
    mesh, hint_txt = build_vmf_3d_overlay_with_parity(
        canvas._scene_backend,
        edit_tool=canvas._edit_tool,
        hover_xyz=canvas._vmf_hover_xyz,
        block_box_start_xyz=canvas._vmf_block_box_start_xyz,
        block_box_curr_xyz=canvas._vmf_block_box_curr_xyz,
        brush_params=canvas._vmf_brush_params(),
        walkability_params=canvas._vmf_walkability_params(),
        append_aabb_box=canvas._append_aabb_box,
        sculpt_session=canvas._vmf_sculpt,
        paint_mode=paint_mode,
        paint_radius_hu=paint_r,
        zone_rgb=zone_rgb,
        vmf_poly_points=vmf_poly,
        draw_shape=draw_shape,
        prop_spray_radius_hu=prop_spray_r,
        structure_preview=struct_preview,
    )
    if hint_txt is not None and isinstance(parent, viewport_cls):
        parent._show_hint_text(hint_txt)
    canvas.set_tool_overlay_mesh(mesh)


def handle_vmf_canvas_press_3d(canvas: Any, event: Any, mods: Any, viewport_cls: type) -> None:
    """Dispatch Left-Press on the 3D canvas while a non-destructive VMF scene is active."""
    caps = canvas._scene_backend.capabilities
    tool = canvas._edit_tool
    pos = event.position()
    if getattr(canvas, "_vmf_face_pick_active", False):
        from .viewport_3d_brush_ops import try_handle_brush_face_pick_3d

        if try_handle_brush_face_pick_3d(canvas, pos, mods):
            return
        hit = canvas._pick_vmf_surface_hit(pos)
        side_id = SurfaceHit.resolve_valid_side_id(hit)
        if hit is not None and side_id is not None:
            canvas.vmf_face_picked.emit(
                side_id, float(hit.x), float(hit.y), float(hit.z), str(hit.surface_kind)
            )
            return
    if getattr(canvas, "_vmf_io_pick_active", False):
        oid = canvas._pick_vmf_object(pos)
        if oid is not None:
            canvas.vmf_io_target_picked.emit(oid)
            return
        from .viewport_3d_brush_ops import pick_convex_brush_face_3d

        br_hit = pick_convex_brush_face_3d(canvas, pos)
        if br_hit is not None and br_hit[0].brush_entity_id:
            canvas.vmf_io_target_picked.emit(br_hit[0].brush_entity_id)
        return
    if tool is EditorTool.WALKABILITY_ZONE:
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            wmode, wrad, _full_h = canvas._vmf_walkability_params()
            parent = canvas.parentWidget()
            if wmode == "unblock":
                canvas.vmf_block_zone_erase_requested.emit(hit_xyz[0], hit_xyz[1], wrad, hit_xyz[2])
            elif isinstance(parent, viewport_cls) and parent.tool_options_bar.walkability_draw_shape == "polygon":
                parent._map_zone_3d.press_vmf_polygon(parent, hit_xyz)
            else:
                canvas._vmf_block_box_start_xyz = hit_xyz
                canvas._vmf_block_box_curr_xyz = hit_xyz
                canvas._vmf_hover_xyz = hit_xyz
                canvas._update_vmf_brush_overlay()
            return
    elif tool in (EditorTool.SCULPT, EditorTool.TEXTURE_PAINT) and caps.supports_displacement_deltas:
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            parent = canvas.parentWidget()
            mode, radius, strength, falloff = (
                resolve_vmf_3d_brush_spec(parent.tool_options_bar, tool)
                if isinstance(parent, viewport_cls)
                else ("raise", 1024.0, 96.0, "soft")
            )
            act = canvas._vmf_sculpt.begin(hit_xyz, mode=mode, radius=radius, strength=strength, falloff=falloff)
            canvas._vmf_hover_xyz = hit_xyz
            if act is not None:
                (canvas.vmf_sculpt_dab if act[0] == "dab" else canvas.vmf_sculpt_stroke_preview).emit(*act[1])
            canvas._update_vmf_brush_overlay()
            return
    elif tool is EditorTool.BUILD_PLOT and caps.supports_displacement_deltas:
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            _m, _r, _s, plot_r = canvas._vmf_brush_params()
            canvas.vmf_build_plot_requested.emit(hit_xyz[0], hit_xyz[1], hit_xyz[2], plot_r)
            return
    elif tool in (EditorTool.BE_BASE, EditorTool.NF_BASE) and caps.supports_entity_kv_edit:
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            fac = "BE" if tool is EditorTool.BE_BASE else "NF"
            canvas.vmf_base_requested.emit(fac, hit_xyz[0], hit_xyz[1], hit_xyz[2])
            return
    elif tool is EditorTool.RESOURCE and caps.supports_entity_kv_edit:
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            canvas.vmf_resource_requested.emit(hit_xyz[0], hit_xyz[1], hit_xyz[2])
            return
    elif tool in (
        EditorTool.MAIN_ROUTE,
        EditorTool.SIDE_ROUTE,
        EditorTool.BUILDING_VISUALIZER,
        EditorTool.ARTILLERY_RANGE,
    ):
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            canvas._claiming_left_drag = True
            canvas.terrain_pressed.emit(Point2D(hit_xyz[0], hit_xyz[1]), mods, None)
            return
    elif tool is EditorTool.PROP and caps.supports_entity_kv_edit:
        mp_bridge = getattr(canvas, "_mprefab_3d", None)
        is_mprefab_placing = bool(
            mp_bridge is not None and mp_bridge.is_placing and mp_bridge.placement.active_asset_id
        )
        if not is_mprefab_placing:
            gizmo = getattr(canvas, "_transform_gizmo_3d", None)
            if gizmo is not None and gizmo.try_begin_drag(canvas, pos, mods):
                return
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            if is_mprefab_placing and mp_bridge is not None:
                pl = mp_bridge.placement
                canvas.vmf_mprefab_place_requested.emit(
                    str(pl.active_asset_id),
                    float(hit_xyz[0]),
                    float(hit_xyz[1]),
                    float(hit_xyz[2]),
                    float(pl.yaw_degrees),
                    float(pl.z_offset_hu),
                )
            else:
                canvas.vmf_place_requested.emit(hit_xyz[0], hit_xyz[1], hit_xyz[2])
            return
    elif tool is EditorTool.BRUSH_BLOCKOUT and caps.supports_brush_groups:
        from .viewport_3d_brush_ops import handle_brush_blockout_press_3d

        handle_brush_blockout_press_3d(canvas, pos, mods)
        return
    elif tool is EditorTool.STRUCTURE and caps.supports_brush_groups:
        hit_xyz = canvas._pick_vmf_surface(pos)
        if hit_xyz is not None:
            parent = canvas.parentWidget()
            skind = (
                str(parent.tool_options_bar.structure_kind.value)
                if isinstance(parent, viewport_cls)
                else "bunker"
            )
            syaw = (
                float(parent.tool_options_bar.structure_yaw_degrees)
                if isinstance(parent, viewport_cls)
                else 0.0
            )
            canvas.vmf_structure_requested.emit(skind, hit_xyz[0], hit_xyz[1], hit_xyz[2], syaw)
            return
    elif tool is EditorTool.DELETE and caps.supports_entity_kv_edit:
        oid = canvas._pick_vmf_object(pos)
        if oid is not None:
            canvas.vmf_object_delete_requested.emit(oid)
            return
        non_ent = pick_vmf_non_entity_3d(canvas, pos)
        if non_ent is not None:
            canvas._selection_3d.vmf_ref_delete_requested.emit(non_ent.kind, non_ent.item_id)
            return
    elif tool is EditorTool.SELECT and caps.supports_entity_kv_edit:
        sd_ren = getattr(canvas, "_source_details_3d", None)
        if sd_ren is not None and sd_ren.try_begin_corner_drag_3d(canvas, pos):
            return
        gizmo = getattr(canvas, "_transform_gizmo_3d", None)
        if gizmo is not None and gizmo.try_begin_drag(canvas, pos, mods):
            return
        oid = canvas._pick_vmf_object(pos)
        if oid is not None:
            if mods & Qt.KeyboardModifier.ShiftModifier:
                canvas.vmf_object_toggled.emit(oid)
            else:
                canvas.vmf_object_selected.emit(oid)
                canvas._vmf_drag_object_id = oid
                canvas._vmf_drag_last_xyz = None
            return
        non_ent = pick_vmf_non_entity_3d(canvas, pos)
        if non_ent is not None:
            bridge = canvas._selection_3d
            bridge.vmf_ref_selected.emit(non_ent.kind, non_ent.item_id)
            bridge.drag_vmf_ref = non_ent
            bridge.drag_vmf_press_pos = pos
            bridge.drag_vmf_engaged = False
            bridge.drag_vmf_last_xyz = canvas._pick_vmf_surface(pos)
            return
        cordon_ov = getattr(canvas, "_vmf_cordon_overlay", None)
        if cordon_ov is not None and cordon_ov.try_begin_drag_3d(canvas, pos):
            return
    canvas._drag_mode = "orbit"
    canvas._empty_select_click = True


__all__ = [
    "VmfSculpt3DSessionController",
    "build_vmf_3d_overlay_with_parity",
    "format_vmf_paint_context_html",
    "handle_vmf_canvas_press_3d",
    "resolve_vmf_3d_brush_spec",
    "update_vmf_canvas_overlay_3d",
]
