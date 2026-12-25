"""Qt-free Hammer Grid (1..512 HU), 3D Smart Workplane, and 2-Click ConvexBrush blockout state machine.

Designed for TrenchBroom-style direct 3D blockout in BOTH Procedural and VMF modes:
- Supports power-of-two Hammer grid sizes ``1, 2, 4, 8, 16, 32, 64, 128, 256, 512 HU``
  plus ``Alt`` temporary ``1 HU`` fine snap with nearby brush edge snapping.
- QWERTZ-AltGr-safe keyboard resolution: supports US ``[``/``]`` AND direct ``,``/``.``
  keys without conflicting with ``Ctrl+Alt+7/8/9`` or camera bookmarks ``1..9``.
- Derives an oriented 3D local workplane from any hit surface (terrain, floor, wall,
  structure, brush, or ``Z=0`` horizontal fallback).
- 2-click / drag-footprint -> move-extrude -> click-commit workflow returning a validated
  :class:`core.convex_brush.ConvexBrush` (``Box`` or ``Ramp (Wedge)``, ``func_detail`` or
  ``worldspawn``, ``auto_nodraw_hidden``). ``Esc`` discards the draft cleanly with 0 history writes.

Zero Qt, OpenGL, ``source.*``, or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal, Sequence

import numpy as np

from core.convex_brush import (
    BrushTargetClass,
    ConvexBrush,
    make_oriented_box_brush,
    make_wedge_brush,
)
from core.convex_brush_uv import (
    DEFAULT_BRUSH_MATERIAL,
    normalize_brush_material,
)

HAMMER_GRID_STEPS_HU: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
DEFAULT_HAMMER_GRID_HU: int = 16

BrushBlockoutShape = Literal["box", "ramp"]
BrushBlockoutPhase = Literal["idle", "footprint", "extrude"]
RampDirection = Literal["+u", "-u", "+v", "-v"]


def clamp_hammer_grid_hu(grid_hu: int) -> int:
    """Snap *grid_hu* to the nearest canonical power-of-two Hammer Grid step in ``1..512 HU``."""
    val = max(1, min(512, int(grid_hu)))
    return min(HAMMER_GRID_STEPS_HU, key=lambda s: (abs(s - val), s))


def step_hammer_grid_hu(current_hu: int, delta_steps: int) -> int:
    """Step *current_hu* up/down by *delta_steps* power-of-two notches inside ``1..512 HU``."""
    cur = clamp_hammer_grid_hu(current_hu)
    idx = HAMMER_GRID_STEPS_HU.index(cur)
    nxt = max(0, min(len(HAMMER_GRID_STEPS_HU) - 1, idx + int(delta_steps)))
    return HAMMER_GRID_STEPS_HU[nxt]


def snap_value_hu(value: float, grid_hu: int, *, alt_fine: bool = False) -> float:
    """Snap scalar coordinate *value* to *grid_hu* (or ``1 HU`` when *alt_fine* is held)."""
    step = 1.0 if alt_fine else float(clamp_hammer_grid_hu(grid_hu))
    return round(float(value) / step) * step


def resolve_hammer_grid_key_delta(
    *,
    key: int,
    text: str,
    ctrl_held: bool,
    alt_held: bool,
    meta_held: bool,
    key_bracket_left: int,
    key_bracket_right: int,
    key_comma: int,
    key_period: int,
    playtest_active: bool = False,
) -> int | None:
    """QWERTZ-AltGr-safe grid step resolver returning ``-1``, ``+1``, or ``None``.

    - Never triggers when ``Ctrl`` or ``Meta`` is pressed (preserves ``Ctrl+Alt+7/8/9`` QWERTZ
      Inspector typing and all ``Ctrl+...`` window shortcuts at 0.000 HU drift).
    - Supports direct QWERTZ-friendly ``,`` / ``.`` (no ``Alt``) AND US ``[`` / ``]``
      (including Linux ``GroupSwitchModifier`` AltGr when ``Ctrl`` is not held).
    - Yields ``[``/``]`` to playtest vehicle cycling when ``playtest_active=True``.
    """
    if ctrl_held or meta_held:
        return None
    if not alt_held:
        if key == key_comma or text == ",":
            return -1
        if key == key_period or text == ".":
            return 1
    if playtest_active:
        return None
    if key == key_bracket_left or text == "[":
        return -1
    if key == key_bracket_right or text == "]":
        return 1
    return None


@dataclass(frozen=True)
class SmartWorkplane3D:
    """Orthonormal local 3D construction plane ``(origin, u_axis, v_axis, w_axis)``."""

    origin: tuple[float, float, float]
    u_axis: tuple[float, float, float]
    v_axis: tuple[float, float, float]
    w_axis: tuple[float, float, float]
    label: str = "World Z=0"

    @classmethod
    def horizontal(cls, z_hu: float = 0.0, *, anchor_xy: tuple[float, float] = (0.0, 0.0), label: str = "Floor") -> "SmartWorkplane3D":
        return cls(
            origin=(float(anchor_xy[0]), float(anchor_xy[1]), float(z_hu)),
            u_axis=(1.0, 0.0, 0.0),
            v_axis=(0.0, 1.0, 0.0),
            w_axis=(0.0, 0.0, 1.0),
            label=label,
        )

    @classmethod
    def from_surface_hit(
        cls,
        hit_xyz: Sequence[float] | None,
        hit_normal: Sequence[float] | None,
        *,
        grid_hu: int = DEFAULT_HAMMER_GRID_HU,
        alt_fine: bool = False,
        fallback_z_hu: float = 0.0,
    ) -> "SmartWorkplane3D":
        """Derive a clean snapped workplane from a 3D hit point & surface normal."""
        if hit_xyz is None:
            return cls.horizontal(fallback_z_hu, label="World Z=0")

        hx, hy, hz = float(hit_xyz[0]), float(hit_xyz[1]), float(hit_xyz[2])
        if hit_normal is None:
            nx, ny, nz = 0.0, 0.0, 1.0
        else:
            nx, ny, nz = float(hit_normal[0]), float(hit_normal[1]), float(hit_normal[2])
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            if not math.isfinite(nlen) or nlen < 1e-6:
                nx, ny, nz = 0.0, 0.0, 1.0
            else:
                nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

        # Snap near-horizontal ground/floor hits cleanly to world +Z so blockouts stay level.
        if abs(nz) >= 0.92:
            w = (0.0, 0.0, 1.0 if nz >= 0.0 else -1.0)
            u = (1.0, 0.0, 0.0)
            v = (0.0, 1.0, 0.0) if w[2] > 0.0 else (0.0, -1.0, 0.0)
            ox = snap_value_hu(hx, grid_hu, alt_fine=alt_fine)
            oy = snap_value_hu(hy, grid_hu, alt_fine=alt_fine)
            oz = snap_value_hu(hz, grid_hu, alt_fine=True) if alt_fine else round(hz, 2)
            return cls(origin=(ox, oy, oz), u_axis=u, v_axis=v, w_axis=w, label="Floor" if w[2] > 0 else "Ceiling")

        # Snap near-vertical wall hits to clean horizontal normal + world +Z vertical axis.
        if abs(nz) <= 0.12:
            hlen = math.hypot(nx, ny)
            wx, wy = (nx / hlen, ny / hlen) if hlen > 1e-6 else (1.0, 0.0)
            # Snap within ~3 deg of cardinal X/Y axes for hammer-clean walls
            if abs(wx) >= 0.998:
                wx, wy = (1.0 if wx > 0 else -1.0), 0.0
            elif abs(wy) >= 0.998:
                wx, wy = 0.0, (1.0 if wy > 0 else -1.0)
            w = (wx, wy, 0.0)
            # Horizontal tangent u = (-wy, wx, 0), vertical v = (0, 0, 1); u x v = (wx, wy, 0) == +w
            u = (-wy, wx, 0.0)
            v = (0.0, 0.0, 1.0)
            # Snap along wall tangent/vertical while staying glued to wall plane
            u_coord = snap_value_hu(hx * u[0] + hy * u[1], grid_hu, alt_fine=alt_fine)
            v_coord = snap_value_hu(hz, grid_hu, alt_fine=alt_fine)
            w_coord = hx * w[0] + hy * w[1]
            ox = u[0] * u_coord + w[0] * w_coord
            oy = u[1] * u_coord + w[1] * w_coord
            oz = v_coord
            return cls(origin=(ox, oy, oz), u_axis=u, v_axis=v, w_axis=w, label="Wall")

        # General sloped surface (e.g. ramp face)
        w_arr = np.array([nx, ny, nz], dtype=np.float64)
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_arr = np.cross(ref, w_arr)
        u_arr /= float(np.linalg.norm(u_arr))
        v_arr = np.cross(w_arr, u_arr)
        v_arr /= float(np.linalg.norm(v_arr))
        return cls(
            origin=(hx, hy, hz),
            u_axis=(float(u_arr[0]), float(u_arr[1]), float(u_arr[2])),
            v_axis=(float(v_arr[0]), float(v_arr[1]), float(v_arr[2])),
            w_axis=(nx, ny, nz),
            label="Slope",
        )

    def world_point(self, u: float, v: float, w: float = 0.0) -> tuple[float, float, float]:
        return (
            self.origin[0] + self.u_axis[0] * u + self.v_axis[0] * v + self.w_axis[0] * w,
            self.origin[1] + self.u_axis[1] * u + self.v_axis[1] * v + self.w_axis[1] * w,
            self.origin[2] + self.u_axis[2] * u + self.v_axis[2] * v + self.w_axis[2] * w,
        )

    def local_coords(self, pt: Sequence[float]) -> tuple[float, float, float]:
        dx = float(pt[0]) - self.origin[0]
        dy = float(pt[1]) - self.origin[1]
        dz = float(pt[2]) - self.origin[2]
        return (
            dx * self.u_axis[0] + dy * self.u_axis[1] + dz * self.u_axis[2],
            dx * self.v_axis[0] + dy * self.v_axis[1] + dz * self.v_axis[2],
            dx * self.w_axis[0] + dy * self.w_axis[1] + dz * self.w_axis[2],
        )

    def intersect_ray(
        self,
        ro: Sequence[float],
        rd: Sequence[float],
        *,
        max_dist: float = 160000.0,
    ) -> tuple[float, float] | None:
        """Intersect 3D ray ``(ro, rd)`` with this workplane, returning local ``(u, v)``."""
        rox, roy, roz = float(ro[0]), float(ro[1]), float(ro[2])
        rdx, rdy, rdz = float(rd[0]), float(rd[1]), float(rd[2])
        wx, wy, wz = self.w_axis
        denom = rdx * wx + rdy * wy + rdz * wz
        if abs(denom) < 1e-6:
            return None
        t = (
            (self.origin[0] - rox) * wx
            + (self.origin[1] - roy) * wy
            + (self.origin[2] - roz) * wz
        ) / denom
        if t <= 0.0 or t > float(max_dist):
            return None
        hit = (rox + rdx * t, roy + rdy * t, roz + rdz * t)
        lu, lv, _lw = self.local_coords(hit)
        return (lu, lv)

    def project_ray_height(
        self,
        ro: Sequence[float],
        rd: Sequence[float],
        anchor_uv: tuple[float, float],
    ) -> float | None:
        """Return signed height ``w`` along ``w_axis`` passing through ``anchor_uv`` closest to ray."""
        p0 = np.array(self.world_point(anchor_uv[0], anchor_uv[1], 0.0), dtype=np.float64)
        axis = np.array(self.w_axis, dtype=np.float64)
        r0 = np.array(ro, dtype=np.float64).reshape(3)
        d = np.array(rd, dtype=np.float64).reshape(3)
        dlen = float(np.linalg.norm(d))
        if dlen < 1e-9:
            return None
        d /= dlen
        # Closest point on line L1(w) = p0 + w*axis to ray L2(t) = r0 + t*d
        w0 = p0 - r0
        a = 1.0  # dot(axis, axis)
        b = float(np.dot(axis, d))
        c = 1.0  # dot(d, d)
        dv = float(np.dot(axis, w0))
        ev = float(np.dot(d, w0))
        denom = a * c - b * b
        if abs(denom) < 1e-6:
            return None
        w_val = (b * ev - c * dv) / denom
        return float(w_val)


def _snap_uv_with_nearby_edges(
    u_val: float,
    v_val: float,
    plane: SmartWorkplane3D,
    grid_hu: int,
    *,
    alt_fine: bool = False,
    existing_brushes: Sequence[ConvexBrush] = (),
    edge_snap_tol_hu: float = 12.0,
) -> tuple[float, float]:
    """Snap ``(u, v)`` to grid, plus nearby brush edges when *alt_fine* is active."""
    su = snap_value_hu(u_val, grid_hu, alt_fine=alt_fine)
    sv = snap_value_hu(v_val, grid_hu, alt_fine=alt_fine)
    if alt_fine and existing_brushes:
        best_u_err = float(edge_snap_tol_hu)
        best_v_err = float(edge_snap_tol_hu)
        for br in existing_brushes:
            bmin, bmax = br.bounds_min, br.bounds_max
            for corner in (bmin, bmax):
                cu, cv, _cw = plane.local_coords(corner)
                eu = abs(cu - u_val)
                if eu < best_u_err:
                    best_u_err = eu
                    su = round(cu, 2)
                ev = abs(cv - v_val)
                if ev < best_v_err:
                    best_v_err = ev
                    sv = round(cv, 2)
    return (su, sv)


class BrushBlockoutSession:
    """Interactive 2-click TrenchBroom-style 3D blockout controller (zero Qt dependency)."""

    def __init__(self) -> None:
        self.grid_hu: int = DEFAULT_HAMMER_GRID_HU
        self.shape: BrushBlockoutShape = "box"
        self.ramp_dir: RampDirection = "+u"
        self.target_class: BrushTargetClass = "func_detail"
        self.material: str = DEFAULT_BRUSH_MATERIAL
        self.auto_nodraw_hidden: bool = True
        self.hide_clip_volumes: bool = False

        self.phase: BrushBlockoutPhase = "idle"
        self.hover_plane: SmartWorkplane3D = SmartWorkplane3D.horizontal(0.0)
        self.active_plane: SmartWorkplane3D | None = None
        self.start_uv: tuple[float, float] = (0.0, 0.0)
        self.end_uv: tuple[float, float] = (0.0, 0.0)
        self.height_w: float = 64.0
        self.default_height_hu: float = 128.0

    @property
    def is_drafting(self) -> bool:
        return self.phase != "idle"

    def set_grid_hu(self, grid_hu: int) -> int:
        self.grid_hu = clamp_hammer_grid_hu(grid_hu)
        return self.grid_hu

    def step_grid(self, delta_steps: int) -> int:
        self.grid_hu = step_hammer_grid_hu(self.grid_hu, delta_steps)
        return self.grid_hu

    def set_material(self, material: str) -> str:
        self.material = normalize_brush_material(material)
        return self.material

    def update_hover(
        self,
        hit_xyz: Sequence[float] | None,
        hit_normal: Sequence[float] | None,
        *,
        alt_fine: bool = False,
        fallback_z_hu: float = 0.0,
    ) -> SmartWorkplane3D:
        self.hover_plane = SmartWorkplane3D.from_surface_hit(
            hit_xyz,
            hit_normal,
            grid_hu=self.grid_hu,
            alt_fine=alt_fine,
            fallback_z_hu=fallback_z_hu,
        )
        return self.hover_plane

    def begin_footprint(
        self,
        ro: Sequence[float],
        rd: Sequence[float],
        *,
        hit_xyz: Sequence[float] | None = None,
        hit_normal: Sequence[float] | None = None,
        alt_fine: bool = False,
        fallback_z_hu: float = 0.0,
        existing_brushes: Sequence[ConvexBrush] = (),
    ) -> bool:
        """Start footprint placement on the active surface workplane."""
        plane = SmartWorkplane3D.from_surface_hit(
            hit_xyz,
            hit_normal,
            grid_hu=self.grid_hu,
            alt_fine=alt_fine,
            fallback_z_hu=fallback_z_hu,
        )
        uv = plane.intersect_ray(ro, rd)
        if uv is None:
            uv = (0.0, 0.0)
        su, sv = _snap_uv_with_nearby_edges(
            uv[0], uv[1], plane, self.grid_hu, alt_fine=alt_fine, existing_brushes=existing_brushes
        )
        self.hover_plane = plane
        self.active_plane = plane
        self.start_uv = (su, sv)
        self.end_uv = (su, sv)
        self.height_w = float(max(self.grid_hu, self.default_height_hu))
        self.phase = "footprint"
        return True

    def update_footprint(
        self,
        ro: Sequence[float],
        rd: Sequence[float],
        *,
        alt_fine: bool = False,
        existing_brushes: Sequence[ConvexBrush] = (),
    ) -> bool:
        if self.phase != "footprint" or self.active_plane is None:
            return False
        uv = self.active_plane.intersect_ray(ro, rd)
        if uv is None:
            return False
        self.end_uv = _snap_uv_with_nearby_edges(
            uv[0], uv[1], self.active_plane, self.grid_hu, alt_fine=alt_fine, existing_brushes=existing_brushes
        )
        return True

    def finish_footprint_start_extrude(self) -> bool:
        """Transition from footprint drag into height extrusion if footprint is non-degenerate."""
        if self.phase != "footprint" or self.active_plane is None:
            return False
        du = abs(self.end_uv[0] - self.start_uv[0])
        dv = abs(self.end_uv[1] - self.start_uv[1])
        min_dim = max(1.0, float(min(self.grid_hu, 4)))
        if du < min_dim or dv < min_dim:
            self.cancel()
            return False
        self.height_w = float(max(self.grid_hu, self.default_height_hu))
        self.phase = "extrude"
        return True

    def update_extrude(
        self,
        ro: Sequence[float],
        rd: Sequence[float],
        *,
        alt_fine: bool = False,
    ) -> bool:
        if self.phase != "extrude" or self.active_plane is None:
            return False
        anchor = (
            0.5 * (self.start_uv[0] + self.end_uv[0]),
            0.5 * (self.start_uv[1] + self.end_uv[1]),
        )
        w = self.active_plane.project_ray_height(ro, rd, anchor)
        if w is None or not math.isfinite(w):
            return False
        snapped = snap_value_hu(w, self.grid_hu, alt_fine=alt_fine)
        min_h = 1.0 if alt_fine else float(max(1, self.grid_hu))
        if abs(snapped) < min_h:
            snapped = min_h if w >= 0.0 else -min_h
        self.height_w = float(snapped)
        return True

    def build_preview_brush(self, brush_id: str = "preview_brush") -> ConvexBrush | None:
        """Construct the live preview/commit :class:`ConvexBrush`, or ``None`` if footprint < 1 HU."""
        if self.active_plane is None or self.phase == "idle":
            return None
        u0, v0 = self.start_uv
        u1, v1 = self.end_uv
        lu = u1 - u0
        wv = v1 - v0
        hw = float(self.height_w)
        if abs(lu) < 1.0 or abs(wv) < 1.0 or abs(hw) < 1.0:
            return None
        corner = self.active_plane.world_point(u0, v0, 0.0)
        try:
            if self.shape == "ramp":
                return make_wedge_brush(
                    brush_id,
                    corner,
                    self.active_plane.u_axis,
                    self.active_plane.v_axis,
                    self.active_plane.w_axis,
                    lu,
                    wv,
                    hw,
                    ramp_dir=self.ramp_dir,
                    material=self.material,
                    target_class=self.target_class,
                    auto_nodraw_hidden=self.auto_nodraw_hidden,
                    label=f"Ramp ({self.target_class})",
                )
            return make_oriented_box_brush(
                brush_id,
                corner,
                self.active_plane.u_axis,
                self.active_plane.v_axis,
                self.active_plane.w_axis,
                lu,
                wv,
                hw,
                material=self.material,
                target_class=self.target_class,
                auto_nodraw_hidden=self.auto_nodraw_hidden,
                label=f"Box ({self.target_class})",
            )
        except ValueError:
            return None

    def commit(self, brush_id: str) -> ConvexBrush | None:
        """Finalize the active draft into a validated :class:`ConvexBrush` and reset to ``idle``."""
        brush = self.build_preview_brush(brush_id)
        if brush is not None and abs(self.height_w) >= 4.0:
            self.default_height_hu = abs(float(self.height_w))
        self.cancel()
        return brush

    def cancel(self) -> bool:
        """Discard any in-progress draft with zero history impact."""
        was_active = self.phase != "idle"
        self.phase = "idle"
        self.active_plane = None
        return was_active

    def dimensions_hu(self) -> tuple[float, float, float]:
        if self.phase == "idle":
            return (0.0, 0.0, 0.0)
        return (
            abs(self.end_uv[0] - self.start_uv[0]),
            abs(self.end_uv[1] - self.start_uv[1]),
            abs(self.height_w),
        )

    def live_readout_text(self) -> str:
        """Format compact TrenchBroom-style HUD dimension readout ``L × B × H HU``."""
        shape_lbl = "Ramp" if self.shape == "ramp" else "Box"
        if self.phase == "idle":
            return f"Brush ({shape_lbl}) · {self.target_class} · Grid {self.grid_hu} HU · {self.hover_plane.label}"
        lu, wv, hw = self.dimensions_hu()
        stage = "Drag footprint" if self.phase == "footprint" else "Set height · Click to commit · Esc cancel"
        return f"{lu:.0f} × {wv:.0f} × {hw:.0f} HU · {shape_lbl} · {self.target_class} · Grid {self.grid_hu} HU · {stage}"


def build_workplane_grid_vertices(
    plane: SmartWorkplane3D,
    *,
    grid_hu: int = DEFAULT_HAMMER_GRID_HU,
    half_cells: int = 8,
    z_lift_hu: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Build local 3D workplane grid line vertices ``(minor_lines, major_lines)`` as ``(N, 3)`` float32."""
    step = float(clamp_hammer_grid_hu(grid_hu))
    hc = max(4, min(16, int(half_cells)))
    extent = step * hc
    minor: list[tuple[float, float, float]] = []
    major: list[tuple[float, float, float]] = []
    for i in range(-hc, hc + 1):
        coord = i * step
        target = major if (i == 0 or i % 4 == 0) else minor
        # Line parallel to u_axis
        target.append(plane.world_point(-extent, coord, z_lift_hu))
        target.append(plane.world_point(extent, coord, z_lift_hu))
        # Line parallel to v_axis
        target.append(plane.world_point(coord, -extent, z_lift_hu))
        target.append(plane.world_point(coord, extent, z_lift_hu))
    return (
        np.asarray(minor, dtype=np.float32).reshape(-1, 3),
        np.asarray(major, dtype=np.float32).reshape(-1, 3),
    )


__all__ = [
    "BrushBlockoutPhase",
    "BrushBlockoutSession",
    "BrushBlockoutShape",
    "DEFAULT_HAMMER_GRID_HU",
    "HAMMER_GRID_STEPS_HU",
    "RampDirection",
    "SmartWorkplane3D",
    "build_workplane_grid_vertices",
    "clamp_hammer_grid_hu",
    "resolve_hammer_grid_key_delta",
    "snap_value_hu",
    "step_hammer_grid_hu",
]

