"""Pure-core Region-Compile / Cordon-Box data model and 2D/3D interactive handle drag math.

Provides an immutable, JSON-serializable :class:`VmfCordonBox` stored in
``VmfOverlayDocument.cordon`` (``*.mapire.json``) plus pure 2D/3D hit-testing and
64 HU grid-snapped resize/move math so mappers can isolate a small sub-region of a
large Empires map for ~5-second VBSP/VVIS/VRAD iteration compiles without leaks.

Pure Core + stdlib only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

from ..block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .interfaces import SceneBounds

DEFAULT_CORDON_SKYBOX_THICKNESS_HU: float = 64.0
MIN_CORDON_SPAN_XY_HU: float = 512.0
MIN_CORDON_SPAN_Z_HU: float = 384.0
CORDON_SAFE_INTERIOR_LIMIT_HU: float = SOURCE_SAFE_COORD_LIMIT_HU - 256.0

CordonHandleKind = Literal[
    "min_x",
    "max_x",
    "min_y",
    "max_y",
    "min_z",
    "max_z",
    "min_x_min_y",
    "max_x_min_y",
    "max_x_max_y",
    "min_x_max_y",
    "move",
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _snap_val(val: float, grid_hu: float) -> float:
    g = float(grid_hu)
    if g <= 0.0:
        return float(val)
    return round(float(val) / g) * g


def _ensure_span(lo: float, hi: float, min_span: float, limit: float) -> tuple[float, float]:
    a = _clamp(min(float(lo), float(hi)), -limit, limit)
    b = _clamp(max(float(lo), float(hi)), -limit, limit)
    if b - a < min_span:
        mid = 0.5 * (a + b)
        a = _clamp(mid - 0.5 * min_span, -limit, limit - min_span)
        b = a + min_span
    return (round(a, 2), round(b, 2))


@dataclass(frozen=True)
class VmfCordonBox:
    """Persisted axis-aligned Region-Compile Cordon Box (Hammer / Unreal-style local compile)."""

    enabled: bool = False
    min_xyz: tuple[float, float, float] = (-2048.0, -2048.0, -512.0)
    max_xyz: tuple[float, float, float] = (2048.0, 2048.0, 2048.0)
    skybox_thickness_hu: float = DEFAULT_CORDON_SKYBOX_THICKNESS_HU

    def __post_init__(self) -> None:
        lim = CORDON_SAFE_INTERIOR_LIMIT_HU
        x0, x1 = _ensure_span(self.min_xyz[0], self.max_xyz[0], MIN_CORDON_SPAN_XY_HU, lim)
        y0, y1 = _ensure_span(self.min_xyz[1], self.max_xyz[1], MIN_CORDON_SPAN_XY_HU, lim)
        z0, z1 = _ensure_span(self.min_xyz[2], self.max_xyz[2], MIN_CORDON_SPAN_Z_HU, lim)
        thick = max(32.0, min(256.0, float(self.skybox_thickness_hu)))
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "min_xyz", (x0, y0, z0))
        object.__setattr__(self, "max_xyz", (x1, y1, z1))
        object.__setattr__(self, "skybox_thickness_hu", round(thick, 2))

    @property
    def width_hu(self) -> float:
        return float(self.max_xyz[0] - self.min_xyz[0])

    @property
    def depth_hu(self) -> float:
        return float(self.max_xyz[1] - self.min_xyz[1])

    @property
    def height_hu(self) -> float:
        return float(self.max_xyz[2] - self.min_xyz[2])

    @property
    def size_xyz(self) -> tuple[float, float, float]:
        return (self.width_hu, self.depth_hu, self.height_hu)

    @property
    def center_xyz(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.min_xyz[0] + self.max_xyz[0]),
            0.5 * (self.min_xyz[1] + self.max_xyz[1]),
            0.5 * (self.min_xyz[2] + self.max_xyz[2]),
        )

    def contains_point(
        self,
        xyz: tuple[float, float, float],
        *,
        pad_hu: float = 0.0,
    ) -> bool:
        p = float(pad_hu)
        return (
            self.min_xyz[0] - p <= float(xyz[0]) <= self.max_xyz[0] + p
            and self.min_xyz[1] - p <= float(xyz[1]) <= self.max_xyz[1] + p
            and self.min_xyz[2] - p <= float(xyz[2]) <= self.max_xyz[2] + p
        )

    def intersects_aabb(
        self,
        bmin: tuple[float, float, float],
        bmax: tuple[float, float, float],
        *,
        pad_hu: float = 0.0,
    ) -> bool:
        p = float(pad_hu)
        return (
            float(bmax[0]) >= self.min_xyz[0] - p
            and float(bmin[0]) <= self.max_xyz[0] + p
            and float(bmax[1]) >= self.min_xyz[1] - p
            and float(bmin[1]) <= self.max_xyz[1] + p
            and float(bmax[2]) >= self.min_xyz[2] - p
            and float(bmin[2]) <= self.max_xyz[2] + p
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "min_xyz": [round(v, 2) for v in self.min_xyz],
            "max_xyz": [round(v, 2) for v in self.max_xyz],
            "skybox_thickness_hu": round(self.skybox_thickness_hu, 2),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "VmfCordonBox | None":
        if not isinstance(data, Mapping):
            return None
        raw_min = data.get("min_xyz")
        raw_max = data.get("max_xyz")
        if (
            not isinstance(raw_min, (list, tuple))
            or len(raw_min) != 3
            or not isinstance(raw_max, (list, tuple))
            or len(raw_max) != 3
        ):
            return None
        try:
            min_v = (float(raw_min[0]), float(raw_min[1]), float(raw_min[2]))
            max_v = (float(raw_max[0]), float(raw_max[1]), float(raw_max[2]))
            thick = float(data.get("skybox_thickness_hu", DEFAULT_CORDON_SKYBOX_THICKNESS_HU))
        except (TypeError, ValueError):
            return None
        return cls(
            enabled=bool(data.get("enabled", False)),
            min_xyz=min_v,
            max_xyz=max_v,
            skybox_thickness_hu=thick,
        )


def default_cordon_for_bounds(
    bounds: SceneBounds,
    *,
    enabled: bool = True,
    snap_grid_hu: float = 64.0,
) -> VmfCordonBox:
    """Create a centered, grid-aligned starter Cordon Box covering a practical ~5s sub-region."""
    half_x = _clamp(bounds.width_hu * 0.25, 768.0, 3072.0)
    half_y = _clamp(bounds.height_hu * 0.25, 768.0, 3072.0)
    cx = _snap_val(bounds.center_x, snap_grid_hu)
    cy = _snap_val(bounds.center_y, snap_grid_hu)
    x0 = _snap_val(cx - half_x, snap_grid_hu)
    x1 = _snap_val(cx + half_x, snap_grid_hu)
    y0 = _snap_val(cy - half_y, snap_grid_hu)
    y1 = _snap_val(cy + half_y, snap_grid_hu)
    z0 = _snap_val(bounds.min_z - 256.0, snap_grid_hu)
    z1 = _snap_val(max(bounds.max_z + 512.0, z0 + 1536.0), snap_grid_hu)
    return VmfCordonBox(enabled=enabled, min_xyz=(x0, y0, z0), max_xyz=(x1, y1, z1))


def fit_cordon_around_point(
    point_xyz: tuple[float, float, float],
    bounds: SceneBounds | None = None,
    *,
    half_xy_hu: float = 1536.0,
    z_pad_down_hu: float = 512.0,
    z_pad_up_hu: float = 1536.0,
    enabled: bool = True,
    snap_grid_hu: float = 64.0,
) -> VmfCordonBox:
    """Center a grid-aligned Cordon Box around *point_xyz* (e.g. camera target)."""
    px, py, pz = float(point_xyz[0]), float(point_xyz[1]), float(point_xyz[2])
    hxy = max(MIN_CORDON_SPAN_XY_HU * 0.5, float(half_xy_hu))
    x0 = _snap_val(px - hxy, snap_grid_hu)
    x1 = _snap_val(px + hxy, snap_grid_hu)
    y0 = _snap_val(py - hxy, snap_grid_hu)
    y1 = _snap_val(py + hxy, snap_grid_hu)
    z0 = _snap_val(pz - max(192.0, float(z_pad_down_hu)), snap_grid_hu)
    z1 = _snap_val(pz + max(256.0, float(z_pad_up_hu)), snap_grid_hu)
    if bounds is not None:
        z0 = _snap_val(min(z0, bounds.min_z - 128.0), snap_grid_hu)
        z1 = _snap_val(max(z1, bounds.max_z + 384.0), snap_grid_hu)
    return VmfCordonBox(enabled=enabled, min_xyz=(x0, y0, z0), max_xyz=(x1, y1, z1))


def fit_cordon_around_points(
    points_xyz: Sequence[tuple[float, float, float]],
    bounds: SceneBounds | None = None,
    *,
    margin_xy_hu: float = 768.0,
    z_pad_down_hu: float = 384.0,
    z_pad_up_hu: float = 1280.0,
    enabled: bool = True,
    snap_grid_hu: float = 64.0,
) -> VmfCordonBox | None:
    """Fit a grid-aligned Cordon Box tightly around selected world points + margin."""
    if not points_xyz:
        return default_cordon_for_bounds(bounds, enabled=enabled) if bounds is not None else None
    xs = [float(p[0]) for p in points_xyz]
    ys = [float(p[1]) for p in points_xyz]
    zs = [float(p[2]) for p in points_xyz]
    mxy = max(256.0, float(margin_xy_hu))
    x0 = _snap_val(min(xs) - mxy, snap_grid_hu)
    x1 = _snap_val(max(xs) + mxy, snap_grid_hu)
    y0 = _snap_val(min(ys) - mxy, snap_grid_hu)
    y1 = _snap_val(max(ys) + mxy, snap_grid_hu)
    z0 = _snap_val(min(zs) - max(192.0, float(z_pad_down_hu)), snap_grid_hu)
    z1 = _snap_val(max(zs) + max(256.0, float(z_pad_up_hu)), snap_grid_hu)
    if bounds is not None:
        z0 = _snap_val(min(z0, bounds.min_z - 128.0), snap_grid_hu)
    return VmfCordonBox(enabled=enabled, min_xyz=(x0, y0, z0), max_xyz=(x1, y1, z1))


# ------------------------------------------------------------------ 2D & 3D Interactive Handle Math


def cordon_2d_handles(cordon: VmfCordonBox) -> dict[CordonHandleKind, tuple[float, float]]:
    """Return world XY coordinates for the 4 corner + 4 edge handles of *cordon*."""
    x0, y0, _ = cordon.min_xyz
    x1, y1, _ = cordon.max_xyz
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return {
        "min_x_min_y": (x0, y0),
        "max_x_min_y": (x1, y0),
        "max_x_max_y": (x1, y1),
        "min_x_max_y": (x0, y1),
        "min_x": (x0, cy),
        "max_x": (x1, cy),
        "min_y": (cx, y0),
        "max_y": (cx, y1),
    }


def hit_test_cordon_handle_2d(
    cordon: VmfCordonBox | None,
    world_x: float,
    world_y: float,
    *,
    handle_radius_hu: float = 96.0,
) -> CordonHandleKind | None:
    """Hit-test 2D corner/edge handles or border move band on an enabled Cordon Box."""
    if cordon is None or not cordon.enabled:
        return None
    wx, wy = float(world_x), float(world_y)
    r = max(16.0, float(handle_radius_hu))
    handles = cordon_2d_handles(cordon)
    # 1) Corners take highest priority
    for key in ("min_x_min_y", "max_x_min_y", "max_x_max_y", "min_x_max_y"):
        hx, hy = handles[key]  # type: ignore[index]
        if math.hypot(wx - hx, wy - hy) <= r:
            return key  # type: ignore[return-value]
    # 2) Edge midpoint handles
    for key in ("min_x", "max_x", "min_y", "max_y"):
        hx, hy = handles[key]  # type: ignore[index]
        if math.hypot(wx - hx, wy - hy) <= r:
            return key  # type: ignore[return-value]
    # 3) Border edge grab anywhere along the 4 edges (resized)
    x0, y0, _ = cordon.min_xyz
    x1, y1, _ = cordon.max_xyz
    band = r * 0.65
    if (y0 - band) <= wy <= (y1 + band):
        if abs(wx - x0) <= band:
            return "min_x"
        if abs(wx - x1) <= band:
            return "max_x"
    if (x0 - band) <= wx <= (x1 + band):
        if abs(wy - y0) <= band:
            return "min_y"
        if abs(wy - y1) <= band:
            return "max_y"
    return None


def drag_cordon_handle_2d(
    base_cordon: VmfCordonBox,
    handle: CordonHandleKind,
    start_xy: tuple[float, float],
    curr_xy: tuple[float, float],
    *,
    snap_grid_hu: float = 64.0,
) -> VmfCordonBox:
    """Compute a grid-snapped resized or translated Cordon Box from a 2D drag delta."""
    dx = _snap_val(float(curr_xy[0]) - float(start_xy[0]), snap_grid_hu)
    dy = _snap_val(float(curr_xy[1]) - float(start_xy[1]), snap_grid_hu)
    x0, y0, z0 = base_cordon.min_xyz
    x1, y1, z1 = base_cordon.max_xyz
    lim = CORDON_SAFE_INTERIOR_LIMIT_HU

    if handle == "move":
        dx = _clamp(dx, -lim - x0, lim - x1)
        dy = _clamp(dy, -lim - y0, lim - y1)
        return VmfCordonBox(
            enabled=base_cordon.enabled,
            min_xyz=(x0 + dx, y0 + dy, z0),
            max_xyz=(x1 + dx, y1 + dy, z1),
            skybox_thickness_hu=base_cordon.skybox_thickness_hu,
        )

    if "min_x" in handle:
        x0 = _clamp(x0 + dx, -lim, x1 - MIN_CORDON_SPAN_XY_HU)
    if "max_x" in handle:
        x1 = _clamp(x1 + dx, x0 + MIN_CORDON_SPAN_XY_HU, lim)
    if "min_y" in handle:
        y0 = _clamp(y0 + dy, -lim, y1 - MIN_CORDON_SPAN_XY_HU)
    if "max_y" in handle:
        y1 = _clamp(y1 + dy, y0 + MIN_CORDON_SPAN_XY_HU, lim)
    return VmfCordonBox(
        enabled=base_cordon.enabled,
        min_xyz=(x0, y0, z0),
        max_xyz=(x1, y1, z1),
        skybox_thickness_hu=base_cordon.skybox_thickness_hu,
    )


def cordon_3d_face_handles(cordon: VmfCordonBox) -> dict[CordonHandleKind, tuple[float, float, float]]:
    """Return the 6 face-center 3D handle positions (±X, ±Y, ±Z) of *cordon*."""
    x0, y0, z0 = cordon.min_xyz
    x1, y1, z1 = cordon.max_xyz
    cx, cy, cz = cordon.center_xyz
    return {
        "min_x": (x0, cy, cz),
        "max_x": (x1, cy, cz),
        "min_y": (cx, y0, cz),
        "max_y": (cx, y1, cz),
        "min_z": (cx, cy, z0),
        "max_z": (cx, cy, z1),
    }


def _ray_point_distance(
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    pt: tuple[float, float, float],
) -> tuple[float, float]:
    dx, dy, dz = pt[0] - ro[0], pt[1] - ro[1], pt[2] - ro[2]
    t = dx * rd[0] + dy * rd[1] + dz * rd[2]
    if t <= 0.0:
        return math.inf, t
    px, py, pz = ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t
    return math.sqrt((pt[0] - px) ** 2 + (pt[1] - py) ** 2 + (pt[2] - pz) ** 2), t


def hit_test_cordon_handle_3d(
    cordon: VmfCordonBox | None,
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    *,
    handle_radius_hu: float = 128.0,
) -> CordonHandleKind | None:
    """Raycast against the 6 face-center 3D resize handles of *cordon*."""
    if cordon is None or not cordon.enabled:
        return None
    r = max(32.0, float(handle_radius_hu))
    best_key: CordonHandleKind | None = None
    best_t = math.inf
    for key, pos in cordon_3d_face_handles(cordon).items():
        dist, t = _ray_point_distance(ro, rd, pos)
        if dist <= r and t < best_t:
            best_t = t
            best_key = key
    return best_key


def _closest_axis_param(
    axis_origin: tuple[float, float, float],
    axis_dir: tuple[float, float, float],
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
) -> float | None:
    # Closest point on line L1 = axis_origin + s * axis_dir to ray L2 = ro + t * rd
    u = axis_dir
    v = rd
    w = (axis_origin[0] - ro[0], axis_origin[1] - ro[1], axis_origin[2] - ro[2])
    a = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
    b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    c = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
    d = u[0] * w[0] + u[1] * w[1] + u[2] * w[2]
    e = v[0] * w[0] + v[1] * w[1] + v[2] * w[2]
    denom = a * c - b * b
    if abs(denom) < 1e-8:
        return None
    return (b * e - c * d) / denom


def drag_cordon_handle_3d(
    base_cordon: VmfCordonBox,
    handle: CordonHandleKind,
    start_ro: tuple[float, float, float],
    start_rd: tuple[float, float, float],
    curr_ro: tuple[float, float, float],
    curr_rd: tuple[float, float, float],
    *,
    snap_grid_hu: float = 64.0,
) -> VmfCordonBox:
    """Project a 3D drag onto one Cordon Box face axis (±X, ±Y, ±Z) snapped to *snap_grid_hu*."""
    handles = cordon_3d_face_handles(base_cordon)
    if handle not in handles:
        return base_cordon
    origin = handles[handle]
    axis_vec = (
        (1.0, 0.0, 0.0)
        if handle in ("min_x", "max_x")
        else ((0.0, 1.0, 0.0) if handle in ("min_y", "max_y") else (0.0, 0.0, 1.0))
    )
    s0 = _closest_axis_param(origin, axis_vec, start_ro, start_rd)
    s1 = _closest_axis_param(origin, axis_vec, curr_ro, curr_rd)
    if s0 is None or s1 is None:
        return base_cordon
    delta = _snap_val(s1 - s0, snap_grid_hu)
    x0, y0, z0 = base_cordon.min_xyz
    x1, y1, z1 = base_cordon.max_xyz
    lim = CORDON_SAFE_INTERIOR_LIMIT_HU
    if handle == "min_x":
        x0 = _clamp(x0 + delta, -lim, x1 - MIN_CORDON_SPAN_XY_HU)
    elif handle == "max_x":
        x1 = _clamp(x1 + delta, x0 + MIN_CORDON_SPAN_XY_HU, lim)
    elif handle == "min_y":
        y0 = _clamp(y0 + delta, -lim, y1 - MIN_CORDON_SPAN_XY_HU)
    elif handle == "max_y":
        y1 = _clamp(y1 + delta, y0 + MIN_CORDON_SPAN_XY_HU, lim)
    elif handle == "min_z":
        z0 = _clamp(z0 + delta, -lim, z1 - MIN_CORDON_SPAN_Z_HU)
    elif handle == "max_z":
        z1 = _clamp(z1 + delta, z0 + MIN_CORDON_SPAN_Z_HU, lim)
    return VmfCordonBox(
        enabled=base_cordon.enabled,
        min_xyz=(x0, y0, z0),
        max_xyz=(x1, y1, z1),
        skybox_thickness_hu=base_cordon.skybox_thickness_hu,
    )


__all__ = [
    "CORDON_SAFE_INTERIOR_LIMIT_HU",
    "CordonHandleKind",
    "DEFAULT_CORDON_SKYBOX_THICKNESS_HU",
    "MIN_CORDON_SPAN_XY_HU",
    "MIN_CORDON_SPAN_Z_HU",
    "VmfCordonBox",
    "cordon_2d_handles",
    "cordon_3d_face_handles",
    "default_cordon_for_bounds",
    "drag_cordon_handle_2d",
    "drag_cordon_handle_3d",
    "fit_cordon_around_point",
    "fit_cordon_around_points",
    "hit_test_cordon_handle_2d",
    "hit_test_cordon_handle_3d",
]
