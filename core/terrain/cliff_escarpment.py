"""Deterministic ``emp_flat``-style cliff escarpment sculpting and cliff-face rock placement.

Pure Python + NumPy; zero Qt or Source I/O imports.
"""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np

from ..layout import ManualProp, Point2D
from ..symmetry.types import SymmetryMode
from ..terrain_settings import SculptStroke
from .heightfield import HeightField

# Safe 360-degree rounded boulder models (never flat-backed cliff slabs towering over sculpted ledges).
CLIFF_FACE_ROCK_MODELS: tuple[str, ...] = (
    "models/common/props_foliage/lake/rocklarge_a.mdl",
    "models/common/props_foliage/lake/rocklarge_b.mdl",
    "models/common/props_foliage/lake/rocklarge_c.mdl",
)


def _signed_polyline_coords(
    xx: np.ndarray,
    yy: np.ndarray,
    points: Sequence[Point2D],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(signed_dist, abs_dist, end_taper)`` to a directed polyline.

    Points to the *left* of the directed segment ``A -> B`` receive positive
    ``signed_dist`` (upper plateau side); points to the *right* receive negative
    ``signed_dist`` (lower floor side).
    """

    best_d2 = np.full(xx.shape, np.inf, dtype=np.float64)
    best_signed = np.zeros(xx.shape, dtype=np.float64)
    best_s = np.zeros(xx.shape, dtype=np.float64)

    seg_starts: list[float] = [0.0]
    for a, b in zip(points, points[1:]):
        seg_starts.append(seg_starts[-1] + math.hypot(b.x - a.x, b.y - a.y))
    total_len = max(seg_starts[-1], 1e-6)

    for idx, (a, b) in enumerate(zip(points, points[1:])):
        ax, ay = float(a.x), float(a.y)
        bx, by = float(b.x), float(b.y)
        dx, dy = bx - ax, by - ay
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-9:
            continue
        seg_len = math.sqrt(len_sq)
        t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / len_sq, 0.0, 1.0)
        cx = ax + t * dx
        cy = ay + t * dy
        rx = xx - cx
        ry = yy - cy
        d2 = rx * rx + ry * ry
        # 2D cross product (dx, dy) x (rx, ry): >0 on left side of A -> B
        cross = (dx * ry - dy * rx) / seg_len
        closer = d2 < best_d2
        best_d2 = np.where(closer, d2, best_d2)
        best_signed = np.where(closer, cross, best_signed)
        best_s = np.where(closer, seg_starts[idx] + t * seg_len, best_s)

    abs_dist = np.sqrt(np.maximum(best_d2, 0.0))
    # Smooth C2 taper at start and end of the cliff line so ends blend cleanly into terrain.
    taper_len = min(total_len * 0.18, 256.0)
    if taper_len > 1e-3:
        u_start = np.clip(best_s / taper_len, 0.0, 1.0)
        u_end = np.clip((total_len - best_s) / taper_len, 0.0, 1.0)
        u = np.minimum(u_start, u_end)
        end_taper = u * u * u * (u * (6.0 * u - 15.0) + 10.0)
    else:
        end_taper = np.ones(xx.shape, dtype=np.float64)
    return best_signed, abs_dist, end_taper


def apply_cliff_stroke(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    stroke: SculptStroke,
) -> np.ndarray:
    """Carve a sharp ``emp_flat``-style cliff escarpment along ``stroke.points``."""

    result = np.array(values, dtype=np.float64, copy=True)
    if len(stroke.points) < 2 or stroke.radius_hu <= 0.0:
        return result
    rows, cols = result.shape
    half_w = float(world_width_hu) * 0.5
    half_h = float(world_height_hu) * 0.5
    step_x = float(world_width_hu) / max(1, cols - 1)
    step_y = float(world_height_hu) / max(1, rows - 1)

    radius = float(stroke.radius_hu)
    xs_pts = [float(p.x) for p in stroke.points]
    ys_pts = [float(p.y) for p in stroke.points]
    c0 = max(0, int(math.floor((min(xs_pts) - radius + half_w) / step_x)))
    c1 = min(cols, int(math.ceil((max(xs_pts) + radius + half_w) / step_x)) + 1)
    r0 = max(0, int(math.floor((min(ys_pts) - radius + half_h) / step_y)))
    r1 = min(rows, int(math.ceil((max(ys_pts) + radius + half_h) / step_y)) + 1)
    if c0 >= c1 or r0 >= r1:
        return result

    grid_x = -half_w + np.arange(c0, c1, dtype=np.float64) * step_x
    grid_y = -half_h + np.arange(r0, r1, dtype=np.float64) * step_y
    xx, yy = np.meshgrid(grid_x, grid_y)

    signed_dist, abs_dist, end_taper = _signed_polyline_coords(xx, yy, stroke.points)
    in_band = abs_dist < radius
    if not np.any(in_band):
        return result

    # Steep escarpment transition band around signed_dist == 0 (~22% of radius, ~65-75 deg face).
    face_half = max(step_x * 1.1, radius * 0.14)
    face_u = np.clip((signed_dist + face_half) / (2.0 * face_half), 0.0, 1.0)
    step_profile = face_u * face_u * face_u * (face_u * (6.0 * face_u - 15.0) + 10.0)

    # Smooth outer falloff on the elevated shelf so it merges naturally beyond radius.
    outer_u = np.clip(1.0 - abs_dist / radius, 0.0, 1.0)
    shelf_envelope = outer_u * outer_u * (3.0 - 2.0 * outer_u)
    weight = np.where(in_band, step_profile * shelf_envelope * end_taper, 0.0)

    patch = result[r0:r1, c0:c1]
    if stroke.target_height_hu is not None:
        target = float(stroke.target_height_hu)
        patch[:] = patch * (1.0 - weight) + np.maximum(patch, target) * weight
    else:
        patch += weight * float(stroke.strength)
    return result


def propose_cliff_face_rocks(
    field: HeightField,
    points: Sequence[Point2D],
    radius_hu: float,
    *,
    seed: int = 0,
    existing_prop_ids: Sequence[str] = (),
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    spacing_hu: float = 420.0,
) -> tuple[ManualProp, ...]:
    """Deterministically propose facing-aligned ``cliff_rock`` props embedded along a cliff line."""

    if len(points) < 2:
        return ()
    from ..symmetry.geometry import symmetric_transforms

    half_w = field.world_width_hu * 0.5 - 256.0
    half_h = field.world_height_hu * 0.5 - 256.0
    used = set(existing_prop_ids)
    step = max(220.0, float(spacing_hu))

    def _next_id() -> str:
        n = len(used) + 1
        while f"prop-{n}" in used:
            n += 1
        pid = f"prop-{n}"
        used.add(pid)
        return pid

    created: list[ManualProp] = []
    accum = step * 0.5
    idx = 0
    for a, b in zip(points, points[1:]):
        dx, dy = float(b.x) - float(a.x), float(b.y) - float(a.y)
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-3:
            continue
        # Outward cliff normal (right side of A -> B)
        nx, ny = dy / seg_len, -dx / seg_len
        base_yaw = math.degrees(math.atan2(ny, nx)) % 360.0
        pos = accum
        while pos <= seg_len:
            t = pos / seg_len
            px = float(a.x) + dx * t + nx * min(72.0, radius_hu * 0.12)
            py = float(a.y) + dy * t + ny * min(72.0, radius_hu * 0.12)
            if abs(px) <= half_w and abs(py) <= half_h:
                digest = hashlib.sha256(f"cliff|{seed}|{idx}|{px:.1f}|{py:.1f}".encode("utf-8")).digest()
                h_int = int.from_bytes(digest[:4], "little")
                model_path = CLIFF_FACE_ROCK_MODELS[h_int % len(CLIFF_FACE_ROCK_MODELS)]
                jitter = ((h_int >> 8) % 25) - 12.0
                yaw = (base_yaw + jitter) % 360.0
                created.append(
                    ManualProp(
                        prop_id=_next_id(),
                        kind_id="cliff_rock",
                        x=px,
                        y=py,
                        yaw_degrees=yaw,
                        variant=h_int % 16,
                        z_offset_hu=-24.0,
                        model_path=model_path,
                    )
                )
                for m_pt, myaw in symmetric_transforms(Point2D(px, py), yaw, symmetry_mode):
                    mx, my = float(m_pt.x), float(m_pt.y)
                    if abs(mx) <= half_w and abs(my) <= half_h:
                        created.append(
                            ManualProp(
                                prop_id=_next_id(),
                                kind_id="cliff_rock",
                                x=mx,
                                y=my,
                                yaw_degrees=myaw % 360.0,
                                variant=h_int % 16,
                                z_offset_hu=-24.0,
                                model_path=model_path,
                            )
                        )
                idx += 1
            pos += step
        accum = pos - seg_len
    return tuple(created)


__all__ = ["CLIFF_FACE_ROCK_MODELS", "apply_cliff_stroke", "propose_cliff_face_rocks"]
