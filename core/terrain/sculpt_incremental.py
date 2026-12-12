"""Incremental O(1)-per-tick procedural terrain sculpting with bit-exact Preview = Export parity (Etappe 2.1).

Replaces full polyline replay from point 0 on every drag tick by caching per-branch
minimum squared distance grids and patching only the local bounding box of newly
appended stroke segments.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from ..layout import Point2D
from ..terrain_settings import SculptFalloff, SculptKind, SculptStroke
from .sculpt import _sample_height, _smooth_patch, apply_sculpt_strokes, sculpt_falloff_weights

_INCREMENTAL_KINDS = frozenset(
    {SculptKind.RAISE, SculptKind.LOWER, SculptKind.FLATTEN, SculptKind.PLATEAU, SculptKind.SMOOTH}
)


def _segment_dist_sq(xx: np.ndarray, yy: np.ndarray, p0: Point2D, p1: Point2D | None) -> np.ndarray:
    ax, ay = float(p0.x), float(p0.y)
    if p1 is None:
        return (xx - ax) ** 2 + (yy - ay) ** 2
    bx, by = float(p1.x), float(p1.y)
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return (xx - ax) ** 2 + (yy - ay) ** 2
    t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / len_sq, 0.0, 1.0)
    px = ax + t * dx
    py = ay + t * dy
    return (xx - px) ** 2 + (yy - py) ** 2


class IncrementalSculptSession:
    """Bit-exact incremental evaluator for live 3D procedural sculpt strokes."""

    def __init__(
        self,
        base_values: np.ndarray,
        world_width_hu: float,
        world_height_hu: float,
        *,
        kind: SculptKind,
        radius_hu: float,
        strength: float,
        target_height_hu: float | None,
        falloff: SculptFalloff = SculptFalloff.SOFT,
    ) -> None:
        self._base = np.array(base_values, dtype=np.float64, copy=True)
        self._working = self._base.copy()
        self._world_w = float(world_width_hu)
        self._world_h = float(world_height_hu)
        self._kind = kind
        self._radius = float(radius_hu)
        self._strength = float(strength)
        self._target_height_hu = target_height_hu
        self._falloff = falloff
        self._applied_point_count = 0
        self._branch_min_d2: list[np.ndarray] = []
        self._branch_targets: list[float] = []
        self._rows, self._cols = self._base.shape
        self._half_w = self._world_w * 0.5
        self._half_h = self._world_h * 0.5
        self._step_x = self._world_w / max(1, self._cols - 1)
        self._step_y = self._world_h / max(1, self._rows - 1)

    @property
    def working_values(self) -> np.ndarray:
        return self._working

    @property
    def applied_point_count(self) -> int:
        return self._applied_point_count

    def _can_run_incremental(self, strokes: Sequence[SculptStroke]) -> bool:
        if not strokes or self._rows < 2 or self._cols < 2 or self._radius <= 0.0 or self._strength <= 0.0:
            return False
        if self._kind not in _INCREMENTAL_KINDS:
            return False
        if self._kind is SculptKind.SMOOTH and len(strokes) > 1:
            return False
        return True

    def _apply_branch_to_patch(
        self,
        patch: np.ndarray,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        d2_grid: np.ndarray,
        target_h: float,
    ) -> None:
        radius = self._radius
        d2_patch = d2_grid[r0:r1, c0:c1]
        if not np.any(d2_patch < radius * radius):
            return
        dist = np.sqrt(np.minimum(d2_patch, radius * radius))
        norm = np.clip(dist / radius, 0.0, 1.0)
        fo = sculpt_falloff_weights(norm, self._falloff)
        if self._kind is SculptKind.RAISE:
            patch += fo * self._strength
        elif self._kind is SculptKind.LOWER:
            patch -= fo * self._strength
        elif self._kind is SculptKind.FLATTEN:
            w = np.clip(fo * min(1.0, self._strength), 0.0, 1.0)
            patch[:] = patch * (1.0 - w) + target_h * w
        elif self._kind is SculptKind.SMOOTH:
            pr0 = max(0, r0 - 4)
            pr1 = min(self._rows, r1 + 4)
            pc0 = max(0, c0 - 4)
            pc1 = min(self._cols, c1 + 4)
            blurred_pad = _smooth_patch(self._base[pr0:pr1, pc0:pc1], passes=4)
            blurred = blurred_pad[r0 - pr0 : r1 - pr0, c0 - pc0 : c1 - pc0]
            w = np.clip(fo * min(1.0, self._strength), 0.0, 1.0)
            patch[:] = patch * (1.0 - w) + blurred * w
        elif self._kind is SculptKind.PLATEAU:
            if self._falloff is SculptFalloff.SHARP:
                inner_radius = radius * 0.84
            elif self._falloff is SculptFalloff.LINEAR:
                inner_radius = radius * 0.72
            else:
                inner_radius = radius * 0.62
            ramp_width = max(radius - inner_radius, 1e-6)
            ramp_t = np.clip(1.0 - (dist - inner_radius) / ramp_width, 0.0, 1.0)
            if self._falloff is SculptFalloff.LINEAR:
                outer_curve = ramp_t
            else:
                outer_curve = ramp_t * ramp_t * ramp_t * (ramp_t * (6.0 * ramp_t - 15.0) + 10.0)
            plat_fo = np.where(dist <= inner_radius, 1.0, outer_curve)
            patch[:] = patch * (1.0 - plat_fo) + target_h * plat_fo

    def apply_incremental(
        self,
        strokes: Sequence[SculptStroke],
    ) -> tuple[np.ndarray, tuple[float, float, float, float] | None]:
        """Advance working heights for newly appended points; return ``(values, step_aabb)``.

        Falls back transparently to ``apply_sculpt_strokes`` for non-incremental kinds
        (``RAMP``, ``CLIFF``, ``ROUGHEN``, ``POCKET``) or when points were reset/shortened.
        """

        if not strokes:
            return self._working.copy(), None
        n_pts = len(strokes[0].points)
        if (
            not self._can_run_incremental(strokes)
            or n_pts < self._applied_point_count
            or (self._branch_min_d2 and len(self._branch_min_d2) != len(strokes))
        ):
            self._working = apply_sculpt_strokes(self._base, self._world_w, self._world_h, strokes)
            self._applied_point_count = n_pts
            self._branch_min_d2.clear()
            return self._working.copy(), None

        if n_pts == self._applied_point_count and self._applied_point_count > 0:
            return self._working.copy(), None

        if not self._branch_min_d2:
            self._branch_min_d2 = [np.full((self._rows, self._cols), np.inf, dtype=np.float64) for _ in strokes]
            self._branch_targets = []
            for st in strokes:
                if self._target_height_hu is not None:
                    self._branch_targets.append(float(self._target_height_hu))
                elif self._kind is SculptKind.PLATEAU and st.points:
                    self._branch_targets.append(
                        _sample_height(self._base, self._world_w, self._world_h, st.points[0]) + self._strength
                    )
                elif st.points:
                    self._branch_targets.append(
                        _sample_height(self._base, self._world_w, self._world_h, st.points[0])
                    )
                else:
                    self._branch_targets.append(0.0)

        start_idx = max(0, self._applied_point_count - 1) if self._applied_point_count > 0 else 0
        radius = self._radius
        pad = 4 if self._kind is SculptKind.SMOOTH else 1
        dirty_boxes: list[tuple[int, int, int, int]] = []
        aabb_min_x = math.inf
        aabb_min_y = math.inf
        aabb_max_x = -math.inf
        aabb_max_y = -math.inf

        for b_idx, st in enumerate(strokes):
            seg_pts = st.points[start_idx:]
            if not seg_pts:
                continue
            xs_pts = [float(p.x) for p in seg_pts]
            ys_pts = [float(p.y) for p in seg_pts]
            min_x, max_x = min(xs_pts) - radius, max(xs_pts) + radius
            min_y, max_y = min(ys_pts) - radius, max(ys_pts) + radius
            aabb_min_x = min(aabb_min_x, min_x)
            aabb_min_y = min(aabb_min_y, min_y)
            aabb_max_x = max(aabb_max_x, max_x)
            aabb_max_y = max(aabb_max_y, max_y)

            c0 = max(0, int(math.floor((min_x + self._half_w) / self._step_x)) - pad)
            c1 = min(self._cols, int(math.ceil((max_x + self._half_w) / self._step_x)) + 1 + pad)
            r0 = max(0, int(math.floor((min_y + self._half_h) / self._step_y)) - pad)
            r1 = min(self._rows, int(math.ceil((max_y + self._half_h) / self._step_y)) + 1 + pad)
            if c0 >= c1 or r0 >= r1:
                continue

            gx = -self._half_w + np.arange(c0, c1, dtype=np.float64) * self._step_x
            gy = -self._half_h + np.arange(r0, r1, dtype=np.float64) * self._step_y
            xx, yy = np.meshgrid(gx, gy)
            d2_sub = self._branch_min_d2[b_idx][r0:r1, c0:c1]
            if len(seg_pts) == 1:
                np.minimum(d2_sub, _segment_dist_sq(xx, yy, seg_pts[0], None), out=d2_sub)
            else:
                for p_a, p_b in zip(seg_pts, seg_pts[1:]):
                    np.minimum(d2_sub, _segment_dist_sq(xx, yy, p_a, p_b), out=d2_sub)
            dirty_boxes.append((r0, r1, c0, c1))

        for r0, r1, c0, c1 in dirty_boxes:
            patch = self._base[r0:r1, c0:c1].copy()
            for j, d2_grid in enumerate(self._branch_min_d2):
                self._apply_branch_to_patch(patch, r0, r1, c0, c1, d2_grid, self._branch_targets[j])
            self._working[r0:r1, c0:c1] = patch

        self._applied_point_count = n_pts
        step_aabb = (aabb_min_x, aabb_min_y, aabb_max_x, aabb_max_y) if math.isfinite(aabb_min_x) else None
        return self._working.copy(), step_aabb


__all__ = ["IncrementalSculptSession"]
