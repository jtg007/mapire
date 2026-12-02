"""2D uniform-grid spatial index for fast radius & pick queries over 1,500+ scene objects."""

from __future__ import annotations

import math
from typing import Iterable

from .interfaces import SceneObject


class ObjectSpatialIndex:
    """Immutable 2D cell-hashed index over ``SceneObject`` instances."""

    def __init__(self, objects: Iterable[SceneObject], *, cell_size_hu: float = 512.0) -> None:
        self._cell_size = max(32.0, float(cell_size_hu))
        self._inv_cell = 1.0 / self._cell_size
        self._objects: tuple[SceneObject, ...] = tuple(objects)
        self._by_id: dict[str, SceneObject] = {obj.object_id: obj for obj in self._objects}
        cells: dict[tuple[int, int], list[int]] = {}
        for idx, obj in enumerate(self._objects):
            cx = math.floor(obj.origin[0] * self._inv_cell)
            cy = math.floor(obj.origin[1] * self._inv_cell)
            cells.setdefault((cx, cy), []).append(idx)
        self._cells: dict[tuple[int, int], tuple[int, ...]] = {
            key: tuple(indices) for key, indices in cells.items()
        }

    @property
    def objects(self) -> tuple[SceneObject, ...]:
        return self._objects

    def get(self, object_id: str) -> SceneObject | None:
        return self._by_id.get(object_id)

    def query_radius(
        self,
        x: float,
        y: float,
        radius_hu: float,
        *,
        kind: str | None = None,
        hidden_ids: frozenset[str] = frozenset(),
    ) -> tuple[SceneObject, ...]:
        r = max(0.0, float(radius_hu))
        r_sq = r * r
        min_cx = math.floor((x - r) * self._inv_cell)
        max_cx = math.floor((x + r) * self._inv_cell)
        min_cy = math.floor((y - r) * self._inv_cell)
        max_cy = math.floor((y + r) * self._inv_cell)
        hits: list[SceneObject] = []
        for cx in range(min_cx, max_cx + 1):
            for cy in range(min_cy, max_cy + 1):
                bucket = self._cells.get((cx, cy))
                if not bucket:
                    continue
                for idx in bucket:
                    obj = self._objects[idx]
                    if obj.object_id in hidden_ids:
                        continue
                    if kind is not None and obj.kind != kind:
                        continue
                    dx = obj.origin[0] - x
                    dy = obj.origin[1] - y
                    if dx * dx + dy * dy <= r_sq:
                        hits.append(obj)
        return tuple(hits)

    def pick_nearest(
        self,
        x: float,
        y: float,
        max_distance_hu: float,
        *,
        kind: str | None = None,
        hidden_ids: frozenset[str] = frozenset(),
    ) -> SceneObject | None:
        candidates = self.query_radius(x, y, max_distance_hu, kind=kind, hidden_ids=hidden_ids)
        best: SceneObject | None = None
        best_dist_sq = max_distance_hu * max_distance_hu
        for obj in candidates:
            dx = obj.origin[0] - x
            dy = obj.origin[1] - y
            d_sq = dx * dx + dy * dy
            if d_sq <= best_dist_sq:
                best_dist_sq = d_sq
                best = obj
        return best


__all__ = ["ObjectSpatialIndex"]
