"""Pure-core vectorized NumPy 3D entity picking index cached per object-store revision (Wave 2.3).

Replaces the per-mouse-move O(N) Python loop over thousands of entities with a contiguous
``(M, 4)`` NumPy sphere table ``[cx, cy, cz, radius]`` and vectorized batch ray-sphere
intersection (< 0.2 ms on 3,584+ entities).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .vmf_selection import PICKABLE_VMF_ENTITY_KINDS

PICKABLE_ENTITY_KINDS_3D: frozenset[str] = PICKABLE_VMF_ENTITY_KINDS
PROP_TOGGLE_KINDS_3D: frozenset[str] = frozenset({"prop", "resource_prop", "building", "crate"})
_NEAR_ANGLE_FACTOR_SQ: float = 0.016 * 0.016


@dataclass(frozen=True)
class EntityPickIndex3D:
    """Revision-cached vectorized sphere array for O(1)-overhead NumPy 3D entity ray picking."""

    cache_key: tuple[int, int, int, int]
    spheres: np.ndarray  # shape (M, 4) float64: [cx, cy, cz, radius]
    radius_sq: np.ndarray  # shape (M,) float64
    origin_z: np.ndarray  # shape (M,) float64
    is_prop_kind: np.ndarray  # shape (M,) bool
    object_ids: tuple[str, ...]

    @property
    def entity_count(self) -> int:
        return len(self.object_ids)

    def pick_ray(
        self,
        ray_origin: tuple[float, float, float],
        ray_dir: tuple[float, float, float],
        *,
        show_props: bool = True,
        cutaway_z: float | None = None,
    ) -> str | None:
        """Vectorized batch ray-sphere pick returning exact hit (nearest t) else near-angle hit."""
        n = self.spheres.shape[0]
        if n == 0:
            return None

        ro_x, ro_y, ro_z = float(ray_origin[0]), float(ray_origin[1]), float(ray_origin[2])
        rd_x, rd_y, rd_z = float(ray_dir[0]), float(ray_dir[1]), float(ray_dir[2])
        rd_len_sq = rd_x * rd_x + rd_y * rd_y + rd_z * rd_z
        if rd_len_sq < 1e-16:
            return None
        if abs(rd_len_sq - 1.0) > 1e-6:
            inv_len = rd_len_sq ** -0.5
            rd_x *= inv_len
            rd_y *= inv_len
            rd_z *= inv_len

        dx = self.spheres[:, 0] - ro_x
        dy = self.spheres[:, 1] - ro_y
        dz = self.spheres[:, 2] - ro_z
        t = dx * rd_x + dy * rd_y + dz * rd_z

        valid = t > 0.0
        if not show_props:
            valid &= ~self.is_prop_kind
        if cutaway_z is not None:
            valid &= self.origin_z <= float(cutaway_z)
        if not np.any(valid):
            return None

        v_idx = np.nonzero(valid)[0]
        tv = t[v_idx]
        dxv = dx[v_idx]
        dyv = dy[v_idx]
        dzv = dz[v_idx]
        perp_sq = np.maximum(0.0, dxv * dxv + dyv * dyv + dzv * dzv - tv * tv)

        exact = perp_sq <= self.radius_sq[v_idx]
        if np.any(exact):
            e_idx = v_idx[exact]
            e_t = tv[exact]
            return self.object_ids[int(e_idx[int(np.argmin(e_t))])]

        t_sq = tv * tv
        near = perp_sq <= (t_sq * _NEAR_ANGLE_FACTOR_SQ)
        if np.any(near):
            n_idx = v_idx[near]
            ang = perp_sq[near] / t_sq[near]
            return self.object_ids[int(n_idx[int(np.argmin(ang))])]
        return None


def build_entity_pick_index_3d(backend: Any) -> EntityPickIndex3D:
    """Compile a fresh :class:`EntityPickIndex3D` from *backend*'s visible editable active objects."""
    store = backend.objects
    vg_rev = int(getattr(backend, "visgroup_revision", 0))
    cache_key = (id(store), int(getattr(store, "base_revision", 0)), int(store.overlay_revision), vg_rev)
    hidden_vg = backend.visgroup_hidden_object_ids() if hasattr(backend, "visgroup_hidden_object_ids") else frozenset()

    rows: list[tuple[float, float, float, float]] = []
    oz_list: list[float] = []
    prop_flags: list[bool] = []
    oids: list[str] = []

    for obj in store.active_objects():
        if obj.locked or obj.origin_layer == "procedural_zone" or obj.object_id in hidden_vg:
            continue
        if obj.kind not in PICKABLE_ENTITY_KINDS_3D:
            continue
        max_r = max(220.0, 220.0 * float(getattr(obj, "scale", 1.0)))
        r = max(36.0, min(max_r, float(obj.footprint_radius_hu) * 1.15))
        oz = float(obj.origin[2])
        if obj.bounds_min is not None and obj.bounds_max is not None:
            cz = oz + 0.5 * (float(obj.bounds_min[2]) + float(obj.bounds_max[2]))
        else:
            cz = oz + 36.0
        rows.append((float(obj.origin[0]), float(obj.origin[1]), cz, r))
        oz_list.append(oz)
        prop_flags.append(obj.kind in PROP_TOGGLE_KINDS_3D)
        oids.append(obj.object_id)

    if not rows:
        return EntityPickIndex3D(
            cache_key=cache_key,
            spheres=np.zeros((0, 4), dtype=np.float64),
            radius_sq=np.zeros((0,), dtype=np.float64),
            origin_z=np.zeros((0,), dtype=np.float64),
            is_prop_kind=np.zeros((0,), dtype=bool),
            object_ids=(),
        )

    spheres = np.ascontiguousarray(np.asarray(rows, dtype=np.float64))
    radii = spheres[:, 3]
    return EntityPickIndex3D(
        cache_key=cache_key,
        spheres=spheres,
        radius_sq=np.ascontiguousarray(radii * radii, dtype=np.float64),
        origin_z=np.ascontiguousarray(np.asarray(oz_list, dtype=np.float64)),
        is_prop_kind=np.ascontiguousarray(np.asarray(prop_flags, dtype=bool)),
        object_ids=tuple(oids),
    )


def get_entity_pick_index_3d(backend: Any) -> EntityPickIndex3D:
    """Return a cached :class:`EntityPickIndex3D` for *backend*'s active store & visibility revision."""
    store = backend.objects
    vg_rev = int(getattr(backend, "visgroup_revision", 0))
    cache_key = (id(store), int(getattr(store, "base_revision", 0)), int(store.overlay_revision), vg_rev)
    cached = getattr(backend, "_cached_entity_pick_index_3d", None)
    if isinstance(cached, EntityPickIndex3D) and cached.cache_key == cache_key:
        return cached
    index = build_entity_pick_index_3d(backend)
    try:
        setattr(backend, "_cached_entity_pick_index_3d", index)
    except (AttributeError, TypeError):
        pass
    return index


__all__ = [
    "EntityPickIndex3D",
    "PICKABLE_ENTITY_KINDS_3D",
    "PROP_TOGGLE_KINDS_3D",
    "build_entity_pick_index_3d",
    "get_entity_pick_index_3d",
]
