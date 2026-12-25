"""Pure-core 3D spatial Dirty-Box cache for Empires vehicle & build-yard probes (Etappe 2C).

Registers every vehicle/infantry drive simulation and ``EMPIRES_INGAME`` building
placement probe under a deterministic key alongside its exact swept 3D world AABB
(``swept_bounds_hu``, expanded by hull/footprint dimensions + 64 HU safety margin).

On every scene mutation, Undo (``Ctrl+Z``), or Redo (``Ctrl+Y``), the caller computes
the real ``old_aabb U new_aabb`` touched 3D bounding boxes and invalidates ONLY those
cached probes whose ``swept_bounds_hu`` intersect a touched box (``aabb_intersects``).
Untouched routes and build yards return ``cache_hit=True`` in ``< 1 ms``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

from .empires_build_catalog import (
    BuildRuleProfile,
    BuildingKind,
    DEFAULT_STRICT_CLEARANCE_HU,
    REFINERY_RESOURCE_SNAP_RADIUS_HU,
    building_obb_geometry,
    get_building_spec,
)
from .layout import Faction
from .playtest_sim import INFANTRY_EYE_STAND_HU, INFANTRY_RADIUS_HU, PlaytestMode
from .playtest_vehicles import VehicleSpec
from .scene_snapshot import (
    AABB6,
    SceneInventorySnapshot,
    aabb6_intersects,
    normalize_aabb6,
    union_aabb6,
)

DEFAULT_SAFETY_MARGIN_HU: float = 64.0
DEFAULT_VEHICLE_HULL_HEIGHT_HU: float = 160.0
DEFAULT_Z_BELOW_PADDING_HU: float = 128.0
DEFAULT_Z_OVERHEAD_CLEARANCE_HU: float = 256.0

aabb_intersects = aabb6_intersects


def _r2(v: float) -> float:
    return round(float(v), 2)


def _r3(v: float) -> float:
    return round(float(v), 3)


def _clone_json_like(value: Any) -> Any:
    """Fast recursive deep copy for JSON-compatible probe payloads (sub-0.05 ms)."""
    if isinstance(value, dict):
        return {k: _clone_json_like(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_json_like(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_json_like(v) for v in value)
    return value


def _hash_key(prefix: str, payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(raw).hexdigest()[:24]}"


def make_vehicle_probe_key(
    *,
    scene_key: str,
    unit: str,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    waypoints: Sequence[Sequence[float]] = (),
    max_time_s: float = 90.0,
    goal_tolerance_hu: float = 160.0,
) -> str:
    """Build a deterministic cache key for a vehicle or infantry drive simulation."""
    return _hash_key(
        "drive",
        {
            "scene_key": str(scene_key or ""),
            "unit": str(unit or "").strip().lower(),
            "start_xy": [_r3(start_xy[0]), _r3(start_xy[1])],
            "goal_xy": [_r3(goal_xy[0]), _r3(goal_xy[1])],
            "waypoints": [[_r3(p[0]), _r3(p[1])] for p in waypoints],
            "max_time_s": _r3(max_time_s),
            "goal_tolerance_hu": _r3(goal_tolerance_hu),
        },
    )


def make_build_probe_key(
    *,
    scene_key: str,
    faction: str,
    building_kind: str,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float = 0.0,
    profile: str = "empires_ingame",
) -> str:
    """Build a deterministic cache key for one Empires building placement probe."""
    return _hash_key(
        "build",
        {
            "scene_key": str(scene_key or ""),
            "faction": str(faction or "").strip().upper(),
            "building_kind": str(building_kind or "").strip().lower(),
            "x_hu": _r3(x_hu),
            "y_hu": _r3(y_hu),
            "yaw_degrees": _r3(float(yaw_degrees) % 360.0),
            "profile": str(profile or "empires_ingame").strip().lower(),
        },
    )


def compute_vehicle_swept_bounds_hu(
    *,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    waypoints: Sequence[Sequence[float]] = (),
    path_samples_hu: Sequence[Sequence[float]] = (),
    stuck_at_hu: Sequence[float] | None = None,
    mode: PlaytestMode = PlaytestMode.TANK,
    vspec: VehicleSpec | None = None,
    safety_margin_hu: float = DEFAULT_SAFETY_MARGIN_HU,
) -> AABB6:
    """Compute the exact 3D swept AABB covering a vehicle/infantry probe corridor + margin.

    Includes both the sampled 3D path and the intended ``start -> waypoints -> goal``
    XY envelope so removing a blocking obstacle further along an incomplete/stuck route
    also invalidates the cached result losslessly.
    """
    margin = max(0.0, float(safety_margin_hu))
    xs: list[float] = [float(start_xy[0]), float(goal_xy[0])]
    ys: list[float] = [float(start_xy[1]), float(goal_xy[1])]
    zs: list[float] = []
    for wp in waypoints:
        xs.append(float(wp[0]))
        ys.append(float(wp[1]))
    for pt in path_samples_hu:
        if len(pt) >= 2:
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))
        if len(pt) >= 3:
            zs.append(float(pt[2]))
    if stuck_at_hu is not None and len(stuck_at_hu) >= 3:
        xs.append(float(stuck_at_hu[0]))
        ys.append(float(stuck_at_hu[1]))
        zs.append(float(stuck_at_hu[2]))

    if mode is PlaytestMode.WALK or vspec is None:
        pad_xy = float(INFANTRY_RADIUS_HU) + margin
        hull_h = float(INFANTRY_EYE_STAND_HU) + 40.0
    else:
        pad_xy = max(float(vspec.half_width_hu), float(vspec.half_length_hu), float(vspec.radius_hu)) + margin
        hull_h = max(DEFAULT_VEHICLE_HULL_HEIGHT_HU, float(vspec.gunner_eye_z_hu) + 72.0)

    min_z_raw = min(zs) if zs else -512.0
    max_z_raw = max(zs) if zs else 512.0
    z_below = DEFAULT_Z_BELOW_PADDING_HU + margin
    z_above = max(hull_h, DEFAULT_Z_OVERHEAD_CLEARANCE_HU) + margin
    return normalize_aabb6((
        min(xs) - pad_xy, min(ys) - pad_xy, min_z_raw - z_below,
        max(xs) + pad_xy, max(ys) + pad_xy, max_z_raw + z_above,
    ))


def compute_empires_build_swept_bounds_hu(
    *,
    faction: Faction,
    building_kind: BuildingKind,
    x_hu: float,
    y_hu: float,
    ground_z_hu: float,
    yaw_degrees: float = 0.0,
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME,
    safety_margin_hu: float = DEFAULT_SAFETY_MARGIN_HU,
) -> AABB6:
    """Compute the exact 3D swept AABB covering an Empires building placement check + margin."""
    margin = max(0.0, float(safety_margin_hu))
    spec = get_building_spec(faction, building_kind)
    clr_pad = DEFAULT_STRICT_CLEARANCE_HU if profile is BuildRuleProfile.STRICT_MAP_DESIGN else 0.0
    _, hull_corners, clr_corners, trace_center, _ = building_obb_geometry(
        spec, float(x_hu), float(y_hu), float(yaw_degrees), clearance_hu=clr_pad
    )
    tx, ty = trace_center
    trace_r = max(float(spec.collision_radius_hu), 64.0)
    if spec.requires_resource_node:
        trace_r = max(trace_r, float(REFINERY_RESOURCE_SNAP_RADIUS_HU))

    xs: list[float] = [float(x_hu), tx - trace_r, tx + trace_r]
    ys: list[float] = [float(y_hu), ty - trace_r, ty + trace_r]
    for corner in (*hull_corners, *clr_corners):
        xs.append(float(corner[0]))
        ys.append(float(corner[1]))

    gz = float(ground_z_hu)
    z_below = max(96.0, float(spec.max_ring_drop_hu)) + margin
    z_above = float(spec.ground_lift_hu) + max(float(spec.height_hu), float(spec.collision_height_hu)) + margin
    return normalize_aabb6((
        min(xs) - margin, min(ys) - margin, gz - z_below,
        max(xs) + margin, max(ys) + margin, gz + z_above,
    ))


def changed_item_bounds_from_snapshots(
    before: SceneInventorySnapshot,
    after: SceneInventorySnapshot,
) -> tuple[AABB6, ...]:
    """Return per-item ``old_aabb U new_aabb`` dirty boxes for every added/modified/removed item.

    Using per-item dirty boxes instead of a single global union prevents mirrored edits
    in opposite corners (e.g. SW + NE) from falsely invalidating untouched sectors (e.g. NW).
    """
    boxes: list[AABB6] = []
    for key, cur in after.items.items():
        prev = before.items.get(key)
        if prev is None:
            boxes.append(cur.bounds_hu)
        elif prev.digest != cur.digest:
            merged = union_aabb6((prev.bounds_hu, cur.bounds_hu))
            if merged is not None:
                boxes.append(merged)
    for key, prev in before.items.items():
        if key not in after.items:
            boxes.append(prev.bounds_hu)
    return tuple(boxes)


@dataclass
class CachedProbeEntry:
    """One cached vehicle drive or Empires building placement probe with its 3D swept AABB."""

    key: str
    probe_kind: str
    scene_key: str
    swept_bounds_hu: AABB6
    payload: dict[str, Any]
    computed_revision: int
    hit_count: int = 0


class SpatialProbeCache:
    """Pure-core 3D Dirty-Box cache with lossless spatial & global invalidation."""

    def __init__(self, *, max_entries: int = 2048) -> None:
        self._max_entries = max(16, int(max_entries))
        self._entries: dict[str, CachedProbeEntry] = {}
        self._scene_key: str | None = None
        self._last_snapshot: SceneInventorySnapshot | None = None
        self._hits: int = 0
        self._misses: int = 0
        self._spatial_invalidations: int = 0
        self._full_clears: int = 0
        self._last_invalidation_reason: str | None = None
        self._last_touched_bounds_hu: AABB6 | None = None

    @property
    def scene_key(self) -> str | None:
        return self._scene_key

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @property
    def last_snapshot(self) -> SceneInventorySnapshot | None:
        return self._last_snapshot

    def __len__(self) -> int:
        return len(self._entries)

    def has_key(self, key: str) -> bool:
        return key in self._entries

    def get(self, key: str, *, scene_key: str | None = None) -> dict[str, Any] | None:
        """Look up a cached probe entry; returns a fresh payload with ``cache_hit=True``."""
        if scene_key is not None and self._scene_key is not None and scene_key != self._scene_key:
            self._misses += 1
            return None
        entry = self._entries.get(key)
        if entry is None:
            self._misses += 1
            return None
        self._hits += 1
        entry.hit_count += 1
        out = _clone_json_like(entry.payload)
        out["cache_hit"] = True
        out["cached_from_revision"] = int(entry.computed_revision)
        out["swept_bounds_hu"] = [_r2(v) for v in entry.swept_bounds_hu]
        return out

    def put(
        self,
        key: str,
        *,
        probe_kind: str,
        scene_key: str,
        swept_bounds_hu: AABB6,
        payload: Mapping[str, Any],
        computed_revision: int,
    ) -> CachedProbeEntry:
        """Store a freshly computed probe result together with its 3D swept AABB."""
        norm_scene = str(scene_key or "")
        if self._scene_key is not None and norm_scene and norm_scene != self._scene_key:
            self.invalidate_all("scene_key_changed")
        if norm_scene:
            self._scene_key = norm_scene
        if key not in self._entries and len(self._entries) >= self._max_entries:
            oldest = next(iter(self._entries))
            del self._entries[oldest]
        stored = _clone_json_like(dict(payload))
        stored.pop("cache_hit", None)
        stored.pop("cached_from_revision", None)
        entry = CachedProbeEntry(
            key=key,
            probe_kind=str(probe_kind),
            scene_key=norm_scene,
            swept_bounds_hu=normalize_aabb6(swept_bounds_hu),
            payload=stored,
            computed_revision=int(computed_revision),
        )
        self._entries[key] = entry
        return entry

    def invalidate_bounds(
        self,
        touched_bounds_hu: AABB6 | None,
        *,
        reason: str = "spatial_mutation",
    ) -> tuple[str, ...]:
        """Invalidate ONLY cached entries whose ``swept_bounds_hu`` intersects *touched_bounds_hu*."""
        if touched_bounds_hu is None or not self._entries:
            return ()
        dirty = normalize_aabb6(touched_bounds_hu)
        evicted = [k for k, entry in self._entries.items() if aabb_intersects(entry.swept_bounds_hu, dirty)]
        for k in evicted:
            del self._entries[k]
        if evicted:
            self._spatial_invalidations += len(evicted)
        self._last_invalidation_reason = str(reason)
        self._last_touched_bounds_hu = dirty
        return tuple(evicted)

    def invalidate_many_bounds(
        self,
        dirty_boxes: Sequence[AABB6],
        *,
        reason: str = "spatial_mutation",
    ) -> tuple[str, ...]:
        """Invalidate every cached entry intersecting ANY dirty box in *dirty_boxes*."""
        if not dirty_boxes or not self._entries:
            return ()
        norm_boxes = [normalize_aabb6(b) for b in dirty_boxes]
        evicted = [
            k
            for k, entry in self._entries.items()
            if any(aabb_intersects(entry.swept_bounds_hu, box) for box in norm_boxes)
        ]
        for k in evicted:
            del self._entries[k]
        if evicted:
            self._spatial_invalidations += len(evicted)
        self._last_invalidation_reason = str(reason)
        self._last_touched_bounds_hu = union_aabb6(norm_boxes)
        return tuple(evicted)

    def invalidate_all(self, reason: str = "global_world_change") -> int:
        """Clear every cached entry (used on map reload, mode switch, or global terrain change)."""
        count = len(self._entries)
        self._entries.clear()
        self._last_snapshot = None
        self._full_clears += 1
        self._last_invalidation_reason = str(reason)
        self._last_touched_bounds_hu = None
        return count

    def sync_snapshot(
        self,
        next_snapshot: SceneInventorySnapshot,
        *,
        force_clear: bool = False,
        reason: str = "scene_mutation",
    ) -> tuple[str, ...]:
        """Advance tracked scene snapshot and evict every probe intersecting changed item AABBs."""
        if force_clear or (self._scene_key is not None and next_snapshot.scene_key != self._scene_key):
            evicted = tuple(self._entries.keys())
            self.invalidate_all("scene_reload_or_global_change" if not force_clear else reason)
            self._scene_key = next_snapshot.scene_key
            self._last_snapshot = next_snapshot
            return evicted
        prev = self._last_snapshot
        self._scene_key = next_snapshot.scene_key
        self._last_snapshot = next_snapshot
        if prev is None:
            return ()
        dirty_boxes = changed_item_bounds_from_snapshots(prev, next_snapshot)
        if not dirty_boxes:
            return ()
        return self.invalidate_many_bounds(dirty_boxes, reason=reason)

    def stats(self) -> dict[str, Any]:
        """Return compact telemetry suitable for MCP probe responses and diagnostics."""
        return {
            "entries": len(self._entries),
            "hits": int(self._hits),
            "misses": int(self._misses),
            "spatial_invalidations": int(self._spatial_invalidations),
            "full_clears": int(self._full_clears),
            "last_invalidation_reason": self._last_invalidation_reason,
            "last_touched_bounds_hu": (
                [_r2(v) for v in self._last_touched_bounds_hu]
                if self._last_touched_bounds_hu is not None
                else None
            ),
        }


__all__ = [
    "CachedProbeEntry",
    "DEFAULT_SAFETY_MARGIN_HU",
    "DEFAULT_VEHICLE_HULL_HEIGHT_HU",
    "SpatialProbeCache",
    "aabb_intersects",
    "changed_item_bounds_from_snapshots",
    "compute_empires_build_swept_bounds_hu",
    "compute_vehicle_swept_bounds_hu",
    "make_build_probe_key",
    "make_vehicle_probe_key",
]
