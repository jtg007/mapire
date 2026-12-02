"""Deterministic live procedural polygon-zone evaluation on 3D ``SurfaceQuery`` meshes (D-161).

Pure Python + NumPy only — no Qt, ``srctools``, or hardcoded Steam/Empires paths.
Concrete Empires VPK models are injected via ``model_resolver`` from ``source/vmf_scene/zone_catalog.py``
or specified explicitly via ``ProceduralZone.allowed_models``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from .interfaces import InspectionVolume, ObjectStore, SceneObject, SurfaceQuery
from .overlay import ProceduralZone


@dataclass(frozen=True)
class ZoneModelSpec:
    """Resolved model entry used when placing a procedural-zone prop."""

    model: str
    z_offset_hu: float = 0.0
    footprint_radius_hu: float = 84.0
    fade_min_hu: float = -1.0
    fade_max_hu: float = -1.0
    no_shadow: bool = False
    weight: float = 1.0


@dataclass(frozen=True)
class ZoneRulePreset:
    """Abstract procedural-zone placement recipe (pure core data)."""

    preset_id: str
    label: str
    ecology: str
    kind_weights: tuple[tuple[str, float], ...]
    default_spacing_hu: float = 220.0
    default_max_slope_deg: float = 28.0
    default_density: float = 1.0
    default_avoid_radius_hu: float = 180.0


ZONE_RULE_PRESETS: dict[str, ZoneRulePreset] = {
    "temperate_forest": ZoneRulePreset(
        preset_id="temperate_forest",
        label="Temperate Forest & Cover",
        ecology="temperate_canyon",
        kind_weights=(("tree", 0.42), ("tree_small", 0.25), ("bush", 0.23), ("rock_medium", 0.10)),
        default_spacing_hu=240.0,
        default_max_slope_deg=28.0,
        default_density=1.0,
    ),
    "tropical_cover": ZoneRulePreset(
        preset_id="tropical_cover",
        label="Tropical Palms & Ferns",
        ecology="tropical_archipelago",
        kind_weights=(("tree", 0.38), ("tree_small", 0.27), ("bush", 0.25), ("rock_medium", 0.10)),
        default_spacing_hu=210.0,
        default_max_slope_deg=30.0,
        default_density=1.1,
    ),
    "coastal_foliage": ZoneRulePreset(
        preset_id="coastal_foliage",
        label="Coastal Trees & Rocks",
        ecology="maritime_coast",
        kind_weights=(("tree", 0.35), ("tree_small", 0.25), ("bush", 0.25), ("rock_medium", 0.15)),
        default_spacing_hu=230.0,
        default_max_slope_deg=28.0,
        default_density=1.0,
    ),
    "shrub_cover": ZoneRulePreset(
        preset_id="shrub_cover",
        label="Infantry Shrub & Boulder Cover",
        ecology="temperate_canyon",
        kind_weights=(("bush", 0.55), ("rock_medium", 0.35), ("tree_small", 0.10)),
        default_spacing_hu=170.0,
        default_max_slope_deg=32.0,
        default_density=1.25,
    ),
    "boulder_field": ZoneRulePreset(
        preset_id="boulder_field",
        label="Rocky Cover / Boulders",
        ecology="temperate_canyon",
        kind_weights=(("rock_large", 0.35), ("rock_medium", 0.65)),
        default_spacing_hu=260.0,
        default_max_slope_deg=38.0,
        default_density=0.9,
    ),
}

ZoneModelResolver = Callable[[ProceduralZone], tuple[ZoneModelSpec, ...]]

_MAX_PROPS_PER_ZONE = 400


def polygon_area_hu2(polygon: tuple[tuple[float, float], ...]) -> float:
    """Compute unsigned area of a 2D polygon in square HU (Shoelace formula)."""
    n = len(polygon)
    if n < 3:
        return 0.0
    xs = np.array([p[0] for p in polygon], dtype=np.float64)
    ys = np.array([p[1] for p in polygon], dtype=np.float64)
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def points_in_polygon(points_xy: np.ndarray, polygon: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Vectorized even-odd ray-casting test for ``(N, 2)`` world XY points."""
    n = len(polygon)
    inside = np.zeros((points_xy.shape[0],), dtype=bool)
    if n < 3 or points_xy.shape[0] == 0:
        return inside
    px = points_xy[:, 0]
    py = points_xy[:, 1]
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        cond_y = (yi > py) != (yj > py)
        denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
        x_int = (xj - xi) * (py - yi) / denom + xi
        inside ^= cond_y & (px < x_int)
        j = i
    return inside


def _default_model_specs(zone: ProceduralZone) -> tuple[ZoneModelSpec, ...]:
    if zone.allowed_models:
        return tuple(ZoneModelSpec(model=m) for m in zone.allowed_models)
    preset = ZONE_RULE_PRESETS.get(zone.rule_preset, ZONE_RULE_PRESETS["temperate_forest"])
    return tuple(
        ZoneModelSpec(model=f"preset:{preset.ecology}:{kind}", weight=w)
        for kind, w in preset.kind_weights
    )


def evaluate_procedural_zone(
    zone: ProceduralZone,
    surface: SurfaceQuery,
    existing_objects: ObjectStore | None = None,
    *,
    model_resolver: ZoneModelResolver | None = None,
    water_volumes: tuple[InspectionVolume, ...] = (),
    max_props: int = _MAX_PROPS_PER_ZONE,
) -> tuple[SceneObject, ...]:
    """Deterministically scatter props inside ``zone.polygon`` on the 3D ``surface`` mesh.

    Checks:
    - point-in-polygon containment
    - 3D ``surface.sample_ground(x, y)`` (rejects water & missing floor)
    - 3D normal slope ``<= zone.max_slope_deg``
    - optional ``min_height_hu`` / ``max_height_hu`` bounds
    - minimum intra-zone spacing + clearance against ``existing_objects``
    """
    if not zone.enabled or zone.density <= 0.0 or len(zone.polygon) < 3:
        return ()

    specs = (
        tuple(ZoneModelSpec(model=m) for m in zone.allowed_models)
        if zone.allowed_models
        else (model_resolver(zone) if model_resolver is not None else _default_model_specs(zone))
    )
    if not specs:
        return ()

    area = polygon_area_hu2(zone.polygon)
    if area < 16.0:
        return ()

    spacing = max(32.0, float(zone.min_spacing_hu))
    target_count = min(
        int(max_props),
        max(1, int(round((area / (spacing * spacing)) * float(zone.density) * 0.65))),
    )

    xs = [p[0] for p in zone.polygon]
    ys = [p[1] for p in zone.polygon]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    rng = np.random.default_rng(int(zone.seed) & 0xFFFFFFFF)
    # Oversample candidates inside bbox so polygon clipping & slope rejections still fill target_count
    bbox_area = max(1.0, (max_x - min_x) * (max_y - min_y))
    fill_ratio = max(0.05, min(1.0, area / bbox_area))
    n_candidates = min(12000, max(target_count * 6, int(math.ceil(target_count * 4.5 / fill_ratio))))

    cand_xy = np.empty((n_candidates, 2), dtype=np.float64)
    cand_xy[:, 0] = rng.uniform(min_x, max_x, size=n_candidates)
    cand_xy[:, 1] = rng.uniform(min_y, max_y, size=n_candidates)
    mask = points_in_polygon(cand_xy, zone.polygon)
    valid_xy = cand_xy[mask]
    if valid_xy.shape[0] == 0:
        return ()

    weights = np.array([max(1e-4, float(s.weight)) for s in specs], dtype=np.float64)
    probs = weights / weights.sum()

    # Cell hash for O(1) intra-zone spacing checks
    cell_size = max(spacing, max(s.footprint_radius_hu for s in specs) * 2.0)
    placed_cells: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    placed_objs: list[SceneObject] = []

    avoid_r = max(0.0, float(zone.avoid_existing_radius_hu))

    for row in valid_xy:
        if len(placed_objs) >= target_count:
            break
        x = float(row[0])
        y = float(row[1])

        layers = surface.sample_layers_at(x, y)
        if not layers:
            hit = surface.sample_ground(x, y)
            if hit is None or hit.surface_kind == "water":
                continue
        else:
            water_zs = [ly.z for ly in layers if ly.surface_kind == "water"]
            solid_layers = [ly for ly in layers if ly.surface_kind != "water"]
            if not solid_layers:
                continue
            hit = max(solid_layers, key=lambda ly: ly.z)
            if water_zs and hit.z <= max(water_zs) + 2.0:
                continue

        if water_volumes and any(
            (wv.bounds_min[0] <= x <= wv.bounds_max[0])
            and (wv.bounds_min[1] <= y <= wv.bounds_max[1])
            and (hit.z <= wv.bounds_max[2] + 2.0)
            for wv in water_volumes
        ):
            continue

        nz = max(-1.0, min(1.0, float(hit.normal[2])))
        slope_deg = math.degrees(math.acos(abs(nz)))
        if slope_deg > float(zone.max_slope_deg):
            continue
        if zone.min_height_hu is not None and hit.z < float(zone.min_height_hu):
            continue
        if zone.max_height_hu is not None and hit.z > float(zone.max_height_hu):
            continue

        spec_idx = int(rng.choice(len(specs), p=probs))
        spec = specs[spec_idx]
        yaw = float(rng.uniform(0.0, 360.0))

        # Check intra-zone spacing
        cx = int(math.floor(x / cell_size))
        cy = int(math.floor(y / cell_size))
        too_close = False
        for dcx in (-1, 0, 1):
            for dcy in (-1, 0, 1):
                for px, py, pr in placed_cells.get((cx + dcx, cy + dcy), ()):
                    req = max(spacing, pr + spec.footprint_radius_hu)
                    if (x - px) ** 2 + (y - py) ** 2 < req * req:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                break
        if too_close:
            continue

        # Check clearance against existing scene objects (buildings, props, bases, resources)
        if existing_objects is not None and avoid_r > 0.0:
            near = existing_objects.query_radius(x, y, avoid_r + spec.footprint_radius_hu)
            if any(
                (o.origin_layer != "procedural_zone" or dict(o.kv).get("_mapire_zone_id") != zone.zone_id)
                and (
                    (o.origin[0] - x) ** 2 + (o.origin[1] - y) ** 2
                    < (avoid_r + max(0.0, o.footprint_radius_hu) * 0.5) ** 2
                )
                for o in near
            ):
                continue

        r = float(spec.footprint_radius_hu)
        z = float(hit.z + spec.z_offset_hu)
        kv_list: list[tuple[str, str]] = [
            ("_mapire_zone_id", zone.zone_id),
            ("solid", "6"),
        ]
        if spec.fade_min_hu > 0.0:
            kv_list.append(("fademindist", f"{spec.fade_min_hu:.0f}"))
        if spec.fade_max_hu > 0.0:
            kv_list.append(("fademaxdist", f"{spec.fade_max_hu:.0f}"))
        if spec.no_shadow:
            kv_list.append(("disableshadows", "1"))

        placed_cells.setdefault((cx, cy), []).append((x, y, r))
        short_label = spec.model.rsplit("/", 1)[-1].replace(".mdl", "")
        placed_objs.append(
            SceneObject(
                object_id=f"zone:{zone.zone_id}:{len(placed_objs):04d}",
                kind="prop",
                classname="prop_static",
                origin=(x, y, z),
                angles=(0.0, round(yaw, 2), 0.0),
                bounds_min=(-r, -r, 0.0),
                bounds_max=(r, r, max(64.0, r * 2.0)),
                bounds_is_fallback=False,
                origin_layer="procedural_zone",
                model=spec.model,
                kv=tuple(kv_list),
                locked=True,
                hammer_id=None,
                label=f"[{zone.zone_id}] {short_label}",
            )
        )

    return tuple(placed_objs)


__all__ = [
    "ZONE_RULE_PRESETS",
    "ZoneModelResolver",
    "ZoneModelSpec",
    "ZoneRulePreset",
    "evaluate_procedural_zone",
    "points_in_polygon",
    "polygon_area_hu2",
]
