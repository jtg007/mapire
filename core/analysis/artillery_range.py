"""Pure-core Empires 2.39 artillery ballistics & range ring calculator (AP-5b).

All projectile and vehicle elevation constants are verified directly against
the official Empires 2.39 client/server binaries and VPK scripts:

- ``sv_gravity`` = ``800.0 HU/s²`` (verified default of the ``sv_gravity``
  ConVar in both ``empires/bin/server.dll`` and ``empires/bin/client.dll``,
  with no overrides in ``config_dir.vpk`` / ``scripts_dir.vpk``).
- Artillery chassis barrel pitch limits: ``Seat 1 Min Pitch = -15``,
  ``Seat 1 Max Pitch = -85`` in both ``scripts/vehicle_imp_arty_tank.txt`` and
  ``scripts/vehicle_nf_arty_tank.txt`` (Source pitch sign convention: negative
  pitch aims upward, so legal barrel elevation is ``15° .. 85°`` above horizon).
  Because ``45°`` lies strictly inside ``[15°, 85°]``, optimal flat-ground
  range is achieved at ``45°`` and minimum flat-ground mortar-arc range at ``85°``.
- All 4 ``Type = 2`` artillery cannons in ``scripts/vehicle_weapons.txt``:
  - Small Artillery (180mm): ``Speed 2200``, ``Gravity 0.8`` -> ``7,562.5 HU``
  - Medium Artillery (203mm): ``Speed 2400``, ``Gravity 0.7`` -> ``10,285.7 HU``
  - High-Explosive Artillery: ``Speed 2600``, ``Gravity 0.7`` -> ``12,071.4 HU``
  - Ranged Artillery: ``Speed 2800``, ``Gravity 0.6`` -> ``16,333.3 HU``

Strictly pure domain logic: zero Qt and zero Source Engine I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from ..terrain.heightfield import HeightField

# Verified Empires 2.39 physics & artillery chassis limits.
EMPIRES_SV_GRAVITY_HU_S2: float = 800.0
ARTILLERY_MIN_ELEVATION_DEG: float = 15.0
ARTILLERY_MAX_ELEVATION_DEG: float = 85.0
DEFAULT_TERRAIN_RING_AZIMUTH_STEPS: int = 72
DEFAULT_TERRAIN_RING_RADIAL_STEPS: int = 96


class ArtilleryWeaponId(str, Enum):
    """Canonical identifiers for the 4 Empires artillery cannons."""

    SMALL = "small_artillery"
    MEDIUM = "medium_artillery"
    HE = "he_artillery"
    RANGED = "ranged_artillery"


@dataclass(frozen=True)
class ArtilleryWeaponSpec:
    """Verified ``scripts/vehicle_weapons.txt`` parameters for one artillery cannon."""

    weapon_id: ArtilleryWeaponId
    name: str
    short_label: str
    speed_hu_s: float
    gravity_scale: float
    damage: int
    explosion_radius_hu: float
    projectile_spread: float
    cycle_time_s: float
    heat: float
    cost: int
    color_hex: str

    @property
    def rgb_01(self) -> tuple[float, float, float]:
        h = self.color_hex.lstrip("#")
        return (
            int(h[0:2], 16) / 255.0,
            int(h[2:4], 16) / 255.0,
            int(h[4:6], 16) / 255.0,
        )


ARTILLERY_WEAPONS: tuple[ArtilleryWeaponSpec, ...] = (
    ArtilleryWeaponSpec(
        weapon_id=ArtilleryWeaponId.SMALL,
        name="Small Artillery Cannon",
        short_label="Small",
        speed_hu_s=2200.0,
        gravity_scale=0.8,
        damage=150,
        explosion_radius_hu=700.0,
        projectile_spread=0.30,
        cycle_time_s=2.5,
        heat=16.0,
        cost=90,
        color_hex="#4ecdc4",
    ),
    ArtilleryWeaponSpec(
        weapon_id=ArtilleryWeaponId.MEDIUM,
        name="Medium Artillery Cannon",
        short_label="Med",
        speed_hu_s=2400.0,
        gravity_scale=0.7,
        damage=175,
        explosion_radius_hu=800.0,
        projectile_spread=0.25,
        cycle_time_s=3.0,
        heat=21.0,
        cost=110,
        color_hex="#56a8f5",
    ),
    ArtilleryWeaponSpec(
        weapon_id=ArtilleryWeaponId.HE,
        name="High-Explosive Artillery",
        short_label="HE",
        speed_hu_s=2600.0,
        gravity_scale=0.7,
        damage=225,
        explosion_radius_hu=1150.0,
        projectile_spread=0.30,
        cycle_time_s=4.0,
        heat=32.0,
        cost=170,
        color_hex="#f59f45",
    ),
    ArtilleryWeaponSpec(
        weapon_id=ArtilleryWeaponId.RANGED,
        name="Ranged Artillery Cannon",
        short_label="Ranged",
        speed_hu_s=2800.0,
        gravity_scale=0.6,
        damage=200,
        explosion_radius_hu=800.0,
        projectile_spread=0.15,
        cycle_time_s=3.5,
        heat=27.0,
        cost=170,
        color_hex="#f25c66",
    ),
)

ARTILLERY_WEAPON_BY_ID: dict[ArtilleryWeaponId, ArtilleryWeaponSpec] = {
    spec.weapon_id: spec for spec in ARTILLERY_WEAPONS
}


def get_artillery_weapon(weapon_id: ArtilleryWeaponId) -> ArtilleryWeaponSpec:
    """Return the verified :class:`ArtilleryWeaponSpec` for ``weapon_id``."""
    return ARTILLERY_WEAPON_BY_ID[weapon_id]


# ---------------------------------------------------------------- pure ballistics


def effective_gravity_hu_s2(
    spec: ArtilleryWeaponSpec,
    *,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float:
    """Downward acceleration ``g_eff = sv_gravity * weapon.gravity_scale`` in HU/s²."""
    g = float(sv_gravity) * float(spec.gravity_scale)
    if not math.isfinite(g) or g <= 0.0:
        raise ValueError("Effective gravity must be finite and > 0")
    return g


def ballistic_flight_time_s(
    spec: ArtilleryWeaponSpec,
    elevation_deg: float,
    delta_z_hu: float = 0.0,
    *,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float | None:
    """Descending impact flight time (s) for a shell hitting target height ``z0 + delta_z_hu``."""
    g_eff = effective_gravity_hu_s2(spec, sv_gravity=sv_gravity)
    v = float(spec.speed_hu_s)
    vy = v * math.sin(math.radians(float(elevation_deg)))
    disc = vy * vy - 2.0 * g_eff * float(delta_z_hu)
    if disc < 0.0:
        return None
    t = (vy + math.sqrt(disc)) / g_eff
    return t if t > 0.0 else None


def ballistic_range_for_delta_z_hu(
    spec: ArtilleryWeaponSpec,
    elevation_deg: float,
    delta_z_hu: float = 0.0,
    *,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float | None:
    """Horizontal range (HU) at launch elevation ``elevation_deg`` to ``z0 + delta_z_hu``."""
    t = ballistic_flight_time_s(spec, elevation_deg, delta_z_hu, sv_gravity=sv_gravity)
    if t is None:
        return None
    vx = float(spec.speed_hu_s) * math.cos(math.radians(float(elevation_deg)))
    return max(0.0, vx * t)


def flat_range_at_angle_hu(
    spec: ArtilleryWeaponSpec,
    elevation_deg: float,
    *,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float:
    """Flat-ground horizontal range ``v² * sin(2θ) / g_eff`` in HU."""
    g_eff = effective_gravity_hu_s2(spec, sv_gravity=sv_gravity)
    v = float(spec.speed_hu_s)
    sin2 = math.sin(math.radians(2.0 * float(elevation_deg)))
    return max(0.0, (v * v * sin2) / g_eff)


def apex_height_hu(
    spec: ArtilleryWeaponSpec,
    elevation_deg: float,
    *,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float:
    """Peak trajectory altitude above launch origin (HU)."""
    g_eff = effective_gravity_hu_s2(spec, sv_gravity=sv_gravity)
    vy = float(spec.speed_hu_s) * math.sin(math.radians(float(elevation_deg)))
    return (vy * vy) / (2.0 * g_eff) if vy > 0.0 else 0.0


def max_range_for_delta_z_hu(
    spec: ArtilleryWeaponSpec,
    delta_z_hu: float = 0.0,
    *,
    min_elevation_deg: float = ARTILLERY_MIN_ELEVATION_DEG,
    max_elevation_deg: float = ARTILLERY_MAX_ELEVATION_DEG,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float:
    """Exact maximum horizontal range (HU) over legal barrel elevations ``[min_deg, max_deg]``."""
    g_eff = effective_gravity_hu_s2(spec, sv_gravity=sv_gravity)
    v = float(spec.speed_hu_s)
    dz = float(delta_z_hu)
    lo = max(0.0, min(89.9, float(min_elevation_deg)))
    hi = max(lo, min(89.9, float(max_elevation_deg)))

    # Maximum possible apex even at vertical launch is v² / (2 g_eff).
    if dz >= (v * v) / (2.0 * g_eff):
        return 0.0

    candidates = [lo, hi]
    denom = 2.0 * (v * v - g_eff * dz)
    if denom > 0.0:
        sin_opt = v / math.sqrt(denom)
        if 0.0 <= sin_opt <= 1.0:
            opt_deg = math.degrees(math.asin(sin_opt))
            candidates.append(min(hi, max(lo, opt_deg)))

    best = 0.0
    for deg in candidates:
        r = ballistic_range_for_delta_z_hu(spec, deg, dz, sv_gravity=sv_gravity)
        if r is not None and r > best:
            best = r
    return best


def max_flat_range_hu(
    spec: ArtilleryWeaponSpec,
    *,
    min_elevation_deg: float = ARTILLERY_MIN_ELEVATION_DEG,
    max_elevation_deg: float = ARTILLERY_MAX_ELEVATION_DEG,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float:
    """Maximum flat-ground range (HU) respecting the artillery chassis pitch limits."""
    return max_range_for_delta_z_hu(
        spec,
        0.0,
        min_elevation_deg=min_elevation_deg,
        max_elevation_deg=max_elevation_deg,
        sv_gravity=sv_gravity,
    )


def min_flat_range_hu(
    spec: ArtilleryWeaponSpec,
    *,
    max_elevation_deg: float = ARTILLERY_MAX_ELEVATION_DEG,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> float:
    """Minimum flat-ground high-angle range (dead zone radius at ``max_elevation_deg``)."""
    return flat_range_at_angle_hu(spec, max_elevation_deg, sv_gravity=sv_gravity)


# ---------------------------------------------------------------- vectorized terrain-aware range rings


@dataclass(frozen=True)
class ArtilleryRangeRing:
    """Computed range data for one Empires artillery cannon from one world origin."""

    spec: ArtilleryWeaponSpec
    origin_x_hu: float
    origin_y_hu: float
    origin_z_hu: float
    nominal_max_range_hu: float
    min_range_hu: float
    flight_time_45_s: float
    apex_45_hu: float
    terrain_polygon_xy: tuple[tuple[float, float], ...] | None = None
    terrain_min_reach_hu: float | None = None
    terrain_max_reach_hu: float | None = None

    @property
    def label_text(self) -> str:
        return f"{self.spec.short_label} {self.nominal_max_range_hu:,.0f} HU".replace(",", " ")

    @property
    def compact_label_text(self) -> str:
        return f"{self.spec.short_label} {self.nominal_max_range_hu / 1000.0:.1f}k"


def _vectorized_max_range(
    v: float,
    g_eff: float,
    delta_z: np.ndarray,
    lo_rad: float,
    hi_rad: float,
) -> np.ndarray:
    """Vectorized exact maximum range over ``[lo_rad, hi_rad]`` for an array of ``delta_z``."""
    v2 = v * v
    denom = 2.0 * (v2 - g_eff * delta_z)
    valid = denom > 1e-6
    sin_opt = np.where(valid, v / np.sqrt(np.maximum(denom, 1e-6)), 1.0)
    theta_opt = np.arcsin(np.clip(sin_opt, 0.0, 1.0))
    theta = np.clip(theta_opt, lo_rad, hi_rad)

    def _range_at(angle: np.ndarray | float) -> np.ndarray:
        vy = v * np.sin(angle)
        vx = v * np.cos(angle)
        disc = vy * vy - 2.0 * g_eff * delta_z
        ok = disc >= 0.0
        t = (vy + np.sqrt(np.maximum(disc, 0.0))) / g_eff
        return np.where(ok & (t > 0.0), vx * t, 0.0)

    r_opt = _range_at(theta)
    r_lo = _range_at(lo_rad)
    r_hi = _range_at(hi_rad)
    return np.maximum(r_opt, np.maximum(r_lo, r_hi))


def _sample_field_clamped(field: HeightField, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    rows, cols = field.values.shape
    half_w = field.world_width_hu * 0.5
    half_h = field.world_height_hu * 0.5
    gx = np.clip((xs + half_w) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + half_h) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(np.intp), max(0, cols - 2))
    y0 = np.minimum(np.floor(gy).astype(np.intp), max(0, rows - 2))
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    fx = gx - x0
    fy = gy - y0
    vals = field.values
    top = vals[y0, x0] * (1.0 - fx) + vals[y0, x1] * fx
    bot = vals[y1, x0] * (1.0 - fx) + vals[y1, x1] * fx
    return top * (1.0 - fy) + bot * fy


def sample_terrain_range_polygon(
    field: HeightField,
    origin_x_hu: float,
    origin_y_hu: float,
    spec: ArtilleryWeaponSpec,
    *,
    azimuth_steps: int = DEFAULT_TERRAIN_RING_AZIMUTH_STEPS,
    radial_steps: int = DEFAULT_TERRAIN_RING_RADIAL_STEPS,
    min_elevation_deg: float = ARTILLERY_MIN_ELEVATION_DEG,
    max_elevation_deg: float = ARTILLERY_MAX_ELEVATION_DEG,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> tuple[tuple[tuple[float, float], ...], float, float]:
    """Sample the elevation-compensated 360° reach polygon on ``field`` (vectorized NumPy).

    Returns ``(polygon_xy, min_reach_hu, max_reach_hu)``.
    """
    n_az = max(16, int(azimuth_steps))
    n_rad = max(24, int(radial_steps))
    ox, oy = float(origin_x_hu), float(origin_y_hu)
    half_w, half_h = field.world_width_hu * 0.5, field.world_height_hu * 0.5
    z0 = float(field.sample_world(min(max(ox, -half_w), half_w), min(max(oy, -half_h), half_h)))
    z_min = float(field.values.min())

    v = float(spec.speed_hu_s)
    g_eff = effective_gravity_hu_s2(spec, sv_gravity=sv_gravity)
    lo_rad = math.radians(max(0.0, min(89.9, float(min_elevation_deg))))
    hi_rad = math.radians(max(math.degrees(lo_rad), min(89.9, float(max_elevation_deg))))

    # Upper search bound covers steepest possible downhill drop on this heightfield.
    r_flat = max_flat_range_hu(
        spec,
        min_elevation_deg=min_elevation_deg,
        max_elevation_deg=max_elevation_deg,
        sv_gravity=sv_gravity,
    )
    r_downhill_max = max_range_for_delta_z_hu(
        spec,
        min(0.0, z_min - z0),
        min_elevation_deg=min_elevation_deg,
        max_elevation_deg=max_elevation_deg,
        sv_gravity=sv_gravity,
    )
    r_search = max(r_flat * 1.05, r_downhill_max * 1.04)

    angles = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False, dtype=np.float64)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    radii = np.linspace(0.0, r_search, n_rad, dtype=np.float64)

    xs = ox + cos_a[:, None] * radii[None, :]
    ys = oy + sin_a[:, None] * radii[None, :]
    zs = _sample_field_clamped(field, xs, ys)
    delta_z = zs - z0

    r_cap = _vectorized_max_range(v, g_eff, delta_z, lo_rad, hi_rad)
    diff = r_cap - radii[None, :]  # >= 0 means reachable at radius r
    reachable = diff >= 0.0

    # Find farthest reachable sample per ray with linear interpolation across the crossing.
    reaches = np.empty(n_az, dtype=np.float64)
    for i in range(n_az):
        row_ok = reachable[i]
        idx_arr = np.nonzero(row_ok)[0]
        if idx_arr.size == 0:
            reaches[i] = 0.0
            continue
        last_ok = int(idx_arr[-1])
        if last_ok >= n_rad - 1:
            reaches[i] = float(radii[-1])
            continue
        d0 = float(diff[i, last_ok])
        d1 = float(diff[i, last_ok + 1])
        denom = d0 - d1
        frac = min(1.0, max(0.0, d0 / denom)) if denom > 1e-9 else 0.0
        reaches[i] = float(radii[last_ok] + frac * (radii[last_ok + 1] - radii[last_ok]))

    poly = tuple(
        (float(ox + cos_a[i] * reaches[i]), float(oy + sin_a[i] * reaches[i]))
        for i in range(n_az)
    )
    return poly, float(reaches.min()), float(reaches.max())


def compute_artillery_rings(
    origin_x_hu: float,
    origin_y_hu: float,
    *,
    field: HeightField | None = None,
    terrain_adjusted: bool = False,
    weapons: Sequence[ArtilleryWeaponSpec] = ARTILLERY_WEAPONS,
    azimuth_steps: int = DEFAULT_TERRAIN_RING_AZIMUTH_STEPS,
    radial_steps: int = DEFAULT_TERRAIN_RING_RADIAL_STEPS,
    min_elevation_deg: float = ARTILLERY_MIN_ELEVATION_DEG,
    max_elevation_deg: float = ARTILLERY_MAX_ELEVATION_DEG,
    sv_gravity: float = EMPIRES_SV_GRAVITY_HU_S2,
) -> tuple[ArtilleryRangeRing, ...]:
    """Compute range rings for the requested Empires artillery cannons from ``(origin_x_hu, origin_y_hu)``."""
    ox, oy = float(origin_x_hu), float(origin_y_hu)
    if field is not None:
        half_w, half_h = field.world_width_hu * 0.5, field.world_height_hu * 0.5
        oz = float(field.sample_world(min(max(ox, -half_w), half_w), min(max(oy, -half_h), half_h)))
    else:
        oz = 0.0

    opt_flat_deg = min(max(45.0, float(min_elevation_deg)), float(max_elevation_deg))
    rings: list[ArtilleryRangeRing] = []
    for spec in weapons:
        r_max = max_flat_range_hu(
            spec,
            min_elevation_deg=min_elevation_deg,
            max_elevation_deg=max_elevation_deg,
            sv_gravity=sv_gravity,
        )
        r_min = min_flat_range_hu(
            spec,
            max_elevation_deg=max_elevation_deg,
            sv_gravity=sv_gravity,
        )
        t_45 = ballistic_flight_time_s(spec, opt_flat_deg, 0.0, sv_gravity=sv_gravity) or 0.0
        apex_45 = apex_height_hu(spec, opt_flat_deg, sv_gravity=sv_gravity)
        poly = None
        t_min = None
        t_max = None
        if terrain_adjusted and field is not None:
            poly, t_min, t_max = sample_terrain_range_polygon(
                field,
                ox,
                oy,
                spec,
                azimuth_steps=azimuth_steps,
                radial_steps=radial_steps,
                min_elevation_deg=min_elevation_deg,
                max_elevation_deg=max_elevation_deg,
                sv_gravity=sv_gravity,
            )
        rings.append(
            ArtilleryRangeRing(
                spec=spec,
                origin_x_hu=ox,
                origin_y_hu=oy,
                origin_z_hu=oz,
                nominal_max_range_hu=r_max,
                min_range_hu=r_min,
                flight_time_45_s=t_45,
                apex_45_hu=apex_45,
                terrain_polygon_xy=poly,
                terrain_min_reach_hu=t_min,
                terrain_max_reach_hu=t_max,
            )
        )
    return tuple(rings)


__all__ = [
    "ARTILLERY_MAX_ELEVATION_DEG",
    "ARTILLERY_MIN_ELEVATION_DEG",
    "ARTILLERY_WEAPONS",
    "ARTILLERY_WEAPON_BY_ID",
    "ArtilleryRangeRing",
    "ArtilleryWeaponId",
    "ArtilleryWeaponSpec",
    "DEFAULT_TERRAIN_RING_AZIMUTH_STEPS",
    "DEFAULT_TERRAIN_RING_RADIAL_STEPS",
    "EMPIRES_SV_GRAVITY_HU_S2",
    "apex_height_hu",
    "ballistic_flight_time_s",
    "ballistic_range_for_delta_z_hu",
    "compute_artillery_rings",
    "effective_gravity_hu_s2",
    "flat_range_at_angle_hu",
    "get_artillery_weapon",
    "max_flat_range_hu",
    "max_range_for_delta_z_hu",
    "min_flat_range_hu",
    "sample_terrain_range_polygon",
]
