"""Deterministic, Qt-free first/third-person Infantry Walk & Heavy Tank Drive physics.

Coordinates follow Source / Empires world space in Hammer Units (HU):
``+X`` east, ``+Y`` north, ``+Z`` up.

Angle conventions match :class:`ui.camera_3d.OrbitFlyCamera`:
- ``yaw_deg``: 0 = north (``+Y``), 90 = east (``+X``), clockwise around ``+Z``.
- ``look_pitch_deg``: positive = looking downward, negative = looking upward.
- ``hull_pitch_deg``: positive = tank nose pitched upward (climbing).
- ``hull_roll_deg``: positive = right track lower than left track.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Callable, Sequence

import numpy as np

from .block_zones import ClipBox, resolve_clip_boxes_xy
from .mprefab_geometry import PlaytestSolidObb, resolve_rotated_obbs_xy
from .playtest_vehicle_physics import (
    VehicleGroundProbe as _VehicleGroundProbe,
    _forward_xy,
    _normalize_angle,
    _right_xy,
    probe_vehicle_ground as _probe_vehicle_ground,
    resolve_surface_walls_xy as _resolve_surface_walls_xy,
    step_vehicle_vphysics as _step_tank,
)
from .playtest_vehicles import (
    DEFAULT_VEHICLE_ID,
    EMPIRES_VEHICLES,
    VehicleSpec,
    get_vehicle_spec,
)
from .structure_collision import StructureCollisionIndex
from .terrain.heightfield import HeightField


# ------------------------------------------------------------------ Source / Empires constants

INFANTRY_EYE_STAND_HU: float = 64.0
INFANTRY_EYE_CROUCH_HU: float = 28.0
INFANTRY_WALK_SPEED_HU_S: float = 200.0
INFANTRY_SPRINT_SPEED_HU_S: float = 295.0
INFANTRY_CROUCH_SPEED_HU_S: float = 110.0
INFANTRY_SWIM_SPEED_HU_S: float = 165.0
INFANTRY_GRAVITY_HU_S2: float = 600.0
INFANTRY_JUMP_SPEED_HU_S: float = 255.0
INFANTRY_MAX_SLOPE_DEG: float = 45.0
INFANTRY_STEP_HEIGHT_HU: float = 18.0
INFANTRY_RADIUS_HU: float = 20.0
INFANTRY_WATER_WADE_DEPTH_HU: float = 38.0

# Empires Heavy Tank envelope & climbing profile (measured ~200 HU wide x 320 HU long)
TANK_HALF_WIDTH_HU: float = 100.0
TANK_HALF_LENGTH_HU: float = 160.0
TANK_RADIUS_HU: float = 112.0
TANK_GUNNER_EYE_Z_HU: float = 104.0
TANK_MAX_FWD_SPEED_HU_S: float = 360.0
TANK_MAX_REV_SPEED_HU_S: float = 175.0
TANK_ACCEL_HU_S2: float = 280.0
TANK_BRAKE_DECEL_HU_S2: float = 440.0
TANK_COAST_DECEL_HU_S2: float = 190.0
TANK_TURN_RATE_DEG_S: float = 54.0
TANK_FULL_SPEED_SLOPE_DEG: float = 18.0
TANK_SLOW_SLOPE_DEG: float = 28.0
TANK_STALL_SLOPE_DEG: float = 32.0
TANK_HARD_WALL_SLOPE_DEG: float = 36.0
TANK_MAX_FORD_DEPTH_HU: float = 68.0
TANK_GUN_MAX_DEPRESSION_DEG: float = 10.0  # nose-down below hull plane
TANK_GUN_MAX_ELEVATION_DEG: float = 22.0   # nose-up above hull plane
TANK_FOLLOW_DIST_MIN_HU: float = 240.0
TANK_FOLLOW_DIST_MAX_HU: float = 920.0
TANK_FOLLOW_DIST_DEFAULT_HU: float = 440.0

DEFAULT_BORDER_MARGIN_HU: float = 256.0
MAX_SIM_DT: float = 0.05
_MAX_SUBSTEP_DT: float = 1.0 / 60.0


class PlaytestMode(str, Enum):
    """Active 3D viewport navigation/playtest mode."""

    EDITOR = "editor"
    WALK = "walk"
    TANK = "tank"


class TractionState(str, Enum):
    """Live in-game Empires VPhysics traversability & stuck diagnostics."""

    OK = "ok"
    SLOW = "slow"
    STALL = "stall"
    HIGH_CENTERED = "high_centered"
    NOSE_DIG = "nose_dig"
    SIDE_SLIP = "side_slip"
    TIPPING = "tipping"
    FLOODED = "flooded"
    SWIMMING = "swimming"
    AIRBORNE = "airborne"


@dataclass(frozen=True)
class PlaytestInput:
    """Instantaneous player/driver control state for one simulation step."""

    forward: float = 0.0
    right: float = 0.0
    jump: bool = False
    crouch: bool = False
    sprint: bool = False
    look_yaw_delta_deg: float = 0.0
    look_pitch_delta_deg: float = 0.0


@dataclass(frozen=True)
class GroundSample:
    """Terrain elevation, unit upward surface normal, and steepness at a world XY point."""

    z_hu: float
    normal: tuple[float, float, float]
    slope_deg: float


@dataclass(frozen=True)
class CameraPose:
    """Camera eye/target/angles derived from a :class:`PlaytestState`."""

    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float
    distance_hu: float
    fov_deg: float


@dataclass(frozen=True)
class PlaytestState:
    """Immutable snapshot of the simulated Infantry or Heavy Tank agent."""

    mode: PlaytestMode
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_deg: float = 0.0
    turret_yaw_deg: float = 0.0
    look_pitch_deg: float = 4.0
    hull_pitch_deg: float = 0.0
    hull_roll_deg: float = 0.0
    grounded: bool = True
    crouching: bool = False
    submerged: bool = False
    slope_deg: float = 0.0
    traction: TractionState = TractionState.OK
    speed_hu_s: float = 0.0
    third_person: bool = False
    follow_dist_hu: float = TANK_FOLLOW_DIST_DEFAULT_HU
    gun_elevation_deg: float = 0.0
    hull_down_clear: bool = True
    hit_border: bool = False
    vehicle_id: str = DEFAULT_VEHICLE_ID
    wheel_contact: float = 1.0
    belly_clearance_hu: float = 18.0
    lateral_speed_hu_s: float = 0.0
    steer_angle: float = 0.0
    eye_height_hu: float = INFANTRY_EYE_STAND_HU

    @property
    def speed_kmh(self) -> float:
        """Convert Source HU/s (~1 HU = 0.01905 m) to approximate km/h."""

        return abs(self.speed_hu_s) * 0.01905 * 3.6


HeightSamplerFn = Callable[[float, float], float]


class PlaytestWorld:
    """Read-only terrain, water, border, and obstacle query surface for playtesting."""

    def __init__(
        self,
        *,
        sample_z: HeightSamplerFn,
        bounds_xy: tuple[float, float, float, float],
        water_level_hu: float | None = None,
        obstacles: Sequence[tuple[float, float, float]] = (),
        border_margin_hu: float = DEFAULT_BORDER_MARGIN_HU,
        normal_step_hu: float = 48.0,
        structure_collision: StructureCollisionIndex | None = None,
        clip_boxes: Sequence[ClipBox] = (),
        player_clip_boxes: Sequence[ClipBox] = (),
        solid_obbs: Sequence[PlaytestSolidObb] = (),
        brush_bvh: object | None = None,
        solid_brushes: Sequence[object] = (),
        sample_z_ref: Callable[[float, float, float | None], float] | None = None,
        surface_raycast: Callable[[tuple[float, float, float], tuple[float, float, float], float], object] | None = None,
    ) -> None:
        self._sample_z = sample_z
        self._sample_z_ref = sample_z_ref
        self._surface_raycast = surface_raycast
        min_x, max_x, min_y, max_y = bounds_xy
        self.min_x = float(min_x)
        self.max_x = float(max_x)
        self.min_y = float(min_y)
        self.max_y = float(max_y)
        self.water_level_hu = None if water_level_hu is None else float(water_level_hu)
        self.obstacles: tuple[tuple[float, float, float], ...] = tuple(
            (float(ox), float(oy), max(0.0, float(r))) for ox, oy, r in obstacles if float(r) > 0.0
        )
        max_margin_x = max(0.0, (self.max_x - self.min_x) * 0.25)
        max_margin_y = max(0.0, (self.max_y - self.min_y) * 0.25)
        self.border_margin_hu = min(max(0.0, float(border_margin_hu)), max_margin_x, max_margin_y)
        self.normal_step_hu = max(8.0, float(normal_step_hu))
        self.structure_collision = structure_collision
        self.clip_boxes: tuple[ClipBox, ...] = tuple(
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
            for b in clip_boxes
        )
        self.player_clip_boxes: tuple[ClipBox, ...] = tuple(
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
            for b in player_clip_boxes
        )
        self.brush_bvh = brush_bvh
        self.solid_brushes: tuple[object, ...] = tuple(solid_brushes)
        self.solid_obbs: tuple[PlaytestSolidObb, ...] = tuple(
            (
                float(o[0]), float(o[1]), float(o[2]), float(o[3]),
                float(o[4]), float(o[5]), float(o[6]), float(o[7]),
            )
            for o in solid_obbs
        )

    @classmethod
    def from_heightfield(
        cls,
        field: HeightField,
        *,
        water_level_hu: float | None = None,
        obstacles: Sequence[tuple[float, float, float]] = (),
        border_margin_hu: float = DEFAULT_BORDER_MARGIN_HU,
        structures: Sequence = (),
        clip_boxes: Sequence[ClipBox] = (),
        player_clip_boxes: Sequence[ClipBox] = (),
        solid_obbs: Sequence[PlaytestSolidObb] = (),
        brush_bvh: object | None = None,
        solid_brushes: Sequence[object] = (),
        surface_raycast: Callable[[tuple[float, float, float], tuple[float, float, float], float], object] | None = None,
    ) -> "PlaytestWorld":
        half_w = float(field.world_width_hu) * 0.5
        half_h = float(field.world_height_hu) * 0.5

        def _sampler(x: float, y: float) -> float:
            cx = max(-half_w, min(half_w, float(x)))
            cy = max(-half_h, min(half_h, float(y)))
            return float(field.sample_world(cx, cy))

        step = max(
            16.0,
            min(
                64.0,
                float(field.world_width_hu) / max(1, field.grid_width - 1),
            ),
        )
        struct_col = (
            StructureCollisionIndex.from_structures(structures, field, water_level_hu=water_level_hu)
            if structures
            else None
        )
        return cls(
            sample_z=_sampler,
            bounds_xy=(-half_w, half_w, -half_h, half_h),
            water_level_hu=water_level_hu,
            obstacles=obstacles,
            border_margin_hu=border_margin_hu,
            normal_step_hu=step,
            structure_collision=struct_col,
            clip_boxes=clip_boxes,
            player_clip_boxes=player_clip_boxes,
            solid_obbs=solid_obbs,
            brush_bvh=brush_bvh,
            solid_brushes=solid_brushes,
            surface_raycast=surface_raycast,
        )

    def sample_z(self, x: float, y: float, *, ref_z: float | None = None) -> float:
        cx = max(self.min_x, min(self.max_x, float(x)))
        cy = max(self.min_y, min(self.max_y, float(y)))
        tz = float(self._sample_z_ref(cx, cy, ref_z)) if self._sample_z_ref is not None else float(self._sample_z(cx, cy))
        if self.structure_collision is not None and not self.structure_collision.empty:
            tz, _on_struct = self.structure_collision.sample_surface_z(cx, cy, tz, ref_z=ref_z)
        if self.brush_bvh is not None:
            bhit = self.brush_bvh.sample_ground(cx, cy, ref_z=ref_z)  # type: ignore[attr-defined]
            if bhit is not None and float(bhit.z) > tz:
                if ref_z is None or float(bhit.z) <= float(ref_z) + 128.0:
                    tz = float(bhit.z)
        return tz

    def sample_ground(self, x: float, y: float, *, ref_z: float | None = None) -> GroundSample:
        h = self.normal_step_hu
        cx = max(self.min_x, min(self.max_x, float(x)))
        cy = max(self.min_y, min(self.max_y, float(y)))
        z = self.sample_z(cx, cy, ref_z=ref_z)
        x0 = max(self.min_x, cx - h)
        x1 = min(self.max_x, cx + h)
        y0 = max(self.min_y, cy - h)
        y1 = min(self.max_y, cy + h)
        dzdx = (self.sample_z(x1, cy, ref_z=ref_z) - self.sample_z(x0, cy, ref_z=ref_z)) / max(x1 - x0, 1e-3)
        dzdy = (self.sample_z(cx, y1, ref_z=ref_z) - self.sample_z(cx, y0, ref_z=ref_z)) / max(y1 - y0, 1e-3)
        nx, ny, nz = -dzdx, -dzdy, 1.0
        inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
        nx *= inv
        ny *= inv
        nz *= inv
        slope_deg = math.degrees(math.acos(max(-1.0, min(1.0, nz))))
        return GroundSample(z_hu=z, normal=(nx, ny, nz), slope_deg=slope_deg)

    def clamp_world_xy(self, x: float, y: float, agent_radius_hu: float = 0.0) -> tuple[float, float, bool]:
        inset = self.border_margin_hu + max(0.0, float(agent_radius_hu))
        lo_x = self.min_x + inset
        hi_x = self.max_x - inset
        lo_y = self.min_y + inset
        hi_y = self.max_y - inset
        if lo_x > hi_x:
            lo_x = hi_x = 0.5 * (self.min_x + self.max_x)
        if lo_y > hi_y:
            lo_y = hi_y = 0.5 * (self.min_y + self.max_y)
        cx = max(lo_x, min(hi_x, float(x)))
        cy = max(lo_y, min(hi_y, float(y)))
        hit = (abs(cx - x) > 1e-6) or (abs(cy - y) > 1e-6)
        return cx, cy, hit

    def resolve_obstacles_xy(
        self,
        x: float,
        y: float,
        agent_radius_hu: float,
        *,
        z: float | None = None,
        agent_height_hu: float = 72.0,
        is_infantry: bool = False,
        prev_xy: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        px, py = float(x), float(y)
        ar = max(0.0, float(agent_radius_hu))
        if self.obstacles:
            for _ in range(2):
                moved = False
                for ox, oy, radius in self.obstacles:
                    min_dist = radius + ar
                    dx = px - ox
                    dy = py - oy
                    dist_sq = dx * dx + dy * dy
                    if dist_sq < min_dist * min_dist:
                        dist = math.sqrt(dist_sq)
                        if dist < 1e-6:
                            px = ox + min_dist
                        else:
                            push = (min_dist - dist) / dist
                            px += dx * push
                            py += dy * push
                        moved = True
                if not moved:
                    break
        if self.structure_collision is not None and not self.structure_collision.empty:
            ref_z = float(z) if z is not None else self.sample_z(px, py)
            px, py = self.structure_collision.resolve_walls_xy(
                px, py, ref_z, ar, agent_height_hu=agent_height_hu
            )
        if self.clip_boxes:
            ref_z = float(z) if z is not None else self.sample_z(px, py)
            px, py = resolve_clip_boxes_xy(px, py, ref_z, ar, agent_height_hu, self.clip_boxes)
        if is_infantry and self.player_clip_boxes:
            ref_z = float(z) if z is not None else self.sample_z(px, py)
            px, py = resolve_clip_boxes_xy(px, py, ref_z, ar, agent_height_hu, self.player_clip_boxes)
        if self.solid_obbs:
            ref_z = float(z) if z is not None else self.sample_z(px, py)
            px, py = resolve_rotated_obbs_xy(px, py, ref_z, ar, agent_height_hu, self.solid_obbs)
        if self._surface_raycast is not None and prev_xy is not None:
            ref_z = float(z) if z is not None else self.sample_z(prev_xy[0], prev_xy[1])
            px, py = _resolve_surface_walls_xy(
                self._surface_raycast,
                prev_xy[0],
                prev_xy[1],
                px,
                py,
                ar,
                z=ref_z,
                agent_height_hu=agent_height_hu,
                step_height_hu=18.0 if is_infantry else 36.0,
            )
        if self.solid_brushes:
            from .convex_brush_csg_safe import resolve_convex_brushes_obstacles_xy

            ref_z = float(z) if z is not None else self.sample_z(px, py)
            px, py = resolve_convex_brushes_obstacles_xy(
                self.solid_brushes,  # type: ignore[arg-type]
                px,
                py,
                ar,
                z=ref_z,
                agent_height_hu=agent_height_hu,
                step_height_hu=18.0 if is_infantry else 36.0,
            )
        return px, py


def _check_hull_down_clear(
    world: PlaytestWorld,
    x: float,
    y: float,
    gun_z: float,
    turret_yaw_deg: float,
    look_pitch_deg: float,
) -> bool:
    """True when the turret line of fire clears terrain crests out to 750 HU."""

    fx, fy = _forward_xy(turret_yaw_deg)
    pitch_rad = math.radians(float(look_pitch_deg))
    cos_p = math.cos(pitch_rad)
    dz_per_hu = -math.sin(pitch_rad)
    for dist in (200.0, 360.0, 540.0, 750.0):
        sx = x + fx * (dist * cos_p)
        sy = y + fy * (dist * cos_p)
        ray_z = gun_z + dz_per_hu * dist
        if world.sample_z(sx, sy) > ray_z - 8.0:
            return False
    return True


def create_playtest_state(
    world: PlaytestWorld,
    mode: PlaytestMode,
    x: float,
    y: float,
    *,
    yaw_deg: float = 0.0,
    third_person: bool = False,
    vehicle_id: str = DEFAULT_VEHICLE_ID,
) -> PlaytestState:
    """Spawn a grounded Infantry or Empires vehicle playtest agent inside ``world``."""

    vspec = get_vehicle_spec(vehicle_id)
    radius = vspec.radius_hu if mode is PlaytestMode.TANK else INFANTRY_RADIUS_HU
    cx, cy, hit = world.clamp_world_xy(x, y, radius)
    cx, cy = world.resolve_obstacles_xy(cx, cy, radius)
    cx, cy, hit2 = world.clamp_world_xy(cx, cy, radius)
    norm_yaw = _normalize_angle(yaw_deg)

    if mode is PlaytestMode.TANK:
        probe = _probe_vehicle_ground(world, cx, cy, norm_yaw, vspec)
        z_sup, hp, hr, slope = probe.z_support, probe.hull_pitch_deg, probe.hull_roll_deg, probe.effective_slope_deg
        submerged = (
            world.water_level_hu is not None
            and (world.water_level_hu - z_sup) > vspec.max_ford_depth_hu
        )
        if submerged:
            traction = TractionState.FLOODED
        elif probe.belly_clearance_hu < -8.0:
            traction = TractionState.HIGH_CENTERED
        elif abs(hr) >= vspec.rollover_angle_deg:
            traction = TractionState.TIPPING
        elif slope > vspec.stall_slope_deg:
            traction = TractionState.STALL
        elif slope > vspec.full_speed_slope_deg:
            traction = TractionState.SLOW
        else:
            traction = TractionState.OK
        default_pitch = 12.0 if third_person else 2.0
        if third_person:
            look_pitch = default_pitch
        else:
            look_pitch = max(-vspec.gun_max_elevation_deg - hp, min(vspec.gun_max_depression_deg - hp, default_pitch))
        gun_elev = max(-vspec.gun_max_depression_deg, min(vspec.gun_max_elevation_deg, -look_pitch - hp))
        clear = _check_hull_down_clear(world, cx, cy, z_sup + vspec.gunner_eye_z_hu, norm_yaw, -gun_elev - hp)
        return PlaytestState(
            mode=PlaytestMode.TANK,
            x=cx,
            y=cy,
            z=z_sup,
            yaw_deg=norm_yaw,
            turret_yaw_deg=norm_yaw,
            look_pitch_deg=look_pitch,
            hull_pitch_deg=hp,
            hull_roll_deg=hr,
            grounded=True,
            submerged=submerged,
            slope_deg=slope,
            traction=traction,
            speed_hu_s=0.0,
            third_person=bool(third_person),
            follow_dist_hu=vspec.follow_dist_default_hu,
            gun_elevation_deg=gun_elev,
            hull_down_clear=clear,
            hit_border=hit or hit2,
            vehicle_id=vspec.vehicle_id,
            wheel_contact=probe.wheel_contact,
            belly_clearance_hu=probe.belly_clearance_hu,
            lateral_speed_hu_s=0.0,
        )

    ground = world.sample_ground(cx, cy)
    z = ground.z_hu
    submerged = False
    if world.water_level_hu is not None and (world.water_level_hu - z) > INFANTRY_WATER_WADE_DEPTH_HU:
        z = max(z, world.water_level_hu - INFANTRY_WATER_WADE_DEPTH_HU)
        submerged = True
    traction = TractionState.SWIMMING if submerged else (
        TractionState.STALL if ground.slope_deg > INFANTRY_MAX_SLOPE_DEG else TractionState.OK
    )
    return PlaytestState(
        mode=PlaytestMode.WALK,
        x=cx,
        y=cy,
        z=z,
        yaw_deg=norm_yaw,
        turret_yaw_deg=norm_yaw,
        look_pitch_deg=3.0,
        grounded=not submerged,
        submerged=submerged,
        slope_deg=ground.slope_deg,
        traction=traction,
        speed_hu_s=0.0,
        third_person=False,
        hit_border=hit or hit2,
    )


def _step_walk(state: PlaytestState, world: PlaytestWorld, inp: PlaytestInput, dt: float) -> PlaytestState:
    yaw = _normalize_angle(state.yaw_deg + inp.look_yaw_delta_deg)
    pitch = max(-82.0, min(82.0, state.look_pitch_deg + inp.look_pitch_delta_deg))

    fx, fy = _forward_xy(yaw)
    rx, ry = _right_xy(yaw)
    move_f = max(-1.0, min(1.0, float(inp.forward)))
    move_r = max(-1.0, min(1.0, float(inp.right)))
    wish_x = fx * move_f + rx * move_r
    wish_y = fy * move_f + ry * move_r
    wish_len = math.hypot(wish_x, wish_y)
    if wish_len > 1.0:
        wish_x /= wish_len
        wish_y /= wish_len

    crouching = bool(inp.crouch) and not state.submerged
    if state.submerged:
        target_speed = INFANTRY_SWIM_SPEED_HU_S
    elif crouching:
        target_speed = INFANTRY_CROUCH_SPEED_HU_S
    elif inp.sprint:
        target_speed = INFANTRY_SPRINT_SPEED_HU_S
    else:
        target_speed = INFANTRY_WALK_SPEED_HU_S

    vx = wish_x * target_speed
    vy = wish_y * target_speed
    vz = state.vz

    ground_now = world.sample_ground(state.x, state.y, ref_z=state.z)
    # Steep slope sliding when grounded on >45 deg rock faces
    sliding = state.grounded and not state.submerged and ground_now.slope_deg > INFANTRY_MAX_SLOPE_DEG
    if sliding:
        nx, ny, _nz = ground_now.normal
        n_xy = math.hypot(nx, ny)
        if n_xy > 1e-6:
            down_x, down_y = nx / n_xy, ny / n_xy
            # Block uphill component, add downhill slide
            uphill = -(vx * down_x + vy * down_y)
            if uphill > 0.0:
                vx += down_x * uphill
                vy += down_y * uphill
            vx += down_x * 180.0
            vy += down_y * 180.0

    cand_x = state.x + vx * dt
    cand_y = state.y + vy * dt
    cand_x, cand_y = world.resolve_obstacles_xy(
        cand_x, cand_y, INFANTRY_RADIUS_HU, z=state.z, agent_height_hu=72.0, is_infantry=True, prev_xy=(state.x, state.y)
    )
    cand_x, cand_y, hit_border = world.clamp_world_xy(cand_x, cand_y, INFANTRY_RADIUS_HU)
    ground_next = world.sample_ground(cand_x, cand_y, ref_z=state.z)

    # Prevent walking straight up a >45 deg cliff face higher than step height
    if (
        state.grounded
        and not state.submerged
        and ground_next.slope_deg > INFANTRY_MAX_SLOPE_DEG
        and (ground_next.z_hu - state.z) > INFANTRY_STEP_HEIGHT_HU
    ):
        cand_x, cand_y = state.x, state.y
        ground_next = ground_now
        vx, vy = 0.0, 0.0

    water_z = world.water_level_hu
    swim_surface_z = (water_z - INFANTRY_WATER_WADE_DEPTH_HU) if water_z is not None else -1e9
    in_water = water_z is not None and (water_z - ground_next.z_hu) > INFANTRY_WATER_WADE_DEPTH_HU

    if in_water and state.z <= swim_surface_z + 12.0:
        # Buoyant swimming near water surface; Space kicks upward slightly
        target_z = max(ground_next.z_hu, swim_surface_z)
        if inp.jump:
            vz = min(140.0, vz + 260.0 * dt)
        else:
            vz = (target_z - state.z) * 6.0
        new_z = max(ground_next.z_hu, state.z + vz * dt)
        if new_z > swim_surface_z + 6.0 and not inp.jump:
            new_z = swim_surface_z + 6.0
            vz = 0.0
        grounded = new_z <= ground_next.z_hu + 1.0
        submerged = True
        traction = TractionState.SWIMMING
    else:
        submerged = False
        if state.grounded and inp.jump and not sliding:
            vz = INFANTRY_JUMP_SPEED_HU_S
            grounded = False
        else:
            grounded = state.grounded
        if grounded:
            # Stay glued to mild downhill slopes; go airborne on abrupt drop-offs
            dz = ground_next.z_hu - state.z
            if dz < -INFANTRY_STEP_HEIGHT_HU * 2.2:
                grounded = False
                vz -= INFANTRY_GRAVITY_HU_S2 * dt
                new_z = state.z + vz * dt
            else:
                new_z = ground_next.z_hu
                vz = 0.0
        else:
            vz -= INFANTRY_GRAVITY_HU_S2 * dt
            new_z = state.z + vz * dt
            if new_z <= ground_next.z_hu:
                new_z = ground_next.z_hu
                vz = 0.0
                grounded = True

        if not grounded:
            traction = TractionState.AIRBORNE
        elif ground_next.slope_deg > INFANTRY_MAX_SLOPE_DEG:
            traction = TractionState.STALL
        else:
            traction = TractionState.OK

    target_eye_h = INFANTRY_EYE_CROUCH_HU if crouching else INFANTRY_EYE_STAND_HU
    eye_step = 260.0 * dt
    if abs(target_eye_h - state.eye_height_hu) <= eye_step:
        eye_h = target_eye_h
    else:
        eye_h = state.eye_height_hu + math.copysign(eye_step, target_eye_h - state.eye_height_hu)

    speed = math.hypot((cand_x - state.x) / dt, (cand_y - state.y) / dt)
    return PlaytestState(
        mode=PlaytestMode.WALK,
        x=cand_x,
        y=cand_y,
        z=new_z,
        vx=vx,
        vy=vy,
        vz=vz,
        yaw_deg=yaw,
        turret_yaw_deg=yaw,
        look_pitch_deg=pitch,
        hull_pitch_deg=0.0,
        hull_roll_deg=0.0,
        grounded=grounded,
        crouching=crouching,
        submerged=submerged,
        slope_deg=ground_next.slope_deg,
        traction=traction,
        speed_hu_s=speed,
        third_person=False,
        follow_dist_hu=state.follow_dist_hu,
        gun_elevation_deg=-pitch,
        hull_down_clear=True,
        hit_border=hit_border,
        eye_height_hu=eye_h,
    )


def step_playtest(
    state: PlaytestState,
    world: PlaytestWorld,
    inp: PlaytestInput,
    dt: float,
) -> PlaytestState:
    """Advance ``state`` deterministically by ``dt`` seconds (sub-stepped at <= 1/60 s)."""

    if state.mode is PlaytestMode.EDITOR:
        return state
    clamped_dt = max(0.0, min(MAX_SIM_DT, float(dt)))
    if clamped_dt <= 1e-6 and inp.look_yaw_delta_deg == 0.0 and inp.look_pitch_delta_deg == 0.0:
        return state

    steps = max(1, int(math.ceil(clamped_dt / _MAX_SUBSTEP_DT)))
    sub_dt = clamped_dt / steps if clamped_dt > 1e-6 else 1e-4
    cur = state
    for i in range(steps):
        # Apply mouse look deltas exactly once on the first substep.
        sub_inp = inp if i == 0 else replace(inp, look_yaw_delta_deg=0.0, look_pitch_delta_deg=0.0)
        if cur.mode is PlaytestMode.TANK:
            cur = _step_tank(cur, world, sub_inp, sub_dt)
        else:
            cur = _step_walk(cur, world, sub_inp, sub_dt)
    return cur


def find_playtest_spawn_point(
    world: PlaytestWorld,
    mode: PlaytestMode,
    *,
    anchor_xy: tuple[float, float] | None = None,
    look_target_xy: tuple[float, float] = (0.0, 0.0),
    vehicle_id: str = DEFAULT_VEHICLE_ID,
) -> tuple[float, float, float]:
    """Find a flat, dry, unobstructed spawn beside ``anchor_xy`` facing ``look_target_xy``.

    When ``anchor_xy`` is provided (typically the matching BE/NF Base), searches
    apron rings outside the starter base buildings preferring the open forward
    lane toward ``look_target_xy``. Falls back to the flattest dry spot around
    ``look_target_xy`` if no base anchor is present.
    """

    vspec = get_vehicle_spec(vehicle_id)
    is_tank = mode is PlaytestMode.TANK
    radius = vspec.radius_hu if is_tank else INFANTRY_RADIUS_HU
    tx, ty = float(look_target_xy[0]), float(look_target_xy[1])

    def _yaw_toward(px: float, py: float, target_x: float, target_y: float, fallback: float) -> float:
        dx = target_x - px
        dy = target_y - py
        if math.hypot(dx, dy) > 1.0:
            return _normalize_angle(math.degrees(math.atan2(dx, dy)))
        return _normalize_angle(fallback)

    if anchor_xy is not None:
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        base_yaw = _yaw_toward(ax, ay, tx, ty, 0.0)
        radii = (440.0, 620.0, 820.0, 1050.0, 1300.0) if is_tank else (320.0, 480.0, 680.0, 920.0)
        angle_offsets = (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 110.0, -110.0, 145.0, -145.0, 180.0)
        min_clear = 260.0 if is_tank else 180.0
    else:
        ax, ay = tx, ty
        base_yaw = _yaw_toward(ax, ay, 0.0, 0.0, 0.0)
        radii = (0.0, 280.0, 560.0, 900.0, 1400.0, 2200.0, 3200.0)
        angle_offsets = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
        min_clear = 0.0

    best_spawn = (ax, ay, base_yaw)
    best_score = float("inf")
    for r in radii:
        offsets = (0.0,) if r == 0.0 else angle_offsets
        for ang_off in offsets:
            cand_ang = _normalize_angle(base_yaw + ang_off)
            dx_dir, dy_dir = _forward_xy(cand_ang)
            raw_x = ax + dx_dir * r
            raw_y = ay + dy_dir * r
            cx, cy, hit_edge = world.clamp_world_xy(raw_x, raw_y, radius)
            cx, cy = world.resolve_obstacles_xy(cx, cy, radius)
            cx, cy, hit_edge2 = world.clamp_world_xy(cx, cy, radius)
            yaw = _yaw_toward(cx, cy, tx, ty, base_yaw) if anchor_xy is not None else _yaw_toward(cx, cy, 0.0, 0.0, base_yaw)
            dist_anchor = math.hypot(cx - ax, cy - ay)

            if is_tank:
                probe = _probe_vehicle_ground(world, cx, cy, yaw, vspec)
                fx, fy = _forward_xy(yaw)
                ahead_slope = world.sample_ground(cx + fx * 220.0, cy + fy * 220.0).slope_deg
                flooded = (
                    world.water_level_hu is not None
                    and (world.water_level_hu - probe.z_support) > vspec.max_ford_depth_hu
                )
                ideal = (
                    not flooded
                    and probe.effective_slope_deg <= 12.0
                    and ahead_slope <= 22.0
                    and probe.belly_clearance_hu >= 6.0
                    and probe.wheel_contact >= 0.90
                    and dist_anchor >= min_clear
                    and not (hit_edge or hit_edge2)
                )
                if ideal and abs(ang_off) <= 50.0:
                    return (cx, cy, yaw)
                score = (
                    probe.effective_slope_deg
                    + 0.35 * ahead_slope
                    + (140.0 if flooded else 0.0)
                    + (95.0 if probe.belly_clearance_hu < 0.0 else 0.0)
                    + (45.0 if probe.wheel_contact < 0.85 else 0.0)
                    + (40.0 if dist_anchor < min_clear else 0.0)
                    + (25.0 if (hit_edge or hit_edge2) else 0.0)
                    + abs(ang_off) * 0.08
                    + r * 0.012
                )
            else:
                ground = world.sample_ground(cx, cy)
                submerged = (
                    world.water_level_hu is not None
                    and (world.water_level_hu - ground.z_hu) > INFANTRY_WATER_WADE_DEPTH_HU
                )
                ideal = (
                    not submerged
                    and ground.slope_deg <= 16.0
                    and dist_anchor >= min_clear
                    and not (hit_edge or hit_edge2)
                )
                if ideal and abs(ang_off) <= 50.0:
                    return (cx, cy, yaw)
                score = (
                    ground.slope_deg
                    + (120.0 if submerged else 0.0)
                    + (35.0 if dist_anchor < min_clear else 0.0)
                    + (20.0 if (hit_edge or hit_edge2) else 0.0)
                    + abs(ang_off) * 0.06
                    + r * 0.010
                )

            if score < best_score:
                best_score = score
                best_spawn = (cx, cy, yaw)

    return best_spawn


def unstuck_vehicle(state: PlaytestState, world: PlaytestWorld) -> PlaytestState:
    """Find the nearest non-beached, drivable terrain spot around ``state`` (``R`` unstuck key)."""

    if state.mode is not PlaytestMode.TANK:
        return state
    vspec = get_vehicle_spec(state.vehicle_id)
    best_xy = (state.x, state.y)
    best_score = float("inf")
    for radius in (0.0, 128.0, 256.0, 420.0, 640.0):
        angles = (0.0,) if radius == 0.0 else tuple(i * 45.0 for i in range(8))
        for ang in angles:
            rad = math.radians(ang)
            cx, cy, _ = world.clamp_world_xy(state.x + math.sin(rad) * radius, state.y + math.cos(rad) * radius, vspec.radius_hu)
            cx, cy = world.resolve_obstacles_xy(cx, cy, vspec.radius_hu)
            probe = _probe_vehicle_ground(world, cx, cy, state.yaw_deg, vspec)
            flooded = world.water_level_hu is not None and (world.water_level_hu - probe.z_support) > vspec.max_ford_depth_hu
            penalty = (
                probe.effective_slope_deg
                + (80.0 if probe.belly_clearance_hu < 0.0 else 0.0)
                + (120.0 if flooded else 0.0)
                + radius * 0.015
            )
            if penalty < best_score:
                best_score = penalty
                best_xy = (cx, cy)
            if probe.effective_slope_deg <= 18.0 and probe.belly_clearance_hu >= 4.0 and not flooded:
                return create_playtest_state(
                    world,
                    PlaytestMode.TANK,
                    cx,
                    cy,
                    yaw_deg=state.yaw_deg,
                    third_person=state.third_person,
                    vehicle_id=state.vehicle_id,
                )
    return create_playtest_state(
        world,
        PlaytestMode.TANK,
        best_xy[0],
        best_xy[1],
        yaw_deg=state.yaw_deg,
        third_person=state.third_person,
        vehicle_id=state.vehicle_id,
    )


def adjust_tank_follow_camera(state: PlaytestState, wheel_steps: float) -> PlaytestState:
    """Scroll wheel in Tank mode switches smoothly between 1st-person gunner & 3rd-person chase cam."""

    if state.mode is not PlaytestMode.TANK or wheel_steps == 0.0:
        return state
    if wheel_steps < 0.0:
        # Scroll down -> pull back into 3rd person or zoom chase camera further out
        if not state.third_person:
            return replace(state, third_person=True, follow_dist_hu=TANK_FOLLOW_DIST_DEFAULT_HU, look_pitch_deg=max(10.0, state.look_pitch_deg))
        dist = min(TANK_FOLLOW_DIST_MAX_HU, state.follow_dist_hu * (1.16 ** (-wheel_steps)))
        return replace(state, follow_dist_hu=dist)
    # Scroll up -> zoom chase camera closer, then snap into 1st-person gunner sight
    if not state.third_person:
        return state
    dist = state.follow_dist_hu / (1.16 ** wheel_steps)
    if dist < TANK_FOLLOW_DIST_MIN_HU:
        vspec = get_vehicle_spec(state.vehicle_id)
        if not vspec.has_turret:
            clamped_pitch = max(-35.0, min(25.0, state.look_pitch_deg))
        else:
            rel_yaw = math.radians(state.turret_yaw_deg - state.yaw_deg)
            hp_turret = state.hull_pitch_deg * math.cos(rel_yaw) - state.hull_roll_deg * math.sin(rel_yaw)
            clamped_pitch = max(
                -vspec.gun_max_elevation_deg - hp_turret,
                min(vspec.gun_max_depression_deg - hp_turret, state.look_pitch_deg),
            )
        return replace(state, third_person=False, follow_dist_hu=TANK_FOLLOW_DIST_DEFAULT_HU, look_pitch_deg=clamped_pitch)
    return replace(state, follow_dist_hu=dist)


def playtest_camera_pose(
    state: PlaytestState,
    world: PlaytestWorld,
    *,
    z_scale: float = 1.0,
) -> CameraPose:
    """Compute the 3D camera eye/target/angles for the current :class:`PlaytestState`."""

    zs = float(z_scale)
    if state.mode is PlaytestMode.TANK:
        vspec = get_vehicle_spec(state.vehicle_id)
        anchor_z = (state.z + vspec.gunner_eye_z_hu) * zs
        yaw = state.turret_yaw_deg
        pitch = state.look_pitch_deg
        yaw_rad = math.radians(yaw)
        pitch_rad = math.radians(pitch)
        fwd = (
            math.sin(yaw_rad) * math.cos(pitch_rad),
            math.cos(yaw_rad) * math.cos(pitch_rad),
            -math.sin(pitch_rad),
        )
        if state.third_person:
            dist = float(state.follow_dist_hu)
            pivot = (state.x, state.y, anchor_z + 36.0 * zs)
            # Ray-march chase arm from pivot toward desired eye so the camera never clips
            # behind cliffs, bunker roofs, or retaining walls AND stays exact for OrbitFlyCamera.
            safe_dist = dist
            min_arm = min(dist, 120.0)
            for step_i in range(1, 11):
                t = step_i / 10.0
                cand_d = dist * t
                sx = pivot[0] - fwd[0] * cand_d
                sy = pivot[1] - fwd[1] * cand_d
                sz = pivot[2] - fwd[2] * cand_d
                surf_z = world.sample_z(sx, sy, ref_z=pivot[2] / max(zs, 0.1))
                if world.structure_collision is not None and not world.structure_collision.empty:
                    surf_z = world.structure_collision.camera_surface_z(sx, sy, surf_z)
                min_z = surf_z * zs + 36.0
                if sz < min_z:
                    safe_dist = max(min_arm, dist * max(0.0, (step_i - 1) / 10.0))
                    break
            eye_x = pivot[0] - fwd[0] * safe_dist
            eye_y = pivot[1] - fwd[1] * safe_dist
            eye_z = pivot[2] - fwd[2] * safe_dist
            return CameraPose(
                eye=(eye_x, eye_y, eye_z),
                target=pivot,
                yaw_deg=yaw,
                pitch_deg=pitch,
                distance_hu=safe_dist,
                fov_deg=65.0,
            )
        # 1st-person gunner sight
        dist = 180.0
        eye = (state.x, state.y, anchor_z)
        target = (eye[0] + fwd[0] * dist, eye[1] + fwd[1] * dist, eye[2] + fwd[2] * dist)
        return CameraPose(
            eye=eye,
            target=target,
            yaw_deg=yaw,
            pitch_deg=pitch,
            distance_hu=dist,
            fov_deg=62.0,
        )

    # Infantry 1st-person view (smooth crouch eye-height transition)
    eye_h = state.eye_height_hu if state.eye_height_hu > 0.0 else (INFANTRY_EYE_CROUCH_HU if state.crouching else INFANTRY_EYE_STAND_HU)
    eye = (state.x, state.y, (state.z + eye_h) * zs)
    yaw = state.yaw_deg
    pitch = state.look_pitch_deg
    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)
    fwd = (
        math.sin(yaw_rad) * math.cos(pitch_rad),
        math.cos(yaw_rad) * math.cos(pitch_rad),
        -math.sin(pitch_rad),
    )
    dist = 180.0
    target = (eye[0] + fwd[0] * dist, eye[1] + fwd[1] * dist, eye[2] + fwd[2] * dist)
    return CameraPose(
        eye=eye,
        target=target,
        yaw_deg=yaw,
        pitch_deg=pitch,
        distance_hu=dist,
        fov_deg=68.0,
    )


__all__ = [
    "CameraPose",
    "DEFAULT_VEHICLE_ID",
    "EMPIRES_VEHICLES",
    "GroundSample",
    "INFANTRY_EYE_CROUCH_HU",
    "INFANTRY_EYE_STAND_HU",
    "INFANTRY_MAX_SLOPE_DEG",
    "PlaytestInput",
    "PlaytestMode",
    "PlaytestState",
    "PlaytestWorld",
    "TANK_FULL_SPEED_SLOPE_DEG",
    "TANK_GUN_MAX_DEPRESSION_DEG",
    "TANK_GUN_MAX_ELEVATION_DEG",
    "TANK_HALF_LENGTH_HU",
    "TANK_HALF_WIDTH_HU",
    "TANK_MAX_FORD_DEPTH_HU",
    "TANK_STALL_SLOPE_DEG",
    "TractionState",
    "VehicleSpec",
    "adjust_tank_follow_camera",
    "create_playtest_state",
    "find_playtest_spawn_point",
    "get_vehicle_spec",
    "playtest_camera_pose",
    "step_playtest",
    "unstuck_vehicle",
]
