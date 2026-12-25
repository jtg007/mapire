"""Pure-core static accent lighting planner (0-edict ``light_spot`` / ``light`` sockets).

Consumes read-only lamp socket descriptors (e.g. ``fortress_lights.json`` from the
AP-HighEnd 3 Alpine Brutalism pack) and transforms every local socket of every placed
fortress ``MprefabInstance`` into exact world-space Source Engine ``light_spot`` / ``light``
descriptors with empty ``targetname`` (**0 runtime edicts**), plus warm sodium-vapor
tactical floodlights illuminating starter bases, Central Summit Citadel nodes, and
Glacier Forest Valley outposts in ``Mountain Fortress``.

Shared 1:1 by VMF/BSP export (:mod:`source.alpine_fortress_dressing`) and live OpenGL 3.3
viewport rendering (:mod:`ui.accent_lights_3d`) so ``Preview = Export``.

Pure Core + stdlib (zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from .layout import Point2D
from .project_state import ProjectState
from .terrain.heightfield import HeightField
from .terrain_settings import TerrainStyle

SODIUM_VAPOR_RGB: tuple[int, int, int] = (255, 178, 92)


@dataclass(frozen=True)
class FortressLightSocket:
    """One local-space light anchor loaded from ``fortress_lights.json``."""

    asset_id: str
    socket_id: str
    mount_label: str
    local_pos_xyz: tuple[float, float, float]
    aim_dir_xyz: tuple[float, float, float]
    color_rgb: tuple[int, int, int] = SODIUM_VAPOR_RGB
    intensity: float = 320.0
    inner_cone: float = 38.0
    outer_cone: float = 72.0


@dataclass(frozen=True)
class StaticAccentLight:
    """World-space compile-only static ``light_spot`` / ``light`` (0 runtime edicts!)."""

    light_id: str
    light_kind: str  # "light_spot" | "light"
    x: float
    y: float
    z: float
    pitch_degrees: float
    yaw_degrees: float
    dir_xyz: tuple[float, float, float]
    color_rgb: tuple[int, int, int]
    intensity: float
    inner_cone: float
    outer_cone: float
    fifty_percent_distance: float
    zero_percent_distance: float
    source_tag: str = "fortress_socket"


def _normalize_vec3(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    if mag <= 1e-9:
        return (0.0, 0.0, -1.0)
    return (dx / mag, dy / mag, dz / mag)


def direction_to_source_pitch_yaw(
    dx: float,
    dy: float,
    dz: float,
    *,
    fallback_yaw_deg: float = 0.0,
) -> tuple[float, float]:
    """Convert unit aim vector ``(dx, dy, dz)`` into Source ``light_spot`` ``(pitch, yaw)``.

    In Source Engine, negative ``pitch`` aims downward (``-90`` = straight down ``(0, 0, -1)``).
    """

    nx, ny, nz = _normalize_vec3(dx, dy, dz)
    horiz = math.hypot(nx, ny)
    pitch = math.degrees(math.atan2(nz, horiz))
    yaw = math.degrees(math.atan2(ny, nx)) % 360.0 if horiz > 1e-5 else (float(fallback_yaw_deg) % 360.0)
    return round(pitch, 3), round(yaw, 3)


def load_fortress_light_sockets_json(json_path: str | Path) -> dict[str, tuple[FortressLightSocket, ...]]:
    """Parse ``fortress_lights.json`` strictly read-only into ``asset_id -> sockets``."""

    path = Path(json_path)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    default_rgb_raw = raw.get("default_color_rgb", SODIUM_VAPOR_RGB)
    try:
        default_rgb = (
            max(0, min(255, int(default_rgb_raw[0]))),
            max(0, min(255, int(default_rgb_raw[1]))),
            max(0, min(255, int(default_rgb_raw[2]))),
        )
    except (IndexError, TypeError, ValueError):
        default_rgb = SODIUM_VAPOR_RGB

    assets_raw = raw.get("assets", {})
    if not isinstance(assets_raw, dict):
        return {}
    out: dict[str, tuple[FortressLightSocket, ...]] = {}
    for asset_id, entries in assets_raw.items():
        if not isinstance(asset_id, str) or not isinstance(entries, list):
            continue
        parsed: list[FortressLightSocket] = []
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            pos = item.get("local_pos_xyz")
            aim = item.get("aim_dir_xyz", (0.0, 0.0, -1.0))
            if not (isinstance(pos, Sequence) and len(pos) >= 3):
                continue
            if not (isinstance(aim, Sequence) and len(aim) >= 3):
                aim = (0.0, 0.0, -1.0)
            rgb_raw = item.get("color_rgb", default_rgb)
            try:
                rgb = (
                    max(0, min(255, int(rgb_raw[0]))),
                    max(0, min(255, int(rgb_raw[1]))),
                    max(0, min(255, int(rgb_raw[2]))),
                )
            except (IndexError, TypeError, ValueError):
                rgb = default_rgb
            try:
                lpos = (float(pos[0]), float(pos[1]), float(pos[2]))
                laim = _normalize_vec3(float(aim[0]), float(aim[1]), float(aim[2]))
                intensity = max(10.0, float(item.get("intensity", 320.0)))
                inner = max(5.0, min(85.0, float(item.get("inner_cone", 38.0))))
                outer = max(inner + 4.0, min(89.0, float(item.get("outer_cone", 72.0))))
            except (TypeError, ValueError):
                continue
            parsed.append(
                FortressLightSocket(
                    asset_id=asset_id,
                    socket_id=str(item.get("socket_id") or f"socket_{idx + 1}"),
                    mount_label=str(item.get("mount_label") or ""),
                    local_pos_xyz=lpos,
                    aim_dir_xyz=laim,
                    color_rgb=rgb,
                    intensity=intensity,
                    inner_cone=inner,
                    outer_cone=outer,
                )
            )
        if parsed:
            out[asset_id] = tuple(parsed)
    return out


def transform_socket_to_world_light(
    socket: FortressLightSocket,
    *,
    origin_xyz: tuple[float, float, float],
    yaw_degrees: float,
    light_id: str,
    source_tag: str = "fortress_socket",
    scale: float = 1.0,
) -> StaticAccentLight:
    """Transform a local ``FortressLightSocket`` by ``(origin_xyz, yaw_degrees, scale)`` into world space."""

    rad = math.radians(float(yaw_degrees) % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    sc = float(scale)
    lx, ly, lz = socket.local_pos_xyz[0] * sc, socket.local_pos_xyz[1] * sc, socket.local_pos_xyz[2] * sc
    wx = float(origin_xyz[0]) + lx * c - ly * s
    wy = float(origin_xyz[1]) + lx * s + ly * c
    wz = float(origin_xyz[2]) + lz

    ax, ay, az = socket.aim_dir_xyz
    dx = ax * c - ay * s
    dy = ax * s + ay * c
    dz = az
    ndx, ndy, ndz = _normalize_vec3(dx, dy, dz)
    pitch_deg, yaw_deg = direction_to_source_pitch_yaw(ndx, ndy, ndz, fallback_yaw_deg=yaw_degrees)

    # Distance falloff tuned to socket role/intensity (broad warm amber pools without blowing out HDR).
    fifty = round(max(240.0, min(580.0, socket.intensity * 1.15)), 1)
    zero = round(max(620.0, min(1450.0, socket.intensity * 2.85)), 1)
    return StaticAccentLight(
        light_id=light_id,
        light_kind="light_spot",
        x=round(wx, 2),
        y=round(wy, 2),
        z=round(wz, 2),
        pitch_degrees=pitch_deg,
        yaw_degrees=yaw_deg,
        dir_xyz=(round(ndx, 5), round(ndy, 5), round(ndz, 5)),
        color_rgb=socket.color_rgb,
        intensity=round(float(socket.intensity), 1),
        inner_cone=round(float(socket.inner_cone), 1),
        outer_cone=round(float(socket.outer_cone), 1),
        fifty_percent_distance=fifty,
        zero_percent_distance=zero,
        source_tag=source_tag,
    )


def _clamp_sample_z(field: HeightField, x: float, y: float) -> float:
    hw = float(field.world_width_hu) * 0.5
    hh = float(field.world_height_hu) * 0.5
    return float(field.sample_world(max(-hw, min(hw, float(x))), max(-hh, min(hh, float(y)))))


def plan_fortress_accent_lights(
    state: ProjectState,
    field: HeightField,
    *,
    sockets_by_asset: Mapping[str, Sequence[FortressLightSocket]] | None = None,
    include_tactical_beacons: bool = True,
) -> tuple[StaticAccentLight, ...]:
    """Deterministically plan all 0-edict static warm amber lights for ``Mountain Fortress``.

    Combines:
    1. Every transformed lamp socket from ``fortress_lights.json`` for every placed
       ``MprefabInstance`` matching an asset ID in ``sockets_by_asset``.
    2. Warm sodium-vapor floodlights illuminating BE/NF starter bases, Central Summit
       Citadel courtyard & resource nodes, and Glacier Forest Valley outposts (when
       ``style is TerrainStyle.MOUNTAIN_FORTRESS`` and ``include_tactical_beacons=True``).
    """

    lights: list[StaticAccentLight] = []
    socket_map = sockets_by_asset or {}

    # 1. Placed .mprefab architectural lamp sockets (move & rotate 1:1 with editor instances!)
    for inst in sorted(state.mprefab_instances, key=lambda i: i.instance_id):
        sockets = socket_map.get(inst.asset_id)
        if not sockets:
            continue
        gz = _clamp_sample_z(field, inst.x, inst.y) + float(inst.z_offset_hu)
        origin = (float(inst.x), float(inst.y), gz)
        for sock in sockets:
            lights.append(
                transform_socket_to_world_light(
                    sock,
                    origin_xyz=origin,
                    yaw_degrees=inst.yaw_degrees,
                    light_id=f"{inst.instance_id}:{sock.socket_id}",
                    source_tag=inst.asset_id,
                    scale=float(getattr(inst, "scale", 1.0)),
                )
            )

    if not include_tactical_beacons or state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS:
        return tuple(lights)

    # 2. Warm sodium floodlights framing BE & NF starter bases (exact 180-deg symmetry)
    for base in (state.be_base, state.nf_base):
        if base is None:
            continue
        bz = _clamp_sample_z(field, base.x, base.y)
        tag = base.faction.value.lower()
        base_r = (
            float(base.radius_hu)
            if base.radius_hu is not None
            else float(state.terrain_settings.base_pad_radius_hu or 2048.0)
        )
        ring_r = min(max(base_r * 0.62, 680.0), 1280.0)
        for idx, deg in enumerate((45.0, 135.0, 225.0, 315.0)):
            rad = math.radians(deg)
            lx = float(base.x) + math.cos(rad) * ring_r
            ly = float(base.y) + math.sin(rad) * ring_r
            lz = bz + 340.0
            aim = _normalize_vec3(-math.cos(rad) * 0.72, -math.sin(rad) * 0.72, -0.69)
            pitch, yaw = direction_to_source_pitch_yaw(*aim, fallback_yaw_deg=(deg + 180.0) % 360.0)
            lights.append(
                StaticAccentLight(
                    light_id=f"base_flood_{tag}_{idx + 1}",
                    light_kind="light_spot",
                    x=round(lx, 2),
                    y=round(ly, 2),
                    z=round(lz, 2),
                    pitch_degrees=pitch,
                    yaw_degrees=yaw,
                    dir_xyz=tuple(round(v, 5) for v in aim),  # type: ignore[arg-type]
                    color_rgb=SODIUM_VAPOR_RGB,
                    intensity=440.0,
                    inner_cone=44.0,
                    outer_cone=76.0,
                    fifty_percent_distance=540.0,
                    zero_percent_distance=1480.0,
                    source_tag="base_floodlight",
                )
            )

    # 3. Warm sodium overhead beacons at every Resource Node (Citadel & Forest Valley Outposts)
    for res in sorted(state.resources, key=lambda r: r.resource_id):
        rz = _clamp_sample_z(field, res.x, res.y)
        lights.append(
            StaticAccentLight(
                light_id=f"resource_beacon_{res.resource_id}",
                light_kind="light_spot",
                x=round(float(res.x), 2),
                y=round(float(res.y), 2),
                z=round(rz + 320.0, 2),
                pitch_degrees=-90.0,
                yaw_degrees=0.0,
                dir_xyz=(0.0, 0.0, -1.0),
                color_rgb=SODIUM_VAPOR_RGB,
                intensity=420.0,
                inner_cone=46.0,
                outer_cone=78.0,
                fifty_percent_distance=480.0,
                zero_percent_distance=1280.0,
                source_tag="resource_beacon",
            )
        )

    # 4. Central Summit Citadel centerpiece warm beacon (exact origin (0, 0) -> 180-deg invariant!)
    cz = _clamp_sample_z(field, 0.0, 0.0)
    if cz >= 820.0:
        lights.append(
            StaticAccentLight(
                light_id="citadel_center_flood",
                light_kind="light_spot",
                x=0.0,
                y=0.0,
                z=round(cz + 420.0, 2),
                pitch_degrees=-90.0,
                yaw_degrees=0.0,
                dir_xyz=(0.0, 0.0, -1.0),
                color_rgb=SODIUM_VAPOR_RGB,
                intensity=460.0,
                inner_cone=48.0,
                outer_cone=80.0,
                fifty_percent_distance=600.0,
                zero_percent_distance=1560.0,
                source_tag="citadel_floodlight",
            )
        )

    return tuple(lights)


__all__ = [
    "SODIUM_VAPOR_RGB",
    "FortressLightSocket",
    "StaticAccentLight",
    "direction_to_source_pitch_yaw",
    "load_fortress_light_sockets_json",
    "plan_fortress_accent_lights",
    "transform_socket_to_world_light",
]
