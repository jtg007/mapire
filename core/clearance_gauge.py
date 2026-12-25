"""Pure-core Live Vehicle Clearance, Ramp Slope & Local Build-Site Gauge (Etappe 4b.3).

Evaluates Empires 2.39 vehicle envelopes (``nf_heavy``, ``be_heavy``, ``nf_comm``,
``be_comm``, ``nf_apc``, ``be_apc``, ``infantry``, plus all 14 official vehicles in
:mod:`core.playtest_vehicles`) against active ``ConvexBrush``es, VMF ``CompositeBVH``,
and procedural terrain using fast :func:`raycast_bvh_batch` queries (``< 1 ms``).

Pure Python + NumPy — deterministic and identical under ``MAPIRE_BACKEND=native`` and
``MAPIRE_BACKEND=python``. Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or
``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .agent_tactics_probe import resolve_probe_unit
from .brush_entities import BrushEntityRecord, brush_entities_map, effective_brush_physics_class
from .convex_brush import ConvexBrush, build_convex_brushes_collision_mesh
from .convex_brush_uv import material_basename
from .empires_build_catalog import BuildingKind, BuildRuleProfile, get_building_spec
from .empires_build_rules import EmpiresBuildContext, evaluate_placement_point
from .layout import Faction
from .playtest_sim import (
    INFANTRY_EYE_STAND_HU,
    INFANTRY_MAX_SLOPE_DEG,
    INFANTRY_RADIUS_HU,
    INFANTRY_STEP_HEIGHT_HU,
    PlaytestMode,
)
from .playtest_vehicles import VehicleSpec
from .project_state import ProjectState
from .scene.bvh import TriangleBVH
from .scene.bvh_native import raycast_bvh_batch
from .scene.interfaces import TriangleMeshData

CLEARANCE_GAUGE_PRESETS: tuple[str, ...] = (
    "nf_heavy",
    "be_heavy",
    "nf_comm",
    "be_comm",
    "nf_apc",
    "be_apc",
    "infantry",
)

_GAUGE_ALIASES: dict[str, str] = {
    "nf_comm": "nf_command",
    "be_comm": "be_command",
}

_BUILD_KIND_ALIASES: dict[str, BuildingKind] = {
    "refinery": BuildingKind.REFINERY,
    "ref": BuildingKind.REFINERY,
    "barracks": BuildingKind.BARRACKS,
    "rax": BuildingKind.BARRACKS,
    "vehicle_factory": BuildingKind.VEHICLE_FACTORY,
    "vf": BuildingKind.VEHICLE_FACTORY,
    "armory": BuildingKind.ARMORY,
    "radar": BuildingKind.RADAR,
    "repair_pad": BuildingKind.REPAIR_PAD,
}

RampSlopeStatus = Literal["PASS", "MARGINAL", "TOO_STEEP"]
ChokepointStatus = Literal["PASS", "MARGINAL", "BLOCKED"]


@dataclass(frozen=True)
class ClearanceProfileSpec:
    """Physical passage envelope & slope limits for one Empires vehicle or Infantry."""

    profile_id: str
    label: str
    short_label: str
    is_infantry: bool
    hull_width_hu: float
    hull_length_hu: float
    hull_height_hu: float
    collision_width_hu: float
    required_width_hu: float
    required_height_hu: float
    ground_clearance_hu: float
    step_height_hu: float
    full_speed_slope_deg: float
    slow_slope_deg: float
    max_slope_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "label": self.label,
            "short_label": self.short_label,
            "is_infantry": self.is_infantry,
            "hull_width_hu": round(self.hull_width_hu, 2),
            "hull_length_hu": round(self.hull_length_hu, 2),
            "hull_height_hu": round(self.hull_height_hu, 2),
            "collision_width_hu": round(self.collision_width_hu, 2),
            "required_width_hu": round(self.required_width_hu, 2),
            "required_height_hu": round(self.required_height_hu, 2),
            "ground_clearance_hu": round(self.ground_clearance_hu, 2),
            "step_height_hu": round(self.step_height_hu, 2),
            "full_speed_slope_deg": round(self.full_speed_slope_deg, 2),
            "slow_slope_deg": round(self.slow_slope_deg, 2),
            "max_slope_deg": round(self.max_slope_deg, 2),
        }


def resolve_clearance_profile(raw_profile: str | None = "nf_heavy") -> ClearanceProfileSpec:
    """Resolve a vehicle/infantry token into exact Empires 2.39 clearance & slope specs."""
    tok = str(raw_profile or "nf_heavy").strip().lower().replace("-", "_").replace(" ", "_")
    mapped = _GAUGE_ALIASES.get(tok, tok)
    mode, vspec = resolve_probe_unit(mapped)
    if mode is PlaytestMode.WALK or vspec is None:
        w = 2.0 * float(INFANTRY_RADIUS_HU)  # 32 HU
        return ClearanceProfileSpec(
            profile_id="infantry",
            label="Infantry (32×72 HU)",
            short_label="Infantry",
            is_infantry=True,
            hull_width_hu=w,
            hull_length_hu=w,
            hull_height_hu=72.0,
            collision_width_hu=w,
            required_width_hu=w + 16.0,  # 48 HU (comfortably fits 64×112 infantry_door)
            required_height_hu=80.0,  # 72 + 8 HU headroom
            ground_clearance_hu=float(INFANTRY_STEP_HEIGHT_HU),
            step_height_hu=float(INFANTRY_STEP_HEIGHT_HU),
            full_speed_slope_deg=32.0,
            slow_slope_deg=40.0,
            max_slope_deg=float(INFANTRY_MAX_SLOPE_DEG),
        )
    assert isinstance(vspec, VehicleSpec)
    # Match core/playtest_vehicle_physics.py exact collision envelope:
    # horizontal diameter = 2 * radius_hu (+ 16 HU operational steering margin),
    # vertical height = gunner_eye_z_hu + 24 HU (+ 16 HU suspension/turret headroom).
    coll_w = 2.0 * float(vspec.radius_hu)
    coll_h = float(vspec.gunner_eye_z_hu) + 24.0
    canon_id = "nf_comm" if vspec.vehicle_id == "nf_command" else ("be_comm" if vspec.vehicle_id == "be_command" else vspec.vehicle_id)
    return ClearanceProfileSpec(
        profile_id=canon_id,
        label=vspec.label,
        short_label=vspec.short_label,
        is_infantry=False,
        hull_width_hu=2.0 * float(vspec.half_width_hu),
        hull_length_hu=2.0 * float(vspec.half_length_hu),
        hull_height_hu=coll_h,
        collision_width_hu=coll_w,
        required_width_hu=coll_w + 16.0,
        required_height_hu=coll_h + 16.0,
        ground_clearance_hu=float(vspec.ground_clearance_hu),
        step_height_hu=36.0,
        full_speed_slope_deg=float(vspec.full_speed_slope_deg),
        slow_slope_deg=float(vspec.slow_slope_deg),
        max_slope_deg=float(vspec.stall_slope_deg),
    )


@dataclass(frozen=True)
class RampSlopeFinding:
    """Slope evaluation for one inclined ``ConvexBrush`` face or terrain ramp patch."""

    source_kind: Literal["convex_brush_face", "terrain_ramp"]
    brush_id: str | None
    face_index: int
    slope_deg: float
    full_speed_limit_deg: float
    max_slope_limit_deg: float
    slope_excess_deg: float
    status: RampSlopeStatus
    center_hu: tuple[float, float, float]
    normal: tuple[float, float, float]
    area_hu2: float
    face_vertices_hu: tuple[tuple[float, float, float], ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "brush_id": self.brush_id,
            "face_index": int(self.face_index),
            "slope_deg": round(float(self.slope_deg), 2),
            "full_speed_limit_deg": round(float(self.full_speed_limit_deg), 2),
            "max_slope_limit_deg": round(float(self.max_slope_limit_deg), 2),
            "slope_excess_deg": round(float(self.slope_excess_deg), 2),
            "status": self.status,
            "center_hu": [round(v, 2) for v in self.center_hu],
            "normal": [round(v, 4) for v in self.normal],
            "area_hu2": round(float(self.area_hu2), 1),
            "message": self.message,
        }


@dataclass(frozen=True)
class ChokepointClearanceFinding:
    """Measured unobstructed portal / doorway / chokepoint passage envelope."""

    chokepoint_id: str
    profile_id: str
    status: ChokepointStatus
    passable: bool
    origin_hu: tuple[float, float, float]
    forward_xy: tuple[float, float]
    right_xy: tuple[float, float]
    clear_width_hu: float
    clear_height_hu: float  # None-like open sky represented as 1024.0+ with open_sky=True
    open_sky: bool
    required_width_hu: float
    required_height_hu: float
    width_deficit_hu: float
    height_deficit_hu: float
    framing_brush_ids: tuple[str, ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "chokepoint_id": self.chokepoint_id,
            "profile_id": self.profile_id,
            "status": self.status,
            "passable": bool(self.passable),
            "origin_hu": [round(v, 2) for v in self.origin_hu],
            "forward_xy": [round(self.forward_xy[0], 4), round(self.forward_xy[1], 4)],
            "clear_width_hu": round(float(self.clear_width_hu), 2),
            "clear_height_hu": None if self.open_sky else round(float(self.clear_height_hu), 2),
            "open_sky": bool(self.open_sky),
            "required_width_hu": round(float(self.required_width_hu), 2),
            "required_height_hu": round(float(self.required_height_hu), 2),
            "width_deficit_hu": round(float(self.width_deficit_hu), 2),
            "height_deficit_hu": round(float(self.height_deficit_hu), 2),
            "framing_brush_ids": list(self.framing_brush_ids),
            "message": self.message,
        }


@dataclass(frozen=True)
class LocalBuildSiteFinding:
    """Optional local ``EMPIRES_INGAME`` building placement check on an edited plateau."""

    building: str
    label: str
    valid: bool
    origin_xy: tuple[float, float]
    ground_z_hu: float
    yaw_degrees: float
    footprint_size_hu: tuple[float, float]
    reasons: tuple[str, ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "building": self.building,
            "label": self.label,
            "valid": bool(self.valid),
            "origin_xy": [round(self.origin_xy[0], 2), round(self.origin_xy[1], 2)],
            "ground_z_hu": round(float(self.ground_z_hu), 2),
            "yaw_degrees": round(float(self.yaw_degrees), 2),
            "footprint_size_hu": [round(self.footprint_size_hu[0], 1), round(self.footprint_size_hu[1], 1)],
            "reasons": list(self.reasons),
            "message": self.message,
        }


@dataclass(frozen=True)
class ClearanceGaugeReport:
    """Complete live vehicle clearance, ramp slope & optional local build-site report."""

    profile: ClearanceProfileSpec
    ramps: tuple[RampSlopeFinding, ...] = ()
    chokepoints: tuple[ChokepointClearanceFinding, ...] = ()
    build_site: LocalBuildSiteFinding | None = None
    elapsed_ms: float = 0.0

    @property
    def overall_status(self) -> Literal["PASS", "MARGINAL", "BLOCKED"]:
        if any(c.status == "BLOCKED" for c in self.chokepoints) or any(r.status == "TOO_STEEP" for r in self.ramps):
            return "BLOCKED"
        if self.build_site is not None and not self.build_site.valid:
            return "BLOCKED"
        if any(c.status == "MARGINAL" for c in self.chokepoints) or any(r.status == "MARGINAL" for r in self.ramps):
            return "MARGINAL"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "overall_status": self.overall_status,
            "ramp_count": len(self.ramps),
            "chokepoint_count": len(self.chokepoints),
            "ramps": [r.to_dict() for r in self.ramps],
            "chokepoints": [c.to_dict() for c in self.chokepoints],
            "build_site": self.build_site.to_dict() if self.build_site is not None else None,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
        }


# ---------------------------------------------------------------------------
# Ramp Slope Analyzer
# ---------------------------------------------------------------------------


def evaluate_ramp_slopes(
    brushes: Sequence[ConvexBrush],
    profile: ClearanceProfileSpec,
    *,
    brush_entities: Sequence[BrushEntityRecord] = (),
    target_brush_ids: Sequence[str] | None = None,
    min_slope_deg: float = 4.0,
    max_slope_deg: float = 82.0,
) -> tuple[RampSlopeFinding, ...]:
    """Evaluate all inclined ramp surfaces of active solid ``ConvexBrush``es against *profile*."""
    ent_map = brush_entities_map(brush_entities)
    filter_ids = frozenset(target_brush_ids) if target_brush_ids is not None else None
    findings: list[RampSlopeFinding] = []

    for br in brushes:
        if filter_ids is not None and br.brush_id not in filter_ids:
            continue
        pclass = effective_brush_physics_class(br, ent_map)
        if pclass == "nonsolid":
            continue
        if pclass == "player_only" and not profile.is_infantry:
            continue
        geom = br.geometry()
        for rec in geom.faces:
            nz = float(rec.normal[2])
            if nz <= 0.05 or rec.area_hu2 < 128.0:
                continue
            slope = math.degrees(math.acos(max(-1.0, min(1.0, nz))))
            if slope < float(min_slope_deg) or slope > float(max_slope_deg):
                continue
            if slope <= profile.full_speed_slope_deg + 0.1:
                status: RampSlopeStatus = "PASS"
                excess = 0.0
                msg = f"{br.brush_id}: {slope:.1f}° ramp PASS ({profile.short_label} limit ≤{profile.full_speed_slope_deg:.0f}° full / ≤{profile.max_slope_deg:.0f}° max)."
            elif slope <= profile.max_slope_deg + 0.1:
                status = "MARGINAL"
                excess = 0.0
                msg = f"{br.brush_id}: {slope:.1f}° ramp MARGINAL/LIGHT_ONLY ({profile.short_label} full ≤{profile.full_speed_slope_deg:.0f}°, stall >{profile.max_slope_deg:.0f}°)."
            else:
                status = "TOO_STEEP"
                excess = slope - profile.max_slope_deg
                msg = f"{br.brush_id}: {slope:.1f}° ramp TOO STEEP for {profile.short_label} (+{excess:.1f}° over {profile.max_slope_deg:.0f}° limit)."
            verts = rec.vertices
            c = verts.mean(axis=0)
            vtuple = tuple((round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)) for p in verts)
            findings.append(
                RampSlopeFinding(
                    source_kind="convex_brush_face",
                    brush_id=br.brush_id,
                    face_index=int(rec.face_index),
                    slope_deg=float(slope),
                    full_speed_limit_deg=profile.full_speed_slope_deg,
                    max_slope_limit_deg=profile.max_slope_deg,
                    slope_excess_deg=float(excess),
                    status=status,
                    center_hu=(float(c[0]), float(c[1]), float(c[2])),
                    normal=(float(rec.normal[0]), float(rec.normal[1]), float(rec.normal[2])),
                    area_hu2=float(rec.area_hu2),
                    face_vertices_hu=vtuple,
                    message=msg,
                )
            )
    findings.sort(key=lambda r: (0 if r.status == "TOO_STEEP" else (1 if r.status == "MARGINAL" else 2), -r.slope_deg, r.brush_id or ""))
    return tuple(findings)


# ---------------------------------------------------------------------------
# Fast BVH Batch Chokepoint / Portal Clearance Measurement (< 1 ms)
# ---------------------------------------------------------------------------


_OPENABLE_DOOR_CLASSES: frozenset[str] = frozenset(("func_door", "func_door_rotating"))


def _is_openable_door_brush(brush: ConvexBrush, ent_map: Mapping[str, BrushEntityRecord]) -> bool:
    eid = getattr(brush, "brush_entity_id", "")
    if not eid:
        return False
    rec = ent_map.get(eid)
    return rec is not None and rec.classname.lower() in _OPENABLE_DOOR_CLASSES


def _build_scene_collision_bvh(
    *,
    convex_brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    profile: ClearanceProfileSpec,
    base_bvh: Any | None = None,
) -> tuple[Any, ...]:
    """Return tuple of ``(TriangleBVH | CompositeBVH)`` instances representing all solid obstacles."""
    bvhs: list[Any] = []
    if base_bvh is not None:
        if hasattr(base_bvh, "static_bvh") and hasattr(base_bvh, "displacement_bvh"):
            for tier in (base_bvh.static_bvh, base_bvh.displacement_bvh, getattr(base_bvh, "mprefab_bvh", None)):
                if tier is not None and getattr(tier, "triangle_count", 0) > 0:
                    bvhs.append(tier)
        else:
            bvhs.append(base_bvh)
    ent_map = brush_entities_map(brush_entities)
    allowed_classes = ("solid", "player_only") if profile.is_infantry else ("solid",)
    solid_brushes = [
        br
        for br in convex_brushes
        if effective_brush_physics_class(br, ent_map) in allowed_classes
        and not _is_openable_door_brush(br, ent_map)
        and not all(material_basename(f.material) in ("toolshint", "toolsskip", "toolstrigger") for f in br.faces)
    ]
    if solid_brushes:
        mesh: TriangleMeshData = build_convex_brushes_collision_mesh(
            solid_brushes, physics_classes=allowed_classes, brush_entities=brush_entities
        )
        if mesh.triangle_count > 0:
            bvhs.append(TriangleBVH(mesh, leaf_size=32))
    return tuple(bvhs)


def _raycast_multi_bvh_batch(
    bvhs: Sequence[Any],
    origins: np.ndarray,
    directions: np.ndarray,
    max_dist: float,
    *,
    min_dist: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-raycast across 1..N BVHs via ``NativeTriangleBVH.raycast_batch`` (or identical Python fallback)."""
    n = int(origins.shape[0])
    best_t = np.full((n,), np.inf, dtype=np.float32)
    best_pos = np.zeros((n, 3), dtype=np.float32)
    for bvh in bvhs:
        t_arr, pos_arr, _n, _sl, _k, _sid = raycast_bvh_batch(
            bvh, origins, directions, max_dist, min_dist=min_dist, ignore_water=True
        )
        better = t_arr < best_t
        if np.any(better):
            best_t[better] = t_arr[better]
            best_pos[better] = pos_arr[better]
    return best_t, best_pos


def measure_corridor_clearance_bvh(
    bvhs: Sequence[Any],
    *,
    origin_hu: tuple[float, float, float],
    forward_xy: tuple[float, float],
    profile: ClearanceProfileSpec,
    chokepoint_id: str = "corridor",
    depth_half_span_hu: float = 32.0,
    max_probe_width_hu: float = 1024.0,
    max_probe_height_hu: float = 768.0,
    framing_brush_ids: Sequence[str] = (),
    ground_z_fallback: float | None = None,
) -> ChokepointClearanceFinding:
    """Measure clear width & clear height along a corridor cross-section via 1–2 BVH batch calls."""
    fx, fy = float(forward_xy[0]), float(forward_xy[1])
    flen = math.hypot(fx, fy)
    if flen < 1e-6:
        fx, fy = 0.0, 1.0
    else:
        fx, fy = fx / flen, fy / flen
    rx, ry = fy, -fx  # right unit vector in XY

    ox, oy, oz = float(origin_hu[0]), float(origin_hu[1]), float(origin_hu[2])
    floor_z = float(oz) if ground_z_fallback is None else float(ground_z_fallback)

    # Probe exact floor Z if BVH has floor geometry beneath origin
    if bvhs and ground_z_fallback is None:
        f_orig = np.array([[ox, oy, oz + 48.0]], dtype=np.float32)
        f_dir = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
        ft, fpos = _raycast_multi_bvh_batch(bvhs, f_orig, f_dir, max_dist=256.0, min_dist=0.5)
        if np.isfinite(ft[0]):
            floor_z = float(fpos[0, 2])

    # Station offsets along the passage direction (center + fore/aft jamb checks)
    d_off = max(0.0, float(depth_half_span_hu))
    fwd_offsets = (-d_off, 0.0, d_off) if d_off >= 4.0 else (0.0,)

    # 1) Lateral width rays at multiple Z slices inside the vehicle body height
    z_lo = floor_z + max(16.0, profile.step_height_hu * 0.65)
    z_hi = floor_z + max(z_lo - floor_z + 16.0, min(profile.required_height_hu, profile.hull_height_hu) - 8.0)
    z_levels = (
        z_lo,
        z_lo + 0.35 * (z_hi - z_lo),
        z_lo + 0.70 * (z_hi - z_lo),
        z_hi,
    )
    lat_origins: list[tuple[float, float, float]] = []
    lat_dirs: list[tuple[float, float, float]] = []
    for ds in fwd_offsets:
        px, py = ox + fx * ds, oy + fy * ds
        for zl in z_levels:
            lat_origins.append((px, py, zl))
            lat_dirs.append((-rx, -ry, 0.0))  # left
            lat_origins.append((px, py, zl))
            lat_dirs.append((rx, ry, 0.0))  # right

    half_probe = max(128.0, float(max_probe_width_hu) * 0.5)
    if bvhs and lat_origins:
        t_lat, _ = _raycast_multi_bvh_batch(
            bvhs,
            np.asarray(lat_origins, dtype=np.float32),
            np.asarray(lat_dirs, dtype=np.float32),
            max_dist=half_probe,
            min_dist=0.25,
        )
        left_d = np.where(np.isfinite(t_lat[0::2]), t_lat[0::2], half_probe)
        right_d = np.where(np.isfinite(t_lat[1::2]), t_lat[1::2], half_probe)
        widths = left_d + right_d
        min_idx = int(np.argmin(widths))
        clear_width = float(widths[min_idx])
        center_shift = 0.5 * float(right_d[min_idx] - left_d[min_idx])
        # Only re-center if both walls were actually hit on the constraining slice
        if np.isfinite(t_lat[min_idx * 2]) and np.isfinite(t_lat[min_idx * 2 + 1]):
            ox += rx * center_shift
            oy += ry * center_shift
    else:
        clear_width = float(max_probe_width_hu)

    # 2) Overhead height rays across the centered passage footprint
    test_half_w = max(8.0, min(clear_width * 0.44, profile.hull_width_hu * 0.45))
    lat_fracs = (-1.0, -0.5, 0.0, 0.5, 1.0)
    up_origins: list[tuple[float, float, float]] = []
    up_dirs: list[tuple[float, float, float]] = []
    z_start = floor_z + 8.0
    for ds in fwd_offsets:
        for lf in lat_fracs:
            ux = ox + fx * ds + rx * (lf * test_half_w)
            uy = oy + fy * ds + ry * (lf * test_half_w)
            up_origins.append((ux, uy, z_start))
            up_dirs.append((0.0, 0.0, 1.0))

    open_sky = True
    clear_height = float(max_probe_height_hu)
    if bvhs and up_origins:
        t_up, _ = _raycast_multi_bvh_batch(
            bvhs,
            np.asarray(up_origins, dtype=np.float32),
            np.asarray(up_dirs, dtype=np.float32),
            max_dist=float(max_probe_height_hu),
            min_dist=0.5,
        )
        finite_up = t_up[np.isfinite(t_up)]
        if finite_up.size > 0:
            open_sky = False
            clear_height = float(np.min(finite_up)) + 8.0

    # Round tiny fp32 BVH noise (< 0.05 HU) so exact grid openings report crisp exact integers
    clear_width = round(clear_width, 2)
    if abs(clear_width - round(clear_width)) < 0.05:
        clear_width = float(round(clear_width))
    clear_height = round(clear_height, 2)
    if abs(clear_height - round(clear_height)) < 0.05:
        clear_height = float(round(clear_height))

    w_def = max(0.0, round(profile.required_width_hu - clear_width, 2))
    h_def = 0.0 if open_sky else max(0.0, round(profile.required_height_hu - clear_height, 2))

    if w_def > 0.05 or h_def > 0.05:
        status: ChokepointStatus = "BLOCKED"
        passable = False
        parts: list[str] = []
        if w_def > 0.05:
            parts.append(f"width -{w_def:g} HU (clear {clear_width:g} < req {profile.required_width_hu:g})")
        if h_def > 0.05:
            parts.append(f"height -{h_def:g} HU (clear {clear_height:g} < req {profile.required_height_hu:g})")
        msg = f"{profile.short_label} BLOCKED at {chokepoint_id}: {'; '.join(parts)}."
    elif (clear_width < profile.required_width_hu + 16.0) or (
        not open_sky and clear_height < profile.required_height_hu + 12.0
    ):
        status = "MARGINAL"
        passable = True
        h_txt = "open" if open_sky else f"{clear_height:g} HU"
        msg = f"{profile.short_label} TIGHT FIT at {chokepoint_id}: {clear_width:g}×{h_txt}."
    else:
        status = "PASS"
        passable = True
        h_txt = "open" if open_sky else f"{clear_height:g} HU"
        msg = f"{profile.short_label} PASS at {chokepoint_id}: {clear_width:g}×{h_txt}."

    return ChokepointClearanceFinding(
        chokepoint_id=chokepoint_id,
        profile_id=profile.profile_id,
        status=status,
        passable=passable,
        origin_hu=(round(ox, 2), round(oy, 2), round(floor_z, 2)),
        forward_xy=(round(fx, 4), round(fy, 4)),
        right_xy=(round(rx, 4), round(ry, 4)),
        clear_width_hu=clear_width,
        clear_height_hu=clear_height,
        open_sky=open_sky,
        required_width_hu=profile.required_width_hu,
        required_height_hu=profile.required_height_hu,
        width_deficit_hu=w_def,
        height_deficit_hu=h_def,
        framing_brush_ids=tuple(framing_brush_ids),
        message=msg,
    )


def detect_brush_opening_candidates(
    brushes: Sequence[ConvexBrush],
    *,
    brush_entities: Sequence[BrushEntityRecord] = (),
    target_brush_ids: Sequence[str] | None = None,
) -> list[tuple[str, tuple[float, float, float], tuple[float, float], float, tuple[str, ...]]]:
    """Auto-detect doorway/gate cavities framed by adjacent solid ``ConvexBrush`` pairs/triplets."""
    ent_map = brush_entities_map(brush_entities)
    solids = [
        br
        for br in brushes
        if effective_brush_physics_class(br, ent_map) in ("solid", "player_only")
        and not _is_openable_door_brush(br, ent_map)
        and not all(material_basename(f.material) in ("toolshint", "toolsskip", "toolstrigger") for f in br.faces)
    ]
    if len(solids) < 2:
        return []
    target_set = frozenset(target_brush_ids) if target_brush_ids is not None else None

    candidates: list[tuple[str, tuple[float, float, float], tuple[float, float], float, tuple[str, ...]]] = []
    seen_centers: list[tuple[float, float, float]] = []

    for i in range(len(solids)):
        a = solids[i]
        a0, a1 = a.bounds_min, a.bounds_max
        for j in range(i + 1, len(solids)):
            b = solids[j]
            if target_set is not None and (a.brush_id not in target_set and b.brush_id not in target_set):
                continue
            b0, b1 = b.bounds_min, b.bounds_max
            # Must overlap substantially in Z (>= 64 HU vertical wall jambs)
            z_lo = max(a0[2], b0[2])
            z_hi = min(a1[2], b1[2])
            if z_hi - z_lo < 64.0:
                continue

            # Check gap along X (aligned in Y -> corridor passes along Y)
            ov_y = min(a1[1], b1[1]) - max(a0[1], b0[1])
            gap_x = max(b0[0] - a1[0], a0[0] - b1[0])
            # Check gap along Y (aligned in X -> corridor passes along X)
            ov_x = min(a1[0], b1[0]) - max(a0[0], b0[0])
            gap_y = max(b0[1] - a1[1], a0[1] - b1[1])

            picked: tuple[tuple[float, float, float], tuple[float, float], float] | None = None
            if 32.0 <= gap_x <= 768.0 and ov_y >= 12.0:
                gx0, gx1 = (a1[0], b0[0]) if a1[0] <= b0[0] else (b1[0], a0[0])
                cy = 0.5 * (max(a0[1], b0[1]) + min(a1[1], b1[1]))
                picked = ((0.5 * (gx0 + gx1), cy, z_lo), (0.0, 1.0), min(48.0, max(8.0, 0.35 * ov_y)))
            elif 32.0 <= gap_y <= 768.0 and ov_x >= 12.0:
                gy0, gy1 = (a1[1], b0[1]) if a1[1] <= b0[1] else (b1[1], a0[1])
                cx = 0.5 * (max(a0[0], b0[0]) + min(a1[0], b1[0]))
                picked = ((cx, 0.5 * (gy0 + gy1), z_lo), (1.0, 0.0), min(48.0, max(8.0, 0.35 * ov_x)))

            if picked is None:
                continue
            orig, fwd, depth_half = picked
            # Skip if another brush blocks the center completely (not an actual opening!)
            blocked_mid = False
            mid_z = z_lo + 48.0
            for k, other in enumerate(solids):
                if k == i or k == j:
                    continue
                o0, o1 = other.bounds_min, other.bounds_max
                if o0[0] < orig[0] < o1[0] and o0[1] < orig[1] < o1[1] and o0[2] < mid_z < o1[2]:
                    blocked_mid = True
                    break
            if blocked_mid:
                continue
            # Deduplicate near-identical openings
            if any(
                abs(orig[0] - s[0]) < 32.0 and abs(orig[1] - s[1]) < 32.0 and abs(orig[2] - s[2]) < 32.0
                for s in seen_centers
            ):
                continue
            seen_centers.append(orig)
            # Include any overhead lintel brush straddling this gap
            frame_ids = [a.brush_id, b.brush_id]
            for other in solids:
                if other.brush_id in frame_ids:
                    continue
                o0, o1 = other.bounds_min, other.bounds_max
                if o0[0] - 4.0 <= orig[0] <= o1[0] + 4.0 and o0[1] - 4.0 <= orig[1] <= o1[1] + 4.0 and o0[2] >= z_lo + 32.0:
                    frame_ids.append(other.brush_id)
            cid = f"opening:{a.brush_id}+{b.brush_id}"
            candidates.append((cid, orig, fwd, depth_half, tuple(frame_ids)))

    return candidates


def evaluate_local_build_site(
    context: EmpiresBuildContext,
    building: str | BuildingKind,
    origin_xy: tuple[float, float],
    *,
    yaw_degrees: float = 0.0,
    faction: Faction = Faction.NF,
) -> LocalBuildSiteFinding:
    """Evaluate local ``EMPIRES_INGAME`` placement of a reference building on a courtyard/plateau."""
    if isinstance(building, BuildingKind):
        kind = building
    else:
        tok = str(building or "refinery").strip().lower().replace("-", "_").replace(" ", "_")
        kind = _BUILD_KIND_ALIASES.get(tok, BuildingKind.REFINERY)
    spec = get_building_spec(faction, kind)
    ev = evaluate_placement_point(
        context,
        faction,
        kind,
        float(origin_xy[0]),
        float(origin_xy[1]),
        yaw_degrees=float(yaw_degrees),
        profile=BuildRuleProfile.EMPIRES_INGAME,
    )
    reasons = tuple(i.label for i in ev.blocking_issues)
    valid = bool(ev.fits)
    msg = (
        f"{spec.label} valid at ({origin_xy[0]:.0f}, {origin_xy[1]:.0f}) [EMPIRES_INGAME]."
        if valid
        else f"{spec.label} blocked at ({origin_xy[0]:.0f}, {origin_xy[1]:.0f}): {', '.join(reasons) or 'invalid slope/clearance'}."
    )
    return LocalBuildSiteFinding(
        building=kind.value,
        label=spec.label,
        valid=valid,
        origin_xy=(float(origin_xy[0]), float(origin_xy[1])),
        ground_z_hu=float(ev.ground_z_hu),
        yaw_degrees=float(yaw_degrees),
        footprint_size_hu=(float(spec.length_hu), float(spec.width_hu)),
        reasons=reasons,
        message=msg,
    )


def evaluate_scene_clearance_gauge(
    *,
    vehicle: str = "nf_heavy",
    convex_brushes: Sequence[ConvexBrush] = (),
    brush_entities: Sequence[BrushEntityRecord] = (),
    base_bvh: Any | None = None,
    brush_ids: Sequence[str] | None = None,
    corridor_origin_hu: Sequence[float] | None = None,
    corridor_yaw_deg: float | None = None,
    corridor_forward_xy: Sequence[float] | None = None,
    build_context: EmpiresBuildContext | None = None,
    build_check_building: str | None = None,
    build_origin_xy: Sequence[float] | None = None,
) -> ClearanceGaugeReport:
    """Run complete live vehicle clearance, ramp slope & optional local build-site analysis."""
    t0 = time.perf_counter()
    profile = resolve_clearance_profile(vehicle)
    ramps = evaluate_ramp_slopes(
        convex_brushes,
        profile,
        brush_entities=brush_entities,
        target_brush_ids=brush_ids,
    )

    bvhs = _build_scene_collision_bvh(
        convex_brushes=convex_brushes,
        brush_entities=brush_entities,
        profile=profile,
        base_bvh=base_bvh,
    )
    chokepoints: list[ChokepointClearanceFinding] = []

    # 1) Explicit corridor / crosshair measurement if supplied
    if corridor_origin_hu is not None and len(corridor_origin_hu) >= 2:
        ox = float(corridor_origin_hu[0])
        oy = float(corridor_origin_hu[1])
        oz = float(corridor_origin_hu[2]) if len(corridor_origin_hu) >= 3 else 0.0
        if corridor_forward_xy is not None and len(corridor_forward_xy) >= 2:
            fwd = (float(corridor_forward_xy[0]), float(corridor_forward_xy[1]))
        else:
            rad = math.radians(float(corridor_yaw_deg or 0.0))
            fwd = (math.sin(rad), math.cos(rad))
        chokepoints.append(
            measure_corridor_clearance_bvh(
                bvhs,
                origin_hu=(ox, oy, oz),
                forward_xy=fwd,
                profile=profile,
                chokepoint_id="corridor:probe",
                ground_z_fallback=oz if len(corridor_origin_hu) >= 3 else None,
            )
        )

    # 2) Auto-detected doorway / gate / opening cavities from brushes
    opening_cands = detect_brush_opening_candidates(
        convex_brushes,
        brush_entities=brush_entities,
        target_brush_ids=brush_ids,
    )
    for cid, orig, fwd, depth_half, fids in opening_cands[:12]:
        chokepoints.append(
            measure_corridor_clearance_bvh(
                bvhs,
                origin_hu=orig,
                forward_xy=fwd,
                profile=profile,
                chokepoint_id=cid,
                depth_half_span_hu=depth_half,
                framing_brush_ids=fids,
                ground_z_fallback=orig[2],
            )
        )

    # 3) Optional local EMPIRES_INGAME build-site check
    build_site: LocalBuildSiteFinding | None = None
    if build_check_building and build_context is not None:
        if build_origin_xy is not None and len(build_origin_xy) >= 2:
            bxy = (float(build_origin_xy[0]), float(build_origin_xy[1]))
        elif chokepoints:
            bxy = (chokepoints[0].origin_hu[0], chokepoints[0].origin_hu[1])
        elif ramps:
            bxy = (ramps[0].center_hu[0], ramps[0].center_hu[1])
        elif convex_brushes:
            b0 = convex_brushes[0]
            bxy = (0.5 * (b0.bounds_min[0] + b0.bounds_max[0]), 0.5 * (b0.bounds_min[1] + b0.bounds_max[1]))
        else:
            bxy = (0.0, 0.0)
        fac = Faction.BE if profile.profile_id.startswith("be_") else Faction.NF
        build_site = evaluate_local_build_site(build_context, build_check_building, bxy, faction=fac)

    return ClearanceGaugeReport(
        profile=profile,
        ramps=ramps,
        chokepoints=tuple(chokepoints),
        build_site=build_site,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def evaluate_clearance_gauge_for_procedural(
    state: ProjectState,
    terrain_result: Any | None = None,
    *,
    vehicle: str = "nf_heavy",
    brush_ids: Sequence[str] | None = None,
    corridor_origin_hu: Sequence[float] | None = None,
    corridor_yaw_deg: float | None = None,
    corridor_forward_xy: Sequence[float] | None = None,
    build_check_building: str | None = None,
    build_origin_xy: Sequence[float] | None = None,
) -> ClearanceGaugeReport:
    """Run live vehicle clearance & ramp gauge on a procedural :class:`ProjectState`."""
    bctx = (
        EmpiresBuildContext(
            state,
            terrain_result.heightfield,
            walkability=getattr(terrain_result, "walkability", None),
        )
        if (
            build_check_building
            and terrain_result is not None
            and getattr(terrain_result, "heightfield", None) is not None
        )
        else None
    )
    return evaluate_scene_clearance_gauge(
        vehicle=vehicle,
        convex_brushes=state.convex_brushes,
        brush_entities=getattr(state, "brush_entities", ()),
        base_bvh=None,
        brush_ids=brush_ids,
        corridor_origin_hu=corridor_origin_hu,
        corridor_yaw_deg=corridor_yaw_deg,
        corridor_forward_xy=corridor_forward_xy,
        build_context=bctx,
        build_check_building=build_check_building,
        build_origin_xy=build_origin_xy,
    )


def evaluate_clearance_gauge_for_vmf(
    backend: Any,
    *,
    vehicle: str = "nf_heavy",
    brush_ids: Sequence[str] | None = None,
    corridor_origin_hu: Sequence[float] | None = None,
    corridor_yaw_deg: float | None = None,
    corridor_forward_xy: Sequence[float] | None = None,
    build_check_building: str | None = None,
    build_origin_xy: Sequence[float] | None = None,
) -> ClearanceGaugeReport:
    """Run live vehicle clearance & ramp gauge on an active :class:`VmfOverlaySceneBackend`."""
    doc = backend.overlay
    bctx = EmpiresBuildContext(None, None, scene_backend=backend) if build_check_building else None
    return evaluate_scene_clearance_gauge(
        vehicle=vehicle,
        convex_brushes=doc.convex_brushes,
        brush_entities=doc.brush_entities,
        base_bvh=backend.surface.bvh,
        brush_ids=brush_ids,
        corridor_origin_hu=corridor_origin_hu,
        corridor_yaw_deg=corridor_yaw_deg,
        corridor_forward_xy=corridor_forward_xy,
        build_context=bctx,
        build_check_building=build_check_building,
        build_origin_xy=build_origin_xy,
    )


__all__ = [
    "CLEARANCE_GAUGE_PRESETS",
    "ChokepointClearanceFinding",
    "ChokepointStatus",
    "ClearanceGaugeReport",
    "ClearanceProfileSpec",
    "LocalBuildSiteFinding",
    "RampSlopeFinding",
    "RampSlopeStatus",
    "detect_brush_opening_candidates",
    "evaluate_clearance_gauge_for_procedural",
    "evaluate_clearance_gauge_for_vmf",
    "evaluate_local_build_site",
    "evaluate_ramp_slopes",
    "evaluate_scene_clearance_gauge",
    "measure_corridor_clearance_bvh",
    "resolve_clearance_profile",
]
