"""Pure-core deterministic Empires tactical, vehicle-physics & build-rule probe engine (Etappe 1.3).

Drives any of the 14 official Empires vehicles (or Infantry) along a start->goal/waypoint
corridor over the active ``PlaytestWorld`` (backed by ``CompositeBVH`` in VMF mode or
``HeightField`` + ``StructureCollisionIndex`` + ``clip_boxes`` in procedural mode),
evaluates ``EMPIRES_INGAME`` building placements, and summarizes pre-compile / balance /
BSP-rescue check findings.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .analysis import analyze_layout, analyze_terrain
from .block_zones import ClipBox, procedural_playtest_clip_boxes
from .convex_brush import ConvexBrush, build_convex_brushes_collision_mesh
from .convex_brush_uv import material_basename
from .empires_build_catalog import BuildingKind, BuildRuleProfile
from .empires_build_rules import EmpiresBuildContext, evaluate_placement_point
from .layout import Faction
from .map_zones import map_zone_spec
from .mprefab_collision import build_mprefab_collision_mesh, build_vmf_mprefab_collision_mesh
from .mprefab_geometry import collect_mprefab_playtest_obbs, collect_vmf_mprefab_playtest_obbs
from .playtest_sim import (
    PlaytestInput,
    PlaytestMode,
    PlaytestWorld,
    TractionState,
    create_playtest_state,
    step_playtest,
)
from .playtest_vehicles import DEFAULT_VEHICLE_ID, EMPIRES_VEHICLES, VehicleSpec, get_vehicle_spec
from .project_state import ProjectState
from .scene.bvh_composite import CompositeBVH
from .scene.vmf_atmosphere import resolve_vmf_atmosphere
from .scene.vmf_audit import VmfAuditInput, evaluate_vmf_audit
from .scene.vmf_balance_audit import audit_vmf_spawns_and_balance
from .scene.vmf_bsp_rescue import analyze_vmf_bsp_rescue
from .scene.vmf_collision_ghost import collect_vmf_solid_prop_playtest_obbs
from .spatial_probe_cache import (
    SpatialProbeCache,
    compute_empires_build_swept_bounds_hu,
    compute_vehicle_swept_bounds_hu,
    make_build_probe_key,
    make_vehicle_probe_key,
)
from .symmetry import SymmetryMode, measure_symmetry
from .terrain.results import TerrainResult

_VEHICLE_ALIASES: dict[str, str] = {
    "be_commander": "be_command",
    "be_cv": "be_command",
    "nf_commander": "nf_command",
    "nf_cv": "nf_command",
    "be_arty": "be_artillery",
    "nf_arty": "nf_artillery",
    "nf_lt": "nf_light",
    "be_med": "be_medium",
    "nf_med": "nf_medium",
    "be_heavy_tank": "be_heavy",
    "nf_heavy_tank": "nf_heavy",
    "be_medium_tank": "be_medium",
    "nf_medium_tank": "nf_medium",
    "nf_light_tank": "nf_light",
}

_BUILDING_ALIASES: dict[str, BuildingKind] = {
    "barracks": BuildingKind.BARRACKS,
    "rax": BuildingKind.BARRACKS,
    "vf": BuildingKind.VEHICLE_FACTORY,
    "vehicle_factory": BuildingKind.VEHICLE_FACTORY,
    "refinery": BuildingKind.REFINERY,
    "ref": BuildingKind.REFINERY,
    "armory": BuildingKind.ARMORY,
    "armoury": BuildingKind.ARMORY,
    "radar": BuildingKind.RADAR,
    "repair": BuildingKind.REPAIR_PAD,
    "repair_pad": BuildingKind.REPAIR_PAD,
    "repair_station": BuildingKind.REPAIR_PAD,
    "mg_turret": BuildingKind.MG_TURRET,
    "ml_turret": BuildingKind.ML_TURRET,
}

_STUCK_TRACTION_STATES: frozenset[TractionState] = frozenset(
    {
        TractionState.STALL,
        TractionState.HIGH_CENTERED,
        TractionState.NOSE_DIG,
        TractionState.TIPPING,
        TractionState.FLOODED,
    }
)


def resolve_probe_unit(raw_unit: str | None) -> tuple[PlaytestMode, VehicleSpec | None]:
    """Resolve *raw_unit* to ``(PlaytestMode.WALK, None)`` or ``(PlaytestMode.TANK, VehicleSpec)``."""

    token = str(raw_unit or DEFAULT_VEHICLE_ID).strip().lower().replace("-", "_").replace(" ", "_")
    if token in ("infantry", "walk", "soldier", "foot", "player"):
        return PlaytestMode.WALK, None
    canonical = _VEHICLE_ALIASES.get(token, token)
    for spec in EMPIRES_VEHICLES:
        norm_lbl = spec.label.lower().replace("-", "_").replace(" ", "_")
        norm_short = spec.short_label.lower().replace("-", "_").replace(" ", "_")
        if canonical in (spec.vehicle_id, norm_lbl, norm_short):
            return PlaytestMode.TANK, spec
    known = ["infantry", *(v.vehicle_id for v in EMPIRES_VEHICLES)]
    raise ValueError(f"Unsupported vehicle/unit {raw_unit!r}; expected one of {known}")


def _partition_convex_brush_clips(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[Any] = (),
) -> tuple[list[ClipBox], list[ClipBox]]:
    """Split convex brushes into ``(all_agent_clips, player_only_clips)`` for PlaytestWorld."""
    from .brush_entities import brush_entities_map, effective_brush_physics_class

    ent_map = brush_entities_map(brush_entities)
    all_clips: list[ClipBox] = []
    player_clips: list[ClipBox] = []
    for brush in brushes:
        pclass = effective_brush_physics_class(brush, ent_map)
        if pclass == "nonsolid":
            continue
        box: ClipBox = (*brush.bounds_min, *brush.bounds_max)
        if pclass == "player_only":
            player_clips.append(box)
        elif all(material_basename(f.material) in ("toolsclip", "toolsinvisible") for f in brush.faces):
            all_clips.append(box)
    return all_clips, player_clips


def build_playtest_world_from_vmf(backend: Any) -> PlaytestWorld:
    """Build a read-only ``PlaytestWorld`` over a ``VmfOverlaySceneBackend`` (CompositeBVH + clip zones)."""

    surface = backend.surface
    b = surface.bounds
    fallback_z = float(b.min_z)

    def _sample_z(x: float, y: float) -> float:
        hit = surface.sample_ground(float(x), float(y))
        return float(hit.z) if hit is not None else fallback_z

    def _sample_z_ref(x: float, y: float, ref_z: float | None = None) -> float:
        hit = surface.sample_ground(float(x), float(y), ref_z=ref_z)
        return float(hit.z) if hit is not None else fallback_z

    clip_boxes: list[ClipBox] = []
    player_clip_boxes: list[ClipBox] = []
    for vol in backend.overlay.block_volumes():
        spec = map_zone_spec(vol.resolved_zone_kind)
        box: ClipBox = (
            float(vol.bounds_min[0]),
            float(vol.bounds_min[1]),
            float(vol.bounds_min[2]),
            float(vol.bounds_max[0]),
            float(vol.bounds_max[1]),
            float(vol.bounds_max[2]),
        )
        if spec.blocks_vehicles:
            clip_boxes.append(box)
        elif spec.blocks_infantry:
            player_clip_boxes.append(box)
    from .brush_entities import brush_entities_map, effective_brush_physics_class

    b_ents_vmf = getattr(backend.overlay, "brush_entities", ())
    ent_map_vmf = brush_entities_map(b_ents_vmf)
    cb_clips, cb_pclips = _partition_convex_brush_clips(backend.overlay.convex_brushes, b_ents_vmf)
    clip_boxes.extend(cb_clips)
    player_clip_boxes.extend(cb_pclips)
    walk_brushes_vmf = tuple(
        br
        for br in backend.overlay.convex_brushes
        if effective_brush_physics_class(br, ent_map_vmf) == "solid"
        and not all(material_basename(f.material) in ("toolsclip", "toolsinvisible") for f in br.faces)
    )
    vmf_mprefabs = backend.overlay.mprefab_instances()
    mp_mesh_vmf, covered_vmf_mp = build_vmf_mprefab_collision_mesh(vmf_mprefabs)
    eff_bvh_vmf = None
    if mp_mesh_vmf.triangle_count > 0:
        cur_bvh = surface.bvh
        if isinstance(cur_bvh, CompositeBVH):
            eff_bvh_vmf = cur_bvh.with_updated_mprefabs(mp_mesh_vmf, leaf_size=32)
        else:
            eff_bvh_vmf = CompositeBVH.from_mesh(cur_bvh.mesh).with_updated_mprefabs(mp_mesh_vmf, leaf_size=32)

        def _sample_z(x: float, y: float) -> float:
            hit = eff_bvh_vmf.sample_ground(float(x), float(y))
            return float(hit.z) if hit is not None else fallback_z

        def _sample_z_ref(x: float, y: float, ref_z: float | None = None) -> float:
            hit = eff_bvh_vmf.sample_ground(float(x), float(y), ref_z=ref_z)
            return float(hit.z) if hit is not None else fallback_z

    mp_obbs, mp_clips = collect_vmf_mprefab_playtest_obbs(vmf_mprefabs, skip_instance_ids=covered_vmf_mp)
    prop_obbs = collect_vmf_solid_prop_playtest_obbs(backend)
    clip_boxes.extend(mp_clips)
    return PlaytestWorld(
        sample_z=_sample_z,
        bounds_xy=(float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y)),
        water_level_hu=None,
        border_margin_hu=64.0,
        normal_step_hu=48.0,
        clip_boxes=tuple(clip_boxes),
        player_clip_boxes=tuple(player_clip_boxes),
        solid_obbs=mp_obbs + prop_obbs,
        solid_brushes=walk_brushes_vmf,
        sample_z_ref=_sample_z_ref,
        surface_raycast=eff_bvh_vmf.raycast if eff_bvh_vmf is not None else surface.raycast,
    )


def build_playtest_world_from_procedural(
    state: ProjectState,
    terrain: TerrainResult,
) -> PlaytestWorld:
    """Build a read-only ``PlaytestWorld`` over a procedural ``HeightField`` + structures + clip zones."""

    _MANUAL_PROP_PLAYTEST_RADIUS: dict[str, float] = {
        "tree": 30.0,
        "tree_small": 20.0,
        "rock_large": 105.0,
        "rock_medium": 58.0,
        "cliff_rock": 115.0,
    }
    field = terrain.heightfield
    clips = procedural_playtest_clip_boxes(
        field,
        state.terrain_settings.walkability_brush_strokes,
        state.map_zones,
        water_level_hu=terrain.water_level_hu,
    )
    mp_mesh, covered_mp_ids = build_mprefab_collision_mesh(
        state.mprefab_definitions,
        state.mprefab_instances,
        field.sample_world,
    )
    mp_obbs, mp_clips = collect_mprefab_playtest_obbs(
        state.mprefab_definitions,
        state.mprefab_instances,
        field.sample_world,
        skip_instance_ids=covered_mp_ids,
    )
    prop_obstacles: list[tuple[float, float, float]] = []
    for p in state.manual_props:
        base_r = _MANUAL_PROP_PLAYTEST_RADIUS.get(p.kind_id)
        if base_r is None:
            continue
        mp = (p.model_path or "").lower()
        if any(tok in mp for tok in ("grass", "bush", "fern", "shrub", "weed", "flower", "reed")):
            continue
        sc = max(0.25, float(getattr(p, "scale", 1.0)))
        prop_obstacles.append((float(p.x), float(p.y), base_r * sc))
    from .brush_entities import brush_entities_map, effective_brush_physics_class

    b_ents_proc = getattr(state, "brush_entities", ())
    ent_map_proc = brush_entities_map(b_ents_proc)
    cb_clips, cb_pclips = _partition_convex_brush_clips(state.convex_brushes, b_ents_proc)
    bmesh = None
    walk_brushes: list[ConvexBrush] = []
    if state.convex_brushes:
        walk_brushes = [
            br
            for br in state.convex_brushes
            if effective_brush_physics_class(br, ent_map_proc) == "solid"
            and not all(material_basename(f.material) in ("toolsclip", "toolsinvisible") for f in br.faces)
        ]
        if walk_brushes:
            bmesh = build_convex_brushes_collision_mesh(
                walk_brushes, physics_classes=("solid",), brush_entities=b_ents_proc
            )
    has_b = bmesh is not None and bmesh.triangle_count > 0
    has_m = mp_mesh.triangle_count > 0
    composite_bvh = (
        CompositeBVH.from_dynamic_layers(
            brush_mesh=bmesh if has_b else None,
            mprefab_mesh=mp_mesh if has_m else None,
            leaf_size=32,
        )
        if (has_b or has_m)
        else None
    )
    return PlaytestWorld.from_heightfield(
        field,
        water_level_hu=terrain.water_level_hu,
        obstacles=prop_obstacles,
        structures=state.structures,
        clip_boxes=tuple(clips) + mp_clips + tuple(cb_clips),
        player_clip_boxes=tuple(cb_pclips),
        solid_obbs=mp_obbs,
        brush_bvh=composite_bvh,
        solid_brushes=tuple(walk_brushes),
        surface_raycast=composite_bvh.raycast if composite_bvh is not None else None,
    )


def _heading_deg(dx: float, dy: float) -> float:
    """Angle in OrbitFlyCamera/Playtest convention: 0 = +Y (north), 90 = +X (east), clockwise."""

    return math.degrees(math.atan2(float(dx), float(dy))) % 360.0


def _shortest_yaw_delta_deg(current_deg: float, target_deg: float) -> float:
    return ((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0


def simulate_vehicle_or_infantry_path(
    world: PlaytestWorld,
    *,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    waypoints: Sequence[Sequence[float]] = (),
    unit: str = "nf_heavy",
    max_time_s: float = 90.0,
    dt_s: float = 1.0 / 30.0,
    goal_tolerance_hu: float = 160.0,
    stall_timeout_s: float = 3.5,
) -> dict[str, Any]:
    """Deterministically drive *unit* from *start_xy* through *waypoints* to *goal_xy*."""

    mode, vspec = resolve_probe_unit(unit)
    vid = vspec.vehicle_id if vspec is not None else DEFAULT_VEHICLE_ID
    targets: list[tuple[float, float]] = [
        (float(p[0]), float(p[1])) for p in waypoints
    ]
    targets.append((float(goal_xy[0]), float(goal_xy[1])))

    sx, sy = float(start_xy[0]), float(start_xy[1])
    init_yaw = _heading_deg(targets[0][0] - sx, targets[0][1] - sy)
    st = create_playtest_state(world, mode, sx, sy, yaw_deg=init_yaw, vehicle_id=vid)

    dt = max(1.0 / 120.0, min(0.05, float(dt_s)))
    max_t = max(1.0, min(300.0, float(max_time_s)))
    tol = max(48.0, float(goal_tolerance_hu))
    stall_window = max(1.0, float(stall_timeout_s))

    wp_idx = 0
    elapsed = 0.0
    total_dist = 0.0
    max_slope = float(st.slope_deg)
    max_pitch = abs(float(st.hull_pitch_deg))
    max_roll = abs(float(st.hull_roll_deg))
    min_belly = float(st.belly_clearance_hu)
    min_contact = float(st.wheel_contact)
    traction_counts: dict[str, int] = {}

    # Progress tracker for stuck detection.
    anchor_x, anchor_y, anchor_t = st.x, st.y, 0.0
    stuck = False
    stuck_reason: str | None = None
    stuck_at: list[float] | None = None
    reached_goal = False

    path_samples: list[list[float]] = [[round(st.x, 1), round(st.y, 1), round(st.z, 1)]]
    sample_interval_s = max(0.5, max_t / 40.0)
    next_sample_t = sample_interval_s

    while elapsed < max_t:
        tx, ty = targets[wp_idx]
        dx, dy = tx - st.x, ty - st.y
        dist_to_wp = math.hypot(dx, dy)
        if dist_to_wp <= tol:
            if wp_idx + 1 < len(targets):
                wp_idx += 1
                anchor_x, anchor_y, anchor_t = st.x, st.y, elapsed
                continue
            reached_goal = True
            break

        desired_yaw = _heading_deg(dx, dy)
        yaw_err = _shortest_yaw_delta_deg(st.yaw_deg, desired_yaw)

        if mode is PlaytestMode.WALK:
            inp = PlaytestInput(
                forward=1.0,
                right=0.0,
                sprint=True,
                look_yaw_delta_deg=yaw_err,
            )
        else:
            steer = max(-1.0, min(1.0, yaw_err / 24.0))
            # If sharply misaligned and tracked, pivot/ease throttle; if wheeled, modulate throttle smoothly.
            if abs(yaw_err) > 75.0 and (vspec is not None and vspec.tracked):
                throttle = 0.25
            elif abs(yaw_err) > 95.0:
                throttle = 0.35
            else:
                throttle = 1.0
            inp = PlaytestInput(forward=throttle, right=steer)

        prev_x, prev_y = st.x, st.y
        st = step_playtest(st, world, inp, dt)
        elapsed += dt
        total_dist += math.hypot(st.x - prev_x, st.y - prev_y)

        max_slope = max(max_slope, float(st.slope_deg))
        max_pitch = max(max_pitch, abs(float(st.hull_pitch_deg)))
        max_roll = max(max_roll, abs(float(st.hull_roll_deg)))
        min_belly = min(min_belly, float(st.belly_clearance_hu))
        min_contact = min(min_contact, float(st.wheel_contact))
        tkey = st.traction.value
        traction_counts[tkey] = traction_counts.get(tkey, 0) + 1

        if elapsed >= next_sample_t:
            path_samples.append([round(st.x, 1), round(st.y, 1), round(st.z, 1)])
            next_sample_t += sample_interval_s

        if math.hypot(st.x - anchor_x, st.y - anchor_y) >= 48.0:
            anchor_x, anchor_y, anchor_t = st.x, st.y, elapsed
        elif (elapsed - anchor_t) >= stall_window:
            stuck = True
            stuck_reason = st.traction.value if st.traction in _STUCK_TRACTION_STATES else "no_progress"
            stuck_at = [round(st.x, 2), round(st.y, 2), round(st.z, 2)]
            break

    if not path_samples or path_samples[-1] != [round(st.x, 1), round(st.y, 1), round(st.z, 1)]:
        path_samples.append([round(st.x, 1), round(st.y, 1), round(st.z, 1)])

    straight = math.hypot(float(goal_xy[0]) - sx, float(goal_xy[1]) - sy)
    remaining = math.hypot(float(goal_xy[0]) - st.x, float(goal_xy[1]) - st.y)
    return {
        "unit": "infantry" if mode is PlaytestMode.WALK else vid,
        "unit_label": "Infantry" if mode is PlaytestMode.WALK else (vspec.label if vspec else vid),
        "mode": mode.value,
        "reached_goal": bool(reached_goal),
        "travel_time_s": round(elapsed, 3),
        "distance_traveled_hu": round(total_dist, 1),
        "straight_line_distance_hu": round(straight, 1),
        "remaining_distance_hu": round(remaining, 1),
        "waypoints_reached": int(wp_idx + (1 if reached_goal else 0)),
        "waypoints_total": len(targets),
        "max_slope_deg": round(max_slope, 2),
        "max_hull_pitch_deg": round(max_pitch, 2),
        "max_hull_roll_deg": round(max_roll, 2),
        "min_belly_clearance_hu": round(min_belly, 2),
        "min_wheel_contact": round(min_contact, 3),
        "stuck": bool(stuck),
        "stuck_reason": stuck_reason,
        "stuck_at_hu": stuck_at,
        "final_position_hu": [round(st.x, 2), round(st.y, 2), round(st.z, 2)],
        "final_traction": st.traction.value,
        "traction_counts": traction_counts,
        "path_samples_hu": path_samples,
    }


def _parse_build_probe_request(
    idx: int,
    probe: Mapping[str, Any],
) -> tuple[int, Faction, BuildingKind, float, float, float, BuildRuleProfile]:
    raw_b = str(probe.get("building_kind") or probe.get("building") or "barracks").strip().lower().replace("-", "_").replace(" ", "_")
    bkind = _BUILDING_ALIASES.get(raw_b)
    if bkind is None:
        try:
            bkind = BuildingKind(raw_b)
        except ValueError as exc:
            raise ValueError(f"Probe {idx}: unknown building_kind {raw_b!r}") from exc
    fac_s = str(probe.get("faction") or "NF").strip().upper()
    faction = Faction.BE if fac_s in ("BE", "IMP", "IMPERIAL") else Faction.NF
    prof_s = str(probe.get("profile") or "empires_ingame").strip().lower()
    profile = (
        BuildRuleProfile.STRICT_MAP_DESIGN
        if prof_s in ("strict", "strict_map_design")
        else BuildRuleProfile.EMPIRES_INGAME
    )
    return (
        idx,
        faction,
        bkind,
        float(probe["x"]),
        float(probe["y"]),
        float(probe.get("yaw_degrees", probe.get("yaw", 0.0))),
        profile,
    )


def _format_build_probe_eval(
    idx: int,
    faction: Faction,
    bkind: BuildingKind,
    x: float,
    y: float,
    yaw: float,
    profile: BuildRuleProfile,
    ev: Any,
) -> dict[str, Any]:
    return {
        "index": idx,
        "building_kind": bkind.value,
        "faction": faction.value,
        "profile": profile.value,
        "origin_hu": [round(x, 2), round(y, 2), round(float(ev.ground_z_hu), 2)],
        "yaw_degrees": round(yaw % 360.0, 2),
        "fits": bool(ev.fits),
        "blocking_issues": [
            {"kind": iss.kind.value, "label": iss.label, "message": iss.detail}
            for iss in ev.issues
            if iss.blocking
        ],
        "warnings": [
            {"kind": iss.kind.value, "label": iss.label, "message": iss.detail}
            for iss in ev.issues
            if not iss.blocking
        ],
    }


def evaluate_empires_build_probes(
    ctx: EmpiresBuildContext,
    probes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate Empires building placement probes against ``EMPIRES_INGAME`` / ``STRICT_MAP_DESIGN``."""

    results: list[dict[str, Any]] = []
    for idx, probe in enumerate(probes):
        if not isinstance(probe, Mapping):
            continue
        p_idx, faction, bkind, x, y, yaw, profile = _parse_build_probe_request(idx, probe)
        ev = evaluate_placement_point(ctx, faction, bkind, x, y, yaw, profile=profile)
        results.append(_format_build_probe_eval(p_idx, faction, bkind, x, y, yaw, profile, ev))
    return results


def build_scene_check_report(
    *,
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    terrain_result: TerrainResult | None = None,
) -> dict[str, Any]:
    """Build a unified pre-compile, balance, and BSP-rescue check report for VMF or procedural scenes."""

    if vmf_backend is not None:
        base = vmf_backend.base_data
        atmo = resolve_vmf_atmosphere(vmf_backend)
        active = tuple(vmf_backend.objects.active_objects())
        audit_in = VmfAuditInput(
            scene_name=base.scene_name,
            brushes=base.stats.world_brushes + base.stats.detail_brushes,
            brush_sides=base.stats.world_brushes * 6 + base.stats.detail_brushes * 6,
            displacements=base.stats.displacements,
            displacement_powers=base.stats.displacement_powers,
            all_entity_classnames=tuple(o.classname for o in active),
            active_objects=active,
            atmosphere=atmo,
            sky_cameras=(base.sky_camera_fog,) if base.sky_camera_fog is not None else (),
            asset_check_available=False,
        )
        pre_audit = evaluate_vmf_audit(audit_in)
        balance = audit_vmf_spawns_and_balance(vmf_backend)
        rescue = analyze_vmf_bsp_rescue(vmf_backend)

        issues = [
            {
                "source": "pre_compile_audit",
                "code": i.code,
                "severity": i.severity,
                "category": i.category,
                "title": i.title,
                "message": i.message,
                "position_hu": [round(float(v), 1) for v in i.position] if i.position is not None else None,
            }
            for i in pre_audit.issues
        ]
        for f in rescue.findings:
            issues.append(
                {
                    "source": "bsp_rescue",
                    "code": f.code,
                    "severity": f.severity,
                    "category": "bsp_rescue",
                    "title": f.title,
                    "message": f.detail,
                    "count": int(f.count),
                    "auto_fixable": bool(f.auto_fixable),
                }
            )
        for w in balance.warnings:
            issues.append(
                {
                    "source": "balance_audit",
                    "code": "BALANCE_WARNING",
                    "severity": "warning",
                    "category": "balance",
                    "title": "Balance / Spawn Notice",
                    "message": str(w),
                }
            )
        guardians_vmf = _attach_guardian_check_summary(issues, vmf_backend=vmf_backend)
        return {
            "mode": "vmf_overlay",
            "scene_name": base.scene_name,
            "ok": not any(i["severity"] == "error" for i in issues),
            "issue_count": len(issues),
            "error_count": sum(1 for i in issues if i["severity"] == "error"),
            "warning_count": sum(1 for i in issues if i["severity"] == "warning"),
            "meters": [
                {"key": m.key, "label": m.label, "used": m.used, "limit": m.limit, "pct": m.pct, "severity": m.severity}
                for m in pre_audit.meters
            ],
            "balance": {
                "ready_32v32": bool(balance.ready_32v32),
                "be_spawns": int(balance.be_spawn_count),
                "nf_spawns": int(balance.nf_spawn_count),
                "stuck_spawns": len(balance.stuck_spawns),
                "summary": balance.format_summary(),
            },
            "bsp_rescue": {
                "needs_repair": bool(rescue.needs_repair),
                "finding_count": int(rescue.finding_count),
                "summary": rescue.format_banner_summary(),
            },
            "guardians": guardians_vmf,
            "issues": issues,
        }

    if project_state is None:
        return {"mode": "none", "ok": True, "issue_count": 0, "error_count": 0, "warning_count": 0, "issues": []}

    issues_p: list[dict[str, Any]] = []
    layout_res = analyze_layout(project_state)
    for w in getattr(layout_res, "warnings", ()):
        issues_p.append(
            {
                "source": "layout",
                "code": getattr(w, "code", "LAYOUT_WARN"),
                "severity": "warning",
                "category": "layout",
                "title": getattr(w, "code", "Layout Warning"),
                "message": getattr(w, "message", str(w)),
            }
        )
    eff_sym = project_state.symmetry_mode if project_state.symmetry_mode is not SymmetryMode.OFF else SymmetryMode.POINT_180
    sym = measure_symmetry(project_state, eff_sym)
    if not sym.is_symmetric:
        issues_p.append(
            {
                "source": "symmetry",
                "code": "SYMMETRY_DRIFT",
                "severity": "warning",
                "category": "symmetry",
                "title": f"Symmetry drift ({sym.mode.value})",
                "message": f"base_err={sym.base_error_hu:.1f} HU, res_err={sym.max_resource_error_hu:.1f} HU, mprefab_err={sym.max_mprefab_error_hu:.1f} HU",
            }
        )
    terrain_summary: dict[str, Any] = {"generated": terrain_result is not None}
    if terrain_result is not None:
        ta = analyze_terrain(project_state, terrain_result)
        trav, conn = ta.traversability, ta.terrain_connectivity
        terrain_summary.update(
            {
                "mean_slope_deg": round(float(ta.slope_statistics.mean_slope_degrees), 2),
                "max_slope_deg": round(float(ta.slope_statistics.max_slope_degrees), 2),
                "passable_area_fraction": round(float(trav.passable_area_fraction), 4) if trav is not None else None,
                "bases_connected": bool(conn.connected_under_slope_threshold) if conn is not None else None,
            }
        )
        if conn is not None and not conn.connected_under_slope_threshold:
            issues_p.append(
                {
                    "source": "terrain",
                    "code": "BASES_DISCONNECTED",
                    "severity": "error",
                    "category": "connectivity",
                    "title": "Bases disconnected under vehicle slope limit",
                    "message": "No drivable slope-compliant path connects BE and NF bases.",
                }
            )
    guardians_p = _attach_guardian_check_summary(
        issues_p, project_state=project_state, terrain_result=terrain_result
    )
    return {
        "mode": "procedural",
        "scene_name": project_state.map_name,
        "ok": not any(i["severity"] == "error" for i in issues_p),
        "issue_count": len(issues_p),
        "error_count": sum(1 for i in issues_p if i["severity"] == "error"),
        "warning_count": sum(1 for i in issues_p if i["severity"] == "warning"),
        "terrain": terrain_summary,
        "guardians": guardians_p,
        "issues": issues_p,
    }


def _attach_guardian_check_summary(
    issues: list[dict[str, Any]],
    *,
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    terrain_result: Any | None = None,
) -> dict[str, Any]:
    from .agent_guardians import summarize_guardians_for_check_report

    summary, g_issues = summarize_guardians_for_check_report(
        vmf_backend=vmf_backend,
        project_state=project_state,
        terrain_result=terrain_result,
    )
    issues.extend(g_issues)
    return summary


def _resolve_probe_scene_key(
    *,
    scene_key: str,
    spatial_cache: SpatialProbeCache | None,
    vmf_backend: Any | None,
    project_state: ProjectState | None,
) -> str:
    if scene_key:
        return str(scene_key)
    if spatial_cache is not None and spatial_cache.scene_key:
        return str(spatial_cache.scene_key)
    if vmf_backend is not None:
        base = vmf_backend.base_data
        return f"vmf:{base.source_vmf_path or base.scene_name}"
    if project_state is not None:
        return f"proc:{project_state.map_name}:{project_state.seed}"
    return "scene:unknown"


def probe_tactics_and_vehicle(
    *,
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    terrain_result: TerrainResult | None = None,
    start_xy: Sequence[float] | None = None,
    goal_xy: Sequence[float] | None = None,
    waypoints: Sequence[Sequence[float]] = (),
    unit: str = "nf_heavy",
    max_time_s: float = 90.0,
    goal_tolerance_hu: float = 160.0,
    build_probes: Sequence[Mapping[str, Any]] = (),
    include_check_report: bool = True,
    spatial_cache: SpatialProbeCache | None = None,
    force_recompute: bool = False,
    scene_key: str = "",
    scene_revision: int = 0,
) -> dict[str, Any]:
    """Combined deterministic Empires vehicle/infantry drive probe, build-rule check & audit."""

    result: dict[str, Any] = {"ok": True, "mode": "vmf_overlay" if vmf_backend is not None else "procedural"}
    eff_scene_key = _resolve_probe_scene_key(
        scene_key=scene_key,
        spatial_cache=spatial_cache,
        vmf_backend=vmf_backend,
        project_state=project_state,
    )
    hit_flags: list[bool] = []

    if start_xy is not None and goal_xy is not None:
        mode, vspec = resolve_probe_unit(unit)
        canonical_unit = "infantry" if mode is PlaytestMode.WALK else (vspec.vehicle_id if vspec else str(unit))
        drive_key = make_vehicle_probe_key(
            scene_key=eff_scene_key,
            unit=canonical_unit,
            start_xy=start_xy,
            goal_xy=goal_xy,
            waypoints=waypoints,
            max_time_s=max_time_s,
            goal_tolerance_hu=goal_tolerance_hu,
        )
        cached_drive = (
            spatial_cache.get(drive_key, scene_key=eff_scene_key)
            if (spatial_cache is not None and not force_recompute)
            else None
        )
        if cached_drive is not None:
            result["drive_probe"] = cached_drive
            hit_flags.append(True)
        else:
            if vmf_backend is not None:
                world = build_playtest_world_from_vmf(vmf_backend)
            elif project_state is not None and terrain_result is not None:
                world = build_playtest_world_from_procedural(project_state, terrain_result)
            else:
                raise ValueError("Cannot run vehicle/infantry path probe without an active VMF scene or generated terrain.")
            drive_res = simulate_vehicle_or_infantry_path(
                world,
                start_xy=start_xy,
                goal_xy=goal_xy,
                waypoints=waypoints,
                unit=unit,
                max_time_s=max_time_s,
                goal_tolerance_hu=goal_tolerance_hu,
            )
            swept = compute_vehicle_swept_bounds_hu(
                start_xy=start_xy,
                goal_xy=goal_xy,
                waypoints=waypoints,
                path_samples_hu=drive_res.get("path_samples_hu") or (),
                stuck_at_hu=drive_res.get("stuck_at_hu"),
                mode=mode,
                vspec=vspec,
            )
            drive_res["swept_bounds_hu"] = [round(v, 2) for v in swept]
            drive_res["cache_hit"] = False
            if spatial_cache is not None:
                spatial_cache.put(
                    drive_key,
                    probe_kind="vehicle_drive",
                    scene_key=eff_scene_key,
                    swept_bounds_hu=swept,
                    payload=drive_res,
                    computed_revision=int(scene_revision),
                )
            result["drive_probe"] = drive_res
            hit_flags.append(False)

    if build_probes:
        parsed = [
            _parse_build_probe_request(idx, probe)
            for idx, probe in enumerate(build_probes)
            if isinstance(probe, Mapping)
        ]
        ordered: list[dict[str, Any] | None] = [None] * len(parsed)
        misses: list[tuple[int, int, Faction, BuildingKind, float, float, float, BuildRuleProfile, str]] = []
        for slot, (p_idx, faction, bkind, x, y, yaw, profile) in enumerate(parsed):
            bkey = make_build_probe_key(
                scene_key=eff_scene_key,
                faction=faction.value,
                building_kind=bkind.value,
                x_hu=x,
                y_hu=y,
                yaw_degrees=yaw,
                profile=profile.value,
            )
            cached_b = (
                spatial_cache.get(bkey, scene_key=eff_scene_key)
                if (spatial_cache is not None and not force_recompute)
                else None
            )
            if cached_b is not None:
                cached_b["index"] = p_idx
                ordered[slot] = cached_b
                hit_flags.append(True)
            else:
                misses.append((slot, p_idx, faction, bkind, x, y, yaw, profile, bkey))
                hit_flags.append(False)

        if misses:
            if vmf_backend is not None:
                ctx = EmpiresBuildContext(None, None, scene_backend=vmf_backend)
            elif project_state is not None and terrain_result is not None:
                ctx = EmpiresBuildContext(project_state, terrain_result.heightfield, water_level_hu=terrain_result.water_level_hu)
            else:
                raise ValueError("Cannot evaluate build probes without an active VMF scene or generated terrain.")
            for slot, p_idx, faction, bkind, x, y, yaw, profile, bkey in misses:
                ev = evaluate_placement_point(ctx, faction, bkind, x, y, yaw, profile=profile)
                item = _format_build_probe_eval(p_idx, faction, bkind, x, y, yaw, profile, ev)
                swept_b = compute_empires_build_swept_bounds_hu(
                    faction=faction,
                    building_kind=bkind,
                    x_hu=x,
                    y_hu=y,
                    ground_z_hu=float(ev.ground_z_hu),
                    yaw_degrees=yaw,
                    profile=profile,
                )
                item["swept_bounds_hu"] = [round(v, 2) for v in swept_b]
                item["cache_hit"] = False
                if spatial_cache is not None:
                    spatial_cache.put(
                        bkey,
                        probe_kind="empires_build",
                        scene_key=eff_scene_key,
                        swept_bounds_hu=swept_b,
                        payload=item,
                        computed_revision=int(scene_revision),
                    )
                ordered[slot] = item
        result["build_probes"] = [item for item in ordered if item is not None]

    if spatial_cache is not None:
        result["cache_hit"] = bool(hit_flags and all(hit_flags))
        result["cache_stats"] = spatial_cache.stats()

    if include_check_report:
        result["check_report"] = build_scene_check_report(
            vmf_backend=vmf_backend,
            project_state=project_state,
            terrain_result=terrain_result,
        )
    return result


__all__ = [
    "build_playtest_world_from_procedural",
    "build_playtest_world_from_vmf",
    "build_scene_check_report",
    "evaluate_empires_build_probes",
    "probe_tactics_and_vehicle",
    "resolve_probe_unit",
    "simulate_vehicle_or_infantry_path",
]
