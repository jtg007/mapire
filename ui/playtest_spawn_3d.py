"""3D Playtest world builder and spawn point resolver extracted from ``ui/viewport_3d.py``.

Pure structural extraction keeping ``TerrainViewport3D`` well under its falling
line-count ratchet with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.block_zones import procedural_playtest_clip_boxes
from core.playtest_sim import (
    PlaytestMode,
    PlaytestWorld,
    find_playtest_spawn_point,
    get_vehicle_spec,
)
from core.scene.vmf_collision_ghost import (
    CollisionGhostEvaluation,
    evaluate_playtest_spawn_hull,
    playtest_yaw_to_source_yaw,
)


def build_playtest_world_3d(viewport: Any) -> PlaytestWorld | None:
    """Build a :class:`PlaytestWorld` for either the active VMF overlay or procedural 3D scene."""
    be = viewport.canvas._scene_backend
    if be is not None and not be.capabilities.supports_procedural_generation:
        b = be.surface.bounds
        hf = be.surface.primary_heightfield
        fallback_z = float(np.median(hf.values)) if hf.values.size > 0 else float(b.center_z)

        def _vmf_sample(x: float, y: float, ref_z: float | None = None) -> float:
            hit = be.surface.sample_ground(x, y, ref_z=ref_z)
            return float(hit.z) if hit is not None else fallback_z

        water_z = getattr(be.surface, "water_level_hu", None)
        vmf_clips = tuple(
            (
                float(v.bounds_min[0]),
                float(v.bounds_min[1]),
                float(v.bounds_min[2]),
                float(v.bounds_max[0]),
                float(v.bounds_max[1]),
                float(v.bounds_max[2]),
            )
            for v in be.inspection_volumes()
            if v.category in ("clip", "playerclip")
        )
        return PlaytestWorld(
            sample_z=_vmf_sample,
            bounds_xy=(float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y)),
            water_level_hu=float(water_z) if water_z is not None else None,
            border_margin_hu=128.0,
            clip_boxes=vmf_clips,
        )
    if viewport._terrain is None:
        return None
    obstacles: list[tuple[float, float, float]] = []
    for p in viewport.canvas._props:
        mp = (p.model_path or "").lower()
        if mp:
            if any(tok in mp for tok in ("grass", "bush", "fern", "shrub", "weed", "flower", "reed")):
                continue
            if any(tok in mp for tok in ("tree", "pine", "oak", "palm", "spruce")):
                obstacles.append((float(p.x), float(p.y), 28.0))
                continue
            if any(tok in mp for tok in ("rock", "boulder", "cliff", "stone")):
                r = viewport._PROP_RADIUS.get(p.kind_id, 96.0)
                obstacles.append((float(p.x), float(p.y), max(36.0, float(r) * 0.52)))
                continue
            if any(tok in mp for tok in ("barrel", "crate", "barrier", "sandbag", "hedgehog", "wall", "bunker")):
                obstacles.append((float(p.x), float(p.y), 32.0))
                continue
        r = viewport._PROP_RADIUS.get(p.kind_id, 0.0)
        if p.kind_id == "tree":
            obstacles.append((float(p.x), float(p.y), 30.0))
        elif p.kind_id == "tree_small":
            obstacles.append((float(p.x), float(p.y), 20.0))
        elif p.kind_id == "rock_large" and r > 0.0:
            obstacles.append((float(p.x), float(p.y), float(r) * 0.62))
        elif p.kind_id == "rock_medium" and r > 0.0:
            obstacles.append((float(p.x), float(p.y), float(r) * 0.55))
        elif p.kind_id == "cliff_rock" and r > 0.0:
            obstacles.append((float(p.x), float(p.y), float(r) * 0.48))
    # Include solid starter buildings (barracks, factories, refineries) excluding Command Vehicle spawn pads
    for model_path, instances in viewport.canvas._gameplay_instances_by_model.items():
        low = model_path.lower()
        if any(tok in low for tok in ("command", "/cv", "cv_", "flag", "capture", "spawn")):
            continue
        for inst in instances:
            br = max(48.0, min(220.0, float(inst.footprint_radius_hu) * 0.55))
            obstacles.append((float(inst.x), float(inst.y), br))

    proc_clips = (
        procedural_playtest_clip_boxes(
            viewport._terrain.heightfield,
            viewport._state.terrain_settings.walkability_brush_strokes,
            viewport._state.map_zones,
            water_level_hu=viewport._terrain.water_level_hu,
        )
        if viewport._state is not None and (viewport._state.terrain_settings.walkability_brush_strokes or viewport._state.map_zones)
        else ()
    )
    return PlaytestWorld.from_heightfield(
        viewport._terrain.heightfield,
        water_level_hu=viewport._terrain.water_level_hu,
        obstacles=obstacles,
        structures=viewport._state.structures if viewport._state is not None else (),
        clip_boxes=proc_clips,
    )


def default_playtest_spawn_3d(
    viewport: Any,
    world: PlaytestWorld,
    mode: PlaytestMode,
    vehicle_id: str,
) -> tuple[float, float, float]:
    """Compute a flat, unobstructed base-adjacent spawn facing the enemy base / map center."""

    want_faction = get_vehicle_spec(vehicle_id).faction if mode is PlaytestMode.TANK else "BE"
    be_xy: tuple[float, float] | None = None
    nf_xy: tuple[float, float] | None = None

    be_backend = viewport.canvas._scene_backend
    if be_backend is not None and not be_backend.capabilities.supports_procedural_generation:
        for anchor in be_backend.analysis_anchors().bases:
            if anchor.faction == "BE" and be_xy is None:
                be_xy = (float(anchor.x), float(anchor.y))
            elif anchor.faction == "NF" and nf_xy is None:
                nf_xy = (float(anchor.x), float(anchor.y))
    elif viewport._state is not None:
        if viewport._state.be_base is not None:
            be_xy = (float(viewport._state.be_base.x), float(viewport._state.be_base.y))
        if viewport._state.nf_base is not None:
            nf_xy = (float(viewport._state.nf_base.x), float(viewport._state.nf_base.y))

    if want_faction == "NF":
        anchor_xy = nf_xy if nf_xy is not None else be_xy
        look_xy = be_xy if (nf_xy is not None and be_xy is not None) else (0.0, 0.0)
    else:
        anchor_xy = be_xy if be_xy is not None else nf_xy
        look_xy = nf_xy if (be_xy is not None and nf_xy is not None) else (0.0, 0.0)

    return find_playtest_spawn_point(
        world,
        mode,
        anchor_xy=anchor_xy,
        look_target_xy=look_xy,
        vehicle_id=vehicle_id,
    )


def spawn_playtest_here_3d(
    viewport: Any,
    mode: PlaytestMode,
    *,
    world_xyz: tuple[float, float, float] | None = None,
    vehicle_id: str | None = None,
    use_cursor: bool = False,
    validate_hull: bool = True,
) -> tuple[bool, str, CollisionGhostEvaluation | None]:
    """Validate physical hull and enter Walk or Tank playtest (any of 14 vehicles) at a target point.

    When ``mode`` is ``PlaytestMode.EDITOR``, exits playtest immediately.
    When ``world_xyz`` is omitted and ``use_cursor=True``, uses the last hovered 3D surface hit
    if present; otherwise falls back cleanly to default base-adjacent spawning.
    """
    if mode is PlaytestMode.EDITOR:
        viewport.set_playtest_mode(PlaytestMode.EDITOR)
        return (True, "Returned to 3D Editor.", None)

    chosen_vehicle = str(vehicle_id) if vehicle_id else str(viewport._playtest.vehicle_id)
    target = world_xyz
    if target is None and use_cursor:
        bridge = getattr(viewport.canvas, "_selection_3d", None)
        last_xyz = getattr(bridge, "last_hover_world_xyz", None) if bridge is not None else None
        if last_xyz is not None:
            target = (float(last_xyz[0]), float(last_xyz[1]), float(last_xyz[2]))

    if target is not None and validate_hull:
        be = viewport.canvas._scene_backend
        is_vmf = be is not None and not be.capabilities.supports_procedural_generation
        # Convert Playtest/OrbitFlyCamera compass yaw (0=+Y CW) to Source/ghost yaw (0=+X CCW)
        # so elongated vehicle hulls align 1:1 with the spawned vehicle's actual nose direction.
        source_yaw = playtest_yaw_to_source_yaw(float(viewport.canvas.camera.yaw_deg))
        if is_vmf:
            ev = evaluate_playtest_spawn_hull(
                be,
                target,
                mode="tank" if mode is PlaytestMode.TANK else "walk",
                vehicle_id=chosen_vehicle,
                yaw_degrees=source_yaw,
            )
        else:
            world = build_playtest_world_3d(viewport)
            field = viewport._terrain.heightfield if viewport._terrain is not None else None
            ev = evaluate_playtest_spawn_hull(
                field,
                target,
                mode="tank" if mode is PlaytestMode.TANK else "walk",
                vehicle_id=chosen_vehicle,
                yaw_degrees=source_yaw,
                clip_boxes=world.clip_boxes if world is not None else (),
                water_level_hu=world.water_level_hu if world is not None else None,
            )
        if not ev.ok:
            ghost = getattr(viewport.canvas, "_collision_ghost_3d", None)
            if ghost is not None:
                ghost.set_evaluation(ev)
                if hasattr(viewport.canvas, "_mark_dirty_and_update"):
                    viewport.canvas._mark_dirty_and_update()
                else:
                    viewport.canvas.update()
            return (False, ev.reason, ev)
    else:
        ev = None

    if mode is PlaytestMode.TANK:
        viewport._playtest.vehicle_id = chosen_vehicle
        viewport.playtest_bar.set_vehicle_id(chosen_vehicle)

    spawn_xy = (float(target[0]), float(target[1])) if target is not None else None
    viewport.set_playtest_mode(mode, spawn_xy=spawn_xy)
    if target is not None:
        spec_lbl = get_vehicle_spec(chosen_vehicle).label if mode is PlaytestMode.TANK else "Infantry"
        msg = (
            f"Playtest spawned {spec_lbl} at ({target[0]:.0f}, {target[1]:.0f}, {target[2]:.0f}) — Esc exits."
        )
    else:
        msg = "Playtest active — Esc exits."
    return (True, msg, ev)


__all__ = [
    "build_playtest_world_3d",
    "default_playtest_spawn_3d",
    "spawn_playtest_here_3d",
]
