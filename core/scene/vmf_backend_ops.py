"""Pure-core VMF backend geometry/zone/gameplay builders (structural extraction).

Behavior-neutral structural extraction from ``core/scene/vmf_backend.py`` keeping
both modules strictly below 1,000 lines with zero Qt, OpenGL, ``srctools``,
``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .bvh_composite import CompositeBVH
from .vmf_prefabs import commander_ground_clearance_hu
from .vmf_routes import VmfOverlayRoute
from .vmf_surface_store import MeshSurfaceQuery

from ..block_zones import (
    CLIP_DEFAULT_HEADROOM_HU,
    CLIP_FLOOR_EMBED_HU,
    CLIP_MATERIAL_ALL,
    CLIP_MIN_XY_SPAN_HU,
    CLIP_MIN_Z_SPAN_HU,
    CLIP_ROOF_EMBED_HU,
    SOURCE_SAFE_COORD_LIMIT_HU,
    VmfBlockVolume,
    clamp_source_span,
    normalize_clip_material,
)
from ..map_zones import (
    DEFAULT_HURT_DAMAGE,
    MapZoneKind,
    map_zone_spec,
    normalize_zone_team,
    parse_map_zone_kind,
    zone_display_tag,
)
from .interfaces import SceneAnchor, SceneAnchors, SceneObject
from .overlay import AddedEntity, VmfOverlayDocument


def compute_analysis_anchors(
    active_objects: Sequence[SceneObject],
    fallback_anchors: SceneAnchors,
) -> SceneAnchors:
    """Derive current tactical anchors (commanders, resource nodes, cap points) from active objects."""
    bases: list[SceneAnchor] = []
    resources: list[SceneAnchor] = []
    caps: list[SceneAnchor] = []
    for obj in active_objects:
        if obj.kind == "commander":
            fac = obj.faction
            if fac is None:
                cl = obj.classname.lower()
                if "imp" in cl or "_be" in cl:
                    fac = "BE"
                elif "nf" in cl:
                    fac = "NF"
            bases.append(
                SceneAnchor(
                    anchor_id=f"commander-{fac or obj.object_id}",
                    kind="base",
                    x=float(obj.origin[0]),
                    y=float(obj.origin[1]),
                    z=float(obj.origin[2]),
                    faction=fac,
                )
            )
        elif obj.kind == "resource":
            resources.append(
                SceneAnchor(
                    anchor_id=obj.label or obj.object_id,
                    kind="resource",
                    x=float(obj.origin[0]),
                    y=float(obj.origin[1]),
                    z=float(obj.origin[2]),
                )
            )
        elif obj.classname.lower() == "emp_cap_point":
            caps.append(
                SceneAnchor(
                    anchor_id=obj.label or obj.object_id,
                    kind="cap_point",
                    x=float(obj.origin[0]),
                    y=float(obj.origin[1]),
                    z=float(obj.origin[2]),
                )
            )
    return SceneAnchors(
        bases=tuple(bases) if bases else fallback_anchors.bases,
        resources=tuple(resources) if resources else fallback_anchors.resources,
        cap_points=tuple(caps) if caps else fallback_anchors.cap_points,
        comm_restrictions=fallback_anchors.comm_restrictions,
    )


def build_resource_node_overlay(
    doc: VmfOverlayDocument,
    surface: MeshSurfaceQuery,
    x: float,
    y: float,
    *,
    z: float | None = None,
    rate_per_second: float = 2.0,
    prop_model: str = "models/props_wasteland/rockcliff01b.mdl",
) -> tuple[VmfOverlayDocument, str, str]:
    """Build an updated overlay adding a linked ``emp_resource_point`` + ``emp_resource_point_prop`` pair."""
    target_z = float(z) if z is not None else 0.0
    if z is None:
        hit = surface.sample_ground(x, y)
        if hit is not None:
            target_z = float(hit.z)
    pt_id = doc.next_added_entity_id()
    targetname, prop_targetname = f"mapire_res_{pt_id}", f"mapire_res_{pt_id}_prop"
    pt_ent = AddedEntity(
        entity_id=pt_id,
        classname="emp_resource_point",
        origin=(float(x), float(y), target_z),
        angles=(0.0, 0.0, 0.0),
        model="",
        kind="resource",
        keyvalues=(
            ("Enabled", "1"),
            ("ResourcesSecond", f"{float(rate_per_second):g}"),
            ("spawnflags", "0"),
            ("targetname", targetname),
        ),
        connections=(
            ("OnDisable", f"{prop_targetname},InputDisable,,0,-1"),
            ("OnEnable", f"{prop_targetname},InputEnable,,0,-1"),
        ),
    )
    doc2 = doc.with_added_entity(pt_ent)
    prop_id = doc2.next_added_entity_id()
    prop_ent = AddedEntity(
        entity_id=prop_id,
        classname="emp_resource_point_prop",
        origin=(float(x), float(y), target_z),
        angles=(0.0, 0.0, 0.0),
        model=prop_model,
        keyvalues=(
            ("Enabled", "1"),
            ("disableshadows", "1"),
            ("fademindist", "-1"),
            ("skin", "0"),
            ("spawnflags", "0"),
            ("targetname", prop_targetname),
        ),
        kind="resource_prop",
    )
    doc3 = doc2.with_added_entity(prop_ent)
    return doc3, pt_id, prop_id


def build_block_volume_box(
    doc: VmfOverlayDocument,
    surface: MeshSurfaceQuery,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    ref_z: float | None = None,
    full_height: bool = False,
    material: str = CLIP_MATERIAL_ALL,
    height_hu: float | None = None,
    label: str | None = None,
    zone_kind: MapZoneKind | str | None = None,
    team: str = "ALL",
    damage: int = DEFAULT_HURT_DAMAGE,
    nav_tags: str = "",
    points_xy: Sequence[tuple[float, float]] = (),
) -> VmfBlockVolume:
    """Build one non-destructive zone volume (clip, Empires rule, or bot nav) snapped cleanly to *surface*."""
    lim = SOURCE_SAFE_COORD_LIMIT_HU
    pts_tuple = (
        tuple(
            (
                max(-lim, min(lim, round(float(p[0])))),
                max(-lim, min(lim, round(float(p[1])))),
            )
            for p in points_xy
        )
        if len(points_xy) >= 3
        else ()
    )
    if pts_tuple:
        xs_p = [p[0] for p in pts_tuple]
        ys_p = [p[1] for p in pts_tuple]
        lo_x, hi_x = min(xs_p), max(xs_p)
        lo_y, hi_y = min(ys_p), max(ys_p)
    else:
        lo_x, hi_x = min(float(x0), float(x1)), max(float(x0), float(x1))
        lo_y, hi_y = min(float(y0), float(y1)), max(float(y0), float(y1))
    if (hi_x - lo_x) < CLIP_MIN_XY_SPAN_HU:
        cx = 0.5 * (lo_x + hi_x)
        lo_x, hi_x = cx - CLIP_MIN_XY_SPAN_HU * 0.5, cx + CLIP_MIN_XY_SPAN_HU * 0.5
    if (hi_y - lo_y) < CLIP_MIN_XY_SPAN_HU:
        cy = 0.5 * (lo_y + hi_y)
        lo_y, hi_y = cy - CLIP_MIN_XY_SPAN_HU * 0.5, cy + CLIP_MIN_XY_SPAN_HU * 0.5
    lo_x, hi_x = clamp_source_span(lo_x, hi_x, limit=lim, min_span=CLIP_MIN_XY_SPAN_HU)
    lo_y, hi_y = clamp_source_span(lo_y, hi_y, limit=lim, min_span=CLIP_MIN_XY_SPAN_HU)

    resolved_kind = parse_map_zone_kind(zone_kind, fallback_material=material) if zone_kind is not None else None
    spec = map_zone_spec(resolved_kind) if resolved_kind is not None else None
    eff_material = spec.brush_material if spec is not None else normalize_clip_material(material)
    norm_team = normalize_zone_team(team)
    tag = zone_display_tag(resolved_kind, norm_team, damage) if resolved_kind is not None else None

    b = surface.bounds
    if full_height:
        min_z = round(float(b.min_z) - CLIP_FLOOR_EMBED_HU)
        max_z = round(max(float(b.max_z) + 256.0, min_z + CLIP_DEFAULT_HEADROOM_HU))
        default_label = f"{tag} (Full)" if tag else "Block Zone (Full)"
    else:
        sampled_zs: list[float] = []
        if ref_z is not None:
            sampled_zs.append(float(ref_z))
        else:
            cx, cy = 0.5 * (lo_x + hi_x), 0.5 * (lo_y + hi_y)
            for sx, sy in (
                (cx, cy),
                (lo_x + (hi_x - lo_x) * 0.25, lo_y + (hi_y - lo_y) * 0.25),
                (lo_x + (hi_x - lo_x) * 0.75, lo_y + (hi_y - lo_y) * 0.25),
                (lo_x + (hi_x - lo_x) * 0.25, lo_y + (hi_y - lo_y) * 0.75),
                (lo_x + (hi_x - lo_x) * 0.75, lo_y + (hi_y - lo_y) * 0.75),
            ):
                hit = surface.sample_ground(sx, sy)
                if hit is not None:
                    sampled_zs.append(float(hit.z))
        if sampled_zs:
            med_z = float(np.median(sampled_zs))
            near_surface = [z for z in sampled_zs if z >= med_z - 96.0]
            base_z = min(near_surface) if near_surface else med_z
        else:
            base_z = float(b.min_z)
        min_z = round(base_z - CLIP_ROOF_EMBED_HU)
        if height_hu is not None and float(height_hu) >= CLIP_MIN_Z_SPAN_HU:
            max_z = round(base_z + float(height_hu))
        elif spec is not None and not spec.is_world_clip:
            max_z = round(base_z + float(spec.default_headroom_hu))
        else:
            max_z = round(max(float(b.max_z) + 256.0, base_z + CLIP_DEFAULT_HEADROOM_HU))
        default_label = tag or "Block Zone (Roof/Surface)"

    min_z, max_z = clamp_source_span(min_z, max_z, limit=lim, min_span=CLIP_MIN_Z_SPAN_HU)

    used = {v.volume_id for v in doc.block_volumes()}
    idx = 1
    while f"block_{idx:03d}" in used:
        idx += 1
    return VmfBlockVolume(
        volume_id=f"block_{idx:03d}",
        bounds_min=(round(lo_x), round(lo_y), float(min_z)),
        bounds_max=(round(hi_x), round(hi_y), float(max_z)),
        material=eff_material,
        label=label or default_label,
        zone_kind=resolved_kind.value if resolved_kind is not None else None,
        team=norm_team,
        damage=int(damage),
        nav_tags=str(nav_tags or ""),
        points_xy=pts_tuple,
    )


def find_block_volume_ids_at(
    doc: VmfOverlayDocument,
    x: float,
    y: float,
    *,
    radius_hu: float = 0.0,
    z: float | None = None,
    max_z: float | None = None,
    quick_hide: Any = None,
) -> list[str]:
    """Return visible block volume IDs intersecting ``(x, y)`` (optionally filtered by ``z``/``max_z``/Quick-Hide)."""
    from .vmf_selection import VmfSelectionRef

    cut_z = float(max_z) if max_z is not None else None
    vols = [
        vol
        for vol in doc.block_volumes()
        if (quick_hide is None or not quick_hide.is_ref_hidden(VmfSelectionRef("block_volume", vol.volume_id)))
        and (cut_z is None or float(vol.bounds_min[2]) <= cut_z)
    ]
    if not vols:
        return []
    margin = max(0.0, float(radius_hu))
    hits = [
        vol.volume_id
        for vol in vols
        if vol.contains_xy(x, y, margin_hu=margin)
        and (z is None or (vol.bounds_min[2] - 64.0) <= float(z) <= (vol.bounds_max[2] + 64.0))
    ]
    if not hits and z is not None:
        hits = [vol.volume_id for vol in vols if vol.contains_xy(x, y, margin_hu=margin)]
    return hits


def rebuild_surface_from_displacements(
    prev_surface: MeshSurfaceQuery,
    *,
    mesh: Any,
    base_bounds: Any,
    display_mesh: Any,
    changed_xy_aabb: tuple[float, float, float, float] | None = None,
    z_changed: bool = True,
) -> MeshSurfaceQuery:
    """Rebuild ``MeshSurfaceQuery`` after displacement sculpt/alpha edits, reusing static BVH."""
    if not z_changed:
        return MeshSurfaceQuery(
            prev_surface.bvh,
            prev_surface.bounds,
            prev_surface.primary_heightfield,
            revision=prev_surface.terrain_revision + 1,
            display_mesh=display_mesh,
        )
    cur_bvh = prev_surface.bvh
    bvh = (
        cur_bvh.with_updated_displacements(mesh, changed_xy_aabb=changed_xy_aabb)
        if isinstance(cur_bvh, CompositeBVH)
        else CompositeBVH.from_mesh(mesh)
    )
    prev_hf = prev_surface.primary_heightfield
    bounds = bvh.bounds if bvh.triangle_count > 0 else base_bounds
    hf = bvh.derive_primary_heightfield(
        bounds,
        grid_width=prev_hf.grid_width,
        grid_height=prev_hf.grid_height,
    )
    return MeshSurfaceQuery(
        bvh,
        bounds,
        hf,
        revision=prev_surface.terrain_revision + 1,
        display_mesh=display_mesh,
    )


def build_move_object_overlay(
    doc: VmfOverlayDocument,
    cur: SceneObject,
    base_by_hammer_id: Mapping[int, SceneObject],
    surface: MeshSurfaceQuery,
    *,
    origin: tuple[float, float, float] | None = None,
    angles: tuple[float, float, float] | None = None,
    ground_snap: bool = False,
    sync_light_pitch: bool = False,
) -> VmfOverlayDocument | None:
    """Build updated overlay document for moving/rotating *cur*, or ``None`` if unavailable."""
    from .vmf_lights import (
        format_source_light_pitch_kv,
        is_directional_light_classname,
        sync_source_light_pitch_kvs,
    )

    target_origin = origin if origin is not None else cur.origin
    target_angles = angles if angles is not None else cur.angles
    do_sync_pitch = bool(sync_light_pitch and angles is not None and is_directional_light_classname(cur.classname))
    if ground_snap and origin is not None:
        hit = surface.sample_ground(target_origin[0], target_origin[1], ref_z=cur.origin[2])
        if hit is not None:
            min_clearance = commander_ground_clearance_hu(cur.classname)
            base_z_off = min_clearance
            max_preserve = 192.0 if min_clearance > 0.0 else 128.0
            if cur.hammer_id is not None:
                base_obj = base_by_hammer_id.get(cur.hammer_id)
                if base_obj is not None:
                    base_hit = surface.sample_ground(
                        base_obj.origin[0], base_obj.origin[1], ref_z=base_obj.origin[2]
                    )
                    if base_hit is not None:
                        delta = base_obj.origin[2] - base_hit.z
                        if -128.0 <= delta <= max_preserve:
                            base_z_off = max(delta, min_clearance) if min_clearance > 0.0 else delta
            target_origin = (target_origin[0], target_origin[1], float(hit.z + base_z_off))

    if cur.hammer_id is not None:
        base_obj = base_by_hammer_id.get(cur.hammer_id)
        if (
            base_obj is not None
            and target_origin == base_obj.origin
            and target_angles == base_obj.angles
        ):
            kept = tuple(
                ov
                for ov in doc.entity_overrides
                if not (ov.hammer_id == cur.hammer_id and ov.op == "move")
            )
            nxt_doc = replace(doc, entity_overrides=kept)
        else:
            nxt_doc = doc.with_entity_move(cur.hammer_id, origin=target_origin, angles=target_angles)
        if do_sync_pitch:
            nxt_doc = nxt_doc.with_entity_set_kv(
                cur.hammer_id, {"pitch": format_source_light_pitch_kv(target_angles)}
            )
        return nxt_doc

    existing = next((e for e in doc.added_entities if e.entity_id == cur.object_id), None)
    if existing is None:
        return None
    new_kvs = (
        sync_source_light_pitch_kvs(cur.classname, target_angles, existing.keyvalues)
        if do_sync_pitch
        else existing.keyvalues
    )
    return doc.with_added_entity(
        replace(existing, origin=target_origin, angles=target_angles, keyvalues=new_kvs)
    )


def build_set_object_kv_overlay(
    doc: VmfOverlayDocument,
    cur: SceneObject,
    values: Mapping[str, str],
) -> VmfOverlayDocument | None:
    """Build updated overlay document for editing keyvalues on *cur*."""
    if cur.hammer_id is not None:
        return doc.with_entity_set_kv(cur.hammer_id, dict(values))
    existing = next((e for e in doc.added_entities if e.entity_id == cur.object_id), None)
    if existing is None:
        return None
    merged = existing.keyvalues_dict()
    new_model = existing.model
    for k, v in values.items():
        if str(k).lower() == "model":
            new_model = str(v)
        else:
            merged[str(k)] = str(v)
    return doc.with_added_entity(
        replace(existing, model=new_model, keyvalues=tuple(sorted(merged.items())))
    )


def build_add_overlay_route(
    doc: VmfOverlayDocument,
    disp_engine: Any,
    points: tuple[tuple[float, float], ...],
    *,
    width_hu: float = 512.0,
    add_decal: bool = True,
    paint_blend_alpha: bool = True,
    overlay_material: str = "",
) -> tuple[VmfOverlayDocument, VmfOverlayRoute]:
    """Create a route polyline (optionally painting blend alpha) and return ``(new_doc, route)``."""
    route = VmfOverlayRoute(
        route_id=doc.next_route_id(),
        points=points,
        width_hu=float(width_hu),
        add_decal=bool(add_decal),
        paint_blend_alpha=bool(paint_blend_alpha),
        overlay_material=str(overlay_material or ""),
    )
    new_doc = doc.with_route(route)
    if paint_blend_alpha and disp_engine.has_displacements:
        changed = disp_engine.apply_stroke_points(
            "alpha_raise",
            route.points,
            radius_hu=max(96.0, float(width_hu) * 0.5),
            strength=80.0,
        )
        if changed:
            new_doc = new_doc.with_displacement_deltas(disp_engine.to_overlay_deltas())
    return new_doc, route


def build_place_faction_commander_overlay(
    doc: VmfOverlayDocument,
    active_commanders: Sequence[SceneObject],
    base_by_hammer_id: Mapping[int, SceneObject],
    surface: MeshSurfaceQuery,
    faction: str,
    x: float,
    y: float,
    *,
    z: float | None = None,
) -> tuple[VmfOverlayDocument, str]:
    """Move existing BE/NF commander or create one with safe Empires ground clearance."""
    fac = faction.strip().upper()
    if fac not in ("BE", "NF"):
        raise ValueError(f"Unsupported faction {faction!r}; expected 'BE' or 'NF'")
    classname = "emp_imp_commander" if fac == "BE" else "emp_nf_commander"
    model = (
        "models/imperial/vehicles/ground/command/imp_command.mdl"
        if fac == "BE"
        else "models/nf/vehicles/ground/command/nf_command.mdl"
    )
    existing = next((o for o in active_commanders if o.classname.lower() == classname), None)
    lift_hu = commander_ground_clearance_hu(classname)
    if z is not None:
        ground_z = float(z)
    else:
        hit = surface.sample_ground(x, y, ref_z=existing.origin[2] if existing is not None else None)
        ground_z = float(hit.z) if hit is not None else 0.0
    target_origin = (float(x), float(y), ground_z + lift_hu)
    if existing is not None and not existing.locked and existing.origin_layer != "procedural_zone":
        moved_doc = build_move_object_overlay(
            doc, existing, base_by_hammer_id, surface, origin=target_origin, ground_snap=False,
        )
        if moved_doc is not None:
            return moved_doc, existing.object_id
    eid = doc.next_added_entity_id()
    ent = AddedEntity(
        entity_id=eid,
        classname=classname,
        origin=target_origin,
        angles=(0.0, 0.0 if fac == "BE" else 180.0, 0.0),
        model=model,
        keyvalues=(("spawnflags", "0"),),
        kind="commander",
    )
    return doc.with_added_entity(ent), eid


__all__ = [
    "build_add_overlay_route",
    "build_block_volume_box",
    "build_move_object_overlay",
    "build_place_faction_commander_overlay",
    "build_resource_node_overlay",
    "build_set_object_kv_overlay",
    "compute_analysis_anchors",
    "find_block_volume_ids_at",
    "rebuild_surface_from_displacements",
]
