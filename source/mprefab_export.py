"""Procedural & VMF-overlay export emitters for ``.mprefab`` bundles (Source layer, < 1,000 lines).

Emits:
- ``prop_static`` entities with 4-tier Empires distance-fade defaults,
- strictly-inscribed 16-HU-grid ``tools/toolsnodraw`` world brushes inside visgroup
  ``mapire_mprefab_vis`` (shared 1:1 with 3D ``Overlays -> VIS Blockers``), and
- mapped Empires 2.39 clip brushes / gameplay brush entities for manifest ``zones``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping, Sequence

from srctools import Side, Solid as SrctoolsSolid, UVAxis, VMF, Vec

from core.block_zones import CLIP_MIN_Z_SPAN_HU, SOURCE_SAFE_COORD_LIMIT_HU, clamp_source_span
from core.map_zones import (
    build_zone_entity_keyvalues,
    decompose_polygon_to_convex_2d,
    map_zone_spec,
)
from core.mprefab import (
    MPREFAB_VIS_BLOCKER_MATERIAL,
    MprefabDefinition,
    MprefabInstance,
    VmfMprefabInstance,
    is_identity_scale,
    quantize_mprefab_scale,
    resolve_mprefab_world_vis_blockers,
    scale_bounds_hu,
    transform_mprefab_zone_to_world,
)
from core.scene.vmf_audit import is_foliage_model_path
from core.scene.vmf_math import fmt_num as _fmt_num, fmt_vec3 as _fmt_vec3
from core.terrain.heightfield import HeightField

from .prop_catalog import resolve_prop_fade_distances
from .vis_optimization import VisBoxSpec
from .vmf.brush import box_solid, convex_prism_solid
from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

VISGROUP_MAPIRE_MPREFABS = "mapire_mprefabs"
VISGROUP_MAPIRE_MPREFAB_VIS = "mapire_mprefab_vis"
VISGROUP_MAPIRE_MPREFAB_ZONES = "mapire_mprefab_zones"


@dataclass(frozen=True)
class MaterializedMprefabsVMF:
    """Procedural VMF outputs emitted for placed ``.mprefab`` instances."""

    prop_entities: tuple[VMFEntity, ...] = ()
    lighting_entities: tuple[VMFEntity, ...] = ()
    vis_blocker_solids: tuple[Solid, ...] = ()
    zone_clip_solids: tuple[Solid, ...] = ()
    zone_entities: tuple[VMFEntity, ...] = ()
    vis_blocker_specs: tuple[VisBoxSpec, ...] = ()

    @property
    def prop_count(self) -> int:
        return len(self.prop_entities)


def _mprefab_open_air_lighting_offset(
    asset_id: str,
    bounds_min_hu: tuple[float, float, float],
    bounds_max_hu: tuple[float, float, float],
    *,
    has_vis_blockers: bool = False,
    scale: float = 1.0,
) -> tuple[float, float, float] | None:
    """Return a clean local open-air ``info_lighting`` offset for large/embedded ``.mprefab`` props."""

    s = float(scale)
    aid = asset_id.strip().lower()
    if "bunker_hangar" in aid:
        return (240.0 * s, 0.0, 160.0 * s)
    if "avalanche_gallery" in aid:
        return (0.0, 144.0 * s, 160.0 * s)
    if "viaduct_bridge" in aid:
        return (0.0, 0.0, 120.0 * s)
    if "road_parapet" in aid:
        return (0.0, -96.0 * s, 96.0 * s)
    if "cliff_overhang" in aid:
        return (0.0, -196.0 * s, 180.0 * s)
    bmin, bmax = scale_bounds_hu(bounds_min_hu, bounds_max_hu, s)
    sx = float(bmax[0]) - float(bmin[0])
    sy = float(bmax[1]) - float(bmin[1])
    sz = float(bmax[2]) - float(bmin[2])
    if max(sx, sy, sz) >= 220.0 or has_vis_blockers or float(bmin[2]) < -16.0:
        return (max(float(bmax[0]) + 48.0, 64.0), 0.0, max(96.0, 0.45 * sz))
    return None


def build_mprefab_info_lighting_entity(
    *,
    ids: DeterministicIdAllocator,
    prop_entity_id: int,
    asset_id: str,
    origin_xyz: tuple[float, float, float],
    yaw_degrees: float,
    bounds_min_hu: tuple[float, float, float],
    bounds_max_hu: tuple[float, float, float],
    has_vis_blockers: bool = False,
    visgroup_id: int | None = None,
    scale: float = 1.0,
) -> tuple[str, VMFEntity] | None:
    """Build a compile-only open-air ``info_lighting`` anchor (0 edicts) for an embedded ``.mprefab``."""

    local_off = _mprefab_open_air_lighting_offset(
        asset_id, bounds_min_hu, bounds_max_hu, has_vis_blockers=has_vis_blockers, scale=scale
    )
    if local_off is None:
        return None
    rad = math.radians(float(yaw_degrees) % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    lx, ly, lz = local_off
    wx = float(origin_xyz[0]) + lx * c - ly * s
    wy = float(origin_xyz[1]) + lx * s + ly * c
    wz = float(origin_xyz[2]) + lz
    light_name = f"tg_mplight_{prop_entity_id}"
    ent = VMFEntity(
        entity_id=ids.allocate(),
        classname="info_lighting",
        properties=(
            ("targetname", light_name),
            ("origin", f"{format_float(wx)} {format_float(wy)} {format_float(wz)}"),
        ),
        visgroup_id=visgroup_id,
    )
    return light_name, ent


def _nodraw_solid_aabb(solid: Solid) -> tuple[float, float, float, float, float, float] | None:
    """Return ``(x0, y0, z0, x1, y1, z1)`` for a non-displacement ``tools/toolsnodraw`` world solid."""

    if not solid.sides:
        return None
    if any(side.displacement is not None for side in solid.sides):
        return None
    if not all(side.material.strip().replace("\\", "/").lower() == "tools/toolsnodraw" for side in solid.sides):
        return None
    xs = [float(pt.x) for side in solid.sides for pt in side.plane]
    ys = [float(pt.y) for side in solid.sides for pt in side.plane]
    zs = [float(pt.z) for side in solid.sides for pt in side.plane]
    if not xs:
        return None
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


def _parse_origin_xyz(props: Sequence[tuple[str, str]]) -> tuple[int, tuple[float, float, float]] | None:
    for idx, (k, v) in enumerate(props):
        if k.lower() == "origin":
            parts = v.split()
            if len(parts) == 3:
                try:
                    return idx, (float(parts[0]), float(parts[1]), float(parts[2]))
                except ValueError:
                    return None
    return None


def sanitize_entities_against_nodraw_vis_solids(
    entities: Sequence[VMFEntity],
    nodraw_solids: Sequence[Solid],
    *,
    shifted_field: HeightField | None = None,
    clearance_hu: float = 8.0,
) -> list[VMFEntity]:
    """Ensure zero ``prop_static`` or ``info_lighting`` origins sit inside ``tools/toolsnodraw`` brushes.

    Prevents Source Engine solid-leaf prop culling and black VRAD lighting samples inside buried
    ``VIS-Optimization`` (``vis_wall_core``) or ``mapire_mprefab_vis`` world brushes.
    """

    aabbs = [box for solid in nodraw_solids if (box := _nodraw_solid_aabb(solid)) is not None]
    if not aabbs:
        return list(entities)
    pad = max(2.0, float(clearance_hu))
    eps = 1.0
    out: list[VMFEntity] = []
    for ent in entities:
        cname = ent.classname.strip().lower()
        if cname not in ("prop_static", "info_lighting"):
            out.append(ent)
            continue
        parsed = _parse_origin_xyz(ent.properties)
        if parsed is None:
            out.append(ent)
            continue
        idx, (ox, oy, oz) = parsed
        nx, ny, nz = ox, oy, oz
        moved = False
        for _ in range(8):
            hit = next(
                (
                    b
                    for b in aabbs
                    if (b[0] - eps <= nx <= b[3] + eps and b[1] - eps <= ny <= b[4] + eps and b[2] - eps <= nz <= b[5] + eps)
                ),
                None,
            )
            if hit is None:
                break
            x0, y0, z0, x1, y1, z1 = hit
            # Prefer shortest escape vector out of the enclosing nodraw brush (+Z favored when shallow).
            candidates = (
                (abs(z1 + pad - nz) * 0.65, nx, ny, z1 + pad),
                (abs(x0 - pad - nx), x0 - pad, ny, nz),
                (abs(x1 + pad - nx), x1 + pad, ny, nz),
                (abs(y0 - pad - ny), nx, y0 - pad, nz),
                (abs(y1 + pad - ny), nx, y1 + pad, nz),
            )
            _, nx, ny, nz = min(candidates, key=lambda c: c[0])
            moved = True
        if cname == "info_lighting" and shifted_field is not None:
            hw = shifted_field.world_width_hu * 0.5
            hh = shifted_field.world_height_hu * 0.5
            if -hw <= nx <= hw and -hh <= ny <= hh:
                gz = float(shifted_field.sample_world(nx, ny))
                if nz < gz + 16.0:
                    nz = gz + 24.0
                    moved = True
                    # Re-verify lifted lighting origin stays clear of nodraw boxes (e.g. gallery vis_mountainwall).
                    for b in aabbs:
                        if b[0] - eps <= nx <= b[3] + eps and b[1] - eps <= ny <= b[4] + eps and b[2] - eps <= nz <= b[5] + eps:
                            nz = b[5] + pad
        if moved:
            new_props = list(ent.properties)
            new_props[idx] = (
                new_props[idx][0],
                f"{format_float(nx)} {format_float(ny)} {format_float(nz)}",
            )
            out.append(replace(ent, properties=tuple(new_props)))
        else:
            out.append(ent)
    return out


@dataclass(frozen=True)
class VmfMprefabExportSummary:
    """Structured counters returned when exporting VMF-overlay ``kind='mprefab'`` entries."""

    instances_added: int = 0
    vis_blockers_added: int = 0
    zones_added: int = 0
    visgroup_names: tuple[str, ...] = ()
    vis_blocker_visgroup_id: int | None = None
    vis_blocker_world_solid_ids: tuple[int, ...] = ()
    zone_clip_visgroup_id: int | None = None
    zone_clip_world_solid_ids: tuple[int, ...] = ()


def resolve_mprefab_fade_distances(
    definition: MprefabDefinition | None,
    *,
    bounds_min_hu: tuple[float, float, float] | None = None,
    bounds_max_hu: tuple[float, float, float] | None = None,
    kind: str = "prefab",
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
    scale: float = 1.0,
) -> tuple[float, float]:
    """Return 4-tier Empires-safe ``(fademindist, fademaxdist)`` for an ``.mprefab`` ``prop_static``."""

    s = float(scale)
    if definition is not None:
        sx, sy, sz = definition.size_hu
        eff_kind = definition.kind
        model_path = definition.model_path
    else:
        bmin = bounds_min_hu or (-48.0, -48.0, 0.0)
        bmax = bounds_max_hu or (48.0, 48.0, 96.0)
        sx, sy, sz = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
        eff_kind = kind
        model_path = ""
    max_dim = max(float(sx), float(sy), float(sz)) * s
    if eff_kind == "prefab" or max_dim >= 220.0:
        return resolve_prop_fade_distances(
            "cliff_rock",
            fog_end_hu=fog_end_hu,
            fog_max_density=fog_max_density,
            model_path=model_path,
        )
    if max_dim >= 140.0:
        return resolve_prop_fade_distances(
            "rock_large",
            fog_end_hu=fog_end_hu,
            fog_max_density=fog_max_density,
            model_path=model_path,
        )
    return resolve_prop_fade_distances(
        "cover_prop",
        fog_end_hu=fog_end_hu,
        fog_max_density=fog_max_density,
        model_path=model_path,
    )


def _clamp_sample_z(field: HeightField, x: float, y: float) -> float:
    cx = min(max(float(x), float(field.min_x_hu)), float(field.max_x_hu))
    cy = min(max(float(y), float(field.min_y_hu)), float(field.max_y_hu))
    return float(field.sample_world(cx, cy))


def plan_mprefab_vis_blockers(
    definitions: Sequence[MprefabDefinition],
    instances: Sequence[MprefabInstance],
    field: HeightField,
    *,
    z_offset_hu: float = 0.0,
    grid_hu: float = 16.0,
) -> tuple[VisBoxSpec, ...]:
    """Compute exact 16-HU inscribed world ``VisBoxSpec`` entries for Preview & Export parity."""

    def_map = {d.asset_id: d for d in definitions}
    specs: list[VisBoxSpec] = []
    for inst in sorted(instances, key=lambda i: i.instance_id):
        if not inst.emit_vis_blockers:
            continue
        defn = def_map.get(inst.asset_id)
        if defn is None or not defn.vis_blockers:
            continue
        gz = _clamp_sample_z(field, inst.x, inst.y) + float(inst.z_offset_hu) + float(z_offset_hu)
        origin = (float(inst.x), float(inst.y), gz)
        for _name, box in resolve_mprefab_world_vis_blockers(
            defn.vis_blockers, origin, inst.yaw_degrees, grid_hu=grid_hu, scale=inst.scale
        ):
            specs.append(
                VisBoxSpec(
                    rectangle=(0, 0, 0, 0),
                    min_x_hu=box.min_hu[0],
                    max_x_hu=box.max_hu[0],
                    min_y_hu=box.min_hu[1],
                    max_y_hu=box.max_hu[1],
                    min_z_hu=box.min_hu[2],
                    max_z_hu=box.max_hu[2],
                    clearance_hu=0.0,
                )
            )
    return tuple(specs)


def materialize_mprefabs_vmf(
    definitions: Sequence[MprefabDefinition],
    instances: Sequence[MprefabInstance],
    field: HeightField,
    *,
    ids: DeterministicIdAllocator,
    prop_visgroup_id: int | None = None,
    vis_blocker_visgroup_id: int | None = None,
    zone_visgroup_id: int | None = None,
    z_offset_hu: float = 0.0,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
    max_prop_budget: int | None = None,
    grid_hu: float = 16.0,
    scaled_model_paths: Mapping[tuple[str, float], str] | None = None,
) -> MaterializedMprefabsVMF:
    """Emit procedural ``prop_static``, ``mapire_mprefab_vis`` nodraw solids & Empires zones."""

    if not instances:
        return MaterializedMprefabsVMF()
    def_map = {d.asset_id: d for d in definitions}
    props: list[VMFEntity] = []
    lighting_ents: list[VMFEntity] = []
    vis_solids: list[Solid] = []
    vis_specs: list[VisBoxSpec] = []
    zone_clips: list[Solid] = []
    zone_ents: list[VMFEntity] = []
    limit = SOURCE_SAFE_COORD_LIMIT_HU

    for inst in sorted(instances, key=lambda i: i.instance_id):
        if max_prop_budget is not None and len(props) >= max_prop_budget:
            break
        defn = def_map.get(inst.asset_id)
        if defn is None:
            continue
        gz = _clamp_sample_z(field, inst.x, inst.y) + float(inst.z_offset_hu) + float(z_offset_hu)
        origin = (float(inst.x), float(inst.y), gz)
        q_scale = quantize_mprefab_scale(inst.scale)
        resolved_model = defn.model_path
        if not is_identity_scale(q_scale) and scaled_model_paths is not None:
            resolved_model = scaled_model_paths.get((defn.asset_id, q_scale), resolved_model)
        fade_min, fade_max = resolve_mprefab_fade_distances(
            defn, fog_end_hu=fog_end_hu, fog_max_density=fog_max_density, scale=q_scale
        )
        prop_id = ids.allocate()
        is_fol = is_foliage_model_path(resolved_model)
        prop_kv: list[tuple[str, str]] = [
            ("model", resolved_model),
            ("origin", f"{format_float(origin[0])} {format_float(origin[1])} {format_float(origin[2])}"),
            ("angles", f"0 {format_float(inst.yaw_degrees % 360.0)} 0"),
            ("skin", str(int(inst.skin))),
            ("solid", "6" if (inst.solid and defn.is_solid) else "0"),
            ("fademindist", format_float(fade_min)),
            ("fademaxdist", format_float(fade_max)),
            ("disableshadows", "0"),
            ("disablevertexlighting", "0"),
            ("disableselfshadowing", "1" if is_fol else "0"),
        ]
        if is_fol:
            prop_kv.append(("ignorenormals", "1"))
        light_pair = build_mprefab_info_lighting_entity(
            ids=ids,
            prop_entity_id=prop_id,
            asset_id=defn.asset_id,
            origin_xyz=origin,
            yaw_degrees=inst.yaw_degrees,
            bounds_min_hu=defn.bounds_min_hu,
            bounds_max_hu=defn.bounds_max_hu,
            has_vis_blockers=bool(defn.vis_blockers),
            visgroup_id=prop_visgroup_id,
            scale=q_scale,
        )
        if light_pair is not None:
            light_name, light_ent = light_pair
            prop_kv.append(("lightingorigin", light_name))
            lighting_ents.append(light_ent)
        props.append(
            VMFEntity(
                entity_id=prop_id,
                classname="prop_static",
                properties=tuple(prop_kv),
                visgroup_id=prop_visgroup_id,
            )
        )

        if inst.emit_vis_blockers and defn.vis_blockers:
            for _vb_name, box in resolve_mprefab_world_vis_blockers(
                defn.vis_blockers, origin, inst.yaw_degrees, grid_hu=grid_hu, scale=q_scale
            ):
                first_id = ids.allocate()
                for _ in range(6):
                    ids.allocate()
                sol = box_solid(
                    next_id=first_id,
                    min_x_hu=box.min_hu[0],
                    max_x_hu=box.max_hu[0],
                    min_y_hu=box.min_hu[1],
                    max_y_hu=box.max_hu[1],
                    min_z_hu=box.min_hu[2],
                    max_z_hu=box.max_hu[2],
                    material=MPREFAB_VIS_BLOCKER_MATERIAL,
                )
                vis_solids.append(replace(sol, visgroup_id=vis_blocker_visgroup_id))
                vis_specs.append(
                    VisBoxSpec(
                        rectangle=(0, 0, 0, 0),
                        min_x_hu=box.min_hu[0],
                        max_x_hu=box.max_hu[0],
                        min_y_hu=box.min_hu[1],
                        max_y_hu=box.max_hu[1],
                        min_z_hu=box.min_hu[2],
                        max_z_hu=box.max_hu[2],
                        clearance_hu=0.0,
                    )
                )

        if inst.emit_zones and defn.zones:
            for z in defn.zones:
                wz = transform_mprefab_zone_to_world(
                    z, origin, inst.yaw_degrees, coord_limit_hu=limit, scale=q_scale
                )
                if wz is None:
                    continue
                spec = map_zone_spec(wz.zone_kind)
                z0, z1 = clamp_source_span(wz.min_z_hu, wz.max_z_hu, limit=limit, min_span=CLIP_MIN_Z_SPAN_HU)
                rings = decompose_polygon_to_convex_2d(wz.ring_ccw_xy)
                z_solids: list[Solid] = []
                for ring in rings:
                    sid = ids.allocate()
                    sids = [ids.allocate() for _ in range(len(ring) + 2)]
                    sol = convex_prism_solid(
                        solid_id=sid,
                        side_ids=sids,
                        ring_ccw_xy=ring,
                        min_z_hu=z0,
                        max_z_hu=z1,
                        material=spec.brush_material,
                    )
                    z_solids.append(replace(sol, visgroup_id=zone_visgroup_id))
                if not z_solids:
                    continue
                if spec.is_world_clip:
                    zone_clips.extend(z_solids)
                else:
                    assert spec.classname is not None
                    raw_kvs = build_zone_entity_keyvalues(wz.zone_kind)
                    kv_pairs = tuple((k, v) for k, v in raw_kvs.items() if v != "")
                    zone_ents.append(
                        VMFEntity(
                            entity_id=ids.allocate(),
                            classname=spec.classname,
                            properties=kv_pairs,
                            visgroup_id=zone_visgroup_id,
                            solids=tuple(z_solids),
                        )
                    )

    return MaterializedMprefabsVMF(
        prop_entities=tuple(props),
        lighting_entities=tuple(lighting_ents),
        vis_blocker_solids=tuple(vis_solids),
        zone_clip_solids=tuple(zone_clips),
        zone_entities=tuple(zone_ents),
        vis_blocker_specs=tuple(vis_specs),
    )


def _ring_to_srctools_solid(
    vmf: VMF,
    ring_ccw: Sequence[tuple[float, float]],
    z0: float,
    z1: float,
    material: str,
    color_rgb: tuple[int, int, int],
) -> SrctoolsSolid:
    rxs = [p[0] for p in ring_ccw]
    rys = [p[1] for p in ring_ccw]
    rmin_x, rmax_x = min(rxs), max(rxs)
    rmin_y, rmax_y = min(rys), max(rys)
    sides: list[Side] = [
        Side(
            vmf,
            (Vec(rmin_x, rmax_y, z1), Vec(rmax_x, rmax_y, z1), Vec(rmax_x, rmin_y, z1)),
            mat=material,
            uaxis=UVAxis(1, 0, 0, 0, 0.25),
            vaxis=UVAxis(0, -1, 0, 0, 0.25),
        ),
        Side(
            vmf,
            (Vec(rmin_x, rmin_y, z0), Vec(rmax_x, rmin_y, z0), Vec(rmax_x, rmax_y, z0)),
            mat=material,
            uaxis=UVAxis(1, 0, 0, 0, 0.25),
            vaxis=UVAxis(0, -1, 0, 0, 0.25),
        ),
    ]
    k = len(ring_ccw)
    for i in range(k):
        ax, ay = ring_ccw[i]
        bx, by = ring_ccw[(i + 1) % k]
        edge = Vec(bx - ax, by - ay, 0.0)
        e = edge.norm() if edge.mag_sq() >= 1e-6 else Vec(1.0, 0.0, 0.0)
        sides.append(
            Side(
                vmf,
                (Vec(bx, by, z0), Vec(ax, ay, z0), Vec(ax, ay, z1)),
                mat=material,
                uaxis=UVAxis(e.x, e.y, 0.0, 0.0, 0.25),
                vaxis=UVAxis(0.0, 0.0, -1.0, 0.0, 0.25),
            )
        )
    sol = SrctoolsSolid(vmf, sides=sides)
    sol.editor_color = Vec(color_rgb[0], color_rgb[1], color_rgb[2])
    return sol


def export_vmf_mprefabs_to_vmf(
    vmf: VMF,
    instances: Sequence[VmfMprefabInstance],
    *,
    grid_hu: float = 16.0,
    scaled_model_paths: Mapping[tuple[str, float], str] | None = None,
) -> VmfMprefabExportSummary:
    """Deterministically append VMF-overlay ``.mprefab`` props, VIS blockers & zones to *vmf*.

    Caller must run inside :func:`source.vmf_scene._locale.c_numeric_locale`.
    """

    ordered = sorted(instances, key=lambda i: i.instance_id)
    if not ordered:
        return VmfMprefabExportSummary()

    from .vmf_scene.srctools_adapter import find_or_create_visgroup

    vg_props = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_MPREFABS, (116, 204, 184))
    vg_vis = None
    vg_zones = None
    visgroups_used: list[str] = [vg_props.name]
    vis_solid_ids: list[int] = []
    zone_clip_solid_ids: list[int] = []
    vis_count = 0
    zones_count = 0
    limit = SOURCE_SAFE_COORD_LIMIT_HU

    for inst in ordered:
        q_scale = quantize_mprefab_scale(inst.scale)
        resolved_model = inst.model_path
        if not is_identity_scale(q_scale) and scaled_model_paths is not None:
            resolved_model = scaled_model_paths.get((inst.asset_id, q_scale), resolved_model)
        fade_min, fade_max = resolve_mprefab_fade_distances(
            None,
            bounds_min_hu=inst.bounds_min_hu,
            bounds_max_hu=inst.bounds_max_hu,
            kind="prefab" if (inst.vis_blockers or inst.zones) else "prop",
            scale=q_scale,
        )
        ent = vmf.create_ent(
            classname="prop_static",
            origin=_fmt_vec3(inst.origin),
            angles=_fmt_vec3(inst.angles),
        )
        ent["model"] = resolved_model
        ent["skin"] = str(int(inst.skin))
        ent["solid"] = "6" if inst.solid else "0"
        ent["fademindist"] = _fmt_num(fade_min)
        ent["fademaxdist"] = _fmt_num(fade_max)
        is_fol = is_foliage_model_path(resolved_model)
        ent["disableshadows"] = "0"
        ent["disablevertexlighting"] = "0"
        ent["disableselfshadowing"] = "1" if is_fol else "0"
        if is_fol:
            ent["ignorenormals"] = "1"
        ent.visgroup_ids.add(vg_props.id)

        yaw = float(inst.angles[1])
        if inst.emit_vis_blockers and inst.vis_blockers:
            for _vb_name, box in resolve_mprefab_world_vis_blockers(
                inst.vis_blockers, inst.origin, yaw, grid_hu=grid_hu, scale=q_scale
            ):
                if vg_vis is None:
                    vg_vis = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_MPREFAB_VIS, (215, 165, 68))
                    visgroups_used.append(vg_vis.name)
                prism = vmf.make_prism(Vec(*box.min_hu), Vec(*box.max_hu), mat=MPREFAB_VIS_BLOCKER_MATERIAL)
                prism.solid.editor_color = Vec(215, 165, 68)
                prism.solid.visgroup_ids.add(vg_vis.id)
                vmf.add_brush(prism.solid)
                vis_solid_ids.append(int(prism.solid.id))
                vis_count += 1

        if inst.emit_zones and inst.zones:
            for z in inst.zones:
                wz = transform_mprefab_zone_to_world(
                    z, inst.origin, yaw, coord_limit_hu=limit, scale=q_scale
                )
                if wz is None:
                    continue
                if vg_zones is None:
                    vg_zones = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_MPREFAB_ZONES, (220, 92, 124))
                    visgroups_used.append(vg_zones.name)
                spec = map_zone_spec(wz.zone_kind)
                z0, z1 = clamp_source_span(wz.min_z_hu, wz.max_z_hu, limit=limit, min_span=CLIP_MIN_Z_SPAN_HU)
                solids_for_zone = [
                    _ring_to_srctools_solid(vmf, ring, z0, z1, spec.brush_material, spec.editor_rgb_255)
                    for ring in decompose_polygon_to_convex_2d(wz.ring_ccw_xy)
                ]
                if not solids_for_zone:
                    continue
                if spec.is_world_clip:
                    for sol in solids_for_zone:
                        sol.visgroup_ids.add(vg_zones.id)
                        vmf.add_brush(sol)
                        zone_clip_solid_ids.append(int(sol.id))
                else:
                    assert spec.classname is not None
                    zent = vmf.create_ent(classname=spec.classname)
                    for k, v in build_zone_entity_keyvalues(wz.zone_kind).items():
                        if v != "":
                            zent[k] = v
                    for sol in solids_for_zone:
                        zent.solids.append(sol)
                    zent.visgroup_ids.add(vg_zones.id)
                zones_count += 1

    return VmfMprefabExportSummary(
        instances_added=len(ordered),
        vis_blockers_added=vis_count,
        zones_added=zones_count,
        visgroup_names=tuple(visgroups_used),
        vis_blocker_visgroup_id=int(vg_vis.id) if vg_vis is not None else None,
        vis_blocker_world_solid_ids=tuple(vis_solid_ids),
        zone_clip_visgroup_id=int(vg_zones.id) if vg_zones is not None else None,
        zone_clip_world_solid_ids=tuple(zone_clip_solid_ids),
    )


__all__ = [
    "MaterializedMprefabsVMF",
    "VISGROUP_MAPIRE_MPREFABS",
    "VISGROUP_MAPIRE_MPREFAB_VIS",
    "VISGROUP_MAPIRE_MPREFAB_ZONES",
    "VmfMprefabExportSummary",
    "build_mprefab_info_lighting_entity",
    "export_vmf_mprefabs_to_vmf",
    "materialize_mprefabs_vmf",
    "plan_mprefab_vis_blockers",
    "resolve_mprefab_fade_distances",
    "sanitize_entities_against_nodraw_vis_solids",
]
