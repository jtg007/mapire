"""VMF ``func_detail`` + verified ``prop_static`` export for ``core.structures`` prefabs.

Consumes ``core.structures.build_structure_geometry`` directly so every brush face,
ramp slope, pier depth, and prop anchor matches the 2D/3D editor preview 1:1
(``Preview = Export``).

Every brush material and prop model below is verified against the official Empires
VPKs (``LightmappedGeneric`` with zero missing textures; ``$staticprop`` models with
sunlit ``info_lighting`` anchors for clean VRAD lighting).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

from core.layout import Faction
from core.structures import (
    StructureGeometry,
    StructurePrefab,
    StructurePrism,
    StructurePropAnchor,
    build_structure_geometry,
)
from core.terrain.heightfield import HeightField

from .base_dressing import (
    BE_SUPPLY_MODELS,
    CONCRETE_BARRIER_MODEL,
    HEDGEHOG_MODEL,
    NF_SUPPLY_MODELS,
    PALLET_MODEL,
)
from .prop_catalog import resolve_prop_fade_distances
from .vmf.document import Point3D, Side, Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float
from .world_hull import SOURCE_MAX_COORD_HU

# Verified LightmappedGeneric materials shipping in official Empires VPKs
# (matte concrete variants without unbaked env_cubemap glare in DX9 HDR).
STRUCTURE_MATERIALS: dict[str, tuple[str, float]] = {
    "road_deck": ("common/road/roadfloor06", 0.25),
    "concrete_wall": ("common/stene/concretewall002", 0.25),
    "concrete_roof": ("common/stene/dirtyconcrete", 0.25),
    "metal_rail": ("common/metal/metalwall01", 0.25),
    "concrete_trim": ("common/ica/icawall04a", 0.25),
}

DEFAULT_STRUCTURE_LIGHTMAP_SCALE: int = 16
NODRAW_MATERIAL: str = "tools/toolsnodraw"


@dataclass(frozen=True)
class StructuresVMFPlan:
    """Evaluated structures ready for deterministic VMF materialization."""

    geometries: tuple[StructureGeometry, ...]
    max_z_hu: float | None
    buried_bottom_masks: tuple[tuple[bool, ...], ...] = ()


@dataclass(frozen=True)
class StructuresVMFResult:
    """Emitted ``func_detail``, ``prop_static``, and ``info_lighting`` entities for structures."""

    entities: tuple[VMFEntity, ...]
    detail_entity_count: int
    solid_count: int
    prop_count: int
    max_z_hu: float | None


def _sub(a: Point3D, b: Point3D) -> tuple[float, float, float]:
    return (a.x - b.x, a.y - b.y, a.z - b.z)


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length <= 1e-12:
        raise ValueError("degenerate brush face normal")
    return (v[0] / length, v[1] / length, v[2] / length)


def _format_axis(vec: tuple[float, float, float], scale: float) -> str:
    return f"[{format_float(vec[0])} {format_float(vec[1])} {format_float(vec[2])} 0] {format_float(scale)}"


def _face_texture_axes(
    plane: tuple[Point3D, Point3D, Point3D],
    scale: float,
    *,
    material_role: str = "",
) -> tuple[str, str]:
    """Compute an orthonormal tangent ``(uaxis, vaxis)`` pair strictly in the face plane."""

    p0, p1, p2 = plane
    e1 = _sub(p1, p0)
    e2 = _sub(p2, p0)
    # Plane points are clockwise when viewed from outside -> e2 x e1 points outward.
    outward = _normalize(_cross(e2, e1))
    # Sloped road_deck ramps keep deck-aligned UVs up to ~56 deg (cos 56° ≈ 0.55) so asphalt never flips 90°.
    top_thresh = 0.55 if material_role == "road_deck" else 0.88
    if abs(outward[2]) < top_thresh:
        # Side wall: keep U horizontal and V running vertically downward so masonry stays upright.
        u_vec = _normalize(_cross((0.0, 0.0, 1.0), outward))
        v_vec = _normalize(_cross(outward, u_vec))
    else:
        # Top / bottom / sloped ramp deck: align U along local length edge (p1 - p0).
        u_vec = _normalize(e1)
        v_vec = _normalize(_cross(u_vec, outward))
    return _format_axis(u_vec, scale), _format_axis(v_vec, scale)


def _clamp_point(pt: tuple[float, float, float]) -> Point3D:
    limit = SOURCE_MAX_COORD_HU - 32.0
    return Point3D(
        max(-limit, min(limit, float(pt[0]))),
        max(-limit, min(limit, float(pt[1]))),
        max(-limit, min(limit, float(pt[2]))),
    )


def _is_prism_bottom_buried(
    prism: StructurePrism,
    field: HeightField,
    *,
    z_offset_hu: float = 0.0,
    tolerance_hu: float = 2.0,
) -> bool:
    """Return True when all 4 bottom corners and bottom center sit at or below local terrain."""

    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    bot = prism.corners[:4]
    cx = sum(float(p[0]) for p in bot) / 4.0
    cy = sum(float(p[1]) for p in bot) / 4.0
    cz = sum(float(p[2]) for p in bot) / 4.0
    probes = (*bot, (cx, cy, cz))
    for px, py, pz in probes:
        gx = max(-half_w, min(half_w, float(px)))
        gy = max(-half_h, min(half_h, float(py)))
        ground_z = float(field.sample_world(gx, gy)) + float(z_offset_hu)
        if float(pz) > ground_z + float(tolerance_hu):
            return False
    return True


def prism_to_solid(
    prism: StructurePrism,
    ids: DeterministicIdAllocator,
    *,
    lightmap_scale: int = DEFAULT_STRUCTURE_LIGHTMAP_SCALE,
    z_offset_hu: float = 0.0,
    bottom_nodraw: bool = False,
) -> Solid:
    """Convert one 8-corner ``StructurePrism`` into an inward-wound 6-sided VMF ``Solid``."""

    z_off = float(z_offset_hu)
    c = tuple(_clamp_point((pt[0], pt[1], float(pt[2]) + z_off)) for pt in prism.corners)
    material, scale = STRUCTURE_MATERIALS.get(prism.material_role, STRUCTURE_MATERIALS["concrete_wall"])
    # Same face order and inward winding as ``source.vmf.brush.box_solid``:
    # 0=top (+Z), 1=bottom (-Z), 2=west (-X), 3=east (+X), 4=north (+Y), 5=south (-Y).
    planes: tuple[tuple[Point3D, Point3D, Point3D], ...] = (
        (c[7], c[6], c[5]),  # top
        (c[0], c[1], c[2]),  # bottom
        (c[7], c[4], c[0]),  # west
        (c[2], c[1], c[5]),  # east
        (c[6], c[7], c[3]),  # north
        (c[1], c[0], c[4]),  # south
    )
    solid_id = ids.allocate()
    sides: list[Side] = []
    for face_idx, plane in enumerate(planes):
        uaxis, vaxis = _face_texture_axes(plane, scale, material_role=prism.material_role)
        face_material = NODRAW_MATERIAL if (bottom_nodraw and face_idx == 1) else material
        sides.append(
            Side(
                vmf_id=ids.allocate(),
                plane=plane,
                material=face_material,
                uaxis=uaxis,
                vaxis=vaxis,
                lightmapscale=lightmap_scale,
            )
        )
    return Solid(vmf_id=solid_id, sides=tuple(sides))


def _resolve_prop_model(anchor: StructurePropAnchor) -> str:
    if anchor.prop_role == "concrete_barrier":
        return CONCRETE_BARRIER_MODEL
    if anchor.prop_role == "hedgehog":
        return HEDGEHOG_MODEL
    if anchor.prop_role == "supply_crate":
        if anchor.faction is Faction.BE:
            return BE_SUPPLY_MODELS[0]
        if anchor.faction is Faction.NF:
            return NF_SUPPLY_MODELS[0]
        return PALLET_MODEL
    return CONCRETE_BARRIER_MODEL


def _shift_structure_geometry(geom: StructureGeometry, z_offset_hu: float) -> StructureGeometry:
    z_off = float(z_offset_hu)
    if z_off == 0.0:
        return geom
    shifted_prisms = tuple(
        replace(
            prism,
            corners=tuple((float(x), float(y), float(z) + z_off) for x, y, z in prism.corners),
        )
        for prism in geom.prisms
    )
    shifted_anchors = tuple(
        replace(anchor, z=float(anchor.z) + z_off) for anchor in geom.prop_anchors
    )
    bmin = (float(geom.bounds_min[0]), float(geom.bounds_min[1]), float(geom.bounds_min[2]) + z_off)
    bmax = (float(geom.bounds_max[0]), float(geom.bounds_max[1]), float(geom.bounds_max[2]) + z_off)
    return replace(
        geom,
        prisms=shifted_prisms,
        prop_anchors=shifted_anchors,
        anchor_z_hu=float(geom.anchor_z_hu) + z_off,
        bounds_min=bmin,
        bounds_max=bmax,
    )


def plan_structures_vmf(
    structures: Sequence[StructurePrefab],
    field: HeightField,
    *,
    water_level_hu: float | None = None,
    z_offset_hu: float = 0.0,
) -> StructuresVMFPlan:
    """Evaluate all ``StructurePrefab`` geometries prior to VMF ID allocation."""

    if not structures:
        return StructuresVMFPlan((), None)
    z_off = float(z_offset_hu)
    geoms = tuple(
        _shift_structure_geometry(
            build_structure_geometry(item, field, water_level_hu=water_level_hu),
            z_off,
        )
        for item in sorted(structures, key=lambda s: s.structure_id)
    )
    buried_masks = tuple(
        tuple(_is_prism_bottom_buried(prism, field, z_offset_hu=z_off) for prism in geom.prisms)
        for geom in geoms
    )
    max_z = max(g.bounds_max[2] for g in geoms)
    return StructuresVMFPlan(geometries=geoms, max_z_hu=float(max_z), buried_bottom_masks=buried_masks)


def materialize_structures_vmf(
    plan: StructuresVMFPlan,
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    prop_visgroup_id: int | None = None,
    max_prop_budget: int | None = None,
    detail_entity_ids: Sequence[int] | None = None,
    z_offset_hu: float = 0.0,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
) -> StructuresVMFResult:
    """Build ``func_detail``, ``prop_static``, and sunlit ``info_lighting`` entities."""

    if not plan.geometries:
        return StructuresVMFResult((), 0, 0, 0, None)
    if detail_entity_ids is not None and len(detail_entity_ids) != len(plan.geometries):
        raise ValueError("detail_entity_ids length must match plan.geometries")

    z_off = float(z_offset_hu)
    entities: list[VMFEntity] = []
    solid_count = 0
    prop_count = 0
    remaining_props = max_prop_budget
    cover_fade_min, cover_fade_max = resolve_prop_fade_distances(
        "cover_prop", fog_end_hu=fog_end_hu, fog_max_density=fog_max_density
    )

    for idx, geom in enumerate(plan.geometries):
        ent_id = int(detail_entity_ids[idx]) if detail_entity_ids is not None else ids.allocate()
        mask = plan.buried_bottom_masks[idx] if idx < len(plan.buried_bottom_masks) else ()
        solids = tuple(
            prism_to_solid(
                prism,
                ids,
                z_offset_hu=z_off,
                bottom_nodraw=(mask[p_i] if p_i < len(mask) else False),
            )
            for p_i, prism in enumerate(geom.prisms)
        )
        solid_count += len(solids)
        entities.append(
            VMFEntity(
                entity_id=ent_id,
                classname="func_detail",
                properties=(),
                visgroup_id=visgroup_id,
                solids=solids,
            )
        )

    for idx, geom in enumerate(plan.geometries):
        for p_idx, anchor in enumerate(geom.prop_anchors):
            if remaining_props is not None and remaining_props <= 0:
                break
            light_name = f"tg_struct_lt_{idx + 1:02d}_{p_idx + 1:02d}"
            anchor_z = float(anchor.z) + z_off
            light_z = anchor_z + 96.0
            entities.append(
                VMFEntity(
                    entity_id=ids.allocate(),
                    classname="info_lighting",
                    properties=(
                        ("targetname", light_name),
                        ("origin", f"{format_float(anchor.x)} {format_float(anchor.y)} {format_float(light_z)}"),
                    ),
                    visgroup_id=prop_visgroup_id if prop_visgroup_id is not None else visgroup_id,
                )
            )
            entities.append(
                VMFEntity(
                    entity_id=ids.allocate(),
                    classname="prop_static",
                    properties=(
                        ("model", _resolve_prop_model(anchor)),
                        ("origin", f"{format_float(anchor.x)} {format_float(anchor.y)} {format_float(anchor_z)}"),
                        ("angles", f"0 {format_float(anchor.yaw_degrees % 360.0)} 0"),
                        ("skin", "0"),
                        ("solid", "6"),
                        ("disablevertexlighting", "0"),
                        ("lightingorigin", light_name),
                        ("fademindist", format_float(cover_fade_min)),
                        ("fademaxdist", format_float(cover_fade_max)),
                    ),
                    visgroup_id=prop_visgroup_id if prop_visgroup_id is not None else visgroup_id,
                )
            )
            prop_count += 1
            if remaining_props is not None:
                remaining_props -= 1

    out_max_z = None if plan.max_z_hu is None else float(plan.max_z_hu) + z_off
    return StructuresVMFResult(
        entities=tuple(entities),
        detail_entity_count=len(plan.geometries),
        solid_count=solid_count,
        prop_count=prop_count,
        max_z_hu=out_max_z,
    )


def build_structures_vmf(
    structures: Sequence[StructurePrefab],
    field: HeightField,
    *,
    ids: DeterministicIdAllocator,
    water_level_hu: float | None = None,
    visgroup_id: int | None = None,
    prop_visgroup_id: int | None = None,
    max_prop_budget: int | None = None,
    z_offset_hu: float = 0.0,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
) -> StructuresVMFResult:
    """Plan and materialize all structure prefabs into VMF ``func_detail`` + prop entities."""

    plan = plan_structures_vmf(structures, field, water_level_hu=water_level_hu, z_offset_hu=z_offset_hu)
    return materialize_structures_vmf(
        plan,
        ids=ids,
        visgroup_id=visgroup_id,
        prop_visgroup_id=prop_visgroup_id,
        max_prop_budget=max_prop_budget,
        fog_end_hu=fog_end_hu,
        fog_max_density=fog_max_density,
    )


__all__ = [
    "DEFAULT_STRUCTURE_LIGHTMAP_SCALE",
    "STRUCTURE_MATERIALS",
    "StructuresVMFPlan",
    "StructuresVMFResult",
    "build_structures_vmf",
    "materialize_structures_vmf",
    "plan_structures_vmf",
    "prism_to_solid",
]
