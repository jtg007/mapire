"""Pure-core Empires VMF prefab templates (Capture Points, Starter Buildings, Crates, Decals) (VMF 4b).

Pure Python + NumPy only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Literal, Sequence

import numpy as np

from .interfaces import PlaceableCatalogEntry, SceneObject, SurfaceHit
from ..stock_prop_scaling import (
    is_identity_prop_scale,
    parse_prop_skin_index,
    validate_scalable_stock_prop,
)
from .vmf_balance_audit import (
    VmfMirrorAxis,
    mirror_point_and_yaw,
    swap_empires_faction_classname,
    swap_empires_faction_keyvalues,
    swap_empires_faction_model,
)
from .vmf_io_graph import format_connection_spec
from .vmf_math import fmt_num as _fmt_num, fmt_vec3 as _fmt_vec3

if TYPE_CHECKING:
    from .overlay import AddedEntity, VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

FLAG_MODEL_NEUTRAL = "models/common/props_system/flagpole01_neutral.mdl"
FLAG_MODEL_NF = "models/common/props_system/flagpole01_nf.mdl"
FLAG_MODEL_BE = "models/common/props_system/flagpole01_imp.mdl"

DEFAULT_CAPTURE_TRIGGER_SIZE_HU = (256.0, 256.0, 160.0)
DEFAULT_OVERLAY_HALF_SIZE_HU = (96.0, 96.0)

# Verified Empires 2.39 VPK MDL bounds:
# - imp_command.mdl: bounds_min.z = -0.19 HU (origin at track base; official maps use 0..32 HU)
# - nf_command.mdl:  bounds_min.z = -82.51 HU (central hull origin; D-120 / official maps use 59..152 HU, median ~86)
BE_COMMANDER_HEIGHT_HU: float = 16.0
NF_COMMANDER_HEIGHT_HU: float = 90.0


def commander_ground_clearance_hu(classname: str) -> float:
    """Return safe vertical spawn clearance above ground for Empires Command Vehicles."""
    cl = str(classname or "").strip().lower()
    if cl == "emp_nf_commander":
        return NF_COMMANDER_HEIGHT_HU
    if cl == "emp_imp_commander":
        return BE_COMMANDER_HEIGHT_HU
    return 0.0


def _norm3(x: float, y: float, z: float) -> tuple[float, float, float]:
    mag = math.sqrt(x * x + y * y + z * z)
    if mag < 1e-6:
        return (0.0, 0.0, 1.0)
    return (x / mag, y / mag, z / mag)


def _cross3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@dataclass(frozen=True)
class EmpiresBuildingCatalogSpec:
    """Verified Empires ``emp_building_*`` template metadata (models verified against Empires 2.39 VPK)."""

    classname: str
    label: str
    faction: Literal["BE", "NF"]
    model: str
    footprint_radius_hu: float = 140.0
    extra_keyvalues: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class EmpiresDecalPreset:
    """Curated ``info_overlay`` or ``infodecal`` catalog template projected onto surface ``side_id``s."""

    preset_id: str
    label: str
    classname: Literal["info_overlay", "infodecal"]
    material: str
    half_width_hu: float = 96.0
    half_length_hu: float = 96.0


@dataclass(frozen=True)
class CapturePointTemplate:
    """Coupled ``emp_cap_point`` (trigger brush) + ``emp_cap_model`` (flagpole) prefab."""

    template_id: str
    label: str
    team_owner: Literal["0", "1", "2"] = "0"  # 0=Neutral, 1=NF, 2=BE
    trigger_size_hu: tuple[float, float, float] = DEFAULT_CAPTURE_TRIGGER_SIZE_HU
    time_to_cap: int = 5
    time_to_neutral: int = 5
    players_required_be: int = 1
    players_required_nf: int = 1


CAPTURE_POINT_TEMPLATES: tuple[CapturePointTemplate, ...] = (
    CapturePointTemplate(
        template_id="prefab:cap_point_neutral",
        label="Capture Point · Neutral Flag (Trigger + Flagpole + I/O)",
        team_owner="0",
    ),
    CapturePointTemplate(
        template_id="prefab:cap_point_be",
        label="Capture Point · Brenodi Flag (Trigger + Flagpole + I/O)",
        team_owner="2",
    ),
    CapturePointTemplate(
        template_id="prefab:cap_point_nf",
        label="Capture Point · Northern Faction Flag (Trigger + Flagpole + I/O)",
        team_owner="1",
    ),
)

_CAP_TEMPLATES_BY_ID = {t.template_id: t for t in CAPTURE_POINT_TEMPLATES}

EMPIRES_BUILDING_SPECS: tuple[EmpiresBuildingCatalogSpec, ...] = (
    # Brenodi Empire (BE)
    EmpiresBuildingCatalogSpec("emp_building_imp_barracks", "BE Barracks", "BE", "models/imperial/buildings/barracks/imp_barracks.mdl", 160.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_refinery", "BE Refinery", "BE", "models/imperial/buildings/refinery/imp_refinery.mdl", 144.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_vehiclefactory", "BE Vehicle Factory", "BE", "models/imperial/buildings/vehiclefactory/imp_vehiclefactory.mdl", 240.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_armory", "BE Armory", "BE", "models/imperial/buildings/armory/imp_armory.mdl", 128.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_radar", "BE Radar", "BE", "models/imperial/buildings/radar/imp_radar.mdl", 128.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_repairstation", "BE Repair Station", "BE", "models/imperial/buildings/repairpad/imp_repairpad.mdl", 176.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_airfactory", "BE Air Factory", "BE", "models/imperial/buildings/airfactory/imp_airfactory.mdl", 240.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_mgturret", "BE MG Turret", "BE", "models/imperial/turrets/mg_lvl1/imp_turret_mg_lvl1.mdl", 48.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_mlturret", "BE ML Turret", "BE", "models/imperial/turrets/ml_lvl1/imp_turret_ml_lvl1.mdl", 48.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_eng_radar", "BE Engineer Radar", "BE", "models/imperial/turrets/radar/imp_radar.mdl", 40.0),
    EmpiresBuildingCatalogSpec("emp_building_imp_eng_camera", "BE Engineer Camera", "BE", "models/imperial/turrets/camera/imp_camera.mdl", 32.0),
    # Northern Faction (NF)
    EmpiresBuildingCatalogSpec("emp_building_nf_barracks", "NF Barracks", "NF", "models/nf/buildings/barracks/nf_barracks.mdl", 160.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_refinery", "NF Refinery", "NF", "models/nf/buildings/refinery/nf_refinery.mdl", 144.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_vehiclefactory", "NF Vehicle Factory", "NF", "models/nf/buildings/vehiclefactory/nf_vehiclefactory.mdl", 240.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_armory", "NF Armory", "NF", "models/nf/buildings/armory/nf_armory.mdl", 128.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_radar", "NF Radar", "NF", "models/nf/buildings/radar/nf_radar.mdl", 128.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_repairstation", "NF Repair Station", "NF", "models/nf/buildings/repairpad/nf_repairpad.mdl", 176.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_mgturret", "NF MG Turret", "NF", "models/nf/turrets/mg_lvl1/nf_turret_mg_lvl1.mdl", 48.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_mlturret", "NF ML Turret", "NF", "models/nf/turrets/ml_lvl1/nf_turret_ml_lvl1.mdl", 48.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_eng_radar", "NF Engineer Radar", "NF", "models/nf/turrets/radar/nf_radar.mdl", 40.0),
    EmpiresBuildingCatalogSpec("emp_building_nf_eng_camera", "NF Engineer Camera", "NF", "models/nf/turrets/camera/nf_camera.mdl", 32.0),
)

EMPIRES_DECAL_PRESETS: tuple[EmpiresDecalPreset, ...] = (
    EmpiresDecalPreset(
        preset_id="decal:overlay_road",
        label="Overlay · Road Track Patch (info_overlay)",
        classname="info_overlay",
        material="maps/emp_mvalley/road_overlay",
        half_width_hu=128.0,
        half_length_hu=128.0,
    ),
    EmpiresDecalPreset(
        preset_id="decal:overlay_ground",
        label="Overlay · Ground Detail Patch (info_overlay)",
        classname="info_overlay",
        material="maps/emp_mvalley/ground_overlay",
        half_width_hu=96.0,
        half_length_hu=96.0,
    ),
    EmpiresDecalPreset(
        preset_id="decal:overlay_rock",
        label="Overlay · Rock / Debris Patch (info_overlay)",
        classname="info_overlay",
        material="maps/emp_mvalley/rock_overlay1",
        half_width_hu=96.0,
        half_length_hu=96.0,
    ),
    EmpiresDecalPreset(
        preset_id="decal:infodecal_scorch",
        label="Decal · Explosion Scorch (infodecal)",
        classname="infodecal",
        material="decals/scorch1",
        half_width_hu=64.0,
        half_length_hu=64.0,
    ),
    EmpiresDecalPreset(
        preset_id="decal:infodecal_concrete",
        label="Decal · Concrete Impact (infodecal)",
        classname="infodecal",
        material="decals/concrete/shot1",
        half_width_hu=48.0,
        half_length_hu=48.0,
    ),
)

_DECAL_PRESETS_BY_ID = {d.preset_id: d for d in EMPIRES_DECAL_PRESETS}


def build_empires_prefab_catalog_entries() -> tuple[PlaceableCatalogEntry, ...]:
    """Return all Empires prefab, building, crate, spawn, cubemap, and decal catalog entries (pure core)."""
    entries: list[PlaceableCatalogEntry] = []

    # 1) Coupled Capture Points (emp_cap_point + emp_cap_model + trigger)
    for tpl in CAPTURE_POINT_TEMPLATES:
        mdl = FLAG_MODEL_BE if tpl.team_owner == "2" else (FLAG_MODEL_NF if tpl.team_owner == "1" else FLAG_MODEL_NEUTRAL)
        entries.append(
            PlaceableCatalogEntry(
                entry_id=tpl.template_id,
                label=tpl.label,
                category="Capture Points",
                classname="emp_cap_point",
                kind="cap_point",
                model=mdl,
                z_offset_hu=0.0,
                footprint_radius_hu=128.0,
                default_keyvalues=(("teamOwner", tpl.team_owner),),
            )
        )

    # 2) Empires Starter & Base Buildings (StudioMDL preview ready)
    for spec in EMPIRES_BUILDING_SPECS:
        entries.append(
            PlaceableCatalogEntry(
                entry_id=f"bldg:{spec.classname}",
                label=f"Building · {spec.label} ({spec.classname})",
                category=f"Empires Buildings ({spec.faction})",
                classname=spec.classname,
                kind="building",
                model=spec.model,
                z_offset_hu=0.0,
                footprint_radius_hu=spec.footprint_radius_hu,
                default_keyvalues=(
                    ("startBuilt", "1"),
                    ("recycleGivesRefund", "1"),
                    *spec.extra_keyvalues,
                ),
            )
        )

    # 3) Core Empires Gameplay Entities (Spawns, Commanders, Resource, Health/Ammo Crates, Cubemap)
    entries.extend(
        (
            PlaceableCatalogEntry(
                entry_id="prefab:resource_node",
                label="Empires · Resource Node Pair (emp_resource_point + prop)",
                category="Empires Entities",
                classname="emp_resource_point",
                kind="resource",
                model="models/props_wasteland/rockcliff01b.mdl",
                z_offset_hu=0.0,
                footprint_radius_hu=96.0,
                default_keyvalues=(("ResourcesSecond", "2"), ("Enabled", "1")),
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_info_player_imp",
                label="Empires · Brenodi Spawn (emp_info_player_imp)",
                category="Empires Entities",
                classname="emp_info_player_imp",
                kind="spawn",
                z_offset_hu=8.0,
                footprint_radius_hu=32.0,
                default_keyvalues=(("spawnEnabled", "1"), ("pointNumber", "0")),
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_info_player_nf",
                label="Empires · Northern Faction Spawn (emp_info_player_nf)",
                category="Empires Entities",
                classname="emp_info_player_nf",
                kind="spawn",
                z_offset_hu=8.0,
                footprint_radius_hu=32.0,
                default_keyvalues=(("spawnEnabled", "1"), ("pointNumber", "0")),
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_imp_commander",
                label="Empires · BE Commander Start (emp_imp_commander)",
                category="Empires Entities",
                classname="emp_imp_commander",
                kind="commander",
                model="models/imperial/vehicles/ground/command/imp_command.mdl",
                z_offset_hu=BE_COMMANDER_HEIGHT_HU,
                footprint_radius_hu=160.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_nf_commander",
                label="Empires · NF Commander Start (emp_nf_commander)",
                category="Empires Entities",
                classname="emp_nf_commander",
                kind="commander",
                model="models/nf/vehicles/ground/command/nf_command.mdl",
                z_offset_hu=NF_COMMANDER_HEIGHT_HU,
                footprint_radius_hu=160.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_imp_ammo_crate",
                label="Empires · BE Ammo Crate (emp_imp_ammo_crate)",
                category="Empires Entities",
                classname="emp_imp_ammo_crate",
                kind="crate",
                model="models/imperial/props/imp_crateammo.mdl",
                z_offset_hu=0.0,
                footprint_radius_hu=40.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_imp_health_crate",
                label="Empires · BE Health Crate (emp_imp_health_crate)",
                category="Empires Entities",
                classname="emp_imp_health_crate",
                kind="crate",
                model="models/imperial/props/imp_cratehealth.mdl",
                z_offset_hu=0.0,
                footprint_radius_hu=40.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_nf_ammo_crate",
                label="Empires · NF Ammo Crate (emp_nf_ammo_crate)",
                category="Empires Entities",
                classname="emp_nf_ammo_crate",
                kind="crate",
                model="models/nf/props/nf_crateammo.mdl",
                z_offset_hu=0.0,
                footprint_radius_hu=40.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_nf_health_crate",
                label="Empires · NF Health Crate (emp_nf_health_crate)",
                category="Empires Entities",
                classname="emp_nf_health_crate",
                kind="crate",
                model="models/nf/props/nf_cratehealth.mdl",
                z_offset_hu=0.0,
                footprint_radius_hu=40.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:env_cubemap",
                label="Source · Reflection Cubemap (env_cubemap)",
                category="Empires Entities",
                classname="env_cubemap",
                kind="cubemap",
                z_offset_hu=64.0,
                footprint_radius_hu=32.0,
                default_keyvalues=(("cubemapsize", "0"),),
            ),
        )
    )

    # 4) Projected Decals & info_overlay templates
    for dp in EMPIRES_DECAL_PRESETS:
        kv_mat = ("material", dp.material) if dp.classname == "info_overlay" else ("texture", dp.material)
        entries.append(
            PlaceableCatalogEntry(
                entry_id=dp.preset_id,
                label=dp.label,
                category="Decals & Overlays",
                classname=dp.classname,
                kind="decal",
                model="",
                z_offset_hu=0.0,
                footprint_radius_hu=max(dp.half_width_hu, dp.half_length_hu),
                default_keyvalues=(kv_mat,),
            )
        )

    return tuple(entries)


@dataclass(frozen=True)
class VmfDecalProjection:
    """Projected ``info_overlay`` or ``infodecal`` surface hit & touched brush/displacement ``side_id``s."""

    origin: tuple[float, float, float]
    normal: tuple[float, float, float]
    basis_u: tuple[float, float, float]
    basis_v: tuple[float, float, float]
    side_ids: tuple[int, ...]
    half_width_hu: float
    half_length_hu: float

    def to_overlay_keyvalues(self, material: str) -> tuple[tuple[str, str], ...]:
        hw = max(8.0, float(self.half_width_hu))
        hl = max(8.0, float(self.half_length_hu))
        return (
            ("BasisNormal", _fmt_vec3(self.normal)),
            ("BasisOrigin", _fmt_vec3(self.origin)),
            ("BasisU", _fmt_vec3(self.basis_u)),
            ("BasisV", _fmt_vec3(self.basis_v)),
            ("EndU", "1"),
            ("EndV", "1"),
            ("RenderOrder", "0"),
            ("StartU", "0"),
            ("StartV", "0"),
            ("fademaxdist", "0"),
            ("fademindist", "-1"),
            ("material", str(material)),
            ("sides", " ".join(str(sid) for sid in self.side_ids)),
            ("uv0", _fmt_vec3((-hl, -hw, 0.0))),
            ("uv1", _fmt_vec3((-hl, hw, 0.0))),
            ("uv2", _fmt_vec3((hl, hw, 0.0))),
            ("uv3", _fmt_vec3((hl, -hw, 0.0))),
        )

    def to_infodecal_keyvalues(self, texture: str) -> tuple[tuple[str, str], ...]:
        kvs: list[tuple[str, str]] = [("texture", str(texture))]
        if self.side_ids:
            kvs.append(("_mapire_projected_sides", " ".join(str(sid) for sid in self.side_ids)))
        return tuple(kvs)


def _collect_nearby_side_ids(
    backend: "VmfOverlaySceneBackend",
    origin: tuple[float, float, float],
    radius_hu: float,
    primary_side_id: int | None,
) -> tuple[int, ...]:
    """Collect sorted positive VMF brush/displacement ``side_id``s within *radius_hu* of *origin*."""
    found: set[int] = set()
    if primary_side_id is not None and int(primary_side_id) > 0:
        found.add(int(primary_side_id))
    mesh = backend.surface.triangle_mesh
    if mesh is not None and mesh.triangle_count > 0:
        # Check triangle centroids near origin in 3D so overlays bridging seams project cleanly.
        tris = mesh.vertices[mesh.indices]  # (M, 3, 3)
        centroids = tris.mean(axis=1)  # (M, 3)
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        pad = max(32.0, float(radius_hu) + 64.0)
        z_pad = max(96.0, pad)
        mask = (
            (np.abs(centroids[:, 0] - ox) <= pad)
            & (np.abs(centroids[:, 1] - oy) <= pad)
            & (np.abs(centroids[:, 2] - oz) <= z_pad)
        )
        if np.any(mask):
            sids = mesh.source_ids[mask]
            for sid in np.unique(sids):
                iv = int(sid)
                if iv > 0:
                    found.add(iv)
    return tuple(sorted(found))


def project_decal_onto_surface(
    backend: "VmfOverlaySceneBackend",
    x: float,
    y: float,
    *,
    z: float | None = None,
    yaw_deg: float = 0.0,
    half_width_hu: float = 96.0,
    half_length_hu: float = 96.0,
) -> VmfDecalProjection:
    """Sample the 3D VMF surface at ``(x, y[, z])`` and compute tangent basis + touched ``side_id``s."""
    hit: SurfaceHit | None = backend.surface.sample_ground(float(x), float(y), ref_z=z)
    if hit is not None:
        ox, oy, oz = float(hit.x), float(hit.y), float(hit.z)
        normal = _norm3(float(hit.normal[0]), float(hit.normal[1]), float(hit.normal[2]))
        primary_sid = SurfaceHit.resolve_valid_side_id(hit)
    else:
        ox, oy, oz = float(x), float(y), float(z) if z is not None else 0.0
        normal = (0.0, 0.0, 1.0)
        primary_sid = None

    # Build orthonormal tangent frame on the surface plane aligned with yaw_deg.
    rad = math.radians(float(yaw_deg))
    ref_u = (math.cos(rad), math.sin(rad), 0.0)
    dot_un = ref_u[0] * normal[0] + ref_u[1] * normal[1] + ref_u[2] * normal[2]
    proj_u = (
        ref_u[0] - dot_un * normal[0],
        ref_u[1] - dot_un * normal[1],
        ref_u[2] - dot_un * normal[2],
    )
    if math.sqrt(proj_u[0] ** 2 + proj_u[1] ** 2 + proj_u[2] ** 2) < 1e-4:
        proj_u = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
        d2 = proj_u[0] * normal[0] + proj_u[1] * normal[1] + proj_u[2] * normal[2]
        proj_u = (proj_u[0] - d2 * normal[0], proj_u[1] - d2 * normal[1], proj_u[2] - d2 * normal[2])
    basis_u = _norm3(*proj_u)
    basis_v = _norm3(*_cross3(normal, basis_u))

    side_ids = _collect_nearby_side_ids(
        backend,
        (ox, oy, oz),
        max(half_width_hu, half_length_hu),
        primary_sid,
    )
    return VmfDecalProjection(
        origin=(ox, oy, oz),
        normal=normal,
        basis_u=basis_u,
        basis_v=basis_v,
        side_ids=side_ids,
        half_width_hu=float(half_width_hu),
        half_length_hu=float(half_length_hu),
    )


def _next_capture_point_number(backend: "VmfOverlaySceneBackend", doc: "VmfOverlayDocument") -> int:
    used: set[int] = set()
    for obj in backend.objects.active_objects():
        if obj.classname.strip().lower() == "emp_cap_point":
            for k, v in obj.kv:
                if k.lower() == "pointnumber":
                    try:
                        used.add(int(float(v)))
                    except ValueError:
                        pass
    for ent in doc.added_entities:
        if ent.classname.strip().lower() == "emp_cap_point":
            for k, v in ent.keyvalues:
                if k.lower() == "pointnumber":
                    try:
                        used.add(int(float(v)))
                    except ValueError:
                        pass
    num = 1
    while num in used:
        num += 1
    return num


def _append_capture_point_to_doc(
    backend: "VmfOverlaySceneBackend",
    doc: "VmfOverlayDocument",
    template: CapturePointTemplate,
    x: float,
    y: float,
    *,
    z: float | None = None,
    yaw_deg: float = 0.0,
    team_owner_override: str | None = None,
) -> tuple["VmfOverlayDocument", tuple[str, str]]:
    """Append a coupled ``emp_cap_point`` (trigger brush) + ``emp_cap_model`` (flagpole) pair."""
    from .overlay import AddedEntity

    hit = backend.surface.sample_ground(float(x), float(y), ref_z=z)
    gz = float(hit.z) if hit is not None else (float(z) if z is not None else 0.0)
    pt_num = _next_capture_point_number(backend, doc)
    owner = team_owner_override if team_owner_override is not None else template.team_owner
    sx, sy, sz = template.trigger_size_hu

    cap_id = doc.next_added_entity_id()
    cap_tname = f"mapire_cap_{pt_num:02d}_{cap_id}"
    flag_tname = f"{cap_tname}_flag"
    loc_name = f"Capture Point {pt_num}"

    cap_ent = AddedEntity(
        entity_id=cap_id,
        classname="emp_cap_point",
        origin=(float(x), float(y), gz),
        angles=(0.0, float(yaw_deg), 0.0),
        model="",
        keyvalues=(
            ("_mapire_brush_material", "tools/toolstrigger"),
            ("_mapire_brush_size", _fmt_vec3((sx, sy, sz))),
            ("canImpCap", "1"),
            ("canNFCap", "1"),
            ("linearMap", "0"),
            ("locationName", loc_name),
            ("playersRequiredImp", str(int(template.players_required_be))),
            ("playersRequiredNF", str(int(template.players_required_nf))),
            ("pointNumber", str(int(pt_num))),
            ("reinfToTakeImp", "0"),
            ("reinfToTakeNF", "0"),
            ("resToGiveImp", "0"),
            ("resToGiveNF", "0"),
            ("targetname", cap_tname),
            ("teamOwner", str(owner)),
            ("timeToCap", str(int(template.time_to_cap))),
            ("timeToNeutral", str(int(template.time_to_neutral))),
        ),
        kind="cap_point",
        connections=(
            ("OnImpCap", format_connection_spec(flag_tname, "InputIMPOwnership")),
            ("OnNFCap", format_connection_spec(flag_tname, "InputNFOwnership")),
            ("OnNeutral", format_connection_spec(flag_tname, "InputNeutral")),
        ),
    )
    doc2 = doc.with_added_entity(cap_ent)
    flag_id = doc2.next_added_entity_id()
    flag_ent = AddedEntity(
        entity_id=flag_id,
        classname="emp_cap_model",
        origin=(float(x), float(y), gz),
        angles=(0.0, float(yaw_deg), 0.0),
        model=FLAG_MODEL_NEUTRAL,
        keyvalues=(
            ("VisibleOnMap", "1"),
            ("disableshadows", "0"),
            ("fademaxdist", "0"),
            ("fademindist", "-1"),
            ("model2", FLAG_MODEL_NF),
            ("model3", FLAG_MODEL_BE),
            ("pointNumber", str(int(pt_num))),
            ("targetname", flag_tname),
        ),
        kind="cap_point",
    )
    doc3 = doc2.with_added_entity(flag_ent)
    return doc3, (cap_id, flag_id)


def _append_resource_pair_to_doc(
    backend: "VmfOverlaySceneBackend",
    doc: "VmfOverlayDocument",
    x: float,
    y: float,
    *,
    z: float | None = None,
    yaw_deg: float = 0.0,
) -> tuple["VmfOverlayDocument", tuple[str, str]]:
    from .overlay import AddedEntity

    hit = backend.surface.sample_ground(float(x), float(y), ref_z=z)
    gz = float(hit.z) if hit is not None else (float(z) if z is not None else 0.0)
    pt_id = doc.next_added_entity_id()
    tname = f"mapire_res_{pt_id}"
    prop_tname = f"{tname}_prop"
    pt_ent = AddedEntity(
        entity_id=pt_id,
        classname="emp_resource_point",
        origin=(float(x), float(y), gz),
        angles=(0.0, float(yaw_deg), 0.0),
        model="",
        keyvalues=(
            ("Enabled", "1"),
            ("ResourcesSecond", "2"),
            ("spawnflags", "0"),
            ("targetname", tname),
        ),
        kind="resource",
        connections=(
            ("OnDisable", format_connection_spec(prop_tname, "InputDisable")),
            ("OnEnable", format_connection_spec(prop_tname, "InputEnable")),
        ),
    )
    doc2 = doc.with_added_entity(pt_ent)
    prop_id = doc2.next_added_entity_id()
    prop_ent = AddedEntity(
        entity_id=prop_id,
        classname="emp_resource_point_prop",
        origin=(float(x), float(y), gz),
        angles=(0.0, float(yaw_deg), 0.0),
        model="models/props_wasteland/rockcliff01b.mdl",
        keyvalues=(
            ("Enabled", "1"),
            ("disableshadows", "1"),
            ("fademindist", "-1"),
            ("skin", "0"),
            ("spawnflags", "0"),
            ("targetname", prop_tname),
        ),
        kind="resource_prop",
    )
    doc3 = doc2.with_added_entity(prop_ent)
    return doc3, (pt_id, prop_id)


def _append_decal_to_doc(
    backend: "VmfOverlaySceneBackend",
    doc: "VmfOverlayDocument",
    entry: PlaceableCatalogEntry,
    x: float,
    y: float,
    *,
    z: float | None = None,
    yaw_deg: float = 0.0,
) -> tuple["VmfOverlayDocument", tuple[str, ...]]:
    from .overlay import AddedEntity

    preset = _DECAL_PRESETS_BY_ID.get(entry.entry_id)
    hw = preset.half_width_hu if preset is not None else DEFAULT_OVERLAY_HALF_SIZE_HU[0]
    hl = preset.half_length_hu if preset is not None else DEFAULT_OVERLAY_HALF_SIZE_HU[1]
    kv_dict = dict(entry.default_keyvalues)
    mat = (
        preset.material
        if preset is not None
        else (kv_dict.get("material") or kv_dict.get("texture") or "decals/scorch1")
    )
    proj = project_decal_onto_surface(
        backend,
        x,
        y,
        z=z,
        yaw_deg=yaw_deg,
        half_width_hu=hw,
        half_length_hu=hl,
    )
    eid = doc.next_added_entity_id()
    cname = entry.classname.strip().lower()
    if cname == "info_overlay":
        kvs = proj.to_overlay_keyvalues(mat)
    else:
        kvs = proj.to_infodecal_keyvalues(mat)
    ent = AddedEntity(
        entity_id=eid,
        classname=entry.classname,
        origin=proj.origin,
        angles=(0.0, float(yaw_deg), 0.0),
        model="",
        keyvalues=kvs,
        kind="decal",
    )
    return doc.with_added_entity(ent), (eid,)


def _append_single_catalog_entity_to_doc(
    backend: "VmfOverlaySceneBackend",
    doc: "VmfOverlayDocument",
    entry: PlaceableCatalogEntry,
    x: float,
    y: float,
    *,
    z: float | None = None,
    yaw_deg: float = 0.0,
    swap_faction: bool = False,
    scale: float = 1.0,
) -> tuple["VmfOverlayDocument", tuple[str, ...]]:
    from .overlay import AddedEntity

    cname = swap_empires_faction_classname(entry.classname) if swap_faction else entry.classname
    mdl = swap_empires_faction_model(entry.model) if swap_faction else entry.model
    kvs = (
        swap_empires_faction_keyvalues(cname, entry.default_keyvalues)
        if swap_faction
        else tuple(entry.default_keyvalues)
    )
    eff_scale = 1.0
    if not is_identity_prop_scale(scale) and cname.strip().lower() == "prop_static":
        eff_scale = validate_scalable_stock_prop(
            cname, mdl, scale, skin=parse_prop_skin_index(None, kvs), require_model=True, strict_grid=False
        )
    if cname.strip().lower() == "prop_static" and mdl:
        from .vmf_atmosphere import resolve_vmf_atmosphere
        from .vmf_audit import compute_prop_fade_from_bounds, is_foliage_model_path

        kv_map = dict(kvs)
        kv_low = {k.lower() for k in kv_map}
        if "fademindist" not in kv_low and "fademaxdist" not in kv_low:
            atm = resolve_vmf_atmosphere(backend)
            rmin, rmax = compute_prop_fade_from_bounds(
                None, None, model_path=mdl, fog_end_hu=atm.fog_end_hu, fog_max_density=atm.fog_max_density
            )
            if rmax > 0.0:
                kv_map["fademindist"] = f"{int(round(rmin))}"
                kv_map["fademaxdist"] = f"{int(round(rmax))}"
        if is_foliage_model_path(mdl):
            kv_map.setdefault("disableselfshadowing", "1")
            kv_map.setdefault("ignorenormals", "1")
        kvs = tuple(sorted(kv_map.items()))
    cmd_clearance = commander_ground_clearance_hu(cname)
    eff_z_offset = cmd_clearance if cmd_clearance > 0.0 else float(entry.z_offset_hu) * eff_scale
    if z is not None:
        oz = float(z + eff_z_offset)
    else:
        hit = backend.surface.sample_ground(float(x), float(y))
        oz = float(hit.z + eff_z_offset) if hit is not None else eff_z_offset
    eid = doc.next_added_entity_id()
    ent = AddedEntity(
        entity_id=eid,
        classname=cname,
        origin=(float(x), float(y), oz),
        angles=(0.0, float(yaw_deg), 0.0),
        model=mdl,
        keyvalues=kvs,
        kind=entry.kind,
        scale=eff_scale,
    )
    return doc.with_added_entity(ent), (eid,)


@dataclass(frozen=True)
class VmfPrefabPlacementResult:
    """Result of placing one catalog entry / prefab (with optional mirrored counterpart) in 1 Undo step."""

    primary_object_ids: tuple[str, ...]
    mirrored_object_ids: tuple[str, ...] = ()
    description: str = ""

    @property
    def all_object_ids(self) -> tuple[str, ...]:
        return self.primary_object_ids + self.mirrored_object_ids


def place_catalog_entry_or_prefab(
    backend: "VmfOverlaySceneBackend",
    entry: PlaceableCatalogEntry,
    x: float,
    y: float,
    *,
    z: float | None = None,
    yaw_deg: float = 0.0,
    mirror_axis: VmfMirrorAxis | None = None,
    scale: float = 1.0,
) -> VmfPrefabPlacementResult:
    """Place a catalog entity, coupled Capture Point, resource pair, or projected decal (plus optional mirror) in 1 Undo step."""
    doc = backend.overlay
    cap_tpl = _CAP_TEMPLATES_BY_ID.get(entry.entry_id)

    def _place_once(
        cur_doc: "VmfOverlayDocument",
        px: float,
        py: float,
        pz: float | None,
        pyaw: float,
        *,
        is_mirror: bool,
    ) -> tuple["VmfOverlayDocument", tuple[str, ...]]:
        do_swap = bool(is_mirror and mirror_axis is not None and mirror_axis.swap_faction)
        if cap_tpl is not None:
            owner_ov = cap_tpl.team_owner
            if do_swap:
                owner_ov = "2" if owner_ov == "1" else ("1" if owner_ov == "2" else "0")
            return _append_capture_point_to_doc(
                backend, cur_doc, cap_tpl, px, py, z=pz, yaw_deg=pyaw, team_owner_override=owner_ov
            )
        if entry.entry_id == "prefab:resource_node":
            return _append_resource_pair_to_doc(backend, cur_doc, px, py, z=pz, yaw_deg=pyaw)
        if entry.entry_id in _DECAL_PRESETS_BY_ID or entry.classname.strip().lower() in ("info_overlay", "infodecal"):
            return _append_decal_to_doc(backend, cur_doc, entry, px, py, z=pz, yaw_deg=pyaw)
        return _append_single_catalog_entity_to_doc(
            backend, cur_doc, entry, px, py, z=pz, yaw_deg=pyaw, swap_faction=do_swap, scale=scale
        )

    doc2, primary_ids = _place_once(doc, float(x), float(y), z, float(yaw_deg), is_mirror=False)
    mirrored_ids: tuple[str, ...] = ()

    if mirror_axis is not None and mirror_axis.enabled:
        mx, my, myaw = mirror_point_and_yaw(float(x), float(y), float(yaw_deg), mirror_axis)
        if math.hypot(mx - float(x), my - float(y)) >= 24.0:
            doc2, mirrored_ids = _place_once(doc2, mx, my, None, myaw, is_mirror=True)

    backend.apply_overlay(doc2, record_history=True)
    desc = f"Placed {entry.label}"
    if mirrored_ids:
        desc += f" + mirrored counterpart ({len(primary_ids) + len(mirrored_ids)} entities, 1 Undo)"
    elif len(primary_ids) > 1:
        desc += f" ({len(primary_ids)} linked entities, 1 Undo)"
    return VmfPrefabPlacementResult(
        primary_object_ids=primary_ids,
        mirrored_object_ids=mirrored_ids,
        description=desc,
    )


__all__ = [
    "BE_COMMANDER_HEIGHT_HU",
    "CAPTURE_POINT_TEMPLATES",
    "CapturePointTemplate",
    "DEFAULT_CAPTURE_TRIGGER_SIZE_HU",
    "EMPIRES_BUILDING_SPECS",
    "EMPIRES_DECAL_PRESETS",
    "EmpiresBuildingCatalogSpec",
    "EmpiresDecalPreset",
    "FLAG_MODEL_BE",
    "FLAG_MODEL_NEUTRAL",
    "FLAG_MODEL_NF",
    "NF_COMMANDER_HEIGHT_HU",
    "VmfDecalProjection",
    "VmfPrefabPlacementResult",
    "build_empires_prefab_catalog_entries",
    "commander_ground_clearance_hu",
    "place_catalog_entry_or_prefab",
    "project_decal_onto_surface",
]
