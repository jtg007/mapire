"""Non-destructive VMF export for Mapire Structures (``func_detail``) & ``func_instance`` (VMF 6b).

Consumes :func:`core.scene.vmf_structures.build_vmf_structure_geometry` directly so every
exported ``func_detail`` brush face, ramp slope, pier, wall, and bunker matches the 2D/3D
viewport preview 1:1 (``Preview = Export``). Also emits standard Hammer ``func_instance``
entities with ``file``, ``angles``, ``fixup_style``, ``targetname``, and ``replace01..``
parameter fixups, and provides a read-only off-main-thread sub-VMF bounds/parameter inspector.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Sequence

from srctools import Keyvalues, Side, Solid, UVAxis, VMF, Vec

from core.scene.vmf_structures import (
    VmfBrushStructure,
    VmfPrefabInstance,
    build_vmf_structure_geometry,
)
from core.source_paths import normalize_material_name
from core.structures import StructurePrism

from ..prop_catalog import resolve_prop_fade_distances
from ..structures_vmf import (
    DEFAULT_STRUCTURE_LIGHTMAP_SCALE,
    STRUCTURE_MATERIALS,
    _resolve_prop_model,
)
from ..world_hull import SOURCE_MAX_COORD_HU
from ._locale import c_numeric_locale
from .srctools_adapter import find_or_create_visgroup

VISGROUP_MAPIRE_STRUCTURES = "mapire_structures"
VISGROUP_MAPIRE_INSTANCES = "mapire_instances"

_DOLLAR_PARAM_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class VmfStructureExportSummary:
    """Structured counters returned when exporting VMF ``func_detail`` structures."""

    structures_added: int = 0
    solids_added: int = 0
    accent_props_added: int = 0
    visgroup_name: str | None = None


@dataclass(frozen=True)
class VmfInstanceExportSummary:
    """Structured counters returned when exporting VMF ``func_instance`` references."""

    instances_added: int = 0
    visgroup_name: str | None = None


@dataclass(frozen=True)
class InstanceVmfInspection:
    """Read-only metadata discovered from an external ``func_instance`` sub-VMF file."""

    file_path: Path
    bounds_half_extents: tuple[float, float, float]
    solid_count: int
    entity_count: int
    fixup_params: tuple[str, ...] = ()


def _fmt_num(val: float) -> str:
    if abs(val) < 1e-6:
        return "0"
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def _fmt_vec3(v: tuple[float, float, float]) -> str:
    return f"{_fmt_num(v[0])} {_fmt_num(v[1])} {_fmt_num(v[2])}"


def _clamp_vec(pt: tuple[float, float, float]) -> Vec:
    limit = float(SOURCE_MAX_COORD_HU) - 32.0
    return Vec(
        max(-limit, min(limit, float(pt[0]))),
        max(-limit, min(limit, float(pt[1]))),
        max(-limit, min(limit, float(pt[2]))),
    )


def _compute_uv_axes(
    p0: Vec,
    p1: Vec,
    p2: Vec,
    scale: float,
    *,
    material_role: str = "",
) -> tuple[UVAxis, UVAxis]:
    """Compute orthonormal in-plane ``UVAxis`` pair aligned with wall/deck orientation."""
    e1 = p1 - p0
    e2 = p2 - p0
    # Clockwise plane points viewed from outside -> e2 x e1 points outward.
    outward = e2.cross(e1)
    if outward.mag_sq() <= 1e-12:
        return UVAxis(1, 0, 0, 0, scale), UVAxis(0, -1, 0, 0, scale)
    outward = outward.norm()
    top_thresh = 0.55 if material_role == "road_deck" else 0.88
    if abs(float(outward.z)) < top_thresh:
        u_raw = Vec(0.0, 0.0, 1.0).cross(outward)
        u_vec = u_raw.norm() if u_raw.mag_sq() > 1e-12 else Vec(1.0, 0.0, 0.0)
        v_vec = outward.cross(u_vec).norm()
    else:
        u_vec = e1.norm() if e1.mag_sq() > 1e-12 else Vec(1.0, 0.0, 0.0)
        v_vec = u_vec.cross(outward).norm()
    return (
        UVAxis(float(u_vec.x), float(u_vec.y), float(u_vec.z), 0.0, float(scale)),
        UVAxis(float(v_vec.x), float(v_vec.y), float(v_vec.z), 0.0, float(scale)),
    )


def _prism_to_srctools_solid(
    vmf: VMF,
    prism: StructurePrism,
    *,
    material_override: str = "",
    lightmap_scale: int = DEFAULT_STRUCTURE_LIGHTMAP_SCALE,
) -> Solid:
    """Convert one 8-corner ``StructurePrism`` into a valid inward-wound 6-sided ``srctools.Solid``."""
    c = tuple(_clamp_vec(pt) for pt in prism.corners)
    default_mat, scale = STRUCTURE_MATERIALS.get(prism.material_role, STRUCTURE_MATERIALS["concrete_wall"])
    mat = normalize_material_name(material_override) if material_override else default_mat
    planes: tuple[tuple[Vec, Vec, Vec], ...] = (
        (c[7], c[6], c[5]),  # top (+Z)
        (c[0], c[1], c[2]),  # bottom (-Z)
        (c[7], c[4], c[0]),  # west (-X)
        (c[2], c[1], c[5]),  # east (+X)
        (c[6], c[7], c[3]),  # north (+Y)
        (c[1], c[0], c[4]),  # south (-Y)
    )
    sides: list[Side] = []
    for p0, p1, p2 in planes:
        uaxis, vaxis = _compute_uv_axes(p0, p1, p2, scale, material_role=prism.material_role)
        sides.append(
            Side(
                vmf,
                (p0, p1, p2),
                mat=mat,
                uaxis=uaxis,
                vaxis=vaxis,
                lightmap=int(lightmap_scale),
            )
        )
    sol = Solid(vmf, sides=sides)
    sol.editor_color = Vec(232, 184, 92)
    return sol


def export_vmf_structures_to_vmf(
    vmf: VMF,
    structures: Sequence[VmfBrushStructure],
) -> VmfStructureExportSummary:
    """Deterministically append ``func_detail`` brush structures + accent props to *vmf*."""
    ordered = sorted(structures, key=lambda s: s.structure_id)
    if not ordered:
        return VmfStructureExportSummary()

    vg = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_STRUCTURES, (232, 184, 92))
    fade_min, fade_max = resolve_prop_fade_distances("cover_prop")
    solids_added = 0
    props_added = 0

    for idx, item in enumerate(ordered):
        geom = build_vmf_structure_geometry(item)
        detail_ent = vmf.create_ent(classname="func_detail")
        for prism in geom.prisms:
            sol = _prism_to_srctools_solid(
                vmf,
                prism,
                material_override=item.material_override,
            )
            detail_ent.solids.append(sol)
            solids_added += 1
        detail_ent.visgroup_ids.add(vg.id)

        if item.include_accent_props:
            for p_idx, anchor in enumerate(geom.prop_anchors):
                lt_name = f"mapire_vstruct_lt_{idx + 1:03d}_{p_idx + 1:02d}"
                lt_ent = vmf.create_ent(
                    classname="info_lighting",
                    origin=_fmt_vec3((anchor.x, anchor.y, float(anchor.z) + 96.0)),
                )
                lt_ent["targetname"] = lt_name
                lt_ent.visgroup_ids.add(vg.id)

                prop_ent = vmf.create_ent(
                    classname="prop_static",
                    origin=_fmt_vec3((anchor.x, anchor.y, float(anchor.z))),
                    angles=_fmt_vec3((0.0, float(anchor.yaw_degrees) % 360.0, 0.0)),
                )
                prop_ent["model"] = _resolve_prop_model(anchor)
                prop_ent["skin"] = "0"
                prop_ent["solid"] = "6"
                prop_ent["disablevertexlighting"] = "0"
                prop_ent["lightingorigin"] = lt_name
                prop_ent["fademindist"] = _fmt_num(fade_min)
                prop_ent["fademaxdist"] = _fmt_num(fade_max)
                prop_ent.visgroup_ids.add(vg.id)
                props_added += 1

    return VmfStructureExportSummary(
        structures_added=len(ordered),
        solids_added=solids_added,
        accent_props_added=props_added,
        visgroup_name=vg.name,
    )


def export_vmf_instances_to_vmf(
    vmf: VMF,
    instances: Sequence[VmfPrefabInstance],
) -> VmfInstanceExportSummary:
    """Deterministically append ``func_instance`` entities with ``replace01..`` fixups to *vmf*."""
    ordered = sorted(instances, key=lambda i: i.instance_id)
    if not ordered:
        return VmfInstanceExportSummary()

    vg = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_INSTANCES, (136, 178, 255))
    for inst in ordered:
        ent = vmf.create_ent(
            classname="func_instance",
            origin=_fmt_vec3(inst.origin),
            angles=_fmt_vec3(inst.angles),
        )
        ent["file"] = inst.file
        ent["fixup_style"] = str(int(inst.fixup_style))
        if inst.targetname:
            ent["targetname"] = inst.targetname
        for param, val in inst.replace_params:
            ent.fixup[param] = val
        ent.visgroup_ids.add(vg.id)

    return VmfInstanceExportSummary(
        instances_added=len(ordered),
        visgroup_name=vg.name,
    )


def inspect_instance_vmf_file(instance_vmf_path: str | Path) -> InstanceVmfInspection:
    """Inspect a sub-VMF off the Qt main thread for half-extents and ``$param`` fixup tokens."""
    p = Path(instance_vmf_path)
    text = p.read_text(encoding="utf-8", errors="replace")
    with c_numeric_locale():
        vmf = VMF.parse(Keyvalues.parse(text, str(p)))

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    solid_count = 0

    def _collect_solid(solid: Solid) -> None:
        nonlocal solid_count
        solid_count += 1
        for side in solid.sides:
            for pt in side.planes:
                if math.isfinite(float(pt.x)) and math.isfinite(float(pt.y)) and math.isfinite(float(pt.z)):
                    xs.append(float(pt.x))
                    ys.append(float(pt.y))
                    zs.append(float(pt.z))

    for solid in vmf.brushes:
        _collect_solid(solid)

    params: set[str] = set()
    for ent in vmf.entities:
        for solid in ent.solids:
            _collect_solid(solid)
        raw_origin = str(ent.get("origin", "")).strip().split()
        if len(raw_origin) >= 3:
            try:
                ox, oy, oz = float(raw_origin[0]), float(raw_origin[1]), float(raw_origin[2])
                if math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz):
                    xs.append(ox)
                    ys.append(oy)
                    zs.append(oz)
            except ValueError:
                pass
        for key in ent:
            val = str(ent[key])
            for match in _DOLLAR_PARAM_RE.findall(val):
                params.add(match)
        for out in ent.outputs:
            for field_val in (out.target, out.input, out.params):
                for match in _DOLLAR_PARAM_RE.findall(str(field_val)):
                    params.add(match)

    if xs and ys and zs:
        hx = max(32.0, min(8192.0, 0.5 * (max(xs) - min(xs))))
        hy = max(32.0, min(8192.0, 0.5 * (max(ys) - min(ys))))
        hz = max(32.0, min(8192.0, 0.5 * (max(zs) - min(zs))))
    else:
        hx, hy, hz = (96.0, 96.0, 96.0)

    return InstanceVmfInspection(
        file_path=p,
        bounds_half_extents=(round(hx, 2), round(hy, 2), round(hz, 2)),
        solid_count=solid_count,
        entity_count=len(vmf.entities),
        fixup_params=tuple(sorted(params)),
    )


__all__ = [
    "InstanceVmfInspection",
    "VISGROUP_MAPIRE_INSTANCES",
    "VISGROUP_MAPIRE_STRUCTURES",
    "VmfInstanceExportSummary",
    "VmfStructureExportSummary",
    "export_vmf_instances_to_vmf",
    "export_vmf_structures_to_vmf",
    "inspect_instance_vmf_file",
]
