"""Canonical VMF solid & Cordon exporter for :class:`core.convex_brush.ConvexBrush` (Etappe 3A.2).

Exports ``ConvexBrush`` instances identically for BOTH the procedural pipeline
(``source/empires_starter.py`` via :class:`source.vmf.document.Solid`) and the
non-destructive VMF overlay pipeline (``source/vmf_scene/exporter.py`` &
``FAST_REGION_CORDON`` via ``srctools.vmf``):
- ``"worldspawn"`` brushes are emitted directly into ``world`` with deterministic IDs
  and visgroup tracking.
- ``"func_detail"`` brushes are emitted as clean ``func_detail`` brush entities.
- Every face uses clean 3-point CW-from-outside coordinates taken from the maximal-area
  reconstructed face triangle (preventing VBSP float drift), complete Valve-220
  ``uaxis``/``vaxis`` strings, ``rotation``, VBSP-safe 126-luxel ``lightmapscale``,
  and ``smoothing_groups "0"``.

Zero Qt, OpenGL, or ``ui/``/``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

from srctools import Side as SrcSide, Solid as SrcSolid, UVAxis as SrcUVAxis, VMF, Vec

from core.brush_entities import BrushEntityRecord
from core.convex_brush import ConvexBrush, make_convex_brush_from_planes
from core.convex_brush_uv import BrushFaceSpec, default_valve220_axes
from core.scene.vmf_cordon import DEFAULT_CORDON_SKYBOX_THICKNESS_HU, VmfCordonBox
from core.scene.vmf_math import snap_down as _snap_down, snap_up as _snap_up

from .brush_entity_vmf import (
    export_brush_entities_to_srctools_vmf,
    materialize_brush_entities_procedural,
)
from .vmf.document import Point3D, Side as VmfSide, Solid as VmfSolid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .world_hull import SOURCE_MAX_COORD_HU

VISGROUP_MAPIRE_CONVEX_BRUSHES = "mapire_brushes"
_VISGROUP_BRUSHES_RGB = (114, 214, 178)
_SAFE_EXPORT_LIMIT_HU: float = float(SOURCE_MAX_COORD_HU) - 32.0


@dataclass(frozen=True)
class CanonicalBrushSide:
    """Single Hammer-canonical brush side ready for procedural or ``srctools`` VMF emission."""

    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    p2: tuple[float, float, float]
    material: str
    u_vec: tuple[float, float, float]
    u_offset: float
    u_scale: float
    v_vec: tuple[float, float, float]
    v_offset: float
    v_scale: float
    rotation: float
    lightmap_scale: int
    smoothing_groups: int = 0


@dataclass(frozen=True)
class ProceduralConvexBrushExportResult:
    """Deterministic procedural VMF outputs materialized from ``ProjectState.convex_brushes``."""

    world_solids: tuple[VmfSolid, ...] = ()
    entities: tuple[VMFEntity, ...] = ()
    world_count: int = 0
    detail_count: int = 0
    brush_entity_count: int = 0


@dataclass(frozen=True)
class VmfConvexBrushExportSummary:
    """Structured telemetry returned when exporting overlay ``ConvexBrush`` items to ``srctools.VMF``."""

    brushes_added: int = 0
    world_brushes_added: int = 0
    detail_brushes_added: int = 0
    brush_entities_added: int = 0
    sides_added: int = 0
    visgroup_id: int | None = None
    visgroup_name: str | None = None
    world_solid_ids: tuple[int, ...] = ()


def _clean_coord(value: float) -> float:
    """Snap near-integer / near-1/16th grid floats cleanly to avoid VBSP plane-hash drift."""
    v = max(-_SAFE_EXPORT_LIMIT_HU, min(_SAFE_EXPORT_LIMIT_HU, float(value)))
    nearest_int = round(v)
    if abs(v - nearest_int) <= 1e-4:
        return 0.0 if nearest_int == 0 else float(nearest_int)
    nearest_sixteenth = round(v * 16.0) / 16.0
    if abs(v - nearest_sixteenth) <= 1e-4:
        return 0.0 if abs(nearest_sixteenth) < 1e-9 else float(nearest_sixteenth)
    rounded = round(v, 4)
    return 0.0 if abs(rounded) < 1e-9 else rounded


def _fmt_axis_num(value: float, decimals: int = 6) -> str:
    val = float(value)
    if abs(val) < 1e-9:
        return "0"
    nearest_int = round(val)
    if abs(val - nearest_int) <= 1e-6:
        return str(int(nearest_int))
    text = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def format_valve220_axis(
    vec: tuple[float, float, float],
    offset: float,
    scale: float,
) -> str:
    """Format a canonical Valve-220 ``uaxis``/``vaxis`` string ``[x y z off] scale``."""
    return (
        f"[{_fmt_axis_num(vec[0])} {_fmt_axis_num(vec[1])} {_fmt_axis_num(vec[2])} "
        f"{_fmt_axis_num(offset, 4)}] {_fmt_axis_num(scale, 5)}"
    )


def build_canonical_brush_sides(
    brush: ConvexBrush,
    *,
    z_offset_hu: float = 0.0,
) -> tuple[CanonicalBrushSide, ...]:
    """Convert *brush* into canonical CW-from-outside 3-point VMF sides with Texture-Lock Z shift."""
    geom = brush.geometry()
    dz = float(z_offset_hu)
    sides: list[CanonicalBrushSide] = []
    for rec in geom.faces:
        spec = brush.faces[rec.face_index]
        assert spec.uaxis is not None and spec.vaxis is not None
        p0, p1, p2 = rec.plane_3pt_cw
        cp0 = (_clean_coord(p0[0]), _clean_coord(p0[1]), _clean_coord(p0[2] + dz))
        cp1 = (_clean_coord(p1[0]), _clean_coord(p1[1]), _clean_coord(p1[2] + dz))
        cp2 = (_clean_coord(p2[0]), _clean_coord(p2[1]), _clean_coord(p2[2] + dz))
        u_vec = (float(spec.uaxis[0]), float(spec.uaxis[1]), float(spec.uaxis[2]))
        v_vec = (float(spec.vaxis[0]), float(spec.vaxis[1]), float(spec.vaxis[2]))
        u_scale = float(spec.u_scale)
        v_scale = float(spec.v_scale)
        # Preserve exact world-space UV alignment under procedural export_z_offset_hu shift.
        u_off = float(spec.uaxis[3]) - (dz * u_vec[2]) / u_scale
        v_off = float(spec.vaxis[3]) - (dz * v_vec[2]) / v_scale
        sides.append(
            CanonicalBrushSide(
                p0=cp0,
                p1=cp1,
                p2=cp2,
                material=spec.material.upper() if spec.material.startswith("tools/") else spec.material,
                u_vec=u_vec,
                u_offset=u_off,
                u_scale=u_scale,
                v_vec=v_vec,
                v_offset=v_off,
                v_scale=v_scale,
                rotation=float(spec.rotation),
                lightmap_scale=int(rec.lightmap_scale),
                smoothing_groups=0,
            )
        )
    return tuple(sides)


def clip_convex_brushes_to_cordon(
    brushes: Sequence[ConvexBrush],
    cordon: VmfCordonBox | None,
) -> tuple[ConvexBrush, ...]:
    """Filter and cleanly clip *brushes* against a snapped :class:`VmfCordonBox` for fast compiles."""
    if cordon is None or not brushes:
        return tuple(brushes)
    thick = max(32, int(round(cordon.skybox_thickness_hu or DEFAULT_CORDON_SKYBOX_THICKNESS_HU)))
    lim = 16384 - thick - 32
    x0 = max(-lim, min(lim - 512, int(_snap_down(cordon.min_xyz[0], 16))))
    y0 = max(-lim, min(lim - 512, int(_snap_down(cordon.min_xyz[1], 16))))
    z0 = max(-lim, min(lim - 384, int(_snap_down(cordon.min_xyz[2], 16))))
    x1 = max(x0 + 512, min(lim, int(_snap_up(cordon.max_xyz[0], 16))))
    y1 = max(y0 + 512, min(lim, int(_snap_up(cordon.max_xyz[1], 16))))
    z1 = max(z0 + 384, min(lim, int(_snap_up(cordon.max_xyz[2], 16))))

    snapped_min = (float(x0), float(y0), float(z0))
    snapped_max = (float(x1), float(y1), float(z1))
    out: list[ConvexBrush] = []
    for brush in sorted(brushes, key=lambda b: b.brush_id):
        bmin, bmax = brush.bounds_min, brush.bounds_max
        if (
            bmax[0] <= snapped_min[0] + 1.0
            or bmin[0] >= snapped_max[0] - 1.0
            or bmax[1] <= snapped_min[1] + 1.0
            or bmin[1] >= snapped_max[1] - 1.0
            or bmax[2] <= snapped_min[2] + 1.0
            or bmin[2] >= snapped_max[2] - 1.0
        ):
            continue
        if (
            bmin[0] >= snapped_min[0] - 1e-3
            and bmax[0] <= snapped_max[0] + 1e-3
            and bmin[1] >= snapped_min[1] - 1e-3
            and bmax[1] <= snapped_max[1] + 1e-3
            and bmin[2] >= snapped_min[2] - 1e-3
            and bmax[2] <= snapped_max[2] + 1e-3
        ):
            out.append(brush)
            continue

        # Straddling brush: clip its half-space set against any violated cordon face.
        cut_mat = brush.faces[0].material
        clip_planes: list[tuple[tuple[float, float, float], float]] = []
        if bmin[0] < snapped_min[0] - 1e-3:
            clip_planes.append(((-1.0, 0.0, 0.0), -snapped_min[0]))
        if bmax[0] > snapped_max[0] + 1e-3:
            clip_planes.append(((1.0, 0.0, 0.0), snapped_max[0]))
        if bmin[1] < snapped_min[1] - 1e-3:
            clip_planes.append(((0.0, -1.0, 0.0), -snapped_min[1]))
        if bmax[1] > snapped_max[1] + 1e-3:
            clip_planes.append(((0.0, 1.0, 0.0), snapped_max[1]))
        if bmin[2] < snapped_min[2] - 1e-3:
            clip_planes.append(((0.0, 0.0, -1.0), -snapped_min[2]))
        if bmax[2] > snapped_max[2] + 1e-3:
            clip_planes.append(((0.0, 0.0, 1.0), snapped_max[2]))

        # Keep existing faces that remain non-redundant after adding the cordon clip planes.
        candidate_faces = list(brush.faces)
        for n_out, dist in clip_planes:
            ua, va = default_valve220_axes(n_out, mode="world")
            candidate_faces.append(BrushFaceSpec(normal=n_out, dist=dist, material=cut_mat, uaxis=ua, vaxis=va))
        # Prune any original face fully outside the clipped intersection before rebuilding.
        pruned: list[BrushFaceSpec] = []
        for idx, f in enumerate(candidate_faces):
            # Test redundancy lazily via point-cloud hull if direct build fails.
            pruned.append(f)
        try:
            clipped = make_convex_brush_from_planes(
                brush.brush_id,
                pruned,
                target_class=brush.target_class,
                auto_nodraw_hidden=False,
                label=brush.label,
                group_id=brush.group_id,
            )
            if brush.brush_entity_id or brush.source_base_solid_id is not None:
                clipped = replace(
                    clipped,
                    brush_entity_id=brush.brush_entity_id,
                    source_base_solid_id=brush.source_base_solid_id,
                )
            out.append(clipped)
        except ValueError:
            # One or more original faces were completely sliced away; drop redundant planes cleanly.
            from core.convex_brush import _reconstruct_faces_python_f64

            face_polys, _degen = _reconstruct_faces_python_f64(pruned)
            active_faces = [pruned[i] for i in sorted(face_polys.keys())]
            if len(active_faces) >= 4:
                try:
                    clipped = make_convex_brush_from_planes(
                        brush.brush_id,
                        active_faces,
                        target_class=brush.target_class,
                        auto_nodraw_hidden=False,
                        label=brush.label,
                        group_id=brush.group_id,
                    )
                    if brush.brush_entity_id or brush.source_base_solid_id is not None:
                        clipped = replace(
                            clipped,
                            brush_entity_id=brush.brush_entity_id,
                            source_base_solid_id=brush.source_base_solid_id,
                        )
                    out.append(clipped)
                except ValueError:
                    continue
    return tuple(out)


def materialize_convex_brushes_procedural(
    brushes: Sequence[ConvexBrush],
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    z_offset_hu: float = 0.0,
    brush_entities: Sequence[BrushEntityRecord] = (),
) -> ProceduralConvexBrushExportResult:
    """Materialize ``ProjectState.convex_brushes`` & ``brush_entities`` into procedural VMF blocks."""
    ordered = sorted(brushes, key=lambda b: b.brush_id)
    if not ordered:
        return ProceduralConvexBrushExportResult()

    solids_by_bid: dict[str, VmfSolid] = {}
    for brush in ordered:
        canon_sides = build_canonical_brush_sides(brush, z_offset_hu=z_offset_hu)
        solid_id = ids.allocate()
        vmf_sides: list[VmfSide] = []
        for cs in canon_sides:
            side_id = ids.allocate()
            plane = (
                Point3D(cs.p0[0], cs.p0[1], cs.p0[2]),
                Point3D(cs.p1[0], cs.p1[1], cs.p1[2]),
                Point3D(cs.p2[0], cs.p2[1], cs.p2[2]),
            )
            vmf_sides.append(
                VmfSide(
                    vmf_id=side_id,
                    plane=plane,
                    material=cs.material,
                    uaxis=format_valve220_axis(cs.u_vec, cs.u_offset, cs.u_scale),
                    vaxis=format_valve220_axis(cs.v_vec, cs.v_offset, cs.v_scale),
                    rotation=int(round(cs.rotation)),
                    lightmapscale=int(cs.lightmap_scale),
                    smoothing_groups=int(cs.smoothing_groups),
                )
            )
        solids_by_bid[brush.brush_id] = VmfSolid(vmf_id=solid_id, sides=tuple(vmf_sides), visgroup_id=visgroup_id)

    grouped_entities, consumed_ids, ent_counts = materialize_brush_entities_procedural(
        solids_by_bid,
        ordered,
        brush_entities,
        ids=ids,
        visgroup_id=visgroup_id,
        z_offset_hu=z_offset_hu,
    )

    world_solids: list[VmfSolid] = []
    entities: list[VMFEntity] = list(grouped_entities)
    standalone_detail = 0
    for brush in ordered:
        if brush.brush_id in consumed_ids:
            continue
        solid = solids_by_bid[brush.brush_id]
        if brush.target_class == "worldspawn":
            world_solids.append(solid)
        else:
            ent_id = ids.allocate()
            entities.append(
                VMFEntity(
                    entity_id=ent_id,
                    classname="func_detail",
                    properties=(),
                    solids=(solid,),
                    visgroup_id=visgroup_id,
                )
            )
            standalone_detail += 1

    return ProceduralConvexBrushExportResult(
        world_solids=tuple(world_solids),
        entities=tuple(entities),
        world_count=len(world_solids),
        detail_count=standalone_detail,
        brush_entity_count=ent_counts.entities_added,
    )


def _brush_to_srctools_solid(vmf: VMF, brush: ConvexBrush) -> tuple[SrcSolid, int]:
    canon_sides = build_canonical_brush_sides(brush, z_offset_hu=0.0)
    src_sides: list[SrcSide] = []
    for cs in canon_sides:
        side = SrcSide(
            vmf,
            planes=(
                Vec(cs.p0[0], cs.p0[1], cs.p0[2]),
                Vec(cs.p1[0], cs.p1[1], cs.p1[2]),
                Vec(cs.p2[0], cs.p2[1], cs.p2[2]),
            ),
            mat=cs.material,
            uaxis=SrcUVAxis(cs.u_vec[0], cs.u_vec[1], cs.u_vec[2], offset=cs.u_offset, scale=cs.u_scale),
            vaxis=SrcUVAxis(cs.v_vec[0], cs.v_vec[1], cs.v_vec[2], offset=cs.v_offset, scale=cs.v_scale),
            lightmap=int(cs.lightmap_scale),
            smoothing=int(cs.smoothing_groups),
        )
        side.ham_rot = float(cs.rotation)
        src_sides.append(side)
    return SrcSolid(vmf, sides=src_sides), len(src_sides)


def export_convex_brushes_to_vmf(
    vmf: VMF,
    brushes: Sequence[ConvexBrush],
    *,
    cordon: VmfCordonBox | None = None,
    brush_entities: Sequence[BrushEntityRecord] = (),
) -> VmfConvexBrushExportSummary:
    """Deterministically append overlay ``ConvexBrush`` & ``BrushEntityRecord`` items to ``srctools.VMF``."""
    effective = clip_convex_brushes_to_cordon(brushes, cordon) if cordon is not None else sorted(brushes, key=lambda b: b.brush_id)
    if not effective:
        return VmfConvexBrushExportSummary()

    from .vmf_scene._locale import c_numeric_locale
    from .vmf_scene.srctools_adapter import find_or_create_visgroup

    with c_numeric_locale():
        vg = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_CONVEX_BRUSHES, _VISGROUP_BRUSHES_RGB)
        world_solid_ids: list[int] = []
        world_added = 0
        detail_added = 0
        sides_added = 0

        solids_by_bid: dict[str, SrcSolid] = {}
        for brush in effective:
            sol, n_sides = _brush_to_srctools_solid(vmf, brush)
            sides_added += n_sides
            solids_by_bid[brush.brush_id] = sol

        consumed_ids, ent_counts = export_brush_entities_to_srctools_vmf(
            vmf,
            solids_by_bid,
            effective,
            brush_entities,
            visgroup_id=int(vg.id),
        )

        for brush in effective:
            if brush.brush_id in consumed_ids:
                continue
            sol = solids_by_bid[brush.brush_id]
            if brush.target_class == "worldspawn":
                sol.visgroup_ids.add(vg.id)
                vmf.add_brush(sol)
                world_solid_ids.append(int(sol.id))
                world_added += 1
            else:
                ent = vmf.create_ent(classname="func_detail")
                ent.solids.append(sol)
                ent.visgroup_ids.add(vg.id)
                detail_added += 1

    return VmfConvexBrushExportSummary(
        brushes_added=world_added + detail_added + ent_counts.solids_in_entities,
        world_brushes_added=world_added,
        detail_brushes_added=detail_added,
        brush_entities_added=ent_counts.entities_added,
        sides_added=sides_added,
        visgroup_id=int(vg.id),
        visgroup_name=vg.name,
        world_solid_ids=tuple(world_solid_ids),
    )


__all__ = [
    "CanonicalBrushSide",
    "ProceduralConvexBrushExportResult",
    "VISGROUP_MAPIRE_CONVEX_BRUSHES",
    "VmfConvexBrushExportSummary",
    "build_canonical_brush_sides",
    "clip_convex_brushes_to_cordon",
    "export_convex_brushes_to_vmf",
    "format_valve220_axis",
    "materialize_convex_brushes_procedural",
]
