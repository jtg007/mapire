"""Canonical multi-solid FGD Brush-Entity VMF & procedural exporter (Etappe 3C.1).

Exports grouped :class:`core.brush_entities.BrushEntityRecord` objects together with
their member :class:`core.convex_brush.ConvexBrush` solids as ONE single Source
``entity { "classname" "..." "origin" "..." <properties> solid { ... } solid { ... } connections { ... } }``
block — avoiding edict waste while supporting full FGD keyvalues, hinge/pivot origins,
and comma-formatted Entity I/O connections across both Procedural and VMF Overlay export.

Zero Qt, OpenGL, or ``ui/``/``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from srctools import Output, Side, Solid as SrcSolid, VMF

from core.brush_entities import (
    BrushEntityRecord,
    brush_entities_map,
    sanitize_brush_entity_connections,
    sanitize_brush_entity_properties,
)
from core.convex_brush import ConvexBrush
from core.convex_brush_uv import (
    BrushFaceSpec,
    DEFAULT_BRUSH_MATERIAL,
    DEFAULT_LIGHTMAP_SCALE,
    DEFAULT_UV_SCALE,
    MAX_LIGHTMAP_SCALE,
    MIN_LIGHTMAP_SCALE,
    cw_3pt_to_outward_plane,
    default_valve220_axes,
    material_basename,
    normalize_brush_material,
)
from core.scene.vmf_io_types import parse_connection_spec
from core.scene.vmf_math import (
    aabb_overlaps as _aabb_overlaps,
    fmt_vec3 as _fmt_vec3,
    parse_vec3_opt as _parse_vec3_opt,
)
from core.scene.vmf_world_brush_thaw import (
    AREAPORTAL_CLASSNAMES,
    AREAPORTAL_SEALER_TOLERANCE_HU,
    BaseVmfSolidSnapshot,
    SKYBOX_TOOL_BASENAMES,
)

from .vmf.document import Solid as VmfSolid, VMFEntity
from .vmf.ids import DeterministicIdAllocator


@dataclass(frozen=True)
class BrushEntityExportCounts:
    """Deterministic counters for exported multi-solid brush entities."""

    entities_added: int = 0
    solids_in_entities: int = 0
    connections_added: int = 0


@dataclass(frozen=True)
class ReplacedSolidExportRemoval:
    """Summary of base VMF solids & emptied brush entities stripped before emitting thawed overlays."""

    world_solids_removed: int = 0
    entity_solids_removed: int = 0
    empty_entities_removed: int = 0

    @property
    def total_solids_removed(self) -> int:
        return self.world_solids_removed + self.entity_solids_removed


def _build_procedural_entity_properties(
    record: BrushEntityRecord,
    *,
    z_offset_hu: float = 0.0,
) -> tuple[tuple[str, str], ...]:
    props: list[tuple[str, str]] = []
    if record.origin_hu is not None:
        ox, oy, oz = record.origin_hu
        props.append(("origin", _fmt_vec3((ox, oy, oz + float(z_offset_hu)), decimals=4)))
    for k, v in sorted(record.properties, key=lambda kv: kv[0].lower()):
        ks = str(k)
        if ks.startswith("_mapire_") or ks.lower() in ("id", "classname", "origin"):
            continue
        props.append((ks, str(v)))
    return tuple(props)


def _canonical_procedural_connections(
    record: BrushEntityRecord,
) -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    for out_name, spec in record.connections:
        parsed = parse_connection_spec(out_name, spec)
        if parsed is not None:
            out.append(parsed.as_pair())
    return tuple(out)


def materialize_brush_entities_procedural(
    solids_by_brush_id: Mapping[str, VmfSolid],
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    z_offset_hu: float = 0.0,
) -> tuple[tuple[VMFEntity, ...], frozenset[str], BrushEntityExportCounts]:
    """Build ONE :class:`VMFEntity` per :class:`BrushEntityRecord` owning >= 1 solid.

    Returns ``(vmf_entities, consumed_brush_ids, counts)``.
    """
    if not brush_entities:
        return (), frozenset(), BrushEntityExportCounts()

    ent_map = brush_entities_map(brush_entities)
    grouped: dict[str, list[VmfSolid]] = {}
    consumed: set[str] = set()
    for br in sorted(brushes, key=lambda b: b.brush_id):
        eid = br.brush_entity_id
        if not eid or eid not in ent_map:
            continue
        sol = solids_by_brush_id.get(br.brush_id)
        if sol is None:
            continue
        grouped.setdefault(eid, []).append(sol)
        consumed.add(br.brush_id)

    entities_out: list[VMFEntity] = []
    solids_total = 0
    conns_total = 0
    for eid in sorted(grouped.keys()):
        rec = ent_map[eid]
        member_solids = tuple(grouped[eid])
        if not member_solids:
            continue
        conns = _canonical_procedural_connections(rec)
        ent_id = ids.allocate()
        entities_out.append(
            VMFEntity(
                entity_id=ent_id,
                classname=rec.classname,
                properties=_build_procedural_entity_properties(rec, z_offset_hu=z_offset_hu),
                solids=member_solids,
                connections=conns,
                visgroup_id=visgroup_id,
            )
        )
        solids_total += len(member_solids)
        conns_total += len(conns)

    return (
        tuple(entities_out),
        frozenset(consumed),
        BrushEntityExportCounts(
            entities_added=len(entities_out),
            solids_in_entities=solids_total,
            connections_added=conns_total,
        ),
    )


def export_brush_entities_to_srctools_vmf(
    vmf: VMF,
    solids_by_brush_id: Mapping[str, SrcSolid],
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    *,
    visgroup_id: int | None = None,
) -> tuple[frozenset[str], BrushEntityExportCounts]:
    """Append ONE ``srctools`` entity per :class:`BrushEntityRecord` owning >= 1 surviving solid."""
    if not brush_entities:
        return frozenset(), BrushEntityExportCounts()

    ent_map = brush_entities_map(brush_entities)
    grouped: dict[str, list[SrcSolid]] = {}
    consumed: set[str] = set()
    for br in sorted(brushes, key=lambda b: b.brush_id):
        eid = br.brush_entity_id
        if not eid or eid not in ent_map:
            continue
        sol = solids_by_brush_id.get(br.brush_id)
        if sol is None:
            continue
        grouped.setdefault(eid, []).append(sol)
        consumed.add(br.brush_id)

    entities_added = 0
    solids_total = 0
    conns_total = 0
    for eid in sorted(grouped.keys()):
        rec = ent_map[eid]
        member_solids = grouped[eid]
        if not member_solids:
            continue
        ent = vmf.create_ent(classname=rec.classname)
        if rec.origin_hu is not None:
            ent["origin"] = _fmt_vec3(rec.origin_hu, decimals=4)
        for k, v in sorted(rec.properties, key=lambda kv: kv[0].lower()):
            ks = str(k)
            if ks.startswith("_mapire_") or ks.lower() in ("id", "classname", "origin"):
                continue
            ent[ks] = str(v)
        for out_name, spec in rec.connections:
            parsed = parse_connection_spec(out_name, spec)
            if parsed is not None:
                ent.add_out(
                    Output(
                        parsed.output,
                        parsed.target,
                        parsed.input_name,
                        parsed.params,
                        float(parsed.delay),
                        times=int(parsed.times),
                        comma_sep=True,
                    )
                )
                conns_total += 1
        for sol in member_solids:
            ent.solids.append(sol)
        if visgroup_id is not None:
            ent.visgroup_ids.add(int(visgroup_id))
        entities_added += 1
        solids_total += len(member_solids)

    return (
        frozenset(consumed),
        BrushEntityExportCounts(
            entities_added=entities_added,
            solids_in_entities=solids_total,
            connections_added=conns_total,
        ),
    )


def _side_to_brush_face_spec(side: Side) -> BrushFaceSpec | None:
    """Convert one ``srctools.Side`` losslessly into a ``BrushFaceSpec`` (half-space + Valve-220 UV)."""
    try:
        p0, p1, p2 = side.planes
        normal, dist = cw_3pt_to_outward_plane(
            (float(p0.x), float(p0.y), float(p0.z)),
            (float(p1.x), float(p1.y), float(p1.z)),
            (float(p2.x), float(p2.y), float(p2.z)),
        )
    except (ValueError, TypeError, IndexError, AttributeError):
        return None

    try:
        mat = normalize_brush_material(str(getattr(side, "mat", "") or DEFAULT_BRUSH_MATERIAL))
    except ValueError:
        mat = DEFAULT_BRUSH_MATERIAL

    uax = getattr(side, "uaxis", None)
    vax = getattr(side, "vaxis", None)
    try:
        rot = float(getattr(side, "ham_rot", 0.0) or 0.0)
        if not math.isfinite(rot):
            rot = 0.0
    except (TypeError, ValueError):
        rot = 0.0
    try:
        lm_raw = int(getattr(side, "lightmap", DEFAULT_LIGHTMAP_SCALE) or DEFAULT_LIGHTMAP_SCALE)
    except (TypeError, ValueError):
        lm_raw = DEFAULT_LIGHTMAP_SCALE
    lm = max(MIN_LIGHTMAP_SCALE, min(MAX_LIGHTMAP_SCALE, lm_raw))

    if uax is not None and vax is not None:
        try:
            u_sc = float(uax.scale)
            v_sc = float(vax.scale)
            return BrushFaceSpec(
                normal=normal,
                dist=dist,
                material=mat,
                uaxis=(float(uax.x), float(uax.y), float(uax.z), float(uax.offset)),
                vaxis=(float(vax.x), float(vax.y), float(vax.z), float(vax.offset)),
                u_scale=u_sc if (math.isfinite(u_sc) and abs(u_sc) > 1e-5) else DEFAULT_UV_SCALE,
                v_scale=v_sc if (math.isfinite(v_sc) and abs(v_sc) > 1e-5) else DEFAULT_UV_SCALE,
                rotation=rot,
                lightmap_scale=lm,
            )
        except (ValueError, TypeError, AttributeError):
            pass

    du, dv = default_valve220_axes(normal, mode="world")
    return BrushFaceSpec(
        normal=normal,
        dist=dist,
        material=mat,
        uaxis=du,
        vaxis=dv,
        u_scale=DEFAULT_UV_SCALE,
        v_scale=DEFAULT_UV_SCALE,
        rotation=rot,
        lightmap_scale=lm,
    )


def _safe_entity_metadata(
    ent: Any,
) -> tuple[tuple[tuple[str, str], ...], tuple[float, float, float] | None, tuple[tuple[str, str], ...]]:
    """Extract sanitized ``(properties, origin_hu, connections)`` from a ``srctools.Entity``."""
    raw_kvs: list[tuple[str, str]] = []
    origin_hu = _parse_vec3_opt(str(ent.get("origin", "") or ""))
    for k in ent:
        ks = str(k)
        if ks.lower() in ("id", "classname", "origin"):
            continue
        raw_kvs.append((ks, str(ent[k])))
    try:
        props = sanitize_brush_entity_properties(raw_kvs)
    except ValueError:
        safe_kvs = [
            (k, v)
            for k, v in raw_kvs
            if not any(ch in k or ch in v for ch in '"\r\n{}')
        ]
        props = sanitize_brush_entity_properties(safe_kvs)

    raw_conns: list[tuple[str, str]] = []
    for out in getattr(ent, "outputs", ()):
        try:
            dval = round(float(out.delay), 4)
            dstr = str(int(round(dval))) if abs(dval - round(dval)) < 1e-6 else f"{dval:.4f}".rstrip("0").rstrip(".")
            raw_conns.append((str(out.output), f"{out.target},{out.input},{out.params},{dstr},{int(out.times)}"))
        except (TypeError, ValueError):
            continue
    try:
        conns = sanitize_brush_entity_connections(raw_conns)
    except ValueError:
        conns = ()
    return props, origin_hu, conns


def build_base_vmf_solid_snapshots(
    reconstructed: Sequence[Any],
    vmf_entities: Sequence[Any],
    *,
    skybox_solid_indices: set[int] | frozenset[int] = frozenset(),
) -> tuple[BaseVmfSolidSnapshot, ...]:
    """Capture lossless read-only :class:`BaseVmfSolidSnapshot` entries for all playable base VMF solids."""
    ent_meta_by_id: dict[
        int,
        tuple[tuple[tuple[str, str], ...], tuple[float, float, float] | None, tuple[tuple[str, str], ...]],
    ] = {}
    for ent in vmf_entities:
        if not getattr(ent, "solids", ()):
            continue
        try:
            eid = int(ent.id)
        except (TypeError, ValueError):
            continue
        ent_meta_by_id[eid] = _safe_entity_metadata(ent)

    # First pass: collect all playable areaportal AABBs for Sealer Protection Shield (<= 2.0 HU).
    areaportal_boxes: list[tuple[int, tuple[float, float, float], tuple[float, float, float]]] = []
    for idx, rec in enumerate(reconstructed):
        if idx in skybox_solid_indices:
            continue
        try:
            sid_int = int(rec.solid.id)
        except (TypeError, ValueError):
            continue
        owner_l = str(rec.owner_classname or "worldspawn").strip().lower()
        is_ap = owner_l in AREAPORTAL_CLASSNAMES or any(
            material_basename(str(getattr(side, "mat", "") or "")) == "toolsareaportal"
            for side in getattr(rec.solid, "sides", ())
        )
        if is_ap:
            areaportal_boxes.append((sid_int, rec.bmin, rec.bmax))

    snapshots: list[BaseVmfSolidSnapshot] = []
    for idx, rec in enumerate(reconstructed):
        if idx in skybox_solid_indices:
            continue
        solid = rec.solid
        try:
            solid_id = int(solid.id)
        except (TypeError, ValueError):
            continue
        if solid_id < 0:
            continue

        side_ids: list[int] = []
        faces: list[BrushFaceSpec] = []
        for side in getattr(solid, "sides", ()):
            try:
                side_id = int(side.id)
            except (TypeError, ValueError):
                side_id = -1
            if side_id >= 0:
                side_ids.append(side_id)
            spec = _side_to_brush_face_spec(side)
            if spec is not None:
                faces.append(spec)
        if len(faces) < 4:
            continue

        owner_l = str(rec.owner_classname or "worldspawn").strip().lower()
        owner_eid = rec.owner_entity_id
        props, orig, conns = ent_meta_by_id.get(owner_eid, ((), None, ())) if owner_eid is not None else ((), None, ())
        is_sky = owner_l == "worldspawn" and any(
            material_basename(f.material) in SKYBOX_TOOL_BASENAMES for f in faces
        )
        is_ap_sealer = False
        if owner_l == "worldspawn" and areaportal_boxes:
            for ap_sid, ap_min, ap_max in areaportal_boxes:
                if ap_sid == solid_id:
                    continue
                if _aabb_overlaps(
                    rec.bmin,
                    rec.bmax,
                    ap_min,
                    ap_max,
                    pad=AREAPORTAL_SEALER_TOLERANCE_HU,
                    inclusive=True,
                ):
                    is_ap_sealer = True
                    break

        snapshots.append(
            BaseVmfSolidSnapshot(
                solid_id=solid_id,
                side_ids=tuple(side_ids),
                faces=tuple(faces),
                bounds_min=rec.bmin,
                bounds_max=rec.bmax,
                owner_classname=owner_l,
                owner_entity_id=owner_eid,
                owner_properties=props,
                owner_origin_hu=orig,
                owner_connections=conns,
                has_displacement=bool(rec.has_disp),
                is_skybox_hull=is_sky,
                is_areaportal_sealer=is_ap_sealer,
            )
        )
    return tuple(snapshots)


def remove_replaced_world_solids_from_vmf(
    vmf: VMF,
    replaced_solid_ids: Sequence[int] | frozenset[int],
) -> ReplacedSolidExportRemoval:
    """Strip thawed/replaced base solids from ``vmf`` and drop any now-empty brush entities."""
    drop = frozenset(int(s) for s in replaced_solid_ids)
    if not drop:
        return ReplacedSolidExportRemoval()

    world_removed = 0
    kept_world: list[SrcSolid] = []
    for sol in list(vmf.brushes):
        try:
            sid = int(sol.id)
        except (TypeError, ValueError):
            sid = -1
        if sid in drop:
            world_removed += 1
        else:
            kept_world.append(sol)
    if world_removed:
        vmf.brushes[:] = kept_world

    ent_solids_removed = 0
    empty_ents_removed = 0
    for ent in list(vmf.entities):
        if not ent.solids:
            continue
        kept_sols: list[SrcSolid] = []
        removed_here = 0
        for sol in list(ent.solids):
            try:
                sid = int(sol.id)
            except (TypeError, ValueError):
                sid = -1
            if sid in drop:
                removed_here += 1
            else:
                kept_sols.append(sol)
        if removed_here:
            ent_solids_removed += removed_here
            ent.solids[:] = kept_sols
            if not ent.solids:
                vmf.remove_ent(ent)
                empty_ents_removed += 1

    return ReplacedSolidExportRemoval(
        world_solids_removed=world_removed,
        entity_solids_removed=ent_solids_removed,
        empty_entities_removed=empty_ents_removed,
    )


__all__ = [
    "BrushEntityExportCounts",
    "ReplacedSolidExportRemoval",
    "build_base_vmf_solid_snapshots",
    "export_brush_entities_to_srctools_vmf",
    "materialize_brush_entities_procedural",
    "remove_replaced_world_solids_from_vmf",
]
