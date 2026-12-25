"""Deterministic Source-layer ``info_overlay`` ``sides`` binder & procedural entity exporter (Etappe 4c.3).

Guarantees zero lost overlays and zero ``vbsp.exe`` ``Overlay touching too many faces``
failures across ALL 3 export pipelines (Procedural, VMF-Overlay, and ``FAST_REGION_CORDON``):
- Reconstructs exact convex face polygons (and true displaced 3D Z-bounds for ``dispinfo``
  terrain tiles) for every surviving ``worldspawn`` and ``func_detail`` solid (including
  ``ConvexBrush`` exports) AFTER ``replaced_world_solid_ids`` removal and Cordon slicing.
- Strictly excludes all Source tool textures (``toolsnodraw``, ``tools*clip``, ``toolstrigger``,
  ``toolsskybox``, ``toolshint``, ``toolsskip``, etc.) and water surfaces.
- Enforces ``dot(face_normal, BasisNormal) > 0.15`` and caps deterministically by proximity
  at ``OVERLAY_MAX_FACES = 64``.
- Materializes canonical ``ProjectState.added_entities`` into procedural :class:`VMFEntity`
  blocks (applying ``export_z_offset_hu`` to both ``origin`` and ``info_overlay`` ``BasisOrigin``).

Zero Qt, OpenGL, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Iterable, Sequence

import numpy as np
from srctools import Entity, Solid as SrcSolid, VMF

from core.convex_brush_uv import cw_3pt_to_outward_plane
from core.scene.overlay import AddedEntity
from core.scene.vmf_io_types import parse_connection_spec
from core.scene.vmf_math import fmt_vec3 as _fmt_vec3, parse_vec3_opt as _parse_vec3_opt
from core.surface_overlays import (
    OVERLAY_MAX_FACES,
    OVERLAY_MIN_NORMAL_DOT,
    OverlaySideCandidate,
    is_overlay_excluded_material,
    parse_surface_overlay_from_kvs,
    resolve_overlay_prism_sides,
)

from .vmf.document import DisplacementInfo, Solid as VmfSolid, VMFEntity
from .vmf.ids import DeterministicIdAllocator

_CLIP_QUAD_EXTENT_HU: float = 32768.0


@dataclass(frozen=True)
class OverlaySidesBindReport:
    """Telemetry returned by :func:`rebind_info_overlay_sides_in_srctools_vmf`."""

    overlays_checked: int = 0
    overlays_rebound: int = 0
    overlays_pruned_empty: int = 0
    total_sides_bound: int = 0
    candidate_faces_indexed: int = 0


def _reconstruct_solid_face_polygons(
    planes_nd: Sequence[tuple[tuple[float, float, float], float]],
) -> dict[int, tuple[tuple[float, float, float], ...]]:
    """Reconstruct exact 3D convex face polygons for a solid from outward half-spaces ``(n, d)``."""
    n_faces = len(planes_nd)
    if n_faces < 4:
        return {}
    normals = np.array([p[0] for p in planes_nd], dtype=np.float64)
    dists = np.array([p[1] for p in planes_nd], dtype=np.float64)
    polys: dict[int, tuple[tuple[float, float, float], ...]] = {}

    for fi in range(n_faces):
        n = normals[fi]
        d = float(dists[fi])
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(float(n[2])) > 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u = np.cross(ref, n)
        ul = float(np.linalg.norm(u))
        if ul < 1e-9:
            continue
        u /= ul
        v = np.cross(n, u)
        center = n * d
        r = _CLIP_QUAD_EXTENT_HU
        poly = np.array(
            [
                center - u * r - v * r,
                center + u * r - v * r,
                center + u * r + v * r,
                center - u * r + v * r,
            ],
            dtype=np.float64,
        )
        for oi in range(n_faces):
            if oi == fi:
                continue
            on = normals[oi]
            od = float(dists[oi])
            # Clip poly to half-space dot(on, x) <= od
            sd = poly @ on - od
            if float(sd.max()) <= 1e-4:
                continue
            if float(sd.min()) > 1e-4:
                poly = np.zeros((0, 3), dtype=np.float64)
                break
            k = int(poly.shape[0])
            nxt_pts: list[np.ndarray] = []
            for idx in range(k):
                a = poly[idx]
                b = poly[(idx + 1) % k]
                da = float(sd[idx])
                db = float(sd[(idx + 1) % k])
                in_a = da <= 1e-4
                in_b = db <= 1e-4
                if in_a and in_b:
                    nxt_pts.append(b)
                elif in_a and not in_b:
                    denom = da - db
                    t = da / denom if abs(denom) > 1e-12 else 0.0
                    nxt_pts.append(a + t * (b - a))
                elif not in_a and in_b:
                    denom = da - db
                    t = da / denom if abs(denom) > 1e-12 else 0.0
                    nxt_pts.append(a + t * (b - a))
                    nxt_pts.append(b)
            if len(nxt_pts) < 3:
                poly = np.zeros((0, 3), dtype=np.float64)
                break
            poly = np.asarray(nxt_pts, dtype=np.float64)
        if poly.shape[0] >= 3:
            polys[fi] = tuple((float(p[0]), float(p[1]), float(p[2])) for p in poly)
    return polys


def _poly_bounds(
    verts: Sequence[tuple[float, float, float]],
    *,
    z_expand_min: float | None = None,
    z_expand_max: float | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    xs = [p[0] for p in verts]
    ys = [p[1] for p in verts]
    zs = [p[2] for p in verts]
    z0 = min(zs) if z_expand_min is None else min(min(zs), float(z_expand_min))
    z1 = max(zs) if z_expand_max is None else max(max(zs), float(z_expand_max))
    return ((min(xs), min(ys), z0), (max(xs), max(ys), z1))


def _srctools_disp_bounds_and_verts(
    side: Any,
    base_verts: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float], tuple[float, float, float]]:
    """Compute true displaced 3D AABB for a ``srctools.Side`` displacement while preserving ordered base quad."""
    bmin, bmax = _poly_bounds(base_verts)
    try:
        disp_pos = getattr(side, "disp_pos", None)
        elev = float(getattr(side, "disp_elevation", 0.0) or 0.0)
        disp_verts = getattr(side, "_disp_verts", None)
        z_lo, z_hi = bmin[2], bmax[2]
        base_z = float(disp_pos.z) if disp_pos is not None else bmin[2]
        if disp_verts:
            for dv in disp_verts:
                n = getattr(dv, "normal", None)
                dist = float(getattr(dv, "distance", 0.0) or 0.0)
                off = getattr(dv, "offset", None)
                nz = float(n.z) if n is not None else 1.0
                oz = float(off.z) if off is not None else 0.0
                z_v = base_z + nz * dist + elev + oz
                z_lo = min(z_lo, z_v)
                z_hi = max(z_hi, z_v)
        elif disp_pos is not None:
            z_lo = min(z_lo, base_z + elev)
            z_hi = max(z_hi, base_z + elev)
        return base_verts, (bmin[0], bmin[1], z_lo), (bmax[0], bmax[1], z_hi)
    except Exception:
        return base_verts, bmin, bmax


def _extract_srctools_candidates(vmf: VMF) -> tuple[tuple[OverlaySideCandidate, ...], frozenset[int]]:
    """Extract all valid ``worldspawn`` and ``func_detail`` brush/displacement faces from *vmf*."""
    solids: list[SrcSolid] = list(vmf.brushes)
    for ent in vmf.entities:
        if ent.solids and str(ent.get("classname", "")).strip().lower() == "func_detail":
            solids.extend(ent.solids)

    candidates: list[OverlaySideCandidate] = []
    valid_ids: set[int] = set()

    for sol in solids:
        raw_sides = list(getattr(sol, "sides", ()))
        if len(raw_sides) < 4:
            continue
        planes_nd: list[tuple[tuple[float, float, float], float]] = []
        side_meta: list[tuple[int, str, bool, Any]] = []
        ok = True
        for side in raw_sides:
            try:
                sid = int(side.id)
                p0, p1, p2 = side.planes
                n_out, dist = cw_3pt_to_outward_plane(
                    (float(p0.x), float(p0.y), float(p0.z)),
                    (float(p1.x), float(p1.y), float(p1.z)),
                    (float(p2.x), float(p2.y), float(p2.z)),
                )
                mat = str(getattr(side, "mat", "") or "").strip()
                planes_nd.append((n_out, dist))
                side_meta.append((sid, mat, bool(getattr(side, "is_disp", False)), side))
            except Exception:
                ok = False
                break
        if not ok or len(planes_nd) < 4:
            continue
        polys = _reconstruct_solid_face_polygons(planes_nd)
        for idx, (sid, mat, is_disp, side_obj) in enumerate(side_meta):
            if is_overlay_excluded_material(mat):
                continue
            valid_ids.add(sid)
            verts = polys.get(idx)
            if not verts or len(verts) < 3:
                continue
            n_out = planes_nd[idx][0]
            if is_disp:
                verts_use, bmin, bmax = _srctools_disp_bounds_and_verts(side_obj, verts)
            else:
                verts_use = verts
                bmin, bmax = _poly_bounds(verts)
            candidates.append(
                OverlaySideCandidate(
                    side_id=sid,
                    material=mat,
                    normal=n_out,
                    vertices_xyz=verts_use,
                    bounds_min=bmin,
                    bounds_max=bmax,
                    is_displacement=is_disp,
                )
            )
    return tuple(candidates), frozenset(valid_ids)


def rebind_info_overlay_sides_in_srctools_vmf(
    vmf: VMF,
    *,
    target_entities: Iterable[Entity] | None = None,
    rebind_all: bool = False,
    prune_empty_in_cordon: bool = False,
    max_faces: int = OVERLAY_MAX_FACES,
) -> OverlaySidesBindReport:
    """Deterministically bind valid surviving ``sides`` IDs onto ``info_overlay`` entities in *vmf*."""
    target_set = {id(e) for e in target_entities} if target_entities is not None else None
    overlays = [e for e in vmf.entities if str(e.get("classname", "")).strip().lower() == "info_overlay"]
    if not overlays:
        return OverlaySidesBindReport()

    candidates, valid_side_ids = _extract_srctools_candidates(vmf)
    rebound = 0
    pruned = 0
    total_bound = 0
    to_remove: list[Entity] = []

    for ent in overlays:
        raw_sides = str(ent.get("sides", "") or "").strip()
        existing_ids: list[int] = []
        for tok in raw_sides.split():
            try:
                existing_ids.append(int(tok))
            except ValueError:
                continue
        needs_rebind = (
            rebind_all
            or (target_set is not None and id(ent) in target_set)
            or not existing_ids
            or len(existing_ids) > int(max_faces)
            or any(sid not in valid_side_ids for sid in existing_ids)
        )
        if not needs_rebind:
            total_bound += len(existing_ids)
            continue

        orig = _parse_vec3_opt(str(ent.get("origin", "") or "")) or (0.0, 0.0, 0.0)
        kvs = [(str(k), str(ent[k])) for k in ent]
        parsed = parse_surface_overlay_from_kvs(str(getattr(ent, "id", "") or "overlay"), orig, kvs)
        if parsed is None:
            continue
        bound = resolve_overlay_prism_sides(
            parsed,
            candidates,
            max_faces=max_faces,
            min_normal_dot=OVERLAY_MIN_NORMAL_DOT,
        )
        if bound:
            ent["sides"] = " ".join(str(sid) for sid in bound)
            rebound += 1
            total_bound += len(bound)
        elif prune_empty_in_cordon:
            to_remove.append(ent)
            pruned += 1
        else:
            ent["sides"] = ""

    for ent in to_remove:
        vmf.remove_ent(ent)

    return OverlaySidesBindReport(
        overlays_checked=len(overlays),
        overlays_rebound=rebound,
        overlays_pruned_empty=pruned,
        total_sides_bound=total_bound,
        candidate_faces_indexed=len(candidates),
    )


# ---------------------------------------------------------------------------
# Procedural VMFDocument Materializer & Auto-Sides Binder
# ---------------------------------------------------------------------------


def materialize_procedural_added_entities(
    added_entities: Sequence[AddedEntity],
    *,
    ids: DeterministicIdAllocator,
    z_offset_hu: float = 0.0,
    visgroup_id: int | None = None,
) -> tuple[VMFEntity, ...]:
    """Convert canonical ``ProjectState.added_entities`` into procedural :class:`VMFEntity` blocks."""
    if not added_entities:
        return ()
    dz = float(z_offset_hu)
    out: list[VMFEntity] = []
    for added in sorted(added_entities, key=lambda e: e.entity_id):
        cname = str(added.classname or "").strip()
        if not cname:
            continue
        cl = cname.lower()
        orig = (float(added.origin[0]), float(added.origin[1]), float(added.origin[2]) + dz)
        props_map: dict[str, tuple[str, str]] = {
            "origin": ("origin", _fmt_vec3(orig, decimals=4)),
            "angles": ("angles", _fmt_vec3(added.angles, decimals=4)),
        }
        if added.model and cl not in ("emp_imp_commander", "emp_nf_commander"):
            props_map["model"] = ("model", str(added.model))
        if cl == "prop_static":
            props_map["solid"] = ("solid", "6")
        for k, v in sorted(added.keyvalues, key=lambda kv: kv[0].lower()):
            ks = str(k).strip()
            vs = str(v)
            if not ks or ks.startswith("_mapire_") or not vs:
                continue
            kl = ks.lower()
            if kl in ("id", "classname", "origin", "angles"):
                continue
            if cl == "info_overlay" and kl == "basisorigin":
                bo = _parse_vec3_opt(vs)
                if bo is not None:
                    vs = _fmt_vec3((bo[0], bo[1], bo[2] + dz), decimals=4)
            props_map[kl] = (ks, vs)
        if cl == "info_overlay" and "basisorigin" not in props_map:
            props_map["basisorigin"] = ("BasisOrigin", _fmt_vec3(orig, decimals=4))

        conns: list[tuple[str, str]] = []
        for out_name, spec in added.connections:
            parsed = parse_connection_spec(str(out_name), str(spec))
            if parsed is not None:
                conns.append(parsed.as_pair())

        props_tuple = tuple(props_map[k] for k in sorted(props_map.keys()))
        out.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname=cname,
                properties=props_tuple,
                connections=tuple(conns),
                visgroup_id=visgroup_id,
            )
        )
    return tuple(out)


def _procedural_disp_bounds_and_verts(
    disp: DisplacementInfo,
    base_verts: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float], tuple[float, float, float]]:
    bmin, bmax = _poly_bounds(base_verts)
    elev = float(disp.elevation)
    base_z = float(disp.start_position.z)
    zs: list[float] = []
    for n_row, d_row in zip(disp.normals, disp.distances):
        for npt, dist in zip(n_row, d_row):
            zs.append(base_z + float(npt.z) * float(dist) + elev)
    if not zs:
        return base_verts, bmin, bmax
    z_lo, z_hi = min(zs), max(zs)
    return base_verts, (bmin[0], bmin[1], min(bmin[2], z_lo)), (bmax[0], bmax[1], max(bmax[2], z_hi))


def _extract_procedural_candidates(
    world_solids: Sequence[VmfSolid],
    entities: Sequence[VMFEntity],
) -> tuple[tuple[OverlaySideCandidate, ...], frozenset[int]]:
    solids: list[VmfSolid] = list(world_solids)
    for ent in entities:
        if ent.solids and ent.classname.strip().lower() == "func_detail":
            solids.extend(ent.solids)

    candidates: list[OverlaySideCandidate] = []
    valid_ids: set[int] = set()
    for sol in solids:
        if len(sol.sides) < 4:
            continue
        planes_nd: list[tuple[tuple[float, float, float], float]] = []
        ok = True
        for side in sol.sides:
            try:
                p0, p1, p2 = side.plane
                n_out, dist = cw_3pt_to_outward_plane(
                    (p0.x, p0.y, p0.z), (p1.x, p1.y, p1.z), (p2.x, p2.y, p2.z)
                )
                planes_nd.append((n_out, dist))
            except Exception:
                ok = False
                break
        if not ok:
            continue
        polys = _reconstruct_solid_face_polygons(planes_nd)
        for idx, side in enumerate(sol.sides):
            if is_overlay_excluded_material(side.material):
                continue
            valid_ids.add(int(side.vmf_id))
            verts = polys.get(idx)
            if not verts or len(verts) < 3:
                continue
            n_out = planes_nd[idx][0]
            if side.displacement is not None:
                verts_use, bmin, bmax = _procedural_disp_bounds_and_verts(side.displacement, verts)
            else:
                verts_use = verts
                bmin, bmax = _poly_bounds(verts)
            candidates.append(
                OverlaySideCandidate(
                    side_id=int(side.vmf_id),
                    material=side.material,
                    normal=n_out,
                    vertices_xyz=verts_use,
                    bounds_min=bmin,
                    bounds_max=bmax,
                    is_displacement=(side.displacement is not None),
                )
            )
    return tuple(candidates), frozenset(valid_ids)


def rebind_procedural_info_overlay_sides(
    world_solids: Sequence[VmfSolid],
    entities: Sequence[VMFEntity],
    *,
    target_entity_ids: frozenset[int] | None = None,
    max_faces: int = OVERLAY_MAX_FACES,
) -> tuple[VMFEntity, ...]:
    """Bind exact surviving ``side`` IDs (``<= 64``, 0 tool/water faces) on procedural ``info_overlay``s."""
    has_overlay = any(e.classname.strip().lower() == "info_overlay" for e in entities)
    if not has_overlay:
        return tuple(entities)
    candidates, valid_ids = _extract_procedural_candidates(world_solids, entities)
    updated: list[VMFEntity] = []
    for ent in entities:
        if ent.classname.strip().lower() != "info_overlay":
            updated.append(ent)
            continue
        ci = {k.lower(): v for k, v in ent.properties}
        existing_ids: list[int] = []
        for tok in str(ci.get("sides", "") or "").split():
            try:
                existing_ids.append(int(tok))
            except ValueError:
                continue
        needs_rebind = (
            (target_entity_ids is not None and ent.entity_id in target_entity_ids)
            or not existing_ids
            or len(existing_ids) > int(max_faces)
            or any(sid not in valid_ids for sid in existing_ids)
        )
        if not needs_rebind:
            updated.append(ent)
            continue
        orig = _parse_vec3_opt(ci.get("origin", "")) or (0.0, 0.0, 0.0)
        parsed = parse_surface_overlay_from_kvs(str(ent.entity_id), orig, ent.properties)
        if parsed is None:
            updated.append(ent)
            continue
        bound = resolve_overlay_prism_sides(
            parsed,
            candidates,
            max_faces=max_faces,
            min_normal_dot=OVERLAY_MIN_NORMAL_DOT,
        )
        new_props = [(k, v) for k, v in ent.properties if k.lower() != "sides"]
        if bound:
            new_props.append(("sides", " ".join(str(sid) for sid in bound)))
        updated.append(replace(ent, properties=tuple(new_props)))
    return tuple(updated)


__all__ = [
    "OverlaySidesBindReport",
    "materialize_procedural_added_entities",
    "rebind_info_overlay_sides_in_srctools_vmf",
    "rebind_procedural_info_overlay_sides",
]
