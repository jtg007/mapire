"""Pure-core deterministic scene inventory snapshots, 3D AABB diffs & sector counts.

Shared by ``tools/mcp_delta_tracker.py`` (Etappe 2B revision-delta & sector-focus transport)
and ``core/spatial_probe_cache.py`` (Etappe 2C exact ``old_aabb U new_aabb`` invalidation).
Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

from .agent_context import world_xy_to_minimap_sector
from .mprefab import extract_vmf_mprefabs
from .mprefab_collision import mprefab_instance_world_aabb
from .project_state import ProjectState
from .symmetry import SymmetryMode, measure_symmetry
from .terrain.heightfield import HeightField
from .vis_and_portal_guardian import (
    scan_vis_splitters_for_procedural,
    scan_vis_splitters_for_vmf,
)

AABB6 = tuple[float, float, float, float, float, float]


def normalize_aabb6(raw: Sequence[float]) -> AABB6:
    x0, y0, z0, x1, y1, z1 = (float(raw[i]) for i in range(6))
    return (min(x0, x1), min(y0, y1), min(z0, z1), max(x0, x1), max(y0, y1), max(z0, z1))


def aabb6_intersects(a: AABB6, b: AABB6, *, eps: float = 0.0) -> bool:
    return (
        a[0] <= b[3] + eps and a[3] >= b[0] - eps
        and a[1] <= b[4] + eps and a[4] >= b[1] - eps
        and a[2] <= b[5] + eps and a[5] >= b[2] - eps
    )


def union_aabb6(boxes: Sequence[AABB6]) -> AABB6 | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes), min(b[2] for b in boxes),
        max(b[3] for b in boxes), max(b[4] for b in boxes), max(b[5] for b in boxes),
    )


def _r2(v: float) -> float:
    return round(float(v), 2)


def _digest_item(data: Mapping[str, Any]) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _safe_hf_z(field: HeightField | None, x: float, y: float) -> float:
    if field is None:
        return 0.0
    cx = max(float(field.min_x_hu) + 1e-3, min(float(field.max_x_hu) - 1e-3, float(x)))
    cy = max(float(field.min_y_hu) + 1e-3, min(float(field.max_y_hu) - 1e-3, float(y)))
    return float(field.sample_world(cx, cy))


@dataclass(frozen=True)
class SceneItemRecord:
    """One tracked scene object with canonical compact payload, world 3D AABB, and digest."""

    key: str
    kind: str
    item_id: str
    data: dict[str, Any]
    bounds_hu: AABB6
    sector: str | None
    digest: str


@dataclass(frozen=True)
class SceneInventorySnapshot:
    """Immutable indexed snapshot of all trackable objects in a VMF or procedural scene."""

    scene_key: str
    scene_revision: int
    items: dict[str, SceneItemRecord]
    sector_counts: dict[str, int]
    bounds_xy: tuple[float, float, float, float]

    @property
    def item_count(self) -> int:
        return len(self.items)


def _make_record(
    kind: str,
    item_id: str,
    payload: dict[str, Any],
    bounds_hu: AABB6,
    bounds_xy: tuple[float, float, float, float],
    *,
    extra_digest: Any = None,
) -> SceneItemRecord:
    cx, cy = 0.5 * (bounds_hu[0] + bounds_hu[3]), 0.5 * (bounds_hu[1] + bounds_hu[4])
    sector = world_xy_to_minimap_sector(cx, cy, bounds_xy)
    full = dict(payload)
    full["id"], full["kind"] = item_id, kind
    if sector is not None:
        full["sector"] = sector
    dig_src: Mapping[str, Any] = full if extra_digest is None else {"p": full, "x": extra_digest}
    return SceneItemRecord(
        key=f"{kind}:{item_id}", kind=kind, item_id=item_id,
        data=full, bounds_hu=bounds_hu, sector=sector, digest=_digest_item(dig_src),
    )


def _count_sectors(items: Mapping[str, SceneItemRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in items.values():
        sec = rec.sector or "?"
        counts[sec] = counts.get(sec, 0) + 1
    return dict(sorted(counts.items()))


def _index_brushes_and_entities(
    brushes: Sequence[Any],
    brush_entities: Sequence[Any],
    bounds_xy: tuple[float, float, float, float],
    items: dict[str, SceneItemRecord],
) -> None:
    brush_aabbs: dict[str, AABB6] = {}
    brushes_by_ent: dict[str, list[str]] = {}
    for br in brushes:
        aabb = normalize_aabb6((*br.bounds_min, *br.bounds_max))
        brush_aabbs[br.brush_id] = aabb
        payload: dict[str, Any] = {
            "target_class": br.target_class, "physics_class": br.physics_class,
            "origin_hu": [_r2(v) for v in br.origin],
            "bounds_min_hu": [_r2(v) for v in br.bounds_min], "bounds_max_hu": [_r2(v) for v in br.bounds_max],
            "face_count": int(br.face_count),
        }
        if br.brush_entity_id:
            payload["brush_entity_id"] = br.brush_entity_id
            brushes_by_ent.setdefault(br.brush_entity_id, []).append(br.brush_id)
        f_sig = [[_r2(f.normal[0]), _r2(f.normal[1]), _r2(f.normal[2]), _r2(f.dist), str(f.material).lower()] for f in br.faces]
        rec = _make_record("convex_brush", br.brush_id, payload, aabb, bounds_xy, extra_digest=f_sig)
        items[rec.key] = rec
    for be in brush_entities:
        member_ids = sorted(brushes_by_ent.get(be.brush_entity_id, ()))
        be_box = union_aabb6([brush_aabbs[bid] for bid in member_ids if bid in brush_aabbs])
        if be.origin_hu is not None:
            ox, oy, oz = float(be.origin_hu[0]), float(be.origin_hu[1]), float(be.origin_hu[2])
        elif be_box is not None:
            ox, oy, oz = 0.5 * (be_box[0] + be_box[3]), 0.5 * (be_box[1] + be_box[4]), 0.5 * (be_box[2] + be_box[5])
        else:
            ox, oy, oz = 0.0, 0.0, 0.0
        aabb_be = be_box if be_box is not None else (ox - 32.0, oy - 32.0, oz - 32.0, ox + 32.0, oy + 32.0, oz + 32.0)
        rec = _make_record(
            "brush_entity", be.brush_entity_id,
            {"classname": be.classname, "targetname": be.targetname, "origin_hu": [_r2(ox), _r2(oy), _r2(oz)], "brush_ids": member_ids},
            aabb_be, bounds_xy, extra_digest=list(getattr(be, "properties", ())),
        )
        items[rec.key] = rec


def build_vmf_inventory_snapshot(
    backend: Any,
    *,
    scene_revision: int,
    document_path: str | None = None,
) -> SceneInventorySnapshot:
    """Index active VMF entities, mprefabs, convex brushes, brush entities, block volumes, and displacements."""

    b = backend.surface.bounds
    bounds_xy = (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
    scene_key = f"vmf:{document_path or backend.base_data.scene_name}"
    items: dict[str, SceneItemRecord] = {}

    for obj in backend.objects.active_objects():
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        bmin, bmax = getattr(obj, "bounds_min", None), getattr(obj, "bounds_max", None)
        if bmin is not None and bmax is not None:
            sc = max(0.25, float(getattr(obj, "scale", 1.0)))
            aabb = normalize_aabb6((
                ox + float(bmin[0]) * sc, oy + float(bmin[1]) * sc, oz + float(bmin[2]) * sc,
                ox + float(bmax[0]) * sc, oy + float(bmax[1]) * sc, oz + float(bmax[2]) * sc,
            ))
        else:
            aabb = (ox - 24.0, oy - 24.0, oz - 16.0, ox + 24.0, oy + 24.0, oz + 64.0)
        payload: dict[str, Any] = {
            "classname": obj.classname,
            "origin_hu": [_r2(ox), _r2(oy), _r2(oz)],
            "angles": [_r2(obj.angles[0]), _r2(obj.angles[1]), _r2(obj.angles[2])],
        }
        if obj.model:
            payload["model"] = obj.model
        sc_val = round(float(getattr(obj, "scale", 1.0)), 2)
        if abs(sc_val - 1.0) > 1e-4:
            payload["scale"] = sc_val
        rec = _make_record("entity", str(obj.object_id), payload, aabb, bounds_xy, extra_digest=list(getattr(obj, "kv", ())))
        items[rec.key] = rec

    ov = backend.overlay
    for mp in extract_vmf_mprefabs(ov):
        aabb = mprefab_instance_world_aabb(
            mp.bounds_min_hu, mp.bounds_max_hu, mp.origin, float(mp.angles[1]), scale=float(mp.scale)
        )
        rec = _make_record(
            "mprefab", mp.instance_id,
            {"asset_id": mp.asset_id, "origin_hu": [_r2(v) for v in mp.origin], "yaw_degrees": round(float(mp.angles[1]) % 360.0, 2), "scale": round(float(mp.scale), 2), "solid": bool(mp.solid)},
            aabb, bounds_xy,
        )
        items[rec.key] = rec

    _index_brushes_and_entities(
        getattr(ov, "convex_brushes", ()),
        getattr(ov, "brush_entities", ()),
        bounds_xy,
        items,
    )

    for vol in ov.block_volumes():
        rec = _make_record(
            "block_volume", vol.volume_id,
            {"zone_kind": vol.resolved_zone_kind.value, "bounds_min_hu": [_r2(v) for v in vol.bounds_min], "bounds_max_hu": [_r2(v) for v in vol.bounds_max]},
            normalize_aabb6((*vol.bounds_min, *vol.bounds_max)), bounds_xy,
        )
        items[rec.key] = rec

    disp_deltas = getattr(ov, "displacement_deltas", ())
    if disp_deltas:
        patches_by_side = {int(p.side_id): p for p in getattr(backend.base_data, "displacement_patches", ())}
        for delta in disp_deltas:
            sid = int(delta.get("side_id", -1))
            patch = patches_by_side.get(sid)
            if patch is not None and getattr(patch, "world_positions", None) is not None:
                pts = patch.world_positions
                dz_vals = delta.get("dz") or ()
                vals = dz_vals.values() if isinstance(dz_vals, Mapping) else dz_vals
                max_dz = max((abs(float(v)) for v in vals), default=0.0)
                dbox = normalize_aabb6((
                    float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min()) - max_dz - 32.0,
                    float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max()) + max_dz + 32.0,
                ))
                rec = _make_record("displacement_patch", str(sid), {"side_id": sid, "delta": delta}, dbox, bounds_xy)
                items[rec.key] = rec
    for sid in getattr(ov, "replaced_world_solid_ids", ()):
        snap = backend.base_solid_by_id(int(sid)) if hasattr(backend, "base_solid_by_id") else None
        sbox = normalize_aabb6((*snap.bounds_min, *snap.bounds_max)) if snap is not None else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        rec = _make_record("replaced_solid", str(int(sid)), {"solid_id": int(sid)}, sbox, bounds_xy)
        items[rec.key] = rec
    return SceneInventorySnapshot(scene_key=scene_key, scene_revision=int(scene_revision), items=items, sector_counts=_count_sectors(items), bounds_xy=bounds_xy)


def build_procedural_inventory_snapshot(
    state: ProjectState,
    heightfield: HeightField | None,
    *,
    scene_revision: int,
    document_path: str | None = None,
    pockets: Sequence[Mapping[str, Any]] = (),
) -> SceneInventorySnapshot:
    """Index procedural props, structures, mprefabs, convex brushes, zones, added entities, and sculpt strokes."""

    hw, hh = 0.5 * float(state.map_width_hu), 0.5 * float(state.map_height_hu)
    bounds_xy = (-hw, hw, -hh, hh)
    scene_key = f"proc:{document_path or state.map_name}:{state.seed}"
    items: dict[str, SceneItemRecord] = {}
    dmap = {d.asset_id: d for d in state.mprefab_definitions}

    for prop in state.manual_props:
        gz, sc = _safe_hf_z(heightfield, prop.x, prop.y) + float(prop.z_offset_hu), max(0.25, float(getattr(prop, "scale", 1.0)))
        hr = 64.0 * sc
        rec = _make_record("prop", prop.prop_id, {"kind_id": prop.kind_id, "model": prop.model_path, "origin_hu": [_r2(prop.x), _r2(prop.y), _r2(gz)], "yaw_degrees": round(float(prop.yaw_degrees) % 360.0, 2), "scale": round(sc, 2)}, (prop.x - hr, prop.y - hr, gz, prop.x + hr, prop.y + hr, gz + 160.0 * sc), bounds_xy)
        items[rec.key] = rec
    for st in state.structures:
        gz, rad = _safe_hf_z(heightfield, st.x, st.y) + float(st.z_offset_hu), max(float(st.length_hu), float(st.width_hu)) * 0.5
        rec = _make_record("structure", st.structure_id, {"structure_kind": st.kind.value, "origin_hu": [_r2(st.x), _r2(st.y), _r2(gz)], "yaw_degrees": round(float(st.yaw_degrees) % 360.0, 2), "size_hu": [_r2(st.length_hu), _r2(st.width_hu), _r2(st.height_hu)]}, (st.x - rad, st.y - rad, gz, st.x + rad, st.y + rad, gz + float(st.height_hu)), bounds_xy)
        items[rec.key] = rec
    for mp in state.mprefab_instances:
        gz = _safe_hf_z(heightfield, mp.x, mp.y) + float(mp.z_offset_hu)
        defn, sc = dmap.get(mp.asset_id), float(getattr(mp, "scale", 1.0))
        aabb = mprefab_instance_world_aabb(defn.bounds_min_hu, defn.bounds_max_hu, (mp.x, mp.y, gz), mp.yaw_degrees, scale=sc) if defn is not None else (mp.x - 128.0 * sc, mp.y - 128.0 * sc, gz, mp.x + 128.0 * sc, mp.y + 128.0 * sc, gz + 256.0 * sc)
        rec = _make_record("mprefab", mp.instance_id, {"asset_id": mp.asset_id, "origin_hu": [_r2(mp.x), _r2(mp.y), _r2(gz)], "yaw_degrees": round(float(mp.yaw_degrees) % 360.0, 2), "scale": round(sc, 2), "solid": bool(mp.solid)}, aabb, bounds_xy)
        items[rec.key] = rec
    _index_brushes_and_entities(state.convex_brushes, getattr(state, "brush_entities", ()), bounds_xy, items)

    for ent in getattr(state, "added_entities", ()):
        ox, oy, oz = float(ent.origin[0]), float(ent.origin[1]), float(ent.origin[2])
        rec = _make_record(
            "entity", ent.entity_id,
            {"classname": ent.classname, "origin_hu": [_r2(ox), _r2(oy), _r2(oz)], "angles": [_r2(v) for v in ent.angles], "model": ent.model or None},
            (ox - 24.0, oy - 24.0, oz - 16.0, ox + 24.0, oy + 24.0, oz + 64.0), bounds_xy, extra_digest=list(getattr(ent, "keyvalues", ())),
        )
        items[rec.key] = rec

    for mz in state.map_zones:
        if not mz.points:
            continue
        xs, ys = [float(p.x) for p in mz.points], [float(p.y) for p in mz.points]
        cz = _safe_hf_z(heightfield, sum(xs) / len(xs), sum(ys) / len(ys))
        z0 = float(mz.z_min_hu) if mz.z_min_hu is not None else cz - 64.0
        z1 = float(mz.z_max_hu) if mz.z_max_hu is not None else cz + 384.0
        rec = _make_record("map_zone", mz.zone_id, {"zone_kind": mz.kind.value, "team": mz.team, "label": mz.label}, normalize_aabb6((min(xs), min(ys), z0, max(xs), max(ys), z1)), bounds_xy)
        items[rec.key] = rec

    for idx, stroke in enumerate(state.terrain_settings.sculpt_strokes):
        if not stroke.points:
            continue
        xs, ys = [float(p.x) for p in stroke.points], [float(p.y) for p in stroke.points]
        r, cz = max(64.0, float(stroke.radius_hu)), _safe_hf_z(heightfield, sum(xs) / len(xs), sum(ys) / len(ys))
        s_extra = [stroke.target_height_hu, stroke.falloff.value, [[_r2(p.x), _r2(p.y)] for p in stroke.points]]
        rec = _make_record(
            "sculpt_stroke", f"stroke_{idx}",
            {"sculpt_kind": stroke.kind.value, "radius_hu": _r2(r), "strength": _r2(stroke.strength), "n_pts": len(stroke.points)},
            normalize_aabb6((min(xs) - r, min(ys) - r, cz - 512.0, max(xs) + r, max(ys) + r, cz + 512.0)), bounds_xy, extra_digest=s_extra,
        )
        items[rec.key] = rec
    for idx, ws in enumerate(state.terrain_settings.walkability_brush_strokes):
        if not ws.points:
            continue
        xs, ys = [float(p.x) for p in ws.points], [float(p.y) for p in ws.points]
        r, cz = max(64.0, float(ws.radius_hu)), _safe_hf_z(heightfield, sum(xs) / len(xs), sum(ys) / len(ys))
        rec = _make_record(
            "walk_stroke", f"wstroke_{idx}", {"blocked": bool(ws.blocked), "radius_hu": _r2(r), "raise_terrain": bool(ws.raise_terrain)},
            normalize_aabb6((min(xs) - r, min(ys) - r, cz - 256.0, max(xs) + r, max(ys) + r, cz + 512.0)), bounds_xy,
            extra_digest=[[_r2(p.x), _r2(p.y)] for p in ws.points],
        )
        items[rec.key] = rec

    for p in pockets:
        sid, orig = str(p.get("slot_id") or ""), p.get("origin_hu") or {}
        if not sid or not isinstance(orig, Mapping):
            continue
        px, py, pz = float(orig.get("x", 0.0)), float(orig.get("y", 0.0)), float(orig.get("z", 0.0))
        dims = p.get("dimensions_hu") or {}
        hw_p, hd_p = max(64.0, 0.5 * float(dims.get("width", 256.0))), max(64.0, 0.5 * float(dims.get("depth", 256.0)))
        rec = _make_record("pocket", sid, dict(p), (px - hw_p, py - hd_p, pz - 32.0, px + hw_p, py + hd_p, pz + 256.0), bounds_xy)
        items[rec.key] = rec

    return SceneInventorySnapshot(
        scene_key=scene_key, scene_revision=int(scene_revision),
        items=items, sector_counts=_count_sectors(items), bounds_xy=bounds_xy,
    )


def _rank_class_counts(counts: Mapping[str, int], *, max_classes: int = 20) -> dict[str, int]:
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ranked) <= max_classes:
        return dict(ranked)
    top = dict(ranked[:max_classes])
    top["_other_classes"] = sum(v for _, v in ranked[max_classes:])
    return top


def summarize_vmf_inventory_counts(backend: Any, *, max_classes: int = 20) -> dict[str, Any]:
    """Compute exact ``sector_counts``, ``class_summary`` & ``total_item_count`` with zero SHA-1 hashing."""
    b = backend.surface.bounds
    bounds_xy = (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
    sectors: dict[str, int] = {}
    classes: dict[str, int] = {}
    total = 0

    def _add(cx: float, cy: float, cls_name: str) -> None:
        nonlocal total
        sec = world_xy_to_minimap_sector(cx, cy, bounds_xy) or "?"
        sectors[sec] = sectors.get(sec, 0) + 1
        classes[cls_name] = classes.get(cls_name, 0) + 1
        total += 1

    for obj in backend.objects.active_objects():
        ox, oy = float(obj.origin[0]), float(obj.origin[1])
        bmin, bmax = getattr(obj, "bounds_min", None), getattr(obj, "bounds_max", None)
        if bmin is not None and bmax is not None:
            sc = max(0.25, float(getattr(obj, "scale", 1.0)))
            cx = ox + 0.5 * (float(bmin[0]) + float(bmax[0])) * sc
            cy = oy + 0.5 * (float(bmin[1]) + float(bmax[1])) * sc
        else:
            cx, cy = ox, oy
        _add(cx, cy, str(obj.classname or "entity"))

    ov = backend.overlay
    for mp in extract_vmf_mprefabs(ov):
        aabb = mprefab_instance_world_aabb(
            mp.bounds_min_hu, mp.bounds_max_hu, mp.origin, float(mp.angles[1]), scale=float(mp.scale)
        )
        _add(0.5 * (aabb[0] + aabb[3]), 0.5 * (aabb[1] + aabb[4]), "mprefab")

    brush_centers: dict[str, tuple[float, float, float, float]] = {}
    brushes_by_ent: dict[str, list[str]] = {}
    for br in getattr(ov, "convex_brushes", ()):
        bx0, bx1 = min(float(br.bounds_min[0]), float(br.bounds_max[0])), max(float(br.bounds_min[0]), float(br.bounds_max[0]))
        by0, by1 = min(float(br.bounds_min[1]), float(br.bounds_max[1])), max(float(br.bounds_min[1]), float(br.bounds_max[1]))
        brush_centers[br.brush_id] = (bx0, by0, bx1, by1)
        if br.brush_entity_id:
            brushes_by_ent.setdefault(br.brush_entity_id, []).append(br.brush_id)
        _add(0.5 * (bx0 + bx1), 0.5 * (by0 + by1), "convex_brush")

    for be in getattr(ov, "brush_entities", ()):
        mboxes = [brush_centers[bid] for bid in brushes_by_ent.get(be.brush_entity_id, ()) if bid in brush_centers]
        if mboxes:
            cx = 0.5 * (min(m[0] for m in mboxes) + max(m[2] for m in mboxes))
            cy = 0.5 * (min(m[1] for m in mboxes) + max(m[3] for m in mboxes))
        elif be.origin_hu is not None:
            cx, cy = float(be.origin_hu[0]), float(be.origin_hu[1])
        else:
            cx, cy = 0.0, 0.0
        _add(cx, cy, str(be.classname or "brush_entity"))

    for vol in ov.block_volumes():
        _add(0.5 * (float(vol.bounds_min[0]) + float(vol.bounds_max[0])), 0.5 * (float(vol.bounds_min[1]) + float(vol.bounds_max[1])), "block_volume")

    disp_deltas = getattr(ov, "displacement_deltas", ())
    if disp_deltas:
        patches_by_side = {int(p.side_id): p for p in getattr(backend.base_data, "displacement_patches", ())}
        for delta in disp_deltas:
            patch = patches_by_side.get(int(delta.get("side_id", -1)))
            if patch is not None and getattr(patch, "world_positions", None) is not None:
                pts = patch.world_positions
                _add(0.5 * (float(pts[:, 0].min()) + float(pts[:, 0].max())), 0.5 * (float(pts[:, 1].min()) + float(pts[:, 1].max())), "displacement_patch")

    for sid in getattr(ov, "replaced_world_solid_ids", ()):
        snap = backend.base_solid_by_id(int(sid)) if hasattr(backend, "base_solid_by_id") else None
        if snap is not None:
            cx = 0.5 * (float(snap.bounds_min[0]) + float(snap.bounds_max[0]))
            cy = 0.5 * (float(snap.bounds_min[1]) + float(snap.bounds_max[1]))
        else:
            cx, cy = 0.0, 0.0
        _add(cx, cy, "replaced_solid")

    return {
        "sector_counts": dict(sorted(sectors.items())),
        "class_summary": _rank_class_counts(classes, max_classes=max_classes),
        "total_item_count": total,
    }


def summarize_procedural_inventory_counts(
    state: ProjectState,
    *,
    pockets: Sequence[Mapping[str, Any]] = (),
    max_classes: int = 20,
) -> dict[str, Any]:
    """Compute exact procedural ``sector_counts``, ``class_summary`` & ``total_item_count`` with zero SHA-1 hashing."""
    hw, hh = 0.5 * float(state.map_width_hu), 0.5 * float(state.map_height_hu)
    bounds_xy = (-hw, hw, -hh, hh)
    sectors: dict[str, int] = {}
    classes: dict[str, int] = {}
    total = 0

    def _add(cx: float, cy: float, cls_name: str) -> None:
        nonlocal total
        sec = world_xy_to_minimap_sector(cx, cy, bounds_xy) or "?"
        sectors[sec] = sectors.get(sec, 0) + 1
        classes[cls_name] = classes.get(cls_name, 0) + 1
        total += 1

    dmap = {d.asset_id: d for d in state.mprefab_definitions}
    for prop in state.manual_props:
        _add(float(prop.x), float(prop.y), "prop")
    for st in state.structures:
        _add(float(st.x), float(st.y), "structure")
    for mp in state.mprefab_instances:
        defn, sc = dmap.get(mp.asset_id), float(getattr(mp, "scale", 1.0))
        if defn is not None:
            aabb = mprefab_instance_world_aabb(defn.bounds_min_hu, defn.bounds_max_hu, (mp.x, mp.y, 0.0), mp.yaw_degrees, scale=sc)
            _add(0.5 * (aabb[0] + aabb[3]), 0.5 * (aabb[1] + aabb[4]), "mprefab")
        else:
            _add(float(mp.x), float(mp.y), "mprefab")
    brush_centers: dict[str, tuple[float, float, float, float]] = {}
    brushes_by_ent: dict[str, list[str]] = {}
    for br in state.convex_brushes:
        bx0, bx1 = min(float(br.bounds_min[0]), float(br.bounds_max[0])), max(float(br.bounds_min[0]), float(br.bounds_max[0]))
        by0, by1 = min(float(br.bounds_min[1]), float(br.bounds_max[1])), max(float(br.bounds_min[1]), float(br.bounds_max[1]))
        brush_centers[br.brush_id] = (bx0, by0, bx1, by1)
        if br.brush_entity_id:
            brushes_by_ent.setdefault(br.brush_entity_id, []).append(br.brush_id)
        _add(0.5 * (bx0 + bx1), 0.5 * (by0 + by1), "convex_brush")
    for be in getattr(state, "brush_entities", ()):
        mboxes = [brush_centers[bid] for bid in brushes_by_ent.get(be.brush_entity_id, ()) if bid in brush_centers]
        if mboxes:
            cx, cy = 0.5 * (min(m[0] for m in mboxes) + max(m[2] for m in mboxes)), 0.5 * (min(m[1] for m in mboxes) + max(m[3] for m in mboxes))
        elif be.origin_hu is not None:
            cx, cy = float(be.origin_hu[0]), float(be.origin_hu[1])
        else:
            cx, cy = 0.0, 0.0
        _add(cx, cy, str(be.classname or "brush_entity"))
    for ent in getattr(state, "added_entities", ()):
        _add(float(ent.origin[0]), float(ent.origin[1]), str(ent.classname or "entity"))
    for mz in state.map_zones:
        if mz.points:
            xs, ys = [float(p.x) for p in mz.points], [float(p.y) for p in mz.points]
            _add(0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), "map_zone")
    for stroke in state.terrain_settings.sculpt_strokes:
        if stroke.points:
            xs, ys = [float(p.x) for p in stroke.points], [float(p.y) for p in stroke.points]
            _add(0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), "sculpt_stroke")
    for ws in state.terrain_settings.walkability_brush_strokes:
        if ws.points:
            xs, ys = [float(p.x) for p in ws.points], [float(p.y) for p in ws.points]
            _add(0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), "walk_stroke")
    for p in pockets:
        sid, orig = str(p.get("slot_id") or ""), p.get("origin_hu") or {}
        if sid and isinstance(orig, Mapping):
            _add(float(orig.get("x", 0.0)), float(orig.get("y", 0.0)), "pocket")
    return {
        "sector_counts": dict(sorted(sectors.items())),
        "class_summary": _rank_class_counts(classes, max_classes=max_classes),
        "total_item_count": total,
    }


def serialize_snapshot_items(snapshot: SceneInventorySnapshot) -> list[dict[str, Any]]:
    """Serialize snapshot items compactly for localhost live-bridge transport."""
    return [
        {"key": r.key, "kind": r.kind, "item_id": r.item_id, "data": r.data, "bounds_hu": [_r2(v) for v in r.bounds_hu], "sector": r.sector, "digest": r.digest}
        for r in snapshot.items.values()
    ]


def deserialize_snapshot_items(
    raw_items: Sequence[Mapping[str, Any]],
    *,
    scene_key: str,
    scene_revision: int,
    bounds_xy: tuple[float, float, float, float] = (-12288.0, 12288.0, -12288.0, 12288.0),
) -> SceneInventorySnapshot:
    """Reconstruct a :class:`SceneInventorySnapshot` from serialized bridge items."""
    items: dict[str, SceneItemRecord] = {}
    for entry in raw_items:
        key = str(entry.get("key") or "")
        if not key:
            continue
        rec = SceneItemRecord(
            key=key,
            kind=str(entry.get("kind") or "entity"),
            item_id=str(entry.get("item_id") or ""),
            data=dict(entry.get("data") or {}),
            bounds_hu=normalize_aabb6(entry.get("bounds_hu") or (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            sector=entry.get("sector"),
            digest=str(entry.get("digest") or ""),
        )
        items[key] = rec
    return SceneInventorySnapshot(
        scene_key=scene_key, scene_revision=int(scene_revision),
        items=items, sector_counts=_count_sectors(items), bounds_xy=bounds_xy,
    )


def diff_inventory_snapshots(
    before: SceneInventorySnapshot,
    after: SceneInventorySnapshot,
    *,
    focus_bounds_hu: AABB6 | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], AABB6 | None]:
    """Compute exact ``(added, modified, removed_ids, touched_bounds_hu)`` across two revisions."""
    added: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    removed_ids: list[str] = []
    touched_boxes: list[AABB6] = []

    for key in sorted(after.items.keys()):
        cur, prev = after.items[key], before.items.get(key)
        if prev is None:
            touched_boxes.append(cur.bounds_hu)
            if focus_bounds_hu is None or aabb6_intersects(cur.bounds_hu, focus_bounds_hu):
                added.append(cur.data)
        elif prev.digest != cur.digest:
            touched_boxes.extend((prev.bounds_hu, cur.bounds_hu))
            if focus_bounds_hu is None or aabb6_intersects(prev.bounds_hu, focus_bounds_hu) or aabb6_intersects(cur.bounds_hu, focus_bounds_hu):
                modified.append(cur.data)

    for key in sorted(before.items.keys()):
        if key not in after.items:
            prev = before.items[key]
            touched_boxes.append(prev.bounds_hu)
            if focus_bounds_hu is None or aabb6_intersects(prev.bounds_hu, focus_bounds_hu):
                removed_ids.append(key)

    return added, modified, removed_ids, union_aabb6(touched_boxes)


def compute_vis_and_symmetry_metrics(
    *,
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
) -> tuple[int, bool]:
    """Return ``(vis_splitter_count, symmetry_ok)`` for compact batch receipt telemetry."""
    if vmf_backend is not None:
        vis_cnt = len(scan_vis_splitters_for_vmf(vmf_backend).findings)
        return vis_cnt, True
    if project_state is not None:
        vis_cnt = len(scan_vis_splitters_for_procedural(project_state).findings)
        sym_ok = True
        if project_state.symmetry_mode is not SymmetryMode.OFF:
            sym_ok = bool(measure_symmetry(project_state, project_state.symmetry_mode).is_symmetric)
        return vis_cnt, sym_ok
    return 0, True


def build_batch_receipt_summary(
    *,
    execution_mode: str,
    workflow: str,
    summary: str,
    step_results: Sequence[Mapping[str, Any]],
    before_snap: SceneInventorySnapshot,
    after_snap: SceneInventorySnapshot,
    before_vis: int,
    after_vis: int,
    symmetry_ok: bool,
    revision_id: str | None = None,
) -> dict[str, Any]:
    """Assemble the canonical batch receipt telemetry payload from before/after snapshots."""
    added, modified, removed_ids, touched = diff_inventory_snapshots(before_snap, after_snap)
    out: dict[str, Any] = {
        "ok": True,
        "execution_mode": execution_mode,
        "workflow": workflow,
        "summary": summary,
        "undo_steps_added": 1,
        "operation_count": len(step_results),
        "applied_op_count": len(step_results),
        "scene_revision": int(after_snap.scene_revision),
        "created_ids": [str(it.get("id") or "") for it in added if it.get("id")],
        "modified_ids": [str(it.get("id") or "") for it in modified if it.get("id")],
        "deleted_ids": [rid.split(":", 1)[1] if ":" in rid else rid for rid in removed_ids],
        "touched_bounds_hu": [_r2(v) for v in touched] if touched is not None else None,
        "symmetry_ok": bool(symmetry_ok),
        "vis_splitter_delta": int(after_vis - before_vis),
        "results": list(step_results),
    }
    if revision_id is not None:
        out["revision_id"] = revision_id
    return out


__all__ = [
    "AABB6",
    "SceneInventorySnapshot",
    "SceneItemRecord",
    "aabb6_intersects",
    "build_batch_receipt_summary",
    "build_procedural_inventory_snapshot",
    "build_vmf_inventory_snapshot",
    "compute_vis_and_symmetry_metrics",
    "deserialize_snapshot_items",
    "diff_inventory_snapshots",
    "normalize_aabb6",
    "serialize_snapshot_items",
    "summarize_procedural_inventory_counts",
    "summarize_vmf_inventory_counts",
    "union_aabb6",
]
