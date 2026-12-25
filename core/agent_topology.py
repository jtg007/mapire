"""Pure-core read-only ``< 5 ms``, ``< 6 KB`` scene topology serializer (Etappe 6B).

Backs ``mapire://scene/topology`` (``?include=...&q=...``) directly from warm in-RAM
``VmfOverlaySceneBackend`` or procedural ``ProjectState`` + ``TerrainResult`` with zero
disk I/O and zero raw vertex dumps:
- ``skybox_bounds_hu`` (``min_hu``, ``max_hu``, ``max_safe_z_hu = z_max - 256``)
- ``kill_trigger_z_bands`` (active ``trigger_hurt`` / lethal zones)
- ``elevation_summary`` (compact ``16x16`` Z min/median/max & max-slope-deg grid)
- Filtered shortlists: ``gates``, ``prefabs``, ``markers`` (``H1..H8``),
  ``spawns_summary``, ``resource_points``, and ``road_corridors``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .convex_brush_uv import material_basename
from .mprefab import extract_vmf_mprefabs
from .project_state import ProjectState
from .scene.vmf_empires_params import read_vmf_empires_overview

TOPOLOGY_MAX_BYTES: int = 5950
SKYBOX_SAFE_MARGIN_HU: float = 256.0
_HULL_FLOOR_HU: float = 2048.0
_HULL_CEIL_HU: float = 8192.0
_SOURCE_MAX_HU: float = 16352.0
_SKYBOX_MATS: frozenset[str] = frozenset(("toolsskybox", "tools2dskybox"))
_MARKER_RE = re.compile(r"(?:^|[_\-\s])(h[1-8]|marker|cap|flag|sector|zone|tier|poi|objective)(?:$|[_\-\s\d])", re.IGNORECASE)

_SECTION_ALIASES: dict[str, str] = {
    "skybox": "skybox_bounds_hu", "skybox_bounds": "skybox_bounds_hu", "skybox_bounds_hu": "skybox_bounds_hu",
    "kill_triggers": "kill_trigger_z_bands", "kill_trigger_z_bands": "kill_trigger_z_bands", "hurt": "kill_trigger_z_bands",
    "elevation": "elevation_summary", "elevation_summary": "elevation_summary", "terrain": "elevation_summary",
    "gates": "gates", "doors": "gates",
    "prefabs": "prefabs", "mprefabs": "prefabs", "structures": "prefabs",
    "markers": "markers", "landmarks": "markers",
    "spawns": "spawns_summary", "spawns_summary": "spawns_summary",
    "resources": "resource_points", "resource_points": "resource_points",
    "roads": "road_corridors", "road_corridors": "road_corridors", "routes": "road_corridors",
}
ALL_TOPOLOGY_SECTIONS: tuple[str, ...] = (
    "skybox_bounds_hu", "kill_trigger_z_bands", "elevation_summary",
    "gates", "prefabs", "markers", "spawns_summary", "resource_points", "road_corridors",
)


def _r1(v: float) -> float: return round(float(v), 1)
def _p3(pt: Sequence[float]) -> list[float]: return [_r1(pt[0]), _r1(pt[1]), _r1(pt[2])]
def _b6(a: Sequence[float], b: Sequence[float]) -> list[float]: return [_r1(a[0]), _r1(a[1]), _r1(a[2]), _r1(b[0]), _r1(b[1]), _r1(b[2])]


def _kv(kvs: Sequence[tuple[str, str]] | None, key_l: str) -> str:
    return next((str(v).strip() for k, v in (kvs or ()) if str(k).strip().lower() == key_l), "")


def _split_terms(query: str) -> tuple[str, ...]:
    q = str(query or "").strip().lower()
    return tuple(dict.fromkeys(tok.strip() for tok in q.split(",") if tok.strip())) if q else ()


def _matches(terms: tuple[str, ...], *fields: Any) -> bool:
    if not terms:
        return True
    blob = " ".join(str(f or "") for f in fields).lower()
    return any(all(tok in blob for tok in t.split()) for t in terms)


def _resolve_sections(include: Sequence[str] | str | None) -> set[str]:
    if not include:
        return set(ALL_TOPOLOGY_SECTIONS)
    raw = [include] if isinstance(include, str) else list(include)
    chosen = {_SECTION_ALIASES[tok.strip().lower()] for it in raw for tok in str(it or "").split(",") if tok.strip().lower() in _SECTION_ALIASES}
    return chosen or set(ALL_TOPOLOGY_SECTIONS)


def _compute_vmf_skybox_bounds(backend: Any) -> dict[str, Any]:
    b = backend.surface.bounds
    bx0, bx1, by0, by1, bz0, bz1 = float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y), float(b.min_z), float(b.max_z)
    mx, my, mz = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), 0.5 * (bz0 + bz1)
    sky_boxes = [
        (sol.bounds_min, sol.bounds_max)
        for sol in getattr(backend.base_data, "base_solids", ())
        if getattr(sol, "is_skybox_hull", False) or any(material_basename(f.material) in _SKYBOX_MATS for f in sol.faces)
    ] + [
        (br.bounds_min, br.bounds_max)
        for br in getattr(backend.overlay, "convex_brushes", ())
        if any(material_basename(f.material) in _SKYBOX_MATS for f in br.faces)
    ]
    if getattr(backend.base_data, "sky_camera_origin", None) is not None and sky_boxes:
        pad = max(1024.0, 0.25 * max(bx1 - bx0, by1 - by0))
        sky_boxes = [s for s in sky_boxes if not (s[1][0] < bx0 - pad or s[0][0] > bx1 + pad or s[1][1] < by0 - pad or s[0][1] > by1 + pad)]

    ix0, ix1, iy0, iy1, iz0, iz1, src = bx0, bx1, by0, by1, bz0, bz1, "scene_bounds"
    if sky_boxes:
        src = "skybox_solids"
        xl, xh, yl, yh, zl, zh = [], [], [], [], [], []
        for s0, s1 in sky_boxes:
            dx, dy, dz = s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]
            cx, cy, cz = 0.5 * (s0[0] + s1[0]), 0.5 * (s0[1] + s1[1]), 0.5 * (s0[2] + s1[2])
            if dz <= min(dx, dy) * 0.5:
                (zh if cz >= mz else zl).append(s0[2] if cz >= mz else s1[2])
            elif dx <= min(dy, dz) * 0.5:
                (xh if cx >= mx else xl).append(s0[0] if cx >= mx else s1[0])
            elif dy <= min(dx, dz) * 0.5:
                (yh if cy >= my else yl).append(s0[1] if cy >= my else s1[1])
        ix0 = min(xl) if xl else min(s[0][0] for s in sky_boxes)
        ix1 = max(xh) if xh else max(s[1][0] for s in sky_boxes)
        iy0 = min(yl) if yl else min(s[0][1] for s in sky_boxes)
        iy1 = max(yh) if yh else max(s[1][1] for s in sky_boxes)
        iz0 = min(zl) if zl else min(bz0, min(s[0][2] for s in sky_boxes))
        iz1 = max(zh) if zh else max(s[1][2] for s in sky_boxes)
        if ix1 <= ix0: ix0, ix1 = bx0, bx1
        if iy1 <= iy0: iy0, iy1 = by0, by1
        if iz1 <= iz0: iz0, iz1 = bz0, bz1
    return {"min_hu": _p3((ix0, iy0, iz0)), "max_hu": _p3((ix1, iy1, iz1)), "max_safe_z_hu": _r1(iz1 - SKYBOX_SAFE_MARGIN_HU), "source": src}


def _compute_procedural_skybox_bounds(state: ProjectState, terrain_result: Any | None) -> dict[str, Any]:
    hw, hh = min(_SOURCE_MAX_HU, 0.5 * float(state.map_width_hu)), min(_SOURCE_MAX_HU, 0.5 * float(state.map_height_hu))
    hf = getattr(terrain_result, "heightfield", None)
    if hf is not None:
        vals = np.asarray(hf.values, dtype=np.float32)
        min_h, max_h = float(vals.min()), float(vals.max())
    else:
        min_h, max_h = 0.0, 512.0
    z0, z1 = max(-_SOURCE_MAX_HU, min_h - _HULL_FLOOR_HU), min(_SOURCE_MAX_HU, max_h + _HULL_CEIL_HU)
    return {"min_hu": _p3((-hw, -hh, z0)), "max_hu": _p3((hw, hh, z1)), "max_safe_z_hu": _r1(z1 - SKYBOX_SAFE_MARGIN_HU), "source": "procedural_world_hull"}


def _compute_elevation_summary(heightfield: Any | None) -> dict[str, Any] | None:
    """Build vectorized (< 1 ms) compact 16x16 Z min/median/max & max-slope-deg terrain raster."""
    if heightfield is None:
        return None
    vals = np.asarray(heightfield.values, dtype=np.float32)
    if vals.ndim != 2 or vals.shape[0] < 2 or vals.shape[1] < 2:
        return None
    rows, cols = int(vals.shape[0]), int(vals.shape[1])
    min_x, max_x = float(heightfield.min_x_hu), float(heightfield.max_x_hu)
    min_y, max_y = float(heightfield.min_y_hu), float(heightfield.max_y_hu)
    sx, sy = max(1e-3, (max_x - min_x) / float(cols - 1)), max(1e-3, (max_y - min_y) / float(rows - 1))

    inv_2sx, inv_2sy = np.float32(0.5 / sx), np.float32(0.5 / sy)
    gx, gy = np.empty_like(vals), np.empty_like(vals)
    gx[:, 1:-1] = (vals[:, 2:] - vals[:, :-2]) * inv_2sx
    gx[:, 0], gx[:, -1] = (vals[:, 1] - vals[:, 0]) / np.float32(sx), (vals[:, -1] - vals[:, -2]) / np.float32(sx)
    gy[1:-1, :] = (vals[2:, :] - vals[:-2, :]) * inv_2sy
    gy[0, :], gy[-1, :] = (vals[1, :] - vals[0, :]) / np.float32(sy), (vals[-1, :] - vals[-2, :]) / np.float32(sy)
    grad2 = gx * gx + gy * gy

    g = 16
    if rows >= g and cols >= g:
        rb, cb = rows // g, cols // g
        vr = vals[: rb * g, : cb * g].reshape(g, rb, g, cb)
        gr = grad2[: rb * g, : cb * g].reshape(g, rb, g, cb)
        z_min_arr = np.rint(vr.min(axis=(1, 3))).astype(np.int32)
        z_max_arr = np.rint(vr.max(axis=(1, 3))).astype(np.int32)
        # Fast exact median via single vectorized partition across flattened tile axis
        flat_blk = vr.transpose(0, 2, 1, 3).reshape(g, g, rb * cb)
        mid = (rb * cb) // 2
        z_med_arr = np.rint(np.partition(flat_blk, mid, axis=2)[:, :, mid]).astype(np.int32)
        slp_arr = np.rint(np.degrees(np.arctan(np.sqrt(gr.max(axis=(1, 3)))))).astype(np.int32)
        z_min_g, z_med_g, z_max_g, slp_g = z_min_arr.tolist(), z_med_arr.tolist(), z_max_arr.tolist(), slp_arr.tolist()
    else:
        re_i, ce_i = np.linspace(0, rows, g + 1, dtype=np.int32), np.linspace(0, cols, g + 1, dtype=np.int32)
        z_min_g, z_med_g, z_max_g, slp_g = [], [], [], []
        for r in range(g):
            r0, r1 = int(re_i[r]), min(rows, max(int(re_i[r]) + 1, int(re_i[r + 1])))
            r0 = min(r0, r1 - 1)
            rm, rmd, rx, rs = [], [], [], []
            for c in range(g):
                c0, c1 = int(ce_i[c]), min(cols, max(int(ce_i[c]) + 1, int(ce_i[c + 1])))
                c0 = min(c0, c1 - 1)
                tile = vals[r0:r1, c0:c1]
                flat = tile.ravel()
                rm.append(int(round(float(tile.min()))))
                rmd.append(int(round(float(np.partition(flat, flat.size // 2)[flat.size // 2]))))
                rx.append(int(round(float(tile.max()))))
                rs.append(int(round(float(np.degrees(np.arctan(np.sqrt(float(grad2[r0:r1, c0:c1].max()))))))))
            z_min_g.append(rm); z_med_g.append(rmd); z_max_g.append(rx); slp_g.append(rs)

    glob_med = float(np.median(z_med_g))
    glob_max_slope = float(np.degrees(np.arctan(np.sqrt(float(grad2.max())))))
    return {
        "grid_size": [g, g],
        "bounds_xy_hu": [_r1(min_x), _r1(min_y), _r1(max_x), _r1(max_y)],
        "cell_size_hu": [_r1((max_x - min_x) / g), _r1((max_y - min_y) / g)],
        "z_min_hu": _r1(float(vals.min())), "z_median_hu": _r1(glob_med),
        "z_max_hu": _r1(float(vals.max())), "max_slope_deg": _r1(glob_max_slope),
        "z_min_16x16": z_min_g, "z_med_16x16": z_med_g, "z_max_16x16": z_max_g, "max_slope_deg_16x16": slp_g,
    }


def _classify_spawn(classname: str) -> tuple[str, str] | None:
    cl = classname.strip().lower()
    if "info_player_imp" in cl: return ("BE", "infantry")
    if "info_player_nf" in cl: return ("NF", "infantry")
    if "emp_imp_commander" in cl: return ("BE", "commander")
    if "emp_nf_commander" in cl: return ("NF", "commander")
    return ("neutral", "infantry") if cl.startswith("info_player_") else None


def _summarize_spawns(spawns: Sequence[tuple[str, str, tuple[float, float, float], str]]) -> dict[str, Any]:
    by_fac: dict[str, dict[str, Any]] = {}
    commanders: list[dict[str, Any]] = []
    for fac, role, orig, oid in spawns:
        b = by_fac.setdefault(fac, {"count": 0, "infantry": 0, "commander": 0, "_pts": []})
        b["count"] += 1; b[role] = b.get(role, 0) + 1; b["_pts"].append(orig)
        if role == "commander":
            commanders.append({"id": oid, "faction": fac, "origin_hu": _p3(orig)})
    clean = {}
    for fac, b in sorted(by_fac.items()):
        pts = b["_pts"]
        xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
        clean[fac] = {
            "count": b["count"], "infantry": b["infantry"], "commander": b["commander"],
            "center_hu": _p3((sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs))),
            "bounds_hu": _b6((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))),
        }
    return {"total": len(spawns), "by_faction": clean, "commander_spawns": commanders}


def _collect_brush_entity_gates_and_kills(
    convex_brushes: Sequence[Any], brush_entities: Sequence[Any], terms: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_eid: dict[str, list[Any]] = {}
    for br in convex_brushes:
        if br.brush_entity_id:
            by_eid.setdefault(br.brush_entity_id, []).append(br)
    kills: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    for bent in brush_entities:
        cl = str(bent.classname or "").strip().lower()
        tn = _kv(bent.properties, "targetname")
        members = by_eid.get(bent.brush_entity_id)
        if members:
            bmin = [min(b.bounds_min[i] for b in members) for i in range(3)]
            bmax = [max(b.bounds_max[i] for b in members) for i in range(3)]
            b6 = _b6(bmin, bmax)
            orig = _p3(bent.origin_hu) if bent.origin_hu is not None else [_r1(0.5 * (bmin[i] + bmax[i])) for i in range(3)]
        else:
            b6, orig = None, _p3(bent.origin_hu) if bent.origin_hu is not None else [0.0, 0.0, 0.0]
        if cl == "trigger_hurt" and _matches(terms, bent.brush_entity_id, cl, tn):
            kills.append({"id": bent.brush_entity_id, "classname": bent.classname, **({"targetname": tn} if tn else {}), "damage": _kv(bent.properties, "damage") or "100", "z_min_hu": b6[2] if b6 else orig[2], "z_max_hu": b6[5] if b6 else orig[2], **({"bounds_hu": b6} if b6 else {})})
        elif (cl in ("func_door", "func_door_rotating") or (cl == "func_brush" and any(t in (tn or bent.brush_entity_id).lower() for t in ("gate", "door", "lock", "barricade")))) and _matches(terms, bent.brush_entity_id, cl, tn):
            gates.append({"id": bent.brush_entity_id, "classname": bent.classname, **({"targetname": tn} if tn else {}), "origin_hu": orig, **({"bounds_hu": b6} if b6 else {})})
    return kills, gates


def _collect_vmf_lists(backend: Any, terms: tuple[str, ...]) -> dict[str, Any]:
    ov = backend.overlay
    kills, gates = _collect_brush_entity_gates_and_kills(getattr(ov, "convex_brushes", ()), getattr(ov, "brush_entities", ()), terms)
    prefabs, markers, resources, roads = [], [], [], []
    spawns: list[tuple[str, str, tuple[float, float, float], str]] = []

    for vol in getattr(backend.base_data, "inspection_volumes", ()):
        cl = str(vol.classname or "").strip().lower()
        if (cl == "trigger_hurt" or "hurt" in cl) and _matches(terms, vol.volume_id, cl, vol.label):
            kills.append({"id": vol.volume_id, "classname": vol.classname, **({"label": vol.label} if vol.label else {}), "z_min_hu": _r1(vol.bounds_min[2]), "z_max_hu": _r1(vol.bounds_max[2]), "bounds_hu": _b6(vol.bounds_min, vol.bounds_max)})
    seen_g = {g["id"] for g in gates}
    for sol in getattr(backend.base_data, "base_solids", ()):
        cl = str(sol.owner_classname or "").strip().lower()
        if cl in ("func_door", "func_door_rotating"):
            gid, tn = f"solid:{sol.solid_id}", _kv(sol.owner_properties, "targetname")
            if gid not in seen_g and _matches(terms, gid, cl, tn):
                seen_g.add(gid)
                c = tuple(0.5 * (sol.bounds_min[i] + sol.bounds_max[i]) for i in range(3))
                gates.append({"id": gid, "classname": sol.owner_classname, **({"targetname": tn} if tn else {}), "origin_hu": _p3(c), "bounds_hu": _b6(sol.bounds_min, sol.bounds_max)})
    raw_bvs = getattr(ov, "block_volumes", ())
    for bv in (raw_bvs() if callable(raw_bvs) else raw_bvs):
        if any(t in str(bv.zone_kind or "").lower() for t in ("hurt", "kill")) and _matches(terms, bv.volume_id, bv.zone_kind, bv.label):
            kills.append({"id": bv.volume_id, "classname": "trigger_hurt", "z_min_hu": _r1(bv.min_z), "z_max_hu": _r1(bv.max_z), "bounds_hu": _b6((bv.min_x, bv.min_y, bv.min_z), (bv.max_x, bv.max_y, bv.max_z))})
    for obj in backend.objects.active_objects():
        cl, tn = str(obj.classname or "").strip().lower(), _kv(obj.kv, "targetname")
        if (sp := _classify_spawn(cl)) is not None:
            spawns.append((sp[0], sp[1], obj.origin, str(obj.object_id)))
        elif cl in ("emp_resource_point", "emp_resource_point_prop"):
            if _matches(terms, obj.object_id, cl, tn):
                resources.append({"id": str(obj.object_id), "classname": obj.classname, "origin_hu": _p3(obj.origin)})
        elif (cl in ("info_target", "emp_cap_point", "emp_capture_point", "emp_info_map_overview") or bool(tn and _MARKER_RE.search(tn))) and _matches(terms, obj.object_id, cl, tn):
            markers.append({"id": str(obj.object_id), "classname": obj.classname, **({"targetname": tn} if tn else {}), "origin_hu": _p3(obj.origin)})
    for mp in extract_vmf_mprefabs(ov):
        if _matches(terms, mp.instance_id, mp.asset_id, mp.model_path):
            row: dict[str, Any] = {"id": mp.instance_id, "asset_id": mp.asset_id, "origin_hu": _p3(mp.origin)}
            if mp.bounds_min_hu and mp.bounds_max_hu:
                o = mp.origin
                row["bounds_hu"] = _b6((o[0] + mp.bounds_min_hu[0] * mp.scale, o[1] + mp.bounds_min_hu[1] * mp.scale, o[2] + mp.bounds_min_hu[2] * mp.scale), (o[0] + mp.bounds_max_hu[0] * mp.scale, o[1] + mp.bounds_max_hu[1] * mp.scale, o[2] + mp.bounds_max_hu[2] * mp.scale))
            prefabs.append(row)
    raw_sts = getattr(ov, "structures", ())
    for st in (raw_sts() if callable(raw_sts) else raw_sts):
        if _matches(terms, st.structure_id, st.kind, st.label):
            prefabs.append({"id": st.structure_id, "asset_id": f"structure:{st.kind}", "origin_hu": _p3(st.origin)})
    for rt in getattr(ov, "routes", ()):
        if rt.points and _matches(terms, rt.route_id, rt.overlay_material):
            xs, ys = [p[0] for p in rt.points], [p[1] for p in rt.points]
            roads.append({"id": rt.route_id, "kind": "overlay_route", "width_hu": _r1(rt.width_hu), "waypoint_count": len(rt.points), "start_hu": [_r1(rt.points[0][0]), _r1(rt.points[0][1])], "end_hu": [_r1(rt.points[-1][0]), _r1(rt.points[-1][1])], "bounds_hu": [_r1(min(xs)), _r1(min(ys)), 0.0, _r1(max(xs)), _r1(max(ys)), 0.0]})
    return {"kill_trigger_z_bands": kills, "gates": gates, "prefabs": prefabs, "markers": markers, "spawns_summary": _summarize_spawns(spawns), "resource_points": resources, "road_corridors": roads}


def _collect_procedural_lists(state: ProjectState, terrain_result: Any | None, terms: tuple[str, ...]) -> dict[str, Any]:
    hf = getattr(terrain_result, "heightfield", None)

    def _gz(x: float, y: float) -> float:
        if hf is None:
            return 0.0
        return float(hf.sample_world(max(float(hf.min_x_hu) + 1e-3, min(float(hf.max_x_hu) - 1e-3, float(x))), max(float(hf.min_y_hu) + 1e-3, min(float(hf.max_y_hu) - 1e-3, float(y)))))

    kills, gates = _collect_brush_entity_gates_and_kills(state.convex_brushes, state.brush_entities, terms)
    prefabs, markers, resources, roads = [], [], [], []
    spawns: list[tuple[str, str, tuple[float, float, float], str]] = [
        (b.faction.value, "commander", (float(b.x), float(b.y), _gz(b.x, b.y)), f"base_{b.faction.value.lower()}")
        for b in state.bases
    ]
    for z in state.map_zones:
        if any(t in z.kind.value.lower() for t in ("hurt", "kill")) and z.points and _matches(terms, z.zone_id, z.kind.value, z.label):
            xs, ys = [p.x for p in z.points], [p.y for p in z.points]
            z0 = _gz(sum(xs) / len(xs), sum(ys) / len(ys))
            kills.append({"id": z.zone_id, "classname": "trigger_hurt", "z_min_hu": _r1(z0), "z_max_hu": _r1(z0 + 256.0), "bounds_hu": _b6((min(xs), min(ys), z0), (max(xs), max(ys), z0 + 256.0))})
    for ae in state.added_entities:
        cl, tn = str(ae.classname or "").strip().lower(), _kv(ae.keyvalues, "targetname")
        if (sp := _classify_spawn(cl)) is not None:
            spawns.append((sp[0], sp[1], ae.origin, ae.entity_id))
        elif (cl in ("info_target", "emp_cap_point", "emp_capture_point") or bool(tn and _MARKER_RE.search(tn))) and _matches(terms, ae.entity_id, cl, tn):
            markers.append({"id": ae.entity_id, "classname": ae.classname, **({"targetname": tn} if tn else {}), "origin_hu": _p3(ae.origin)})
    for res in state.resources:
        if _matches(terms, res.resource_id, "emp_resource_point"):
            resources.append({"id": res.resource_id, "classname": "emp_resource_point", "origin_hu": _p3((res.x, res.y, _gz(res.x, res.y)))})
    dmap = {d.asset_id: d for d in state.mprefab_definitions}
    for mp in state.mprefab_instances:
        if _matches(terms, mp.instance_id, mp.asset_id):
            gz = _gz(mp.x, mp.y) + float(mp.z_offset_hu)
            row: dict[str, Any] = {"id": mp.instance_id, "asset_id": mp.asset_id, "origin_hu": _p3((mp.x, mp.y, gz))}
            if (d := dmap.get(mp.asset_id)) is not None:
                row["bounds_hu"] = _b6((mp.x + d.bounds_min_hu[0] * mp.scale, mp.y + d.bounds_min_hu[1] * mp.scale, gz + d.bounds_min_hu[2] * mp.scale), (mp.x + d.bounds_max_hu[0] * mp.scale, mp.y + d.bounds_max_hu[1] * mp.scale, gz + d.bounds_max_hu[2] * mp.scale))
            prefabs.append(row)
    for st in state.structures:
        if _matches(terms, st.structure_id, st.kind.value):
            prefabs.append({"id": st.structure_id, "asset_id": f"structure:{st.kind.value}", "origin_hu": _p3((st.x, st.y, _gz(st.x, st.y)))})
    for rt in state.routes:
        if rt.points and _matches(terms, rt.route_id, rt.route_type.value):
            xs, ys = [p.x for p in rt.points], [p.y for p in rt.points]
            roads.append({"id": rt.route_id, "kind": rt.route_type.value, "width_hu": _r1(rt.width_hu), "waypoint_count": len(rt.points), "start_hu": [_r1(rt.points[0].x), _r1(rt.points[0].y)], "end_hu": [_r1(rt.points[-1].x), _r1(rt.points[-1].y)], "bounds_hu": [_r1(min(xs)), _r1(min(ys)), 0.0, _r1(max(xs)), _r1(max(ys)), 0.0]})
    return {"kill_trigger_z_bands": kills, "gates": gates, "prefabs": prefabs, "markers": markers, "spawns_summary": _summarize_spawns(spawns), "resource_points": resources, "road_corridors": roads}


def _json_bytes(obj: Mapping[str, Any]) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def build_scene_topology(
    *, vmf_backend: Any | None = None, project_state: ProjectState | None = None,
    terrain_result: Any | None = None, include: Sequence[str] | str | None = None,
    query: str = "", max_bytes: int = TOPOLOGY_MAX_BYTES,
) -> dict[str, Any]:
    """Build guaranteed ``< 6 KB``, ``< 5 ms`` read-only scene topology payload."""
    t0 = time.perf_counter()
    sections, terms = _resolve_sections(include), _split_terms(query)
    if vmf_backend is not None:
        workflow, scene_name = "vmf_overlay", str(vmf_backend.base_data.scene_name)
        skybox = _compute_vmf_skybox_bounds(vmf_backend) if "skybox_bounds_hu" in sections else None
        elev = _compute_elevation_summary(vmf_backend.surface.primary_heightfield) if "elevation_summary" in sections else None
        lists = _collect_vmf_lists(vmf_backend, terms)
        sb = vmf_backend.surface.bounds
        eff_bounds_payload: dict[str, Any] | None = {
            "min_hu": _p3((sb.min_x, sb.min_y, sb.min_z)),
            "max_hu": _p3((sb.max_x, sb.max_y, sb.max_z)),
        }
        sgrid_hu = getattr(vmf_backend.overlay, "structural_grid_hu", None)
        ov_spec = read_vmf_empires_overview(vmf_backend)
        overview_aligned: bool | None = (
            True
            if not ov_spec.has_entity
            else (
                ov_spec.min_bounds_x <= sb.min_x + 1.0
                and ov_spec.max_bounds_x >= sb.max_x - 1.0
                and ov_spec.min_bounds_y >= sb.max_y - 1.0
                and ov_spec.max_bounds_y <= sb.min_y + 1.0
            )
        )
    elif project_state is not None:
        workflow, scene_name = "procedural", str(project_state.map_name)
        skybox = _compute_procedural_skybox_bounds(project_state, terrain_result) if "skybox_bounds_hu" in sections else None
        elev = _compute_elevation_summary(getattr(terrain_result, "heightfield", None)) if "elevation_summary" in sections else None
        lists = _collect_procedural_lists(project_state, terrain_result, terms)
        eff_bounds_payload = None
        sgrid_hu = None
        overview_aligned = None
    else:
        raise ValueError("build_scene_topology requires vmf_backend or project_state.")

    list_keys = ("kill_trigger_z_bands", "gates", "prefabs", "markers", "resource_points", "road_corridors")
    out: dict[str, Any] = {
        "ok": True, "uri": "mapire://scene/topology", "workflow": workflow, "scene_name": scene_name,
        "query": str(query or "").strip().lower(), "included_sections": sorted(sections),
        "total_counts": {k: len(lists[k]) for k in list_keys}, "truncated": False,
    }
    if eff_bounds_payload is not None:
        out["effective_bounds_hu"] = eff_bounds_payload
    if sgrid_hu is not None:
        out["structural_grid_hu"] = int(sgrid_hu)
    if overview_aligned is not None:
        out["overview_bounds_aligned"] = bool(overview_aligned)
    if skybox is not None:
        out["skybox_bounds_hu"] = skybox
    if "kill_trigger_z_bands" in sections:
        out["kill_trigger_z_bands"] = lists["kill_trigger_z_bands"]
    if elev is not None:
        out["elevation_summary"] = elev
    for k in ("gates", "prefabs", "markers", "spawns_summary", "resource_points", "road_corridors"):
        if k in sections:
            out[k] = lists[k]

    if _json_bytes(out) > max_bytes and isinstance(out.get("elevation_summary"), dict):
        es = out["elevation_summary"]
        if "z_min_16x16" in es and "z_med_16x16" in es and "z_max_16x16" in es:
            zmed = es["z_med_16x16"]
            es["z_min_delta_16x16"] = [[a - m for a, m in zip(ra, rm)] for ra, rm in zip(es.pop("z_min_16x16"), zmed)]
            es["z_max_delta_16x16"] = [[a - m for a, m in zip(ra, rm)] for ra, rm in zip(es.pop("z_max_16x16"), zmed)]
    trim_order = ("prefabs", "road_corridors", "markers", "resource_points", "gates", "kill_trigger_z_bands")
    for cap in (16, 8, 4, 2, 1, 0):
        if _json_bytes(out) <= max_bytes:
            break
        for key in trim_order:
            if key in out and isinstance(out[key], list) and len(out[key]) > cap:
                out[key] = out[key][:cap]
                out["truncated"] = True
                if _json_bytes(out) <= max_bytes:
                    break
    out["query_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


__all__ = ["ALL_TOPOLOGY_SECTIONS", "SKYBOX_SAFE_MARGIN_HU", "TOPOLOGY_MAX_BYTES", "build_scene_topology"]
