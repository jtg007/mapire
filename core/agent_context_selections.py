"""Pure-core VMF & procedural selection serialization helpers extracted from ``core/agent_context.py``.

Structural extraction (Etappe 3.0) keeping both context modules well under line ratchets
with zero behavioral changes. Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from typing import Any, Sequence

from .agent_brush_batch import summarize_convex_brush_faces
from .mprefab import extract_vmf_mprefabs
from .mprefab_scaling import is_identity_scale
from .project_state import ProjectState
from .scene.vmf_object_adapters import describe_vmf_object
from .scene.vmf_selection import VmfSelectionRef
from .scene.vmf_structures import extract_vmf_instances, extract_vmf_structures
from .terrain.heightfield import HeightField


def _r3(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 2), round(float(vec[1]), 2), round(float(vec[2]), 2)]


def safe_sample_heightfield(field: HeightField, x: float, y: float) -> float:
    """Clamp ``(x, y)`` safely inside ``field`` bounds before bilinear sampling."""

    eps_x = max(1e-6, float(field.world_width_hu) * 1e-9)
    eps_y = max(1e-6, float(field.world_height_hu) * 1e-9)
    cx = max(float(field.min_x_hu) + eps_x, min(float(field.max_x_hu) - eps_x, float(x)))
    cy = max(float(field.min_y_hu) + eps_y, min(float(field.max_y_hu) - eps_y, float(y)))
    return float(field.sample_world(cx, cy))


def ram_bake_status(
    bake_status_fn: Any | None,
    bundle_or_asset: str,
    scale: float,
) -> str:
    if is_identity_scale(scale):
        return "identity"
    if callable(bake_status_fn):
        try:
            return str(bake_status_fn(bundle_or_asset, float(scale)))
        except Exception:
            return "unbaked"
    return "unbaked"


def describe_selected_vmf_refs(
    backend: Any,
    refs: Sequence[VmfSelectionRef],
    *,
    bake_status_fn: Any | None = None,
    stock_prop_bake_status_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Serialize all 7 unified ``VmfSelectionRef`` kinds with bounds, class/asset ID, and KVs."""

    out: list[dict[str, Any]] = []
    ov = backend.overlay
    structs_by_id = {s.structure_id: s for s in extract_vmf_structures(ov)}
    insts_by_id = {i.instance_id: i for i in extract_vmf_instances(ov)}
    mps_by_id = {m.instance_id: m for m in extract_vmf_mprefabs(ov)}
    vols_by_id = {v.volume_id: v for v in ov.block_volumes()}
    routes_by_id = {r.route_id: r for r in ov.routes}
    pzs_by_id = {z.zone_id: z for z in ov.procedural_zones}
    brushes_by_id = {b.brush_id: b for b in getattr(ov, "convex_brushes", ())}

    for ref in refs:
        desc = describe_vmf_object(backend, ref)
        if desc is None:
            continue
        item: dict[str, Any] = {
            "kind": ref.kind,
            "item_id": ref.item_id,
            "label": desc.label,
            "classname": desc.classname,
            "origin_hu": _r3(desc.origin),
            "angles": _r3(desc.angles),
            "bounds_min_hu": _r3(desc.bounds_min),
            "bounds_max_hu": _r3(desc.bounds_max),
            "asset_id": None,
            "model": None,
            "hammer_id": None,
            "keyvalues": {},
        }
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is not None:
                item["model"] = obj.model or None
                item["hammer_id"] = obj.hammer_id
                item["entity_kind"] = obj.kind
                item["keyvalues"] = {str(k): str(v) for k, v in (obj.kv or ())}
                if obj.classname.strip().lower() == "prop_static":
                    sc = round(float(getattr(obj, "scale", 1.0)), 2)
                    item["scale"] = sc
                    item["original_model"] = obj.model or None
                    item["bake_cache_status"] = ram_bake_status(
                        stock_prop_bake_status_fn, str(obj.model or ""), sc
                    )
        elif ref.kind == "mprefab" and ref.item_id in mps_by_id:
            mp = mps_by_id[ref.item_id]
            sc = round(float(getattr(mp, "scale", 1.0)), 2)
            bake_st = ram_bake_status(bake_status_fn, str(mp.bundle_path or mp.asset_id), sc)
            src_fmt = str(getattr(mp, "source_format", "") or "blend")
            col_mode = str(getattr(mp, "collision_mode", "") or ("convex" if mp.solid else "nonsolid"))
            item["asset_id"] = mp.asset_id
            item["model"] = mp.model_path or None
            item["scale"] = sc
            item["bake_cache_status"] = bake_st
            item["source_format"] = src_fmt
            item["collision_mode"] = col_mode
            item["keyvalues"] = {
                "skin": str(mp.skin),
                "scale": f"{sc:.2f}",
                "bake_cache_status": bake_st,
                "source_format": src_fmt,
                "collision_mode": col_mode,
                "bundle_path": str(mp.bundle_path or ""),
                "solid": str(int(mp.solid)),
            }
        elif ref.kind == "structure" and ref.item_id in structs_by_id:
            st = structs_by_id[ref.item_id]
            item["asset_id"] = st.kind
            item["keyvalues"] = {
                "kind": st.kind,
                "length_hu": f"{st.length_hu:g}",
                "width_hu": f"{st.width_hu:g}",
                "height_hu": f"{st.height_hu:g}",
                "faction": st.faction or "",
            }
        elif ref.kind == "instance" and ref.item_id in insts_by_id:
            inst = insts_by_id[ref.item_id]
            item["asset_id"] = inst.file
            item["keyvalues"] = {
                "file": inst.file,
                "targetname": inst.targetname,
                "fixup_style": str(inst.fixup_style),
            }
        elif ref.kind == "block_volume" and ref.item_id in vols_by_id:
            vol = vols_by_id[ref.item_id]
            item["asset_id"] = vol.resolved_zone_kind.value
            item["keyvalues"] = {
                "zone_kind": vol.resolved_zone_kind.value,
                "material": vol.material,
                "team": vol.team,
                "label": vol.label,
            }
        elif ref.kind == "overlay_route" and ref.item_id in routes_by_id:
            rt = routes_by_id[ref.item_id]
            item["keyvalues"] = {
                "width_hu": f"{rt.width_hu:g}",
                "point_count": str(len(rt.points)),
                "overlay_material": rt.overlay_material,
            }
        elif ref.kind == "procedural_zone" and ref.item_id in pzs_by_id:
            pz = pzs_by_id[ref.item_id]
            item["keyvalues"] = {
                "preset": pz.preset,
                "density": f"{pz.density:g}",
                "vertex_count": str(len(pz.polygon)),
            }
        elif ref.kind == "convex_brush" and ref.item_id in brushes_by_id:
            br = brushes_by_id[ref.item_id]
            item["target_class"] = br.target_class
            item["physics_class"] = br.physics_class
            item["size_hu"] = _r3(br.size_hu)
            item["volume_hu3"] = round(float(br.volume_hu3), 2)
            item["face_count"] = int(br.face_count)
            item["faces"] = summarize_convex_brush_faces(br)
            if br.brush_entity_id:
                item["brush_entity_id"] = br.brush_entity_id
            if br.source_base_solid_id is not None:
                item["source_base_solid_id"] = int(br.source_base_solid_id)
            item["keyvalues"] = {
                "target_class": br.target_class,
                "physics_class": br.physics_class,
                "face_count": str(br.face_count),
                "primary_material": br.primary_material,
            }
        out.append(item)
    return out


def describe_procedural_selection_items(
    state: ProjectState,
    field: HeightField | None,
    selections: Sequence[Any],
    *,
    bake_status_fn: Any | None = None,
    stock_prop_bake_status_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Serialize active procedural selections into the same uniform selected_refs schema."""

    def _gz(x: float, y: float) -> float:
        return safe_sample_heightfield(field, x, y) if field is not None else 0.0

    dmap = {d.asset_id: d for d in state.mprefab_definitions}
    out: list[dict[str, Any]] = []
    for sel in selections:
        if sel is None:
            continue
        kind = str(getattr(getattr(sel, "kind", None), "value", getattr(sel, "kind", "")) or "").strip().lower()
        item_id = str(getattr(sel, "item_id", None) or getattr(sel, "object_id", None) or "")
        if kind == "prop":
            prop = next((p for p in state.manual_props if p.prop_id == item_id), None)
            if prop is not None:
                z = _gz(prop.x, prop.y) + float(prop.z_offset_hu)
                sc = round(float(getattr(prop, "scale", 1.0)), 2)
                bake_st = ram_bake_status(stock_prop_bake_status_fn, str(prop.model_path or ""), sc)
                hr = 64.0 * sc
                out.append({
                    "kind": "prop",
                    "item_id": prop.prop_id,
                    "label": f"Prop {prop.kind_id} ({prop.prop_id})",
                    "classname": "prop_static",
                    "asset_id": prop.kind_id,
                    "model": prop.model_path,
                    "original_model": prop.model_path,
                    "scale": sc,
                    "bake_cache_status": bake_st,
                    "origin_hu": _r3((prop.x, prop.y, z)),
                    "angles": [0.0, round(float(prop.yaw_degrees), 2), 0.0],
                    "bounds_min_hu": _r3((prop.x - hr, prop.y - hr, z)),
                    "bounds_max_hu": _r3((prop.x + hr, prop.y + hr, z + 128.0 * sc)),
                    "keyvalues": {"kind_id": prop.kind_id, "variant": str(prop.variant), "scale": f"{sc:.2f}"},
                })
        elif kind == "structure":
            st = next((s for s in state.structures if s.structure_id == item_id), None)
            if st is not None:
                z = _gz(st.x, st.y) + float(st.z_offset_hu)
                rad = max(float(st.length_hu), float(st.width_hu)) * 0.5
                out.append({
                    "kind": "structure",
                    "item_id": st.structure_id,
                    "label": f"Structure {st.kind.value} ({st.structure_id})",
                    "classname": "func_detail",
                    "asset_id": st.kind.value,
                    "model": None,
                    "origin_hu": _r3((st.x, st.y, z)),
                    "angles": [0.0, round(float(st.yaw_degrees), 2), 0.0],
                    "bounds_min_hu": _r3((st.x - rad, st.y - rad, z)),
                    "bounds_max_hu": _r3((st.x + rad, st.y + rad, z + float(st.height_hu))),
                    "keyvalues": {"kind": st.kind.value, "length_hu": f"{st.length_hu:g}", "width_hu": f"{st.width_hu:g}", "height_hu": f"{st.height_hu:g}"},
                })
        elif kind == "mprefab":
            mp = next((m for m in state.mprefab_instances if m.instance_id == item_id), None)
            if mp is not None:
                z = _gz(mp.x, mp.y) + float(mp.z_offset_hu)
                defn = dmap.get(mp.asset_id)
                sc = round(float(getattr(mp, "scale", 1.0)), 2)
                hx = (float(defn.size_hu[0]) * 0.5 if defn is not None else 128.0) * sc
                hy = (float(defn.size_hu[1]) * 0.5 if defn is not None else 128.0) * sc
                hz = (float(defn.size_hu[2]) if defn is not None else 256.0) * sc
                bundle_ref = str(defn.bundle_path if defn is not None and defn.bundle_path else mp.asset_id)
                bake_st = ram_bake_status(bake_status_fn, bundle_ref, sc)
                src_fmt = defn.effective_source_format if defn is not None else "blend"
                col_mode = defn.collision_mode if defn is not None else ("convex" if mp.solid else "nonsolid")
                out.append({
                    "kind": "mprefab",
                    "item_id": mp.instance_id,
                    "label": f"Mprefab {mp.asset_id} ({mp.instance_id})",
                    "classname": "mprefab",
                    "asset_id": mp.asset_id,
                    "model": defn.model_path if defn is not None else None,
                    "origin_hu": _r3((mp.x, mp.y, z)),
                    "angles": [0.0, round(float(mp.yaw_degrees), 2), 0.0],
                    "scale": sc,
                    "bake_cache_status": bake_st,
                    "source_format": src_fmt,
                    "collision_mode": col_mode,
                    "bounds_min_hu": _r3((mp.x - hx, mp.y - hy, z)),
                    "bounds_max_hu": _r3((mp.x + hx, mp.y + hy, z + hz)),
                    "keyvalues": {
                        "skin": str(mp.skin),
                        "scale": f"{sc:.2f}",
                        "bake_cache_status": bake_st,
                        "source_format": src_fmt,
                        "collision_mode": col_mode,
                        "solid": str(int(mp.solid)),
                    },
                })
        elif kind == "map_zone":
            mz = next((z for z in state.map_zones if z.zone_id == item_id), None)
            if mz is not None and mz.points:
                xs = [float(p.x) for p in mz.points]
                ys = [float(p.y) for p in mz.points]
                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                cz = _gz(cx, cy)
                z0 = float(mz.z_min_hu) if mz.z_min_hu is not None else cz
                z1 = float(mz.z_max_hu) if mz.z_max_hu is not None else cz + 384.0
                out.append({
                    "kind": "block_volume",
                    "item_id": mz.zone_id,
                    "label": f"Zone {mz.label or mz.kind.value} ({mz.zone_id})",
                    "classname": f"map_zone:{mz.kind.value}",
                    "asset_id": mz.kind.value,
                    "model": None,
                    "origin_hu": _r3((cx, cy, 0.5 * (z0 + z1))),
                    "angles": [0.0, 0.0, 0.0],
                    "bounds_min_hu": _r3((min(xs), min(ys), z0)),
                    "bounds_max_hu": _r3((max(xs), max(ys), z1)),
                    "keyvalues": {"kind": mz.kind.value, "team": mz.team, "label": mz.label},
                })
        elif kind == "base":
            base = next((b for b in state.bases if b.faction.value == item_id), None)
            if base is not None:
                z = _gz(base.x, base.y)
                r = float(base.radius_hu or state.terrain_settings.base_pad_radius_hu)
                out.append({
                    "kind": "base",
                    "item_id": base.faction.value,
                    "label": f"{base.faction.value} Base",
                    "classname": "emp_base",
                    "asset_id": base.faction.value,
                    "model": None,
                    "origin_hu": _r3((base.x, base.y, z)),
                    "angles": [0.0, 0.0, 0.0],
                    "bounds_min_hu": _r3((base.x - r, base.y - r, z)),
                    "bounds_max_hu": _r3((base.x + r, base.y + r, z + 256.0)),
                    "keyvalues": {"faction": base.faction.value, "radius_hu": f"{r:g}"},
                })
        elif kind == "resource":
            res = next((r for r in state.resources if r.resource_id == item_id), None)
            if res is not None:
                z = _gz(res.x, res.y)
                r = float(res.radius_hu or state.terrain_settings.resource_pad_radius_hu)
                out.append({
                    "kind": "resource",
                    "item_id": res.resource_id,
                    "label": f"Resource {res.resource_id}",
                    "classname": "emp_resource_point",
                    "asset_id": "resource",
                    "model": None,
                    "origin_hu": _r3((res.x, res.y, z)),
                    "angles": [0.0, 0.0, 0.0],
                    "bounds_min_hu": _r3((res.x - r, res.y - r, z)),
                    "bounds_max_hu": _r3((res.x + r, res.y + r, z + 128.0)),
                    "keyvalues": {"radius_hu": f"{r:g}"},
                })
        elif kind == "route":
            rt = next((r for r in state.routes if r.route_id == item_id), None)
            if rt is not None and rt.points:
                xs = [float(p.x) for p in rt.points]
                ys = [float(p.y) for p in rt.points]
                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                cz = _gz(cx, cy)
                out.append({
                    "kind": "route",
                    "item_id": rt.route_id,
                    "label": f"Route {rt.route_id}",
                    "classname": "route",
                    "asset_id": rt.route_type.value,
                    "model": None,
                    "origin_hu": _r3((cx, cy, cz)),
                    "angles": [0.0, 0.0, 0.0],
                    "bounds_min_hu": _r3((min(xs), min(ys), cz)),
                    "bounds_max_hu": _r3((max(xs), max(ys), cz + 64.0)),
                    "keyvalues": {"route_type": rt.route_type.value, "width_hu": f"{rt.width_hu:g}"},
                })
        elif kind == "convex_brush":
            br = next((b for b in state.convex_brushes if b.brush_id == item_id), None)
            if br is not None:
                out.append({
                    "kind": "convex_brush",
                    "item_id": br.brush_id,
                    "label": br.label or f"Brush {br.brush_id}",
                    "classname": br.target_class,
                    "asset_id": br.target_class,
                    "model": None,
                    "origin_hu": _r3(br.origin),
                    "angles": [0.0, 0.0, 0.0],
                    "bounds_min_hu": _r3(br.bounds_min),
                    "bounds_max_hu": _r3(br.bounds_max),
                    "size_hu": _r3(br.size_hu),
                    "volume_hu3": round(float(br.volume_hu3), 2),
                    "target_class": br.target_class,
                    "physics_class": br.physics_class,
                    "face_count": int(br.face_count),
                    "faces": summarize_convex_brush_faces(br),
                    "keyvalues": {
                        "target_class": br.target_class,
                        "physics_class": br.physics_class,
                        "face_count": str(br.face_count),
                        "primary_material": br.primary_material,
                    },
                })
    return out


__all__ = [
    "describe_procedural_selection_items",
    "describe_selected_vmf_refs",
    "ram_bake_status",
    "safe_sample_heightfield",
]
