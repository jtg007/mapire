"""Pure-core live viewport context extraction, raycast helpers, and Agent Scene Dossier formatter.

Shared identically by ``ui/studio_live_bridge.py`` (live GUI mode) and
``tools/mcp_warm_session.py`` (headless warm mode). Zero Qt, OpenGL, ``srctools``,
``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .agent_brush_batch import summarize_convex_brushes
from .agent_brush_entity_batch import (
    enrich_vmf_crosshair_hit_with_base_solid,
    summarize_brush_entities_for_context,
)
from .agent_context_selections import (
    describe_procedural_selection_items,
    describe_selected_vmf_refs,
    ram_bake_status as _ram_bake_status,
    safe_sample_heightfield as _safe_sample_heightfield,
)
from .mprefab import extract_vmf_mprefabs
from .project_state import ProjectState
from .scene.interfaces import SurfaceHit
from .scene.vmf_selection import VmfSelectionRef
from .scene.vmf_structures import extract_vmf_structures
from .terrain.heightfield import HeightField


def _r3(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 2), round(float(vec[1]), 2), round(float(vec[2]), 2)]


def _r4(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4)]


def world_xy_to_minimap_sector(
    x: float,
    y: float,
    bounds_xy: tuple[float, float, float, float],
) -> str | None:
    """Convert world ``(x, y)`` into the Empires minimap sector code (e.g. ``A1``..``E5``).

    Matches ``ui.command_palette_service.parse_minimap_sector_query`` and
    ``source.minimap_overview.overview_sector_grid`` 1:1.
    """

    min_x, max_x, min_y, max_y = (float(v) for v in bounds_xy)
    width = max(256.0, max_x - min_x)
    height = max(256.0, max_y - min_y)
    side = max(width, height)
    sector_px = 256 if side <= 20480.0 else 205
    count = max(1, int(round(1024.0 / sector_px)))

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    left_hu = cx - 0.5 * side
    top_hu = cy + 0.5 * side
    step_hu = side * sector_px / 1024.0
    if step_hu <= 1e-6:
        return None

    col_idx = int(math.floor((float(x) - left_hu) / step_hu))
    row_from_top = int(math.floor((top_hu - float(y)) / step_hu))
    col_idx = max(0, min(count - 1, col_idx))
    row_from_top = max(0, min(count - 1, row_from_top))
    row_num = count - row_from_top
    return f"{chr(ord('A') + col_idx)}{row_num}"


def raycast_heightfield(
    field: HeightField,
    origin: Sequence[float],
    direction: Sequence[float],
    *,
    max_dist: float = 240000.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float] | None:
    """Exact heightfield ray-march + binary refinement returning ``(hit_xyz, normal_xyz, distance)``."""

    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm <= 1e-9:
        return None
    dx, dy, dz = dx / norm, dy / norm, dz / norm

    min_x, max_x = float(field.min_x_hu), float(field.max_x_hu)
    min_y, max_y = float(field.min_y_hu), float(field.max_y_hu)
    z_min = float(field.values.min()) - 64.0
    z_max = float(field.values.max()) + 64.0

    # Clip ray against expanded heightfield AABB.
    t_enter = 0.0
    t_exit = float(max_dist)
    for o, d, lo, hi in ((ox, dx, min_x, max_x), (oy, dy, min_y, max_y), (oz, dz, z_min, z_max)):
        if abs(d) < 1e-9:
            if o < lo or o > hi:
                return None
        else:
            t1 = (lo - o) / d
            t2 = (hi - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_enter = max(t_enter, t1)
            t_exit = min(t_exit, t2)
            if t_enter > t_exit:
                return None

    cell = max(32.0, min(128.0, float(field.world_width_hu) / max(1, field.grid_width - 1)))
    step = cell * 0.5
    t_prev = max(0.0, t_enter)
    px = max(min_x, min(max_x, ox + dx * t_prev))
    py = max(min_y, min(max_y, oy + dy * t_prev))
    prev_diff = (oz + dz * t_prev) - _safe_sample_heightfield(field, px, py)

    hit_t: float | None = None
    if prev_diff <= 0.0:
        hit_t = t_prev
    else:
        t = t_prev + step
        while t <= t_exit + step:
            tc = min(t, t_exit)
            sx = max(min_x, min(max_x, ox + dx * tc))
            sy = max(min_y, min(max_y, oy + dy * tc))
            diff = (oz + dz * tc) - _safe_sample_heightfield(field, sx, sy)
            if diff <= 0.0:
                lo_t, hi_t = t_prev, tc
                for _ in range(12):
                    mid = 0.5 * (lo_t + hi_t)
                    mx = max(min_x, min(max_x, ox + dx * mid))
                    my = max(min_y, min(max_y, oy + dy * mid))
                    if (oz + dz * mid) - _safe_sample_heightfield(field, mx, my) <= 0.0:
                        hi_t = mid
                    else:
                        lo_t = mid
                hit_t = 0.5 * (lo_t + hi_t)
                break
            t_prev = tc
            t += step

    if hit_t is None:
        return None
    hx = max(min_x, min(max_x, ox + dx * hit_t))
    hy = max(min_y, min(max_y, oy + dy * hit_t))
    hz = _safe_sample_heightfield(field, hx, hy)

    # Central-difference surface normal.
    eps = max(16.0, cell * 0.5)
    x0, x1 = max(min_x, hx - eps), min(max_x, hx + eps)
    y0, y1 = max(min_y, hy - eps), min(max_y, hy + eps)
    dzdx = (_safe_sample_heightfield(field, x1, hy) - _safe_sample_heightfield(field, x0, hy)) / max(x1 - x0, 1e-3)
    dzdy = (_safe_sample_heightfield(field, hx, y1) - _safe_sample_heightfield(field, hx, y0)) / max(y1 - y0, 1e-3)
    nx, ny, nz = -dzdx, -dzdy, 1.0
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    return (hx, hy, hz), (nx / nlen, ny / nlen, nz / nlen), float(hit_t)


def compute_crosshair_hit(
    *,
    eye_hu: Sequence[float],
    forward: Sequence[float],
    bounds_xy: tuple[float, float, float, float],
    vmf_backend: Any | None = None,
    heightfield: HeightField | None = None,
    cutaway_z: float | None = None,
) -> dict[str, Any]:
    """Compute exact crosshair raycast against ``CompositeBVH`` (VMF) or ``HeightField`` (procedural)."""

    ro = (float(eye_hu[0]), float(eye_hu[1]), float(eye_hu[2]))
    rd_raw = (float(forward[0]), float(forward[1]), float(forward[2]))
    nlen = math.sqrt(rd_raw[0] ** 2 + rd_raw[1] ** 2 + rd_raw[2] ** 2)
    if nlen <= 1e-9:
        return {"hit": False, "hit_hu": None, "normal": None, "hit_kind": "none", "sector": None, "distance_hu": None}
    rd = (rd_raw[0] / nlen, rd_raw[1] / nlen, rd_raw[2] / nlen)

    if vmf_backend is not None:
        skip_sides = vmf_backend.effective_hidden_side_ids() if hasattr(vmf_backend, "effective_hidden_side_ids") else None
        allow_sides = vmf_backend.effective_isolated_side_ids() if hasattr(vmf_backend, "effective_isolated_side_ids") else None
        hit: SurfaceHit | None = vmf_backend.surface.raycast(
            ro,
            rd,
            240000.0,
            max_z=cutaway_z,
            skip_source_ids=skip_sides or None,
            allow_source_ids=allow_sides,
        )
        if hit is not None:
            dist = math.sqrt((hit.x - ro[0]) ** 2 + (hit.y - ro[1]) ** 2 + (hit.z - ro[2]) ** 2)
            side_id = SurfaceHit.resolve_valid_side_id(hit)
            hit_payload = {
                "hit": True,
                "hit_hu": _r3((hit.x, hit.y, hit.z)),
                "normal": _r4(hit.normal),
                "hit_kind": "vmf_bvh_surface",
                "material": getattr(hit, "material", None) or None,
                "source_id": side_id,
                "sector": world_xy_to_minimap_sector(hit.x, hit.y, bounds_xy),
                "distance_hu": round(dist, 2),
            }
            return enrich_vmf_crosshair_hit_with_base_solid(vmf_backend, side_id, hit_payload)
        return {"hit": False, "hit_hu": None, "normal": None, "hit_kind": "sky_or_void", "sector": None, "distance_hu": None}

    if heightfield is not None:
        res = raycast_heightfield(heightfield, ro, rd)
        if res is not None:
            hit_xyz, nrm, dist = res
            return {
                "hit": True,
                "hit_hu": _r3(hit_xyz),
                "normal": _r4(nrm),
                "hit_kind": "heightfield_terrain",
                "sector": world_xy_to_minimap_sector(hit_xyz[0], hit_xyz[1], bounds_xy),
                "distance_hu": round(dist, 2),
            }
    return {"hit": False, "hit_hu": None, "normal": None, "hit_kind": "none", "sector": None, "distance_hu": None}


def collect_nearby_objects(
    center_xy: tuple[float, float],
    *,
    radius_hu: float = 2048.0,
    limit: int = 16,
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    heightfield: HeightField | None = None,
    bake_status_fn: Any | None = None,
    stock_prop_bake_status_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Collect nearest scene objects within *radius_hu* of *center_xy* for the Scene Dossier."""

    cx, cy = float(center_xy[0]), float(center_xy[1])
    rad = max(64.0, float(radius_hu))
    found: list[tuple[float, dict[str, Any]]] = []

    if vmf_backend is not None:
        for obj in vmf_backend.objects.active_objects():
            d = math.hypot(float(obj.origin[0]) - cx, float(obj.origin[1]) - cy)
            if d <= rad:
                entry_dict: dict[str, Any] = {
                    "kind": "entity",
                    "item_id": obj.object_id,
                    "classname": obj.classname,
                    "label": obj.label or obj.classname,
                    "model": obj.model or None,
                    "origin_hu": _r3(obj.origin),
                    "distance_hu": round(d, 1),
                }
                if obj.classname.strip().lower() == "prop_static":
                    sc = round(float(getattr(obj, "scale", 1.0)), 2)
                    entry_dict["scale"] = sc
                    entry_dict["original_model"] = obj.model or None
                    entry_dict["bake_cache_status"] = _ram_bake_status(
                        stock_prop_bake_status_fn, str(obj.model or ""), sc
                    )
                found.append((d, entry_dict))
        for mp in extract_vmf_mprefabs(vmf_backend.overlay):
            d = math.hypot(float(mp.origin[0]) - cx, float(mp.origin[1]) - cy)
            if d <= rad:
                sc = round(float(getattr(mp, "scale", 1.0)), 2)
                found.append(
                    (
                        d,
                        {
                            "kind": "mprefab",
                            "item_id": mp.instance_id,
                            "classname": "mprefab",
                            "label": mp.asset_id,
                            "scale": sc,
                            "bake_cache_status": _ram_bake_status(bake_status_fn, str(mp.bundle_path or mp.asset_id), sc),
                            "source_format": str(getattr(mp, "source_format", "") or "blend"),
                            "collision_mode": str(getattr(mp, "collision_mode", "") or ("convex" if mp.solid else "nonsolid")),
                            "origin_hu": _r3(mp.origin),
                            "distance_hu": round(d, 1),
                        },
                    )
                )
        for st in extract_vmf_structures(vmf_backend.overlay):
            d = math.hypot(float(st.origin[0]) - cx, float(st.origin[1]) - cy)
            if d <= rad:
                found.append(
                    (
                        d,
                        {
                            "kind": "structure",
                            "item_id": st.structure_id,
                            "classname": "func_detail",
                            "label": st.label or st.kind,
                            "origin_hu": _r3(st.origin),
                            "distance_hu": round(d, 1),
                        },
                    )
                )
    elif project_state is not None:
        def _gz(x: float, y: float) -> float:
            return _safe_sample_heightfield(heightfield, x, y) if heightfield is not None else 0.0

        for b in project_state.bases:
            d = math.hypot(b.x - cx, b.y - cy)
            if d <= rad:
                found.append((d, {"kind": "base", "item_id": b.faction.value, "classname": "emp_base", "label": f"{b.faction.value} Base", "origin_hu": _r3((b.x, b.y, _gz(b.x, b.y))), "distance_hu": round(d, 1)}))
        for r in project_state.resources:
            d = math.hypot(r.x - cx, r.y - cy)
            if d <= rad:
                found.append((d, {"kind": "resource", "item_id": r.resource_id, "classname": "emp_resource_point", "label": r.resource_id, "origin_hu": _r3((r.x, r.y, _gz(r.x, r.y))), "distance_hu": round(d, 1)}))
        dmap = {d.asset_id: d for d in project_state.mprefab_definitions}
        for m in project_state.mprefab_instances:
            d = math.hypot(m.x - cx, m.y - cy)
            if d <= rad:
                sc = round(float(getattr(m, "scale", 1.0)), 2)
                defn = dmap.get(m.asset_id)
                bundle_ref = str(defn.bundle_path if (defn is not None and defn.bundle_path) else m.asset_id)
                found.append(
                    (
                        d,
                        {
                            "kind": "mprefab",
                            "item_id": m.instance_id,
                            "classname": "mprefab",
                            "label": m.asset_id,
                            "scale": sc,
                            "bake_cache_status": _ram_bake_status(bake_status_fn, bundle_ref, sc),
                            "source_format": defn.effective_source_format if defn is not None else "blend",
                            "collision_mode": defn.collision_mode if defn is not None else ("convex" if m.solid else "nonsolid"),
                            "origin_hu": _r3((m.x, m.y, _gz(m.x, m.y) + m.z_offset_hu)),
                            "distance_hu": round(d, 1),
                        },
                    )
                )
        for st in project_state.structures:
            d = math.hypot(st.x - cx, st.y - cy)
            if d <= rad:
                found.append((d, {"kind": "structure", "item_id": st.structure_id, "classname": "func_detail", "label": st.kind.value, "origin_hu": _r3((st.x, st.y, _gz(st.x, st.y) + st.z_offset_hu)), "distance_hu": round(d, 1)}))
        for p in project_state.manual_props:
            d = math.hypot(p.x - cx, p.y - cy)
            if d <= rad:
                sc = round(float(getattr(p, "scale", 1.0)), 2)
                found.append(
                    (
                        d,
                        {
                            "kind": "prop",
                            "item_id": p.prop_id,
                            "classname": "prop_static",
                            "label": p.kind_id,
                            "model": p.model_path,
                            "original_model": p.model_path,
                            "scale": sc,
                            "bake_cache_status": _ram_bake_status(
                                stock_prop_bake_status_fn, str(p.model_path or ""), sc
                            ),
                            "origin_hu": _r3((p.x, p.y, _gz(p.x, p.y) + p.z_offset_hu)),
                            "distance_hu": round(d, 1),
                        },
                    )
                )

    found.sort(key=lambda pair: (pair[0], pair[1]["item_id"]))
    return [item for _, item in found[: max(1, int(limit))]]


def build_live_context_payload(
    *,
    mode: str,
    document_path: str | None,
    map_name: str,
    is_dirty: bool,
    revision_id: str,
    scene_revision: int | None = None,
    last_saved_revision: int | None = None,
    overlay_path: str | None = None,
    camera: Mapping[str, Any],
    bounds_xy: tuple[float, float, float, float],
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    heightfield: HeightField | None = None,
    selected_vmf_refs: Sequence[VmfSelectionRef] = (),
    selected_procedural: Sequence[Any] = (),
    mirror_axis: Any | None = None,
    z_cutaway: Mapping[str, Any] | None = None,
    collision_ghost_active: bool = False,
    chalk_annotations: Mapping[str, Any] | None = None,
    studio_locked_by_user: bool = False,
    bake_status_fn: Any | None = None,
    stock_prop_bake_status_fn: Any | None = None,
    bridge: Mapping[str, Any] | None = None,
    last_guardian_summary: Mapping[str, Any] | None = None,
    include_geometry_lists: bool = True,
) -> dict[str, Any]:
    """Assemble the canonical ``mapire_get_live_context`` response dictionary."""

    eye = camera.get("eye_hu") or [0.0, 0.0, 512.0]
    fwd = camera.get("forward") or [0.0, 1.0, -0.5]
    cut_enabled = bool((z_cutaway or {}).get("enabled", False))
    cut_z = float(z_cutaway["cut_z_hu"]) if (cut_enabled and z_cutaway and "cut_z_hu" in z_cutaway) else None

    crosshair = compute_crosshair_hit(
        eye_hu=eye,
        forward=fwd,
        bounds_xy=bounds_xy,
        vmf_backend=vmf_backend,
        heightfield=heightfield,
        cutaway_z=cut_z,
    )

    if vmf_backend is not None:
        selected = describe_selected_vmf_refs(
            vmf_backend,
            selected_vmf_refs,
            bake_status_fn=bake_status_fn,
            stock_prop_bake_status_fn=stock_prop_bake_status_fn,
        )
        ov = vmf_backend.overlay
        cordon_box = ov.cordon.to_dict() if getattr(ov, "cordon", None) is not None else None
        ov_brushes = ov.convex_brushes
        ov_bents = getattr(ov, "brush_entities", ())
        convex_brush_count = len(ov_brushes)
        brush_entity_count = len(ov_bents)
        convex_brushes_summary = summarize_convex_brushes(ov_brushes) if include_geometry_lists else []
        brush_entities_summary = summarize_brush_entities_for_context(ov_brushes, ov_bents) if include_geometry_lists else []
        replaced_solid_ids = [int(s) for s in getattr(ov, "replaced_world_solid_ids", ())]
        qh = vmf_backend.quick_hide_state
        quick_hide_info: dict[str, Any] = {
            "active": bool(qh.is_active),
            "isolated_active": bool(qh.isolated_active),
            "hidden_entity_count": int(qh.hidden_entity_count),
            "hidden_ref_count": int(qh.hidden_ref_count),
            "hidden_side_count": int(qh.hidden_side_count),
            "badge_label": qh.badge_label(),
        }
        eff_axis = mirror_axis if mirror_axis is not None else getattr(vmf_backend, "mirror_axis", None)
        symmetry_info: dict[str, Any] = (
            {
                "enabled": True,
                "kind": "vmf_mirror_axis",
                "mode": eff_axis.mode,
                "center_x": round(float(eff_axis.center_x), 2),
                "center_y": round(float(eff_axis.center_y), 2),
                "angle_deg": round(float(eff_axis.angle_deg), 2),
                "swap_faction": bool(eff_axis.swap_faction),
            }
            if eff_axis is not None
            else {"enabled": False, "kind": "vmf_mirror_axis", "mode": "off"}
        )
    else:
        selected = (
            describe_procedural_selection_items(
                project_state,
                heightfield,
                selected_procedural,
                bake_status_fn=bake_status_fn,
                stock_prop_bake_status_fn=stock_prop_bake_status_fn,
            )
            if project_state is not None
            else []
        )
        cordon_box = None
        st_brushes = project_state.convex_brushes if project_state is not None else ()
        st_bents = project_state.brush_entities if project_state is not None else ()
        convex_brush_count = len(st_brushes)
        brush_entity_count = len(st_bents)
        convex_brushes_summary = summarize_convex_brushes(st_brushes) if (include_geometry_lists and project_state is not None) else []
        brush_entities_summary = summarize_brush_entities_for_context(st_brushes, st_bents) if (include_geometry_lists and project_state is not None) else []
        replaced_solid_ids = []
        quick_hide_info = {
            "active": False,
            "isolated_active": False,
            "hidden_entity_count": 0,
            "hidden_ref_count": 0,
            "hidden_side_count": 0,
            "badge_label": "",
        }
        sym_mode = project_state.symmetry_mode.value if project_state is not None else "OFF"
        symmetry_info = {
            "enabled": sym_mode.upper() != "OFF",
            "kind": "procedural_symmetry",
            "mode": sym_mode,
        }

    cordon_bounds_hu = (
        [float(v) for v in (*cordon_box["min_xyz"], *cordon_box["max_xyz"])]
        if isinstance(cordon_box, Mapping)
        and isinstance(cordon_box.get("min_xyz"), (list, tuple))
        and isinstance(cordon_box.get("max_xyz"), (list, tuple))
        and len(cordon_box["min_xyz"]) == 3
        and len(cordon_box["max_xyz"]) == 3
        else None
    )
    out: dict[str, Any] = {
        "ok": True,
        "mode": mode,
        "document_path": document_path,
        "map_name": map_name,
        "is_dirty": bool(is_dirty),
        "has_unsaved_changes": bool(is_dirty),
        "last_saved_revision": int(last_saved_revision) if last_saved_revision is not None else None,
        "overlay_path": str(overlay_path) if overlay_path else None,
        "scene_revision": int(scene_revision) if scene_revision is not None else None,
        "revision_id": revision_id,
        "camera": dict(camera),
        "crosshair_hit": crosshair,
        "selected_refs": selected,
        "selection_count": len(selected),
        "symmetry": symmetry_info,
        "cordon": cordon_box,
        "cordon_bounds_hu": cordon_bounds_hu,
        "quick_hide": quick_hide_info,
        "z_cutaway": dict(z_cutaway) if z_cutaway is not None else {"enabled": False, "cut_z_hu": None},
        "collision_ghost_active": bool(collision_ghost_active),
        "studio_locked_by_user": bool(studio_locked_by_user),
        "chalk_annotations": (
            dict(chalk_annotations)
            if chalk_annotations is not None
            else {
                "annotations_revision": 0,
                "total_count": 0,
                "active_ids": [],
                "red": {"pins": [], "boxes": [], "lines": [], "regions": []},
                "blue": {"pins": [], "boxes": [], "lines": [], "regions": []},
                "yellow": {"pins": [], "boxes": [], "lines": [], "regions": []},
            }
        ),
        "world_bounds_xy": [round(float(v), 2) for v in bounds_xy],
        "convex_brushes": convex_brushes_summary,
        "convex_brush_count": convex_brush_count,
        "brush_entities": brush_entities_summary,
        "brush_entity_count": brush_entity_count,
        "replaced_world_solid_ids": replaced_solid_ids,
        "last_guardian_summary": dict(last_guardian_summary) if last_guardian_summary is not None else None,
    }
    if bridge is not None:
        out["bridge"] = dict(bridge)
    return out


def format_agent_scene_dossier(
    context: Mapping[str, Any],
    *,
    nearby_objects: Sequence[Mapping[str, Any]] = (),
    check_warnings: Sequence[Mapping[str, Any]] = (),
    bridge_status: Mapping[str, Any] | None = None,
) -> str:
    """Format a compact, copy-pasteable Markdown + JSON dossier for coding agents (``Ctrl+K``)."""

    cam = context.get("camera") or {}
    hit = context.get("crosshair_hit") or {}
    selected = context.get("selected_refs") or []
    sym = context.get("symmetry") or {}
    cut = context.get("z_cutaway") or {}
    br = dict(bridge_status or {})

    doc_label = context.get("document_path") or f"<unsaved:{context.get('map_name', 'untitled')}>"
    lines: list[str] = [
        "# Mapire Studio — Agent Scene Dossier",
        "",
        f"- **Workflow**: `{context.get('mode', 'procedural')}` | **Map**: `{context.get('map_name', '')}` | **Dirty**: `{bool(context.get('is_dirty'))}`",
        f"- **Document**: `{doc_label}`",
        f"- **Live Bridge**: `{br.get('execution_mode', 'live_gui')}` | **Port**: `{br.get('port', 'n/a')}` | **GL**: `{br.get('gl_renderer') or 'n/a'}`",
        f"- **Camera**: eye=`{cam.get('eye_hu')}` yaw=`{cam.get('yaw')}` pitch=`{cam.get('pitch')}` fov=`{cam.get('fov')}`",
        f"- **Crosshair Hit**: `{hit.get('hit_hu')}` sector=`{hit.get('sector')}` kind=`{hit.get('hit_kind')}`"
        + (
            f" base_solid_id=`{hit.get('base_solid_id')}` sealer=`{bool(hit.get('is_areaportal_sealer'))}` mat=`{hit.get('material')}`"
            if hit.get("base_solid_id") is not None
            else ""
        ),
        f"- **Symmetry**: `{sym.get('mode', 'off')}` | **Z-Cutaway**: `{cut.get('enabled', False)}` ({cut.get('cut_z_hu')}) | **Selected**: `{len(selected)}` | **Convex Brushes**: `{context.get('convex_brush_count', len(context.get('convex_brushes') or ())) }` | **Brush Entities**: `{context.get('brush_entity_count', len(context.get('brush_entities') or ())) }`",
    ]
    if check_warnings:
        lines.append(f"- **Active Check Warnings ({len(check_warnings)})**:")
        for w in list(check_warnings)[:8]:
            lines.append(f"  - [{w.get('severity', 'warn')}] {w.get('title') or w.get('code')}: {w.get('message') or w.get('detail', '')}")
    for sel_item in selected:
        if isinstance(sel_item, Mapping) and sel_item.get("kind") == "convex_brush" and sel_item.get("faces"):
            lines.append(f"- **Selected Brush Faces (`{sel_item.get('item_id')}`)**:")
            for f_info in list(sel_item["faces"])[:16]:
                lines.append(
                    f"  - face #{f_info['face_index']}: normal=`{f_info['normal']}` center=`{f_info['center_hu']}` area=`{f_info['area']}` mat=`{f_info['material']}`"
                )

    payload = {
        "bridge_status": br,
        "context": {
            "mode": context.get("mode"),
            "document_path": context.get("document_path"),
            "map_name": context.get("map_name"),
            "revision_id": context.get("revision_id"),
            "is_dirty": context.get("is_dirty"),
            "camera": cam,
            "crosshair_hit": hit,
            "selected_refs": list(selected),
            "symmetry": sym,
            "cordon": context.get("cordon"),
            "quick_hide": context.get("quick_hide"),
            "z_cutaway": cut,
            "studio_locked_by_user": bool(context.get("studio_locked_by_user", False)),
            "chalk_annotations": context.get("chalk_annotations"),
            "convex_brushes": list(context.get("convex_brushes") or ()),
            "brush_entities": list(context.get("brush_entities") or ()),
            "replaced_world_solid_ids": list(context.get("replaced_world_solid_ids") or ()),
        },
        "nearby_objects": list(nearby_objects),
        "check_warnings": list(check_warnings)[:16],
    }
    lines.extend(
        [
            "",
            "```json",
            json.dumps(payload, indent=2, ensure_ascii=False),
            "```",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "build_live_context_payload",
    "collect_nearby_objects",
    "compute_crosshair_hit",
    "describe_procedural_selection_items",
    "describe_selected_vmf_refs",
    "format_agent_scene_dossier",
    "raycast_heightfield",
    "world_xy_to_minimap_sector",
]
