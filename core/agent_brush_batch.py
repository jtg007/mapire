"""Pure-core ACID batch builders & context serializers for :class:`ConvexBrush` MCP tools (Etappe 3A.3 & 3B.3).

Supports creation, transform/material update, deletion, and full 3D Hammer-free modeling ops:
- ``create_convex_brush``, ``update_convex_brush``, ``delete_convex_brush``
- ``push_pull_brush_face`` (face index or ``+x/-x/+y/-y/+z/-z`` with Texture-Lock & collapse guard)
- ``deform_brush_edge_or_vertices`` (exact ``f64`` 3D convex hull with coplanar facet merging)
- ``bevel_brush_edge`` (single edge or list of edges, 45° symmetric chamfer)
- ``clip_convex_brush`` (3D plane slice: ``front`` / ``back`` / ``both``)
- ``hollow_convex_brush`` (zero-overlap slabs with deterministic role->ID map)
- ``punch_brush_opening`` (splinter-free Door / Embrasure / Heavy Tank Hangar Gate stamp)
- ``wrap_brush_face_uv`` (``edge_wrap`` / ``planar`` Valve-220 UV transfer)

Works identically across BOTH VMF overlay documents (:class:`VmfOverlayDocument`) and
procedural projects (:class:`ProjectState`) in 1 atomic Undo step.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping, Sequence

from .brush_entities import (
    prune_orphaned_brush_entities,
    translate_brush_entities_for_moved_brushes,
)
from .convex_brush import (
    BrushTargetClass,
    ConvexBrush,
    VALID_BRUSH_TARGET_CLASSES,
    make_box_brush,
    make_convex_brush_from_planes,
    make_convex_brush_from_points,
    make_oriented_box_brush,
    make_wedge_brush,
    next_convex_brush_id,
    remove_convex_brushes,
    upsert_convex_brush,
)
from .convex_brush_csg_safe import (
    OpeningSpec,
    clip_convex_brush_detailed,
    get_opening_preset,
    hollow_convex_brush_detailed,
    punch_brush_opening_detailed,
)
from .convex_brush_edit import (
    BrushEditError,
    bevel_brush_edge,
    deform_brush_edge_delta,
    deform_brush_vertices_convex,
    push_pull_brush_face,
    resolve_brush_face_index,
    wrap_brush_face_uv_on_brush,
)
from .convex_brush_uv import (
    DEFAULT_BRUSH_MATERIAL,
    DEFAULT_TEX_HEIGHT_PX,
    DEFAULT_TEX_WIDTH_PX,
    VALID_BRUSH_UV_MODES,
    BrushFaceSpec,
    apply_brush_uv_mode,
    normalize_brush_material,
)
from .layout import SymmetryMode
from .project_state import ProjectState
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_symmetry import append_mirrored_convex_brush_to_doc
from .structural_grid_guard import StructuralGridError, enforce_structural_grid_on_brush_step
from .symmetry.convex_brushes import mirror_convex_brushes
from .symmetry_transform import resolve_step_symmetry_mode, symmetry_mode_to_axis, transform_convex_brush

CONVEX_BRUSH_BATCH_OPS: frozenset[str] = frozenset(
    (
        "create_convex_brush",
        "update_convex_brush",
        "delete_convex_brush",
        "push_pull_brush_face",
        "deform_brush_edge_or_vertices",
        "bevel_brush_edge",
        "clip_convex_brush",
        "hollow_convex_brush",
        "punch_brush_opening",
        "wrap_brush_face_uv",
    )
)


def _r2(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 2), round(float(vec[1]), 2), round(float(vec[2]), 2)]


def _r4(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4)]


def summarize_convex_brush_faces(brush: ConvexBrush) -> list[dict[str, Any]]:
    """Return compact per-face overview (``face_index``, ``normal``, ``center_hu``, ``area``, ``material``)."""
    geom = brush.geometry()
    faces_out: list[dict[str, Any]] = []
    for rec in geom.faces:
        c = rec.vertices.mean(axis=0)
        faces_out.append(
            {
                "face_index": int(rec.face_index),
                "normal": _r4(rec.normal),
                "center_hu": _r2((float(c[0]), float(c[1]), float(c[2]))),
                "area": round(float(rec.area_hu2), 2),
                "material": rec.material,
            }
        )
    return faces_out


def summarize_convex_brush(brush: ConvexBrush, *, include_faces: bool = False) -> dict[str, Any]:
    """Return a compact agent-readable summary dict for one :class:`ConvexBrush`."""
    out: dict[str, Any] = {
        "id": brush.brush_id,
        "label": brush.label,
        "target_class": brush.target_class,
        "physics_class": brush.physics_class,
        "origin_hu": _r2(brush.origin),
        "bounds_min": _r2(brush.bounds_min),
        "bounds_max": _r2(brush.bounds_max),
        "size_hu": _r2(brush.size_hu),
        "volume_hu3": round(float(brush.volume_hu3), 2),
        "face_count": int(brush.face_count),
        "materials": list(brush.materials),
    }
    if brush.brush_entity_id:
        out["brush_entity_id"] = brush.brush_entity_id
    if brush.source_base_solid_id is not None:
        out["source_base_solid_id"] = int(brush.source_base_solid_id)
    if include_faces:
        out["faces"] = summarize_convex_brush_faces(brush)
    return out


def summarize_convex_brushes(brushes: Sequence[ConvexBrush], *, limit: int = 64) -> list[dict[str, Any]]:
    return [summarize_convex_brush(b) for b in brushes[: max(0, int(limit))]]


def _resolve_tok(raw_id: Any, step_ids: Mapping[str, str] | None) -> str:
    tok = str(raw_id or "").strip()
    if step_ids and tok.startswith("$") and tok in step_ids:
        return step_ids[tok]
    return tok


def _parse_vec3(
    raw: Any,
    field_name: str,
    idx: int,
    op: str,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise fail_fn(idx, op, "INVALID_VECTOR", f"Field {field_name!r} must be a 3-element [x, y, z] list.")
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in vals):
        raise fail_fn(idx, op, "NON_FINITE_COORD", f"Field {field_name!r} contains non-finite numbers.")
    return vals


def _apply_optional_step_uv_mode(
    brush: ConvexBrush,
    step: Mapping[str, Any],
    *,
    explicit_faces: Sequence[Mapping[str, Any]] | None = None,
) -> ConvexBrush:
    """Apply declarative ``uv_mode`` (brush-wide or per-face) onto *brush* when requested."""
    cur = brush
    raw_mode = step.get("uv_mode")
    tex_h = int(step.get("tex_height_px", DEFAULT_TEX_HEIGHT_PX))
    tex_w = int(step.get("tex_width_px", DEFAULT_TEX_WIDTH_PX))
    band_h = float(step["band_height_hu"]) if step.get("band_height_hu") is not None else None
    u_sc = float(step["u_scale"]) if step.get("u_scale") is not None else None
    fit_u = bool(step.get("fit_u", False))

    if raw_mode is not None and str(raw_mode).strip():
        sels = step.get("uv_face_selectors")
        f_idxs: list[int] | None = None
        if isinstance(sels, (list, tuple)) and sels:
            f_idxs = [resolve_brush_face_index(cur, s) for s in sels]
        elif step.get("face_index") is not None or step.get("face_selector") is not None:
            sel = step.get("face_index") if step.get("face_index") is not None else step.get("face_selector")
            f_idxs = [resolve_brush_face_index(cur, sel)]
        cur = apply_brush_uv_mode(
            cur,
            str(raw_mode),  # type: ignore[arg-type]
            face_indices=f_idxs,
            tex_height_px=tex_h,
            tex_width_px=tex_w,
            band_height_hu=band_h,
            u_scale=u_sc,
            fit_u=fit_u,
        )

    if explicit_faces is not None:
        for fi, fdict in enumerate(explicit_faces):
            if isinstance(fdict, Mapping) and fdict.get("uv_mode") and fi < cur.face_count:
                cur = apply_brush_uv_mode(
                    cur,
                    str(fdict["uv_mode"]),  # type: ignore[arg-type]
                    face_indices=(fi,),
                    tex_height_px=int(fdict.get("tex_height_px", tex_h)),
                    tex_width_px=int(fdict.get("tex_width_px", tex_w)),
                    band_height_hu=float(fdict["band_height_hu"]) if fdict.get("band_height_hu") is not None else band_h,
                    u_scale=float(fdict["u_scale"]) if fdict.get("u_scale") is not None else u_sc,
                    fit_u=bool(fdict.get("fit_u", fit_u)),
                )
    return cur


def _build_convex_brush_from_step(
    step: Mapping[str, Any],
    idx: int,
    op: str,
    existing: Sequence[ConvexBrush],
    fail_fn: Callable[[int, str, str, str], Exception],
) -> ConvexBrush:
    bid = str(step.get("brush_id") or step.get("id") or "").strip() or next_convex_brush_id(existing)
    tc_raw = str(step.get("target_class") or step.get("structural_role") or "func_detail").strip().lower()
    if tc_raw not in VALID_BRUSH_TARGET_CLASSES:
        raise fail_fn(idx, op, "INVALID_TARGET_CLASS", f"target_class must be 'func_detail' or 'worldspawn', got {tc_raw!r}.")
    target_class: BrushTargetClass = tc_raw  # type: ignore[assignment]
    label = str(step.get("label") or "").strip()
    group_id = str(step.get("group_id") or "").strip()
    mat_raw = str(step.get("material") or DEFAULT_BRUSH_MATERIAL)

    try:
        material = normalize_brush_material(mat_raw)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_MATERIAL", str(exc)) from exc

    raw_faces = step.get("faces") or step.get("planes")
    raw_points = step.get("points")
    shape = str(step.get("shape") or "box").strip().lower()

    try:
        if raw_faces is not None:
            if not isinstance(raw_faces, (list, tuple)) or len(raw_faces) < 4:
                raise ValueError("Explicit 'faces'/'planes' must contain at least 4 face specs.")
            faces = tuple(BrushFaceSpec.from_dict(item) for item in raw_faces)
            auto_nd = bool(step.get("auto_nodraw_hidden", False))
            br = make_convex_brush_from_planes(
                bid, faces, target_class=target_class, auto_nodraw_hidden=auto_nd, label=label, group_id=group_id
            )
            return _apply_optional_step_uv_mode(br, step, explicit_faces=raw_faces)

        if raw_points is not None:
            auto_nd = bool(step.get("auto_nodraw_hidden", True))
            br = make_convex_brush_from_points(
                bid,
                raw_points,
                material=material,
                target_class=target_class,
                auto_nodraw_hidden=auto_nd,
                label=label,
                group_id=group_id,
            )
            return _apply_optional_step_uv_mode(br, step)

        auto_nd = bool(step.get("auto_nodraw_hidden", True))
        if shape in ("ramp", "wedge"):
            orig = _parse_vec3(step.get("origin", [0.0, 0.0, 0.0]), "origin", idx, op, fail_fn)
            if "size_hu" in step:
                sz = _parse_vec3(step["size_hu"], "size_hu", idx, op, fail_fn)
                lu, wv, hw = sz[0], sz[1], sz[2]
            else:
                lu = float(step.get("length_hu", step.get("length_u", 256.0)))
                wv = float(step.get("width_hu", step.get("width_v", 128.0)))
                hw = float(step.get("height_hu", step.get("height_w", 64.0)))
            yaw_rad = math.radians(float(step.get("yaw", step.get("yaw_degrees", 0.0))))
            u_axis = step.get("u_axis") or (math.cos(yaw_rad), math.sin(yaw_rad), 0.0)
            v_axis = step.get("v_axis") or (-math.sin(yaw_rad), math.cos(yaw_rad), 0.0)
            w_axis = step.get("w_axis") or (0.0, 0.0, 1.0)
            ramp_dir = str(step.get("ramp_dir") or "+u").strip().lower()
            br = make_wedge_brush(
                bid,
                orig,
                u_axis,
                v_axis,
                w_axis,
                lu,
                wv,
                hw,
                ramp_dir=ramp_dir,  # type: ignore[arg-type]
                material=material,
                target_class=target_class,
                auto_nodraw_hidden=auto_nd,
                label=label,
                group_id=group_id,
            )
            return _apply_optional_step_uv_mode(br, step)

        raw_bmin = step.get("bounds_min") if "bounds_min" in step else step.get("min_xyz")
        raw_bmax = step.get("bounds_max") if "bounds_max" in step else step.get("max_xyz")
        if raw_bmin is not None and raw_bmax is not None:
            bmin = _parse_vec3(raw_bmin, "bounds_min", idx, op, fail_fn)
            bmax = _parse_vec3(raw_bmax, "bounds_max", idx, op, fail_fn)
            br = make_box_brush(
                bid,
                bmin,
                bmax,
                material=material,
                target_class=target_class,
                auto_nodraw_hidden=auto_nd,
                label=label,
                group_id=group_id,
            )
            return _apply_optional_step_uv_mode(br, step)

        if "size_hu" in step:
            sz = _parse_vec3(step["size_hu"], "size_hu", idx, op, fail_fn)
            lu, wv, hw = sz[0], sz[1], sz[2]
        else:
            lu = float(step.get("length_hu", 128.0))
            wv = float(step.get("width_hu", 128.0))
            hw = float(step.get("height_hu", 128.0))

        yaw_rad = math.radians(float(step.get("yaw", step.get("yaw_degrees", 0.0))))
        u_axis = tuple(float(v) for v in (step.get("u_axis") or (math.cos(yaw_rad), math.sin(yaw_rad), 0.0)))
        v_axis = tuple(float(v) for v in (step.get("v_axis") or (-math.sin(yaw_rad), math.cos(yaw_rad), 0.0)))
        w_axis = tuple(float(v) for v in (step.get("w_axis") or (0.0, 0.0, 1.0)))

        if "center" in step:
            ctr = _parse_vec3(step["center"], "center", idx, op, fail_fn)
            orig = (
                ctr[0] - 0.5 * (lu * u_axis[0] + wv * v_axis[0] + hw * w_axis[0]),
                ctr[1] - 0.5 * (lu * u_axis[1] + wv * v_axis[1] + hw * w_axis[1]),
                ctr[2] - 0.5 * (lu * u_axis[2] + wv * v_axis[2] + hw * w_axis[2]),
            )
        else:
            orig = _parse_vec3(step.get("origin", [0.0, 0.0, 0.0]), "origin", idx, op, fail_fn)

        br = make_oriented_box_brush(
            bid,
            orig,
            u_axis,
            v_axis,
            w_axis,
            lu,
            wv,
            hw,
            material=material,
            target_class=target_class,
            auto_nodraw_hidden=auto_nd,
            label=label,
            group_id=group_id,
        )
        return _apply_optional_step_uv_mode(br, step)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_CONVEX_BRUSH", str(exc)) from exc


def _update_convex_brush_from_step(
    brush: ConvexBrush,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> ConvexBrush:
    cur = brush
    tex_lock = bool(step.get("texture_lock", True))
    try:
        raw_trans = step.get("translate") if step.get("translate") is not None else step.get("delta_xyz")
        if raw_trans is not None:
            dx, dy, dz = _parse_vec3(raw_trans, "translate", idx, op, fail_fn)
            cur = cur.translated(dx, dy, dz, texture_lock=tex_lock)
        if "rotate" in step and step["rotate"] is not None:
            ang = _parse_vec3(step["rotate"], "rotate", idx, op, fail_fn)
            piv = _parse_vec3(step["pivot"], "pivot", idx, op, fail_fn) if step.get("pivot") is not None else None
            cur = cur.rotated(ang, pivot=piv, texture_lock=tex_lock)
        if "material" in step and step["material"] is not None:
            mat = normalize_brush_material(str(step["material"]))
            if step.get("face_index") is not None:
                cur = cur.with_face_material(int(step["face_index"]), mat)
            else:
                cur = cur.with_all_materials(mat, preserve_nodraw=bool(step.get("preserve_nodraw", False)))
        if isinstance(step.get("face_materials"), Mapping):
            for fk, fv in step["face_materials"].items():
                cur = cur.with_face_material(int(fk), str(fv))
        if "target_class" in step and step["target_class"] is not None:
            tc = str(step["target_class"]).strip().lower()
            if tc not in VALID_BRUSH_TARGET_CLASSES:
                raise ValueError(f"Unsupported target_class {tc!r}")
            cur = cur.with_target_class(tc)  # type: ignore[arg-type]
        if "label" in step and step["label"] is not None:
            cur = replace(cur, label=str(step["label"]).strip())
        if step.get("uv_mode") is not None:
            cur = _apply_optional_step_uv_mode(cur, step)
    except (ValueError, IndexError) as exc:
        raise fail_fn(idx, op, "INVALID_CONVEX_BRUSH_UPDATE", str(exc)) from exc
    return cur


def _apply_modeling_step_on_brushes(
    brushes: tuple[ConvexBrush, ...],
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str] | None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[tuple[ConvexBrush, ...], dict[str, Any]]:
    """Shared pure-core implementation of all Etappe 3B.3 brush modeling & safe-CSG batch ops."""
    by_id = {b.brush_id: b for b in brushes}

    def _require_brush(field: str = "brush_id") -> ConvexBrush:
        raw = step.get(field) if field != "brush_id" else (step.get("brush_id") or step.get("id"))
        bid = _resolve_tok(raw, step_ids)
        target = by_id.get(bid)
        if target is None:
            raise fail_fn(idx, op, "NOT_FOUND", f"Convex brush {bid!r} not found.")
        return target

    try:
        if op == "push_pull_brush_face":
            target = _require_brush()
            face_sel = step.get("face_index")
            if face_sel is None:
                face_sel = step.get("face_selector")
            if face_sel is None:
                face_sel = step.get("face")
            if face_sel is None:
                raise fail_fn(idx, op, "MISSING_FACE", "push_pull_brush_face requires 'face_index' or 'face_selector'.")
            raw_delta = step.get("delta_hu") if "delta_hu" in step else step.get("delta")
            if raw_delta is None:
                raise fail_fn(idx, op, "MISSING_DELTA", "push_pull_brush_face requires 'delta_hu'.")
            updated = push_pull_brush_face(
                target,
                face_sel,
                float(raw_delta),
                texture_lock=bool(step.get("texture_lock", True)),
                clamp=bool(step.get("clamp", False)),
            )
            nxt = upsert_convex_brush(brushes, updated)
            return nxt, {
                "step": idx,
                "op": op,
                "brush_id": updated.brush_id,
                "brush": summarize_convex_brush(updated),
            }

        if op == "deform_brush_edge_or_vertices":
            target = _require_brush()
            tex_lock = bool(step.get("texture_lock", True))
            coplanar_eps = float(step.get("coplanar_eps", 1e-5))
            edge_spec = step.get("edge")
            if edge_spec is None:
                edge_spec = step.get("edge_vertex_pair")
            if edge_spec is None:
                edge_spec = step.get("edge_index")
            if edge_spec is None:
                edge_spec = step.get("edge_faces")

            if edge_spec is not None:
                raw_d = step.get("delta_xyz") if step.get("delta_xyz") is not None else step.get("delta")
                if raw_d is None:
                    raise fail_fn(idx, op, "MISSING_DELTA", "Edge deform requires 'delta_xyz' or 'delta'.")
                dvec = _parse_vec3(raw_d, "delta_xyz", idx, op, fail_fn)
                updated = deform_brush_edge_delta(
                    target, edge_spec, dvec, texture_lock=tex_lock, coplanar_eps=coplanar_eps
                )
            else:
                moved = step.get("moved_vertices")
                if moved is None:
                    moved = step.get("vertices")
                if moved is None:
                    raise fail_fn(
                        idx,
                        op,
                        "MISSING_DEFORM_SPEC",
                        "deform_brush_edge_or_vertices requires ('edge' + 'delta_xyz') or 'moved_vertices'.",
                    )
                if isinstance(moved, Mapping):
                    moved = {int(k): v for k, v in moved.items()}
                updated = deform_brush_vertices_convex(
                    target, moved, texture_lock=tex_lock, coplanar_eps=coplanar_eps
                )
            nxt = upsert_convex_brush(brushes, updated)
            return nxt, {
                "step": idx,
                "op": op,
                "brush_id": updated.brush_id,
                "face_count": int(updated.face_count),
                "brush": summarize_convex_brush(updated),
            }

        if op == "bevel_brush_edge":
            target = _require_brush()
            raw_inset = step.get("inset_hu") if "inset_hu" in step else step.get("inset")
            if raw_inset is None:
                raise fail_fn(idx, op, "MISSING_INSET", "bevel_brush_edge requires 'inset_hu'.")
            inset = float(raw_inset)
            mat = str(step["material"]) if step.get("material") is not None else None
            tex_lock = bool(step.get("texture_lock", True))
            clamp = bool(step.get("clamp", False))

            edges_list = step.get("edges")
            if isinstance(edges_list, (list, tuple)) and edges_list:
                cur = target
                for e_item in edges_list:
                    cur = bevel_brush_edge(cur, e_item, inset, material=mat, texture_lock=tex_lock, clamp=clamp)
                updated = cur
            else:
                edge_spec = step.get("edge")
                if edge_spec is None:
                    edge_spec = step.get("edge_vertex_pair")
                if edge_spec is None:
                    edge_spec = step.get("edge_index")
                if edge_spec is None:
                    edge_spec = step.get("edge_faces")
                if edge_spec is None:
                    raise fail_fn(idx, op, "MISSING_EDGE", "bevel_brush_edge requires 'edge' or 'edges'.")
                updated = bevel_brush_edge(target, edge_spec, inset, material=mat, texture_lock=tex_lock, clamp=clamp)
            nxt = upsert_convex_brush(brushes, updated)
            return nxt, {
                "step": idx,
                "op": op,
                "brush_id": updated.brush_id,
                "face_count": int(updated.face_count),
                "brush": summarize_convex_brush(updated),
            }

        if op == "clip_convex_brush":
            target = _require_brush()
            p0 = _parse_vec3(step.get("plane_point"), "plane_point", idx, op, fail_fn)
            n = _parse_vec3(step.get("plane_normal"), "plane_normal", idx, op, fail_fn)
            keep = str(step.get("keep") or "both").strip().lower()
            cap_mat = str(step["cap_material"]) if step.get("cap_material") is not None else None
            res = clip_convex_brush_detailed(
                target,
                p0,
                n,
                keep=keep,  # type: ignore[arg-type]
                cap_material=cap_mat,
                existing_brushes=brushes,
            )
            nxt = brushes
            if res.clipped:
                nxt = remove_convex_brushes(nxt, (target.brush_id,))
                for piece in res.brushes:
                    nxt = upsert_convex_brush(nxt, piece)
            cids = [b.brush_id for b in res.brushes]
            if step_ids is not None and cids:
                step_ids[f"$step_{idx}"] = cids[0]
                step_ids[f"$step_{idx}.all"] = ",".join(cids)
                if len(cids) >= 2:
                    step_ids[f"$step_{idx}.front"] = cids[0]
                    step_ids[f"$step_{idx}.back"] = cids[1]
            return nxt, {
                "step": idx,
                "op": op,
                "clipped": bool(res.clipped),
                "note": res.note,
                "brush_id": cids[0] if cids else target.brush_id,
                "created_ids": cids,
                "brushes": [summarize_convex_brush(b) for b in res.brushes],
            }

        if op == "hollow_convex_brush":
            target = _require_brush()
            raw_t = (
                step.get("wall_thickness_hu")
                if "wall_thickness_hu" in step
                else (step.get("wall_thickness") if "wall_thickness" in step else step.get("thickness_hu"))
            )
            if raw_t is None:
                raise fail_fn(idx, op, "MISSING_WALL_THICKNESS", "hollow_convex_brush requires 'wall_thickness_hu'.")
            int_mat = str(step["interior_material"]) if step.get("interior_material") is not None else None
            res = hollow_convex_brush_detailed(
                target, float(raw_t), existing_brushes=brushes, interior_material=int_mat
            )
            nxt = remove_convex_brushes(brushes, (target.brush_id,))
            for slab in res.brushes:
                nxt = upsert_convex_brush(nxt, slab)
            cids = [b.brush_id for b in res.brushes]
            if step_ids is not None and cids:
                step_ids[f"$step_{idx}"] = cids[0]
                step_ids[f"$step_{idx}.all"] = ",".join(cids)
                for role, cid in res.roles.items():
                    step_ids[f"$step_{idx}.{role}"] = cid
            return nxt, {
                "step": idx,
                "op": op,
                "replaced_brush_id": target.brush_id,
                "created_ids": cids,
                "roles": dict(res.roles),
                "brushes": [summarize_convex_brush(b) for b in res.brushes],
            }

        if op == "punch_brush_opening":
            target = _require_brush()
            face_sel = step.get("face_selector")
            if face_sel is None:
                face_sel = step.get("face_index")
            if face_sel is None:
                face_sel = step.get("face")
            if face_sel is None:
                face_sel = "+x"
            preset_raw = step.get("preset")
            if preset_raw:
                p = get_opening_preset(str(preset_raw))
                w_hu = float(step.get("width_hu", p.width_hu))
                h_hu = float(step.get("height_hu", p.height_hu))
                sill_hu = float(step.get("sill_offset_hu", p.sill_offset_hu))
            else:
                if "width_hu" not in step or "height_hu" not in step:
                    raise fail_fn(
                        idx,
                        op,
                        "MISSING_OPENING_SIZE",
                        "punch_brush_opening requires 'preset' or ('width_hu' and 'height_hu').",
                    )
                w_hu = float(step["width_hu"])
                h_hu = float(step["height_hu"])
                sill_hu = float(step.get("sill_offset_hu", 0.0))
            lat_hu = float(step.get("lateral_offset_hu", 0.0))
            rev_mat = str(step["reveal_material"]) if step.get("reveal_material") is not None else None
            spec = OpeningSpec(
                face_selector=face_sel,
                width_hu=w_hu,
                height_hu=h_hu,
                sill_offset_hu=sill_hu,
                lateral_offset_hu=lat_hu,
                reveal_material=rev_mat,
            )
            res = punch_brush_opening_detailed(target, spec, existing_brushes=brushes)
            nxt = remove_convex_brushes(brushes, (target.brush_id,))
            for piece in res.brushes:
                nxt = upsert_convex_brush(nxt, piece)
            cids = [b.brush_id for b in res.brushes]
            if step_ids is not None and cids:
                step_ids[f"$step_{idx}"] = cids[0]
                step_ids[f"$step_{idx}.all"] = ",".join(cids)
                for role, cid in res.roles.items():
                    step_ids[f"$step_{idx}.{role}"] = cid
            return nxt, {
                "step": idx,
                "op": op,
                "replaced_brush_id": target.brush_id,
                "created_ids": cids,
                "roles": dict(res.roles),
                "brushes": [summarize_convex_brush(b) for b in res.brushes],
            }

        if op == "wrap_brush_face_uv":
            raw_uv_mode = str(step.get("uv_mode") or step.get("mode") or "edge_wrap").strip().lower()
            src_raw = step.get("source_brush_id") or step.get("brush_id") or step.get("id")
            src_id = _resolve_tok(src_raw, step_ids)
            src_brush = by_id.get(src_id)
            if src_brush is None:
                raise fail_fn(idx, op, "NOT_FOUND", f"Source convex brush {src_id!r} not found.")
            dst_raw = step.get("target_brush_id") or src_id
            dst_id = _resolve_tok(dst_raw, step_ids)
            dst_brush = by_id.get(dst_id)
            if dst_brush is None:
                raise fail_fn(idx, op, "NOT_FOUND", f"Target convex brush {dst_id!r} not found.")
            src_face = step.get("source_face") if step.get("source_face") is not None else step.get("source_face_index")
            dst_face = step.get("target_face") if step.get("target_face") is not None else step.get("target_face_index")
            if raw_uv_mode in VALID_BRUSH_UV_MODES and (raw_uv_mode != "world_wrap" or src_face is None):
                f_idxs = [resolve_brush_face_index(dst_brush, dst_face)] if dst_face is not None else None
                updated = apply_brush_uv_mode(
                    dst_brush,
                    raw_uv_mode,  # type: ignore[arg-type]
                    face_indices=f_idxs,
                    tex_height_px=int(step.get("tex_height_px", DEFAULT_TEX_HEIGHT_PX)),
                    tex_width_px=int(step.get("tex_width_px", DEFAULT_TEX_WIDTH_PX)),
                    band_height_hu=float(step["band_height_hu"]) if step.get("band_height_hu") is not None else None,
                    u_scale=float(step["u_scale"]) if step.get("u_scale") is not None else None,
                    fit_u=bool(step.get("fit_u", False)),
                )
                nxt = upsert_convex_brush(brushes, updated)
                return nxt, {
                    "step": idx,
                    "op": op,
                    "brush_id": updated.brush_id,
                    "target_face_index": int(f_idxs[0]) if f_idxs else None,
                    "mode": raw_uv_mode,
                    "uv_mode": raw_uv_mode,
                    "brush": summarize_convex_brush(updated),
                }
            if src_face is None or dst_face is None:
                raise fail_fn(idx, op, "MISSING_FACE", "wrap_brush_face_uv requires 'source_face' and 'target_face'.")
            mode = "edge_wrap" if raw_uv_mode == "world_wrap" else raw_uv_mode
            updated = wrap_brush_face_uv_on_brush(
                src_brush,
                src_face,
                dst_brush,
                dst_face,
                mode=mode,  # type: ignore[arg-type]
            )
            dst_idx = resolve_brush_face_index(updated, dst_face)
            nxt = upsert_convex_brush(brushes, updated)
            return nxt, {
                "step": idx,
                "op": op,
                "brush_id": updated.brush_id,
                "target_face_index": int(dst_idx),
                "mode": mode,
                "brush": summarize_convex_brush(updated),
            }
    except BrushEditError as exc:
        raise fail_fn(idx, op, exc.code, exc.message) from exc
    except (ValueError, IndexError, TypeError) as exc:
        raise fail_fn(idx, op, "INVALID_BRUSH_MODELING_OP", str(exc)) from exc

    raise fail_fn(idx, op, "UNKNOWN_OP", f"Unsupported convex brush op {op!r}")


def apply_convex_brush_vmf_step(
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    mirror_axis: Any = None,
    step_ids: dict[str, str] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Apply one convex-brush ACID batch step onto a :class:`VmfOverlayDocument`."""
    grid_hu = getattr(doc, "structural_grid_hu", None)
    if op == "create_convex_brush":
        try:
            eff_step = enforce_structural_grid_on_brush_step(op, step, grid_hu=grid_hu)
        except StructuralGridError as exc:
            raise fail_fn(idx, op, exc.code, exc.message) from exc
        brush = _build_convex_brush_from_step(eff_step, idx, op, doc.convex_brushes, fail_fn)
        doc = doc.with_convex_brush(brush)
        created_ids = [brush.brush_id]
        try:
            sym_mode = resolve_step_symmetry_mode(eff_step, fallback_axis=mirror_axis)
        except ValueError as exc:
            raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc
        if sym_mode != "none":
            cx = float(getattr(mirror_axis, "center_x", 0.0)) if mirror_axis is not None else 0.0
            cy = float(getattr(mirror_axis, "center_y", 0.0)) if mirror_axis is not None else 0.0
            if eff_step.get("symmetry_mode") is not None or eff_step.get("mirror_180"):
                eff_sym_axis = symmetry_mode_to_axis(sym_mode, center_x=cx, center_y=cy, swap_faction=bool(getattr(mirror_axis, "swap_faction", True)))
                doc, partner = append_mirrored_convex_brush_to_doc(doc, brush, eff_sym_axis)
                if partner is not None:
                    created_ids.append(partner.brush_id)
            elif mirror_axis is not None and getattr(mirror_axis, "enabled", False):
                doc, partner = append_mirrored_convex_brush_to_doc(doc, brush, mirror_axis)
                if partner is not None:
                    created_ids.append(partner.brush_id)
        if step_ids is not None:
            step_ids[f"$step_{idx}"] = brush.brush_id
        return doc, {"step": idx, "op": op, "brush_id": brush.brush_id, "created_ids": created_ids, "symmetry_mode": sym_mode, "brush": summarize_convex_brush(brush)}

    if op == "update_convex_brush":
        bid = _resolve_tok(step.get("brush_id") or step.get("id"), step_ids)
        target = next((b for b in doc.convex_brushes if b.brush_id == bid), None)
        if target is None:
            raise fail_fn(idx, op, "NOT_FOUND", f"Convex brush {bid!r} not found in VMF overlay.")
        try:
            eff_step = enforce_structural_grid_on_brush_step(op, step, grid_hu=grid_hu, target_brush=target)
        except StructuralGridError as exc:
            raise fail_fn(idx, op, exc.code, exc.message) from exc
        updated = _update_convex_brush_from_step(target, eff_step, idx, op, fail_fn)
        doc = doc.with_convex_brush(updated)
        raw_trans = eff_step.get("translate") if eff_step.get("translate") is not None else eff_step.get("delta_xyz")
        if raw_trans is not None and updated.brush_entity_id:
            dx, dy, dz = _parse_vec3(raw_trans, "translate", idx, op, fail_fn)
            nxt_ents = translate_brush_entities_for_moved_brushes(doc.convex_brushes, doc.brush_entities, (updated.brush_id,), (dx, dy, dz))
            doc = doc.with_brushes_and_entities(doc.convex_brushes, nxt_ents)
        return doc, {"step": idx, "op": op, "brush_id": updated.brush_id, "brush": summarize_convex_brush(updated)}

    if op == "delete_convex_brush":
        ids_raw = step.get("brush_ids")
        if isinstance(ids_raw, (list, tuple)):
            drop_ids = [_resolve_tok(x, step_ids) for x in ids_raw if _resolve_tok(x, step_ids)]
        else:
            one = _resolve_tok(step.get("brush_id") or step.get("id"), step_ids)
            drop_ids = [one] if one else []
        if not drop_ids:
            raise fail_fn(idx, op, "MISSING_ID", "delete_convex_brush requires 'brush_id' or 'brush_ids'.")
        existing_ids = {b.brush_id for b in doc.convex_brushes}
        missing = [bid for bid in drop_ids if bid not in existing_ids]
        if missing:
            raise fail_fn(idx, op, "NOT_FOUND", f"Convex brush ID(s) not found: {missing}")
        doc = doc.without_convex_brushes(drop_ids)
        return doc, {"step": idx, "op": op, "deleted_ids": drop_ids}

    bid = _resolve_tok(step.get("brush_id") or step.get("id"), step_ids)
    target = next((b for b in doc.convex_brushes if b.brush_id == bid), None) if bid else None
    try:
        eff_step = enforce_structural_grid_on_brush_step(op, step, grid_hu=grid_hu, target_brush=target)
    except StructuralGridError as exc:
        raise fail_fn(idx, op, exc.code, exc.message) from exc
    nxt_brushes, res = _apply_modeling_step_on_brushes(
        doc.convex_brushes, eff_step, idx, op, step_ids=step_ids, fail_fn=fail_fn
    )
    return replace(doc, convex_brushes=nxt_brushes), res


def apply_convex_brush_procedural_step(
    state: ProjectState,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[ProjectState, dict[str, Any]]:
    """Apply one convex-brush ACID batch step onto a procedural :class:`ProjectState`."""
    if op == "create_convex_brush":
        brush = _build_convex_brush_from_step(step, idx, op, state.convex_brushes, fail_fn)
        cur = upsert_convex_brush(state.convex_brushes, brush)
        created_ids = [brush.brush_id]
        try:
            sym_mode = resolve_step_symmetry_mode(step)
        except ValueError as exc:
            raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc
        if step.get("symmetry_mode") is not None or step.get("mirror_180"):
            if sym_mode != "none":
                pid = next_convex_brush_id(cur)
                partner = transform_convex_brush(brush, sym_mode, new_brush_id=pid, texture_lock=True)
                cur = upsert_convex_brush(cur, partner)
                created_ids.append(partner.brush_id)
        elif bool(step.get("mirror", False)) and state.symmetry_mode is not SymmetryMode.OFF:
            for partner in mirror_convex_brushes(brush, state.symmetry_mode, cur):
                cur = upsert_convex_brush(cur, partner)
                created_ids.append(partner.brush_id)
        if step_ids is not None:
            step_ids[f"$step_{idx}"] = brush.brush_id
        return replace(state, convex_brushes=cur), {
            "step": idx,
            "op": op,
            "brush_id": brush.brush_id,
            "created_ids": created_ids,
            "brush": summarize_convex_brush(brush),
        }

    if op == "update_convex_brush":
        bid = _resolve_tok(step.get("brush_id") or step.get("id"), step_ids)
        target = next((b for b in state.convex_brushes if b.brush_id == bid), None)
        if target is None:
            raise fail_fn(idx, op, "NOT_FOUND", f"Convex brush {bid!r} not found in project.")
        updated = _update_convex_brush_from_step(target, step, idx, op, fail_fn)
        nxt_b = upsert_convex_brush(state.convex_brushes, updated)
        nxt_e = state.brush_entities
        raw_trans = step.get("translate") if step.get("translate") is not None else step.get("delta_xyz")
        if raw_trans is not None and updated.brush_entity_id:
            dx, dy, dz = _parse_vec3(raw_trans, "translate", idx, op, fail_fn)
            nxt_e = translate_brush_entities_for_moved_brushes(nxt_b, nxt_e, (updated.brush_id,), (dx, dy, dz))
        return replace(state, convex_brushes=nxt_b, brush_entities=nxt_e), {
            "step": idx,
            "op": op,
            "brush_id": updated.brush_id,
            "brush": summarize_convex_brush(updated),
        }

    if op == "delete_convex_brush":
        ids_raw = step.get("brush_ids")
        if isinstance(ids_raw, (list, tuple)):
            drop_ids = [_resolve_tok(x, step_ids) for x in ids_raw if _resolve_tok(x, step_ids)]
        else:
            one = _resolve_tok(step.get("brush_id") or step.get("id"), step_ids)
            drop_ids = [one] if one else []
        if not drop_ids:
            raise fail_fn(idx, op, "MISSING_ID", "delete_convex_brush requires 'brush_id' or 'brush_ids'.")
        existing_ids = {b.brush_id for b in state.convex_brushes}
        missing = [bid for bid in drop_ids if bid not in existing_ids]
        if missing:
            raise fail_fn(idx, op, "NOT_FOUND", f"Convex brush ID(s) not found: {missing}")
        nxt_b = remove_convex_brushes(state.convex_brushes, drop_ids)
        nxt_e = prune_orphaned_brush_entities(nxt_b, state.brush_entities)
        return replace(state, convex_brushes=nxt_b, brush_entities=nxt_e), {
            "step": idx,
            "op": op,
            "deleted_ids": drop_ids,
        }

    nxt_brushes, res = _apply_modeling_step_on_brushes(
        state.convex_brushes, step, idx, op, step_ids=step_ids, fail_fn=fail_fn
    )
    return replace(state, convex_brushes=nxt_brushes), res


__all__ = [
    "CONVEX_BRUSH_BATCH_OPS",
    "apply_convex_brush_procedural_step",
    "apply_convex_brush_vmf_step",
    "summarize_convex_brush",
    "summarize_convex_brush_faces",
    "summarize_convex_brushes",
]
