"""Pure-core geometry & terrain builders backing :mod:`core.build_recipes` (Etappe 2D).

Contains the deterministic 3D geometry & yard-flattening implementations for:
- ``fortified_parapet_line``
- ``bunker_emplacement``
- ``cleared_build_yard``
- ``armored_seeder_gate``

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .convex_brush import ConvexBrush, make_box_brush, make_oriented_box_brush, make_wedge_brush
from .convex_brush_csg_safe import OpeningSpec, hollow_convex_brush_detailed, punch_brush_opening_detailed
from .convex_brush_edit import bevel_brush_edge, wrap_brush_face_uv_on_brush
from .convex_brush_uv import TOOL_CLIP, TOOL_NODRAW, TOOL_PLAYERCLIP
from .empires_build_catalog import BuildingKind, BuildRuleProfile
from .empires_build_rules import EmpiresBuildContext, evaluate_placement_point
from .layout import Faction, Point2D
from .mprefab import MprefabDefinition
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .terrain_settings import SculptFalloff, SculptKind, SculptStroke

THEME_MATERIALS: dict[str, tuple[str, str, str]] = {
    "be": ("concrete/concretewall008a", "metal/metalwall014a", "concrete/concretefloor005a"),
    "nf": ("concrete/concretewall012a", "metal/metalwall032a", "concrete/concretefloor012a"),
    "neutral": ("concrete/concretewall004a", "metal/metalwall021a", "concrete/concretefloor005a"),
}

_DECORATIVE_PROP_KINDS: frozenset[str] = frozenset(
    ("tree", "tree_small", "rock_large", "rock_medium", "cliff_rock", "bush", "grass", "rubble", "stump", "foliage", "debris")
)
_DECORATIVE_MODEL_TOKENS: tuple[str, ...] = (
    "tree", "pine", "spruce", "fir", "bush", "foliage", "grass", "shrub", "fern",
    "rock", "cliff", "boulder", "stone", "rubble", "debris", "stump", "log",
)
_PROTECTED_PROP_TOKENS: tuple[str, ...] = (
    "bunker", "bridge", "gallery", "viaduct", "gate", "tower", "building", "refinery", "barracks", "factory", "radar", "turret",
)


def r2(v: float) -> float: return round(float(v), 2)
def snap16(v: float) -> float: return float(round(float(v) / 16.0) * 16.0)


def alloc_id(prefix: str, used: set[str]) -> str:
    if prefix not in used:
        used.add(prefix)
        return prefix
    n = 1
    while f"{prefix}_{n:03d}" in used:
        n += 1
    eid = f"{prefix}_{n:03d}"
    used.add(eid)
    return eid


def _swap_theme(theme: str) -> str:
    t = theme.strip().lower()
    return "nf" if t == "be" else ("be" if t == "nf" else "neutral")
def _local_pt(origin: tuple[float, float, float], u: tuple[float, float, float], v: tuple[float, float, float], lu: float, lv: float, lz: float) -> tuple[float, float, float]:
    return (origin[0] + u[0] * lu + v[0] * lv, origin[1] + u[1] * lu + v[1] * lv, origin[2] + lz)


def _oriented_box_local(
    bid: str, origin: tuple[float, float, float], u: tuple[float, float, float], v: tuple[float, float, float],
    u0: float, u1: float, v0: float, v1: float, z0: float, z1: float,
    *, material: str, target_class: str = "func_detail", label: str = "", group_id: str = "",
) -> ConvexBrush:
    corner = _local_pt(origin, u, v, min(u0, u1), min(v0, v1), min(z0, z1))
    return make_oriented_box_brush(
        bid, corner, u, v, (0.0, 0.0, 1.0), abs(u1 - u0), abs(v1 - v0), abs(z1 - z0),
        material=material, target_class=target_class,  # type: ignore[arg-type]
        auto_nodraw_hidden=False, label=label, group_id=group_id,
    )


def point_in_polygon_xy(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    inside, n = False, len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def _polygon_outside_distance_vec(px: np.ndarray, py: np.ndarray, poly: Sequence[tuple[float, float]]) -> np.ndarray:
    n = len(poly)
    inside = np.zeros(px.shape, dtype=bool)
    min_d2 = np.full(px.shape, np.inf, dtype=np.float64)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        cond = (ay > py) != (by > py)
        denom = (by - ay) if abs(by - ay) > 1e-12 else 1e-12
        inside ^= cond & (px < ax + (py - ay) * (bx - ax) / denom)
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            d2 = (px - ax) ** 2 + (py - ay) ** 2
        else:
            t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0)
            d2 = (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2
        min_d2 = np.minimum(min_d2, d2)
    return np.where(inside, 0.0, np.sqrt(min_d2))


def resolve_yard_polygon(params: Mapping[str, Any], idx: int, fail_fn: Callable[[int, str, str, str], Exception]) -> list[tuple[float, float]]:
    raw_poly = params.get("region_polygon_hu") or params.get("polygon_hu")
    if raw_poly is not None:
        if not isinstance(raw_poly, (list, tuple)) or len(raw_poly) < 3:
            raise fail_fn(idx, "expand_recipe", "INVALID_POLYGON", "cleared_build_yard requires >= 3 [x, y] polygon vertices.")
        pts = [(float(p[0]), float(p[1])) for p in raw_poly]
    else:
        ctr, sz = params.get("center_hu") or params.get("origin_hu"), params.get("size_hu")
        if ctr is None or sz is None or len(ctr) < 2 or len(sz) < 2:
            raise fail_fn(idx, "expand_recipe", "MISSING_YARD_REGION", "cleared_build_yard requires 'region_polygon_hu' or ('center_hu' + 'size_hu').")
        cx, cy = float(ctr[0]), float(ctr[1])
        hw, hh = max(128.0, 0.5 * float(sz[0])), max(128.0, 0.5 * float(sz[1]))
        pts = [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)]
    for x, y in pts:
        if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > SOURCE_SAFE_COORD_LIMIT_HU or abs(y) > SOURCE_SAFE_COORD_LIMIT_HU:
            raise fail_fn(idx, "expand_recipe", "COORD_OUT_OF_BOUNDS", "cleared_build_yard polygon exceeds safe Source bounds.")
    return pts


def is_decorative_vmf_prop(obj: Any, mprefab_ids: frozenset[str]) -> bool:
    if getattr(obj, "locked", False) or obj.object_id in mprefab_ids:
        return False
    if str(getattr(obj, "classname", "")).strip().lower() != "prop_static":
        return False
    mp = str(getattr(obj, "model", "") or "").lower()
    if any(tok in mp for tok in _PROTECTED_PROP_TOKENS):
        return False
    return (not mp) or any(tok in mp for tok in _DECORATIVE_MODEL_TOKENS)


def is_decorative_procedural_prop(prop: Any) -> bool:
    if str(getattr(prop, "kind_id", "")).strip().lower() in _DECORATIVE_PROP_KINDS:
        return True
    mp = str(getattr(prop, "model_path", "") or "").lower()
    return bool(mp) and any(tok in mp for tok in _DECORATIVE_MODEL_TOKENS) and not any(tok in mp for tok in _PROTECTED_PROP_TOKENS)


def build_parapet_line_geometry(
    params: Mapping[str, Any], *, sample_ground_z: Callable[[float, float], float],
    used_brush_ids: set[str], used_mp_ids: set[str], definitions_by_id: Mapping[str, MprefabDefinition],
    idx: int, fail_fn: Callable[[int, str, str, str], Exception], mirror_pass: bool = False,
) -> tuple[list[ConvexBrush], list[tuple[MprefabDefinition, tuple[float, float, float], float, str]], list[str], dict[str, Any]]:
    raw_line = params.get("centerline_hu") or params.get("points_hu")
    if not isinstance(raw_line, (list, tuple)) or len(raw_line) < 2:
        raise fail_fn(idx, "expand_recipe", "INVALID_CENTERLINE", "fortified_parapet_line requires centerline_hu with >= 2 points.")
    pts: list[tuple[float, float, float]] = []
    for p in raw_line:
        px, py = (-float(p[0]), -float(p[1])) if mirror_pass else (float(p[0]), float(p[1]))
        pz = float(p[2]) if len(p) >= 3 else float(sample_ground_z(px, py))
        if abs(px) > SOURCE_SAFE_COORD_LIMIT_HU or abs(py) > SOURCE_SAFE_COORD_LIMIT_HU:
            raise fail_fn(idx, "expand_recipe", "COORD_OUT_OF_BOUNDS", "Parapet centerline exceeds safe Source limits.")
        pts.append((px, py, pz))

    style = str(params.get("style") or "convex_concrete").strip().lower()
    if style not in ("parapet_mprefab", "convex_concrete", "nf_wall"):
        raise fail_fn(idx, "expand_recipe", "INVALID_STYLE", f"Unknown parapet style {style!r}.")
    valley_req = str(params.get("valley_side") or "auto").strip().lower()
    if valley_req not in ("left", "right", "auto", "flat"):
        raise fail_fn(idx, "expand_recipe", "INVALID_VALLEY_SIDE", f"valley_side must be left|right|auto|flat, got {valley_req!r}.")
    add_pclip = bool(params.get("add_playerclip_bevel", True))

    if valley_req in ("auto", "flat"):
        slope_bias = 0.0
        for a, b in zip(pts, pts[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 1.0:
                continue
            lx, ly = -dy / seg_len, dx / seg_len
            mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
            slope_bias += float(sample_ground_z(mx - lx * 192.0, my - ly * 192.0)) - float(sample_ground_z(mx + lx * 192.0, my + ly * 192.0))
        valley_side = "left" if slope_bias >= 0.0 else "right"
    else:
        valley_side = valley_req
    v_sign = 1.0 if valley_side == "left" else -1.0

    mp_defn: MprefabDefinition | None = None
    if style in ("parapet_mprefab", "nf_wall"):
        req_aid = str(params.get("mprefab_asset_id") or "").strip()
        mp_defn = definitions_by_id.get(req_aid) if req_aid else next((d for aid, d in definitions_by_id.items() if ("parapet" if style == "parapet_mprefab" else "nf_wall") in aid.lower()), None)
        if mirror_pass and mp_defn is not None and mp_defn.counterpart_asset_id:
            mp_defn = definitions_by_id.get(mp_defn.counterpart_asset_id, mp_defn)

    wall_h, wall_t = (128.0, 48.0) if style == "nf_wall" else (56.0, 40.0)
    mat = "concrete/concretewall012a" if style == "nf_wall" else "concrete/concretewall008a"
    max_seg = max(64.0, float(mp_defn.size_xyz_hu[0]) if mp_defn is not None else float(params.get("segment_length_hu", 256.0)))
    sfx, group_id = ("_m" if mirror_pass else ""), f"recipe_parapet{'_m' if mirror_pass else ''}"
    brushes: list[ConvexBrush] = []
    mp_places: list[tuple[MprefabDefinition, tuple[float, float, float], float, str]] = []
    foundation_ids: list[str] = []
    seg_count = 0

    for a, b in zip(pts, pts[1:]):
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        seg_len = math.hypot(dx, dy)
        if seg_len < 16.0:
            continue
        tx, ty = dx / seg_len, dy / seg_len
        u, v = (tx, ty, 0.0), (-ty, tx, 0.0)
        yaw_deg = math.degrees(math.atan2(ty, tx)) % 360.0
        n_sub = max(1, int(math.ceil(seg_len / max_seg)))
        sub_len, v_off = seg_len / n_sub, v_sign * (0.5 * wall_t)
        for k in range(n_sub):
            t0, t1 = k / n_sub, (k + 1) / n_sub
            sx, sy, sz0, sz1 = a[0] + dx * t0, a[1] + dy * t0, a[2] + dz * t0, a[2] + dz * t1
            z_lo, z_hi = min(sz0, sz1) - 24.0, max(sz0, sz1) + wall_h
            seg_count += 1
            if mp_defn is not None:
                mx, my, mz = a[0] + dx * (0.5 * (t0 + t1)) + v[0] * v_off, a[1] + dy * (0.5 * (t0 + t1)) + v[1] * v_off, 0.5 * (sz0 + sz1)
                mid = alloc_id(f"parapet_mp{sfx}_{seg_count:02d}", used_mp_ids)
                mp_places.append((mp_defn, (mx, my, mz), yaw_deg, mid))
                cid = alloc_id(f"parapet_curb{sfx}_{seg_count:02d}", used_brush_ids)
                brushes.append(_oriented_box_local(cid, (sx, sy, 0.0), u, v, 0.0, sub_len, v_off - 0.5 * wall_t, v_off + 0.5 * wall_t, z_lo, min(sz0, sz1) + 8.0, material=mat, label="parapet_curb", group_id=group_id))
                foundation_ids.append(cid)
            else:
                bid = alloc_id(f"parapet_seg{sfx}_{seg_count:02d}", used_brush_ids)
                brushes.append(_oriented_box_local(bid, (sx, sy, 0.0), u, v, 0.0, sub_len, v_off - 0.5 * wall_t, v_off + 0.5 * wall_t, z_lo, z_hi, material=mat, label=f"parapet_{style}", group_id=group_id))
                foundation_ids.append(bid)
            if add_pclip:
                inner_v, clip_w = v_off - v_sign * (0.5 * wall_t), 16.0
                cv0 = inner_v - clip_w if v_sign > 0 else inner_v
                pcid = alloc_id(f"parapet_pclip{sfx}_{seg_count:02d}", used_brush_ids)
                brushes.append(make_wedge_brush(pcid, _local_pt((sx, sy, 0.0), u, v, 0.0, cv0, min(sz0, sz1)), u, v, (0.0, 0.0, 1.0), sub_len, clip_w, wall_h, ramp_dir="+v" if v_sign > 0 else "-v", material=TOOL_PLAYERCLIP, target_class="func_detail", auto_nodraw_hidden=False, label="parapet_playerclip_bevel", group_id=group_id))  # type: ignore[arg-type]

    return brushes, mp_places, foundation_ids, {"valley_side_resolved": valley_side, "style": style, "segment_count": seg_count, "playerclip_bevels_added": add_pclip}


def build_bunker_emplacement_geometry(
    params: Mapping[str, Any], *, sample_ground_z: Callable[[float, float], float],
    used_brush_ids: set[str], idx: int, fail_fn: Callable[[int, str, str, str], Exception], mirror_pass: bool = False,
) -> tuple[list[ConvexBrush], list[str], dict[str, Any]]:
    raw_orig = params.get("origin_hu") or params.get("origin")
    if not isinstance(raw_orig, (list, tuple)) or len(raw_orig) < 2:
        raise fail_fn(idx, "expand_recipe", "MISSING_ORIGIN", "bunker_emplacement requires origin_hu [x, y, z].")
    ox, oy = (-float(raw_orig[0]), -float(raw_orig[1])) if mirror_pass else (float(raw_orig[0]), float(raw_orig[1]))
    oz = float(raw_orig[2]) if len(raw_orig) >= 3 else float(sample_ground_z(ox, oy))
    if abs(ox) > SOURCE_SAFE_COORD_LIMIT_HU or abs(oy) > SOURCE_SAFE_COORD_LIMIT_HU:
        raise fail_fn(idx, "expand_recipe", "COORD_OUT_OF_BOUNDS", "bunker_emplacement origin exceeds safe Source bounds.")

    facing_yaw = (float(params.get("facing_yaw_deg", 0.0)) + (180.0 if mirror_pass else 0.0)) % 360.0
    raw_fp = params.get("footprint_hu") or (384.0, 320.0)
    fp_len, fp_wid = max(192.0, float(raw_fp[0])), max(192.0, float(raw_fp[1]))
    raw_slit = params.get("slit_direction_deg")
    slit_yaw = facing_yaw if raw_slit is None else ((float(raw_slit) + (180.0 if mirror_pass else 0.0)) % 360.0)
    theme_raw = str(params.get("theme") or "neutral").strip().lower()
    if theme_raw not in THEME_MATERIALS:
        raise fail_fn(idx, "expand_recipe", "INVALID_THEME", f"bunker_emplacement theme must be be|nf|neutral, got {theme_raw!r}.")
    theme = _swap_theme(theme_raw) if mirror_pass else theme_raw
    wall_mat, trim_mat, int_mat = THEME_MATERIALS[theme]

    sfx = "_m" if mirror_pass else ""
    group_id, wall_t, z_bot, z_top = f"recipe_bunker_{theme}{sfx}", 24.0, oz - 16.0, oz + 152.0
    outer = make_box_brush(alloc_id(f"bunker_shell{sfx}", used_brush_ids), (ox - 0.5 * fp_len, oy - 0.5 * fp_wid, z_bot), (ox + 0.5 * fp_len, oy + 0.5 * fp_wid, z_top), material=wall_mat, target_class="func_detail", auto_nodraw_hidden=False, label=f"bunker_{theme}", group_id=group_id)
    hollow = hollow_convex_brush_detailed(outer, wall_t, interior_material=int_mat)
    slabs: dict[str, ConvexBrush] = {
        role: replace(next(b for b in hollow.brushes if b.brush_id == bid), brush_id=alloc_id(f"bunker_{role}{sfx}", used_brush_ids), target_class="func_detail", group_id=group_id)
        for role, bid in hollow.roles.items()
    }

    rel = ((slit_yaw - facing_yaw + 180.0) % 360.0) - 180.0
    if abs(rel) <= 45.0:
        front_role, front_sel, rear_role, rear_sel, front_span = "wall_pos_x", "+x", "wall_neg_x", "-x", fp_wid - 2.0 * wall_t
    elif 45.0 < rel <= 135.0:
        front_role, front_sel, rear_role, rear_sel, front_span = "wall_pos_y", "+y", "wall_neg_y", "-y", fp_len - 2.0 * wall_t
    elif -135.0 <= rel < -45.0:
        front_role, front_sel, rear_role, rear_sel, front_span = "wall_neg_y", "-y", "wall_pos_y", "+y", fp_len - 2.0 * wall_t
    else:
        front_role, front_sel, rear_role, rear_sel, front_span = "wall_neg_x", "-x", "wall_pos_x", "+x", fp_wid - 2.0 * wall_t

    slit_res = punch_brush_opening_detailed(slabs.pop(front_role), OpeningSpec(face_selector=front_sel, width_hu=max(64.0, min(160.0, front_span - 64.0)), height_hu=44.0, sill_offset_hu=48.0, reveal_material=trim_mat))
    door_res = punch_brush_opening_detailed(slabs.pop(rear_role), OpeningSpec(face_selector=rear_sel, width_hu=max(48.0, min(64.0, front_span - 64.0)), height_hu=96.0, sill_offset_hu=0.0, reveal_material=trim_mat))

    roof = slabs["roof"]
    base_fc = roof.face_count
    for pair in (("+z", "+x"), ("+z", "-x"), ("+z", "+y"), ("+z", "-y")):
        roof = bevel_brush_edge(roof, pair, 10.0, material=trim_mat, texture_lock=True)
    for fi in range(base_fc, roof.face_count):
        roof = wrap_brush_face_uv_on_brush(roof, "+z", roof, fi, mode="edge_wrap")
    slabs["roof"] = roof

    local_detail: list[ConvexBrush] = list(slabs.values())
    for res_open, tag in ((slit_res, "embrasure"), (door_res, "entry")):
        for piece in res_open.brushes:
            local_detail.append(replace(piece, brush_id=alloc_id(f"bunker_{tag}{sfx}", used_brush_ids), target_class="func_detail", group_id=group_id))

    hx, hy = 0.5 * fp_len, 0.5 * fp_wid
    for c_idx, (sx_c, sy_c) in enumerate(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))):
        cx, cy = ox + sx_c * hx, oy + sy_c * hy
        cbox = make_box_brush(alloc_id(f"bunker_pclip{sfx}_{c_idx + 1}", used_brush_ids), (cx - 12.0, cy - 12.0, oz), (cx + 12.0, cy + 12.0, z_top - 12.0), material=TOOL_PLAYERCLIP, target_class="func_detail", auto_nodraw_hidden=False, label="bunker_playerclip", group_id=group_id)
        local_detail.append(bevel_brush_edge(cbox, ("+x" if sx_c > 0 else "-x", "+y" if sy_c > 0 else "-y"), 8.0, material=TOOL_PLAYERCLIP))

    pivot, do_rot = (ox, oy, oz), abs(facing_yaw % 360.0) > 1e-3
    rotated = [br.rotated((0.0, facing_yaw, 0.0), pivot=pivot, texture_lock=True) if do_rot else br for br in local_detail]

    core_half = max(32.0, min(hx, hy) * 0.55)
    sx0, sx1 = snap16(ox - core_half), snap16(ox + core_half)
    sy0, sy1 = snap16(oy - core_half), snap16(oy + core_half)
    sx1, sy1 = (sx0 + 32.0 if sx1 <= sx0 else sx1), (sy0 + 32.0 if sy1 <= sy0 else sy1)
    sz1 = snap16(z_top - 8.0)
    sealer_id = alloc_id(f"bunker_vis_sealer{sfx}", used_brush_ids)
    sealer = make_box_brush(sealer_id, (sx0, sy0, sz1 - 16.0), (sx1, sy1, sz1), material=TOOL_NODRAW, target_class="worldspawn", auto_nodraw_hidden=False, label="blockout_vis_sealer", group_id=group_id)

    floor_id = slabs["floor"].brush_id
    return [*rotated, sealer], [floor_id], {"theme": theme, "facing_yaw_deg": r2(facing_yaw), "slit_direction_deg": r2(slit_yaw), "vis_sealer_id": sealer_id, "floor_brush_id": floor_id, "brush_count": len(rotated) + 1}


def build_armored_seeder_gate_geometry(
    params: Mapping[str, Any], *, sample_ground_z: Callable[[float, float], float],
    used_brush_ids: set[str], used_ent_ids: set[str], idx: int,
    fail_fn: Callable[[int, str, str, str], Exception], mirror_pass: bool = False,
) -> tuple[list[ConvexBrush], list[tuple[str, str, dict[str, str]]], list[AddedEntity], list[str], dict[str, Any]]:
    raw_orig = params.get("origin_hu") or params.get("origin")
    if not isinstance(raw_orig, (list, tuple)) or len(raw_orig) < 2:
        raise fail_fn(idx, "expand_recipe", "MISSING_ORIGIN", "armored_seeder_gate requires origin_hu [x, y, z].")
    ox, oy = (-float(raw_orig[0]), -float(raw_orig[1])) if mirror_pass else (float(raw_orig[0]), float(raw_orig[1]))
    oz = float(raw_orig[2]) if len(raw_orig) >= 3 else float(sample_ground_z(ox, oy))
    if abs(ox) > SOURCE_SAFE_COORD_LIMIT_HU or abs(oy) > SOURCE_SAFE_COORD_LIMIT_HU:
        raise fail_fn(idx, "expand_recipe", "COORD_OUT_OF_BOUNDS", "armored_seeder_gate origin exceeds safe Source bounds.")

    yaw_deg = (float(params.get("yaw_deg", params.get("yaw_degrees", 0.0))) + (180.0 if mirror_pass else 0.0)) % 360.0
    cw, ch = max(256.0, float(params.get("clear_width_hu", 480.0))), max(160.0, float(params.get("clear_height_hu", 282.0)))
    base_prefix = str(params.get("gate_id_prefix") or "seeder_gate").strip() or "seeder_gate"
    prefix = f"{base_prefix}_mirror" if mirror_pass else base_prefix
    group_id, rad = f"recipe_{prefix}", math.radians(yaw_deg)
    u, v, origin = (math.cos(rad), math.sin(rad), 0.0), (-math.sin(rad), math.cos(rad), 0.0), (ox, oy, oz)
    depth_half, pillar_w, lintel_h, half_cw = 96.0, 128.0, 96.0, 0.5 * cw

    p_l = alloc_id(f"{prefix}_pillar_left", used_brush_ids)
    p_r = alloc_id(f"{prefix}_pillar_right", used_brush_ids)
    lintel = alloc_id(f"{prefix}_lintel", used_brush_ids)
    apron = alloc_id(f"{prefix}_apron", used_brush_ids)
    d_l = alloc_id(f"{prefix}_door_left_brush", used_brush_ids)
    d_r = alloc_id(f"{prefix}_door_right_brush", used_brush_ids)
    c_l = alloc_id(f"{prefix}_clip_left", used_brush_ids)
    c_r = alloc_id(f"{prefix}_clip_right", used_brush_ids)

    brushes = [
        _oriented_box_local(p_l, origin, u, v, -depth_half, depth_half, half_cw, half_cw + pillar_w, -48.0, ch + lintel_h, material="concrete/concretewall008a", label="gate_pillar_left", group_id=group_id),
        _oriented_box_local(p_r, origin, u, v, -depth_half, depth_half, -half_cw - pillar_w, -half_cw, -48.0, ch + lintel_h, material="concrete/concretewall008a", label="gate_pillar_right", group_id=group_id),
        _oriented_box_local(lintel, origin, u, v, -depth_half, depth_half, -half_cw, half_cw, ch, ch + lintel_h, material="concrete/concretewall012a", label="gate_lintel", group_id=group_id),
        _oriented_box_local(apron, origin, u, v, -depth_half - 64.0, depth_half + 64.0, -half_cw - 32.0, half_cw + 32.0, -48.0, 0.0, material="concrete/concretefloor005a", label="gate_threshold_apron", group_id=group_id),
        # Split func_door leaves: exact 1 HU light-tight center overlap in V ([-0.5..+half_cw] & [-half_cw..+0.5])
        # staggered in U ([-16..0] & [0..+16]) for 0 coplanar same-facing faces (zero Z-fighting).
        _oriented_box_local(d_l, origin, u, v, -16.0, 0.0, -0.5, half_cw, 0.0, ch, material="metal/metaldoor017a", label="gate_door_left", group_id=group_id),
        _oriented_box_local(d_r, origin, u, v, 0.0, 16.0, -half_cw, 0.5, 0.0, ch, material="metal/metaldoor017a", label="gate_door_right", group_id=group_id),
        _oriented_box_local(c_l, origin, u, v, -depth_half, depth_half, half_cw + pillar_w, half_cw + pillar_w + 32.0, -48.0, ch + lintel_h, material=TOOL_CLIP, label="gate_flank_clip_left", group_id=group_id),
        _oriented_box_local(c_r, origin, u, v, -depth_half, depth_half, -half_cw - pillar_w - 32.0, -half_cw - pillar_w, -48.0, ch + lintel_h, material=TOOL_CLIP, label="gate_flank_clip_right", group_id=group_id),
    ]
    door_ties = [
        (d_l, "func_door", {"targetname": f"{prefix}_door_left", "movedir": f"0 {(yaw_deg + 90.0) % 360.0:g} 0", "speed": "96", "wait": "-1", "lip": "16", "dmg": "0", "spawnflags": "0"}),
        (d_r, "func_door", {"targetname": f"{prefix}_door_right", "movedir": f"0 {(yaw_deg - 90.0) % 360.0:g} 0", "speed": "96", "wait": "-1", "lip": "16", "dmg": "0", "spawnflags": "0"}),
    ]
    lights = [
        AddedEntity(
            entity_id=alloc_id(f"{prefix}_{tag}", used_ent_ids), classname="light",
            origin=tuple(r2(c) for c in _local_pt(origin, u, v, lu, lv, ch - 16.0)),  # type: ignore[arg-type]
            angles=(0.0, 0.0, 0.0), keyvalues=(("targetname", f"{prefix}_{tag}"), ("_light", rgb), ("_quadratic_attn", "1")), kind="light",
        )
        for tag, lu, lv, rgb in (("signal_red", depth_half + 16.0, half_cw - 24.0, "255 64 48 95"), ("signal_gold", -(depth_half + 16.0), -(half_cw - 24.0), "255 196 72 110"))
    ]
    return brushes, door_ties, lights, [p_l, p_r, apron], {
        "gate_id_prefix": prefix, "clear_width_hu": r2(cw), "clear_height_hu": r2(ch), "center_overlap_hu": 1.0,
        "door_wait": "-1", "corridor_origin_hu": [r2(ox), r2(oy), r2(oz)], "corridor_forward_xy": [round(u[0], 4), round(u[1], 4)],
        "signal_light_ids": [lt.entity_id for lt in lights],
    }


def verify_empires_yard_fit(
    ctx: EmpiresBuildContext, poly: Sequence[tuple[float, float]], faction: Faction, resource_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    cx, cy = sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    dx_off, dy_off = min(640.0, 0.28 * (max(xs) - min(xs))), min(640.0, 0.28 * (max(ys) - min(ys)))
    candidates = [(cx, cy), (cx + dx_off, cy - dy_off), (cx - dx_off, cy - dy_off), (cx + dx_off, cy + dy_off), (cx - dx_off, cy + dy_off)]
    if resource_xy is not None:
        candidates.sort(key=lambda pt: -math.hypot(pt[0] - resource_xy[0], pt[1] - resource_xy[1]))
    checks: dict[str, Any] = {}
    slots = (
        ("refinery", BuildingKind.REFINERY, [(resource_xy[0], resource_xy[1])] if resource_xy else candidates),
        ("vehicle_factory", BuildingKind.VEHICLE_FACTORY, candidates),
        ("barracks", BuildingKind.BARRACKS, list(reversed(candidates)) if len(candidates) > 1 else candidates),
    )
    for label, bkind, pts_try in slots:
        best_ev, best_pt = None, pts_try[0]
        for px, py in pts_try:
            ev = evaluate_placement_point(ctx, faction, bkind, px, py, 0.0, profile=BuildRuleProfile.EMPIRES_INGAME)
            if best_ev is None or (ev.fits and not best_ev.fits):
                best_ev, best_pt = ev, (px, py)
            if ev.fits:
                break
        assert best_ev is not None
        blocking = [{"kind": i.kind.value, "label": i.label, "message": i.detail} for i in best_ev.issues if i.blocking]
        checks[label] = {
            "fits": bool(best_ev.fits), "geometry_fits": all(b["kind"] == "resource_missing" for b in blocking),
            "origin_hu": [r2(best_pt[0]), r2(best_pt[1]), r2(best_ev.ground_z_hu)], "max_slope_deg": round(float(best_ev.max_slope_degrees), 2), "blocking_issues": blocking,
        }
    return {"faction": faction.value, "profile": BuildRuleProfile.EMPIRES_INGAME.value, "all_fit": all(c["fits"] for c in checks.values()), "all_geometry_fit": all(c["geometry_fits"] for c in checks.values()), "buildings": checks}


def flatten_vmf_displacements_polygon(
    backend: Any, doc: VmfOverlayDocument, polygons: Sequence[tuple[list[tuple[float, float]], float]], skirt_width_hu: float,
) -> tuple[VmfOverlayDocument, int, Any | None]:
    from .scene.vmf_backend_ops import rebuild_surface_from_displacements
    from .scene.vmf_displacements import VmfDisplacementEngine

    if not backend.base_data.displacement_patches:
        return doc, 0, None
    scratch = VmfDisplacementEngine(backend.base_data.mesh, backend.base_data.displacement_patches)
    scratch.load_overlay_deltas(doc.displacement_deltas)
    if not scratch.has_displacements or scratch._disp_vidx.size == 0:
        return doc, 0, None

    disp_vidx = scratch._disp_vidx
    full_z = scratch._verts[:, 2].astype(np.float64).copy()
    orig_z, px, py = full_z.copy(), scratch._verts[disp_vidx, 0].astype(np.float64), scratch._verts[disp_vidx, 1].astype(np.float64)
    skirt = max(32.0, float(skirt_width_hu))
    for poly, tz in polygons:
        dist = _polygon_outside_distance_vec(px, py, poly)
        t = np.clip(1.0 - dist / skirt, 0.0, 1.0)
        w = np.where(dist <= 0.0, 1.0, t * t * t * (t * (6.0 * t - 15.0) + 10.0))
        mask = w > 1e-4
        if np.any(mask):
            sub_v = disp_vidx[mask]
            full_z[sub_v] = full_z[sub_v] + w[mask] * (float(tz) - full_z[sub_v])

    changed = (np.abs(full_z - orig_z) >= 1e-4) & (scratch._vert_to_patch >= 0)
    changed_vidx = np.nonzero(changed)[0].astype(np.int32)
    if changed_vidx.size == 0:
        return doc, 0, None
    if scratch._seam_groups:
        for gid in np.unique(scratch._vert_to_seam[changed_vidx]).tolist():
            if gid >= 0:
                members = scratch._seam_groups[gid][0]
                full_z[members] = float(np.mean(full_z[members]))
                changed[members] = True
        changed_vidx = np.nonzero(changed)[0].astype(np.int32)
    scratch._verts[disp_vidx, 2] = full_z[disp_vidx].astype(np.float32)
    touched_patches: set[int] = set()
    for p_idx in np.unique(scratch._vert_to_patch[changed_vidx]).tolist():
        if p_idx >= 0:
            touched_patches.add(int(p_idx))
            scratch._dirty_side_ids.add(int(scratch._patches[int(p_idx)].side_id))
    if touched_patches:
        scratch._recompute_patch_normals(touched_patches)
    rebuilt = rebuild_surface_from_displacements(backend.surface, mesh=scratch.current_mesh(), base_bounds=backend.surface.bounds, display_mesh=None, z_changed=True)
    return doc.with_displacement_deltas(scratch.to_overlay_deltas()), int(changed_vidx.size), rebuilt


def procedural_plateau_strokes_for_polygon(poly: Sequence[tuple[float, float]], target_z: float, skirt_width_hu: float) -> list[SculptStroke]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    skirt = max(64.0, float(skirt_width_hu))
    inner_r = max(128.0, min(0.5 * min(max_x - min_x, max_y - min_y), 320.0))
    radius, step = inner_r + skirt, max(96.0, inner_r * 0.85)
    strokes: list[SculptStroke] = []
    y = min_y + 0.5 * step
    while y <= max_y + 1.0:
        row_pts = [Point2D(x, y) for x in np.arange(min_x + 0.5 * step, max_x + 1.0, step) if point_in_polygon_xy(float(x), y, poly)]
        if row_pts:
            strokes.append(SculptStroke(kind=SculptKind.PLATEAU, points=tuple(row_pts), radius_hu=radius, strength=1.0, target_height_hu=float(target_z), falloff=SculptFalloff.SHARP))
        y += step
    if not strokes:
        strokes.append(SculptStroke(kind=SculptKind.PLATEAU, points=(Point2D(sum(xs) / len(xs), sum(ys) / len(ys)),), radius_hu=radius, strength=1.0, target_height_hu=float(target_z), falloff=SculptFalloff.SHARP))
    return strokes


__all__ = [
    "THEME_MATERIALS",
    "alloc_id",
    "build_armored_seeder_gate_geometry",
    "build_bunker_emplacement_geometry",
    "build_parapet_line_geometry",
    "flatten_vmf_displacements_polygon",
    "is_decorative_procedural_prop",
    "is_decorative_vmf_prop",
    "point_in_polygon_xy",
    "procedural_plateau_strokes_for_polygon",
    "r2",
    "resolve_yard_polygon",
    "snap16",
    "verify_empires_yard_fit",
]
