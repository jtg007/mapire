"""Pure-core ``mountain_tunnel_blast_gate`` high-build recipe builder (Etappe 6D).

Constructs in ONE atomic call a deeply recessed alpine concrete tunnel portal embedded into
a rock massif:
- Splayed wing walls (lower ``plinth_01`` with ``fit_1d_bottom`` + upper ``formwork_01`` with ``world_wrap``)
- Portal piers / tunnel cheeks (``plinth_01`` ``fit_1d_bottom`` + ``formwork_01`` ``world_wrap``)
- Portal cornice lintel (``trim_01`` with ``fit_1d_full``)
- Zero-overlap vertical-spandrel arched ``tunnel_liner_01`` vault (0 false ramp findings, continuous UVs)
- Embedded 16-HU pure ``tools/toolsnodraw`` VIS-sealer collar (``worldspawn``, 0 VIS splitters)
- ``recess_depth_hu=192`` recessed split double blast doors (``blastdoor_steel_01`` ``fit_1d_bottom``,
  ``spawnflags="2048"`` Starts Locked, ``wait="-1"`` Stay Open, 1 HU light-tight non-Z-fighting seam)
- Optional ``logic_relay`` wiring ``Unlock`` @ ``0.00s`` -> ``Open`` @ ``0.05s`` + Red/Gold signal lamps.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .build_recipes_geom import _local_pt, _oriented_box_local, alloc_id, r2, snap16
from .convex_brush import ConvexBrush, make_convex_brush_from_planes
from .convex_brush_edit import wrap_brush_face_uv
from .convex_brush_uv import (
    DEFAULT_TEX_HEIGHT_PX,
    TOOL_CLIP,
    TOOL_NODRAW,
    BrushFaceSpec,
    apply_brush_uv_mode,
    default_valve220_axes,
)
from .scene.overlay import AddedEntity

MAT_PLINTH = "mapire_alpine_moon/alpine_concrete_plinth_01"
MAT_FORMWORK = "mapire_alpine_moon/alpine_concrete_formwork_01"
MAT_TRIM = "mapire_alpine_moon/alpine_concrete_trim_01"
MAT_LINER = "mapire_alpine_moon/alpine_tunnel_liner_01"
MAT_BLASTDOOR = "mapire_alpine_moon/alpine_blastdoor_steel_01"


def _plane_face(
    n_vec: np.ndarray,
    pt: np.ndarray,
    material: str,
) -> BrushFaceSpec:
    n = n_vec / max(1e-9, float(np.linalg.norm(n_vec)))
    n_tup = (float(n[0]), float(n[1]), float(n[2]))
    d = float(np.dot(n, pt))
    ua, va = default_valve220_axes(n_tup, mode="face")
    return BrushFaceSpec(normal=n_tup, dist=d, material=material, uaxis=ua, vaxis=va)


def _build_vault_spandrel_segments(
    prefix: str,
    origin: tuple[float, float, float],
    u: tuple[float, float, float],
    v: tuple[float, float, float],
    *,
    u_front: float,
    u_back: float,
    half_cw: float,
    z_spring: float,
    arch_rise: float,
    z_roof: float,
    segments: int,
    liner_mat: str,
    front_mat: str,
    group_id: str,
    used_brush_ids: set[str],
) -> list[ConvexBrush]:
    """Build ``segments`` vertical-spandrel convex vault slabs (0 gaps, 0 upward slopes, continuous liner UV)."""
    u_arr = np.array(u, dtype=np.float64)
    v_arr = np.array(v, dtype=np.float64)
    z_arr = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    o_arr = np.array(origin, dtype=np.float64)

    def _pt(lu: float, lv: float, lz: float) -> np.ndarray:
        return o_arr + u_arr * lu + v_arr * lv + z_arr * lz

    n_seg = max(4, min(12, int(segments)))
    thetas = [math.pi * (1.0 - k / n_seg) for k in range(n_seg + 1)]
    vs = [half_cw * math.cos(th) for th in thetas]
    zs = [z_spring + arch_rise * math.sin(th) for th in thetas]

    slabs: list[ConvexBrush] = []
    prev_soffit: BrushFaceSpec | None = None
    for k in range(n_seg):
        v0, v1 = vs[k], vs[k + 1]
        z0, z1 = zs[k], zs[k + 1]
        dv, dz = v1 - v0, z1 - z0
        # Outward normal of underside soffit points DOWNWARD into tunnel cavity (nz < 0).
        n_soffit = v_arr * dz - z_arr * dv
        if float(n_soffit[2]) > 0.0:
            n_soffit = -n_soffit
        p_mid = _pt(0.5 * (u_front + u_back), 0.5 * (v0 + v1), 0.5 * (z0 + z1))
        soffit = _plane_face(n_soffit, p_mid, liner_mat)
        if prev_soffit is not None:
            anchor = _pt(0.5 * (u_front + u_back), v0, z0)
            soffit = wrap_brush_face_uv(prev_soffit, soffit, mode="edge_wrap", anchor_point=anchor.tolist())
            soffit = replace(soffit, material=liner_mat)
        prev_soffit = soffit

        faces = (
            _plane_face(z_arr, _pt(0.0, 0.0, z_roof), TOOL_NODRAW),          # flat horizontal top (0 deg slope!)
            soffit,                                                           # curved tunnel_liner soffit (nz < 0)
            _plane_face(-v_arr, _pt(0.0, min(v0, v1), z_spring), TOOL_NODRAW),
            _plane_face(v_arr, _pt(0.0, max(v0, v1), z_spring), TOOL_NODRAW),
            _plane_face(-u_arr, _pt(u_front, 0.0, z_spring), front_mat),      # mouth-facing spandrel
            _plane_face(u_arr, _pt(u_back, 0.0, z_spring), TOOL_NODRAW),      # buried rock-side back
        )
        bid = alloc_id(f"{prefix}_vault_{k + 1:02d}", used_brush_ids)
        slabs.append(
            make_convex_brush_from_planes(
                bid, faces, target_class="func_detail", auto_nodraw_hidden=False,
                label="tunnel_vault_liner", group_id=group_id,
            )
        )
    return slabs


def _build_splayed_wing_wall_pair(
    prefix: str,
    side_tag: str,
    side_sign: float,
    origin: tuple[float, float, float],
    u: tuple[float, float, float],
    v: tuple[float, float, float],
    *,
    u_mouth: float,
    half_cw: float,
    pier_w: float,
    wing_len: float,
    flare_deg: float,
    plinth_h: float,
    wing_top_z: float,
    plinth_mat: str,
    wall_mat: str,
    tex_h: int,
    group_id: str,
    used_brush_ids: set[str],
) -> tuple[ConvexBrush, ConvexBrush]:
    """Build one splayed wing wall (lower plinth ``fit_1d_bottom`` + upper formwork ``world_wrap``), flush at pier."""
    u_arr, v_arr = np.array(u, dtype=np.float64), np.array(v, dtype=np.float64)
    fl = math.radians(max(5.0, min(55.0, float(flare_deg))))
    # Wing extends outward along -u and flares outward along side_sign * +v.
    w_dir = -math.cos(fl) * u_arr + (side_sign * math.sin(fl)) * v_arr
    w_dir /= max(1e-9, float(np.linalg.norm(w_dir)))
    # Outward thickness vector away from roadway center
    w_out = (-w_dir[1], w_dir[0], 0.0) if side_sign < 0 else (w_dir[1], -w_dir[0], 0.0)
    w_out_arr = np.array(w_out, dtype=np.float64)
    if float(np.dot(w_out_arr, side_sign * v_arr)) < 0.0:
        w_out_arr = -w_out_arr
    w_out_arr /= max(1e-9, float(np.linalg.norm(w_out_arr)))

    # Anchor inner corner flush against portal pier front corner (0 gap -> zero false chokepoint!)
    anchor = _local_pt(origin, u, v, u_mouth, side_sign * half_cw, 0.0)
    thick = max(64.0, min(pier_w * 0.75, 96.0))
    u_w = (float(w_dir[0]), float(w_dir[1]), 0.0)
    v_w = (float(w_out_arr[0]), float(w_out_arr[1]), 0.0)
    # Ensure right-handed frame (u_w x v_w points +Z)
    if u_w[0] * v_w[1] - u_w[1] * v_w[0] < 0.0:
        u_w, v_w = u_w, (-v_w[0], -v_w[1], 0.0)
        v0_loc, v1_loc = -thick, 0.0
    else:
        v0_loc, v1_loc = 0.0, thick

    plinth_id = alloc_id(f"{prefix}_wing_{side_tag}_plinth", used_brush_ids)
    plinth = _oriented_box_local(
        plinth_id, anchor, u_w, v_w, 0.0, wing_len, v0_loc, v1_loc, 0.0, plinth_h,
        material=plinth_mat, target_class="func_detail", label=f"tunnel_wing_{side_tag}_plinth", group_id=group_id,
    )
    plinth = apply_brush_uv_mode(plinth, "fit_1d_bottom", tex_height_px=tex_h)

    upper_id = alloc_id(f"{prefix}_wing_{side_tag}_wall", used_brush_ids)
    upper = _oriented_box_local(
        upper_id, anchor, u_w, v_w, 0.0, wing_len, v0_loc, v1_loc, plinth_h, wing_top_z,
        material=wall_mat, target_class="func_detail", label=f"tunnel_wing_{side_tag}_wall", group_id=group_id,
    )
    upper = apply_brush_uv_mode(upper, "world_wrap", tex_height_px=tex_h)
    return plinth, upper


def build_mountain_tunnel_blast_gate_geometry(
    params: Mapping[str, Any],
    *,
    sample_ground_z: Callable[[float, float], float],
    used_brush_ids: set[str],
    used_ent_ids: set[str],
    idx: int,
    fail_fn: Callable[[int, str, str, str], Exception],
    mirror_pass: bool = False,
) -> tuple[list[ConvexBrush], list[tuple[str, str, dict[str, str]]], list[AddedEntity], list[str], dict[str, Any]]:
    """Build complete ``mountain_tunnel_blast_gate`` brushes, ``func_door`` ties, relay & signal lights."""
    raw_orig = params.get("origin_hu") or params.get("origin")
    if not isinstance(raw_orig, (list, tuple)) or len(raw_orig) < 2:
        raise fail_fn(idx, "expand_recipe", "MISSING_ORIGIN", "mountain_tunnel_blast_gate requires origin_hu [x, y, z].")
    ox, oy = (-float(raw_orig[0]), -float(raw_orig[1])) if mirror_pass else (float(raw_orig[0]), float(raw_orig[1]))
    oz = float(raw_orig[2]) if len(raw_orig) >= 3 else float(sample_ground_z(ox, oy))
    if abs(ox) > SOURCE_SAFE_COORD_LIMIT_HU or abs(oy) > SOURCE_SAFE_COORD_LIMIT_HU or abs(oz) > SOURCE_SAFE_COORD_LIMIT_HU:
        raise fail_fn(idx, "expand_recipe", "COORD_OUT_OF_BOUNDS", "mountain_tunnel_blast_gate origin exceeds safe Source bounds.")

    yaw_deg = (float(params.get("yaw_deg", params.get("yaw_degrees", 0.0))) + (180.0 if mirror_pass else 0.0)) % 360.0
    cw = max(288.0, float(params.get("clear_width_hu", 480.0)))
    ch = max(192.0, float(params.get("clear_height_hu", 288.0)))
    recess = max(96.0, float(params.get("recess_depth_hu", 192.0)))
    wing_len = max(128.0, float(params.get("wing_length_hu", 256.0)))
    flare_deg = max(5.0, min(55.0, float(params.get("wing_flare_deg", 28.0))))
    tex_h = int(params.get("tex_height_px", DEFAULT_TEX_HEIGHT_PX))
    wire_relay = bool(params.get("wire_unlock_relay", True))
    base_prefix = str(params.get("gate_id_prefix") or "tunnel_gate").strip() or "tunnel_gate"
    prefix = f"{base_prefix}_mirror" if mirror_pass else base_prefix

    plinth_mat = str(params.get("plinth_material") or MAT_PLINTH)
    wall_mat = str(params.get("wall_material") or MAT_FORMWORK)
    trim_mat = str(params.get("trim_material") or MAT_TRIM)
    liner_mat = str(params.get("liner_material") or MAT_LINER)
    door_mat = str(params.get("door_material") or MAT_BLASTDOOR)

    group_id = f"recipe_{prefix}"
    rad = math.radians(yaw_deg)
    u = (math.cos(rad), math.sin(rad), 0.0)
    v = (-math.sin(rad), math.cos(rad), 0.0)
    origin = (ox, oy, oz)

    half_cw = 0.5 * cw
    pier_w = 128.0
    plinth_h = 80.0
    arch_rise = 32.0
    lintel_h = 56.0
    z_roof = ch + lintel_h
    u_mouth = -recess
    u_back = 96.0

    # 1) Portal piers (lower plinth fit_1d_bottom flush at road z=0 + upper formwork world_wrap)
    p_l_plinth = apply_brush_uv_mode(
        _oriented_box_local(alloc_id(f"{prefix}_pier_l_plinth", used_brush_ids), origin, u, v, u_mouth, u_back, half_cw, half_cw + pier_w, 0.0, plinth_h, material=plinth_mat, label="tunnel_pier_left_plinth", group_id=group_id),
        "fit_1d_bottom", tex_height_px=tex_h,
    )
    p_r_plinth = apply_brush_uv_mode(
        _oriented_box_local(alloc_id(f"{prefix}_pier_r_plinth", used_brush_ids), origin, u, v, u_mouth, u_back, -half_cw - pier_w, -half_cw, 0.0, plinth_h, material=plinth_mat, label="tunnel_pier_right_plinth", group_id=group_id),
        "fit_1d_bottom", tex_height_px=tex_h,
    )
    p_l_wall = apply_brush_uv_mode(
        _oriented_box_local(alloc_id(f"{prefix}_pier_l_wall", used_brush_ids), origin, u, v, u_mouth, u_back, half_cw, half_cw + pier_w, plinth_h, z_roof, material=wall_mat, label="tunnel_pier_left_wall", group_id=group_id),
        "world_wrap", tex_height_px=tex_h,
    )
    p_r_wall = apply_brush_uv_mode(
        _oriented_box_local(alloc_id(f"{prefix}_pier_r_wall", used_brush_ids), origin, u, v, u_mouth, u_back, -half_cw - pier_w, -half_cw, plinth_h, z_roof, material=wall_mat, label="tunnel_pier_right_wall", group_id=group_id),
        "world_wrap", tex_height_px=tex_h,
    )

    # 2) Splayed wing walls (flush at mouth piers, lower plinth fit_1d_bottom + upper formwork world_wrap)
    wl_plinth, wl_wall = _build_splayed_wing_wall_pair(
        prefix, "l", 1.0, origin, u, v, u_mouth=u_mouth, half_cw=half_cw, pier_w=pier_w,
        wing_len=wing_len, flare_deg=flare_deg, plinth_h=plinth_h, wing_top_z=ch + 32.0,
        plinth_mat=plinth_mat, wall_mat=wall_mat, tex_h=tex_h, group_id=group_id, used_brush_ids=used_brush_ids,
    )
    wr_plinth, wr_wall = _build_splayed_wing_wall_pair(
        prefix, "r", -1.0, origin, u, v, u_mouth=u_mouth, half_cw=half_cw, pier_w=pier_w,
        wing_len=wing_len, flare_deg=flare_deg, plinth_h=plinth_h, wing_top_z=ch + 32.0,
        plinth_mat=plinth_mat, wall_mat=wall_mat, tex_h=tex_h, group_id=group_id, used_brush_ids=used_brush_ids,
    )

    # 3) Portal cornice lintel (trim_01 with fit_1d_full across full headwall fascia)
    lintel = apply_brush_uv_mode(
        _oriented_box_local(alloc_id(f"{prefix}_lintel_trim", used_brush_ids), origin, u, v, u_mouth - 24.0, u_mouth + 32.0, -half_cw - pier_w, half_cw + pier_w, ch, z_roof, material=trim_mat, label="tunnel_lintel_trim", group_id=group_id),
        "fit_1d_full", tex_height_px=tex_h,
    )

    # 4) Arched tunnel_liner_01 vault (vertical-spandrel slabs: 0 upward slopes, continuous UV)
    vault_slabs = _build_vault_spandrel_segments(
        prefix, origin, u, v, u_front=u_mouth + 32.0, u_back=u_back, half_cw=half_cw,
        z_spring=ch, arch_rise=arch_rise, z_roof=z_roof, segments=6,
        liner_mat=liner_mat, front_mat=wall_mat, group_id=group_id, used_brush_ids=used_brush_ids,
    )

    # 5) Threshold & tunnel floor foundation slab (spans full pier footprint beneath z=0)
    apron = apply_brush_uv_mode(
        _oriented_box_local(alloc_id(f"{prefix}_apron", used_brush_ids), origin, u, v, u_mouth - 96.0, u_back + 64.0, -half_cw - pier_w, half_cw + pier_w, -48.0, 0.0, material=wall_mat, label="tunnel_threshold_apron", group_id=group_id),
        "world_wrap", tex_height_px=tex_h,
    )

    # 6) Embedded 16-HU pure tools/toolsnodraw VIS-sealer collar (worldspawn, NODRAW_VIS_SEALER protected -> 0 VIS splitters!)
    z_seal_top = snap16(ch + arch_rise + 16.0)
    sealer_l = _oriented_box_local(
        alloc_id(f"{prefix}_vis_sealer_l", used_brush_ids), origin, u, v,
        snap16(u_mouth + 16.0), snap16(u_back - 16.0), half_cw + 32.0, half_cw + 48.0,
        0.0, z_seal_top,
        material=TOOL_NODRAW, target_class="worldspawn", label="blockout_vis_sealer", group_id=group_id,
    )
    sealer_r = _oriented_box_local(
        alloc_id(f"{prefix}_vis_sealer_r", used_brush_ids), origin, u, v,
        snap16(u_mouth + 16.0), snap16(u_back - 16.0), -half_cw - 48.0, -half_cw - 32.0,
        0.0, z_seal_top,
        material=TOOL_NODRAW, target_class="worldspawn", label="blockout_vis_sealer", group_id=group_id,
    )
    sealer_top = _oriented_box_local(
        alloc_id(f"{prefix}_vis_sealer_top", used_brush_ids), origin, u, v,
        snap16(u_mouth + 16.0), snap16(u_back - 16.0), -half_cw - 48.0, half_cw + 48.0,
        z_seal_top - 16.0, z_seal_top,
        material=TOOL_NODRAW, target_class="worldspawn", label="blockout_vis_sealer", group_id=group_id,
    )

    # 7) Recessed double blast doors (at u=0, recess_depth_hu=192 behind portal mouth; fit_1d_bottom + spawnflags="2048")
    d_l_id = alloc_id(f"{prefix}_door_left_brush", used_brush_ids)
    d_r_id = alloc_id(f"{prefix}_door_right_brush", used_brush_ids)
    door_l = apply_brush_uv_mode(
        _oriented_box_local(d_l_id, origin, u, v, -16.0, 0.0, -0.5, half_cw, 0.0, ch, material=door_mat, label="tunnel_blast_door_left", group_id=group_id),
        "fit_1d_bottom", tex_height_px=tex_h,
    )
    door_r = apply_brush_uv_mode(
        _oriented_box_local(d_r_id, origin, u, v, 0.0, 16.0, -half_cw, 0.5, 0.0, ch, material=door_mat, label="tunnel_blast_door_right", group_id=group_id),
        "fit_1d_bottom", tex_height_px=tex_h,
    )

    # 8) Lateral toolsclip flank blockers flush against outer pier faces (0 gap, z=0..z_roof)
    clip_l = _oriented_box_local(
        alloc_id(f"{prefix}_clip_l", used_brush_ids), origin, u, v, u_mouth, u_back,
        half_cw + pier_w, half_cw + pier_w + 32.0, 0.0, z_roof,
        material=TOOL_CLIP, label="tunnel_flank_clip_left", group_id=group_id,
    )
    clip_r = _oriented_box_local(
        alloc_id(f"{prefix}_clip_r", used_brush_ids), origin, u, v, u_mouth, u_back,
        -half_cw - pier_w - 32.0, -half_cw - pier_w, 0.0, z_roof,
        material=TOOL_CLIP, label="tunnel_flank_clip_right", group_id=group_id,
    )

    door_l_name, door_r_name = f"{prefix}_door_left", f"{prefix}_door_right"
    door_ties = [
        (d_l_id, "func_door", {"targetname": door_l_name, "movedir": f"0 {(yaw_deg + 90.0) % 360.0:g} 0", "speed": "64", "wait": "-1", "lip": "16", "dmg": "0", "spawnflags": "2048"}),
        (d_r_id, "func_door", {"targetname": door_r_name, "movedir": f"0 {(yaw_deg - 90.0) % 360.0:g} 0", "speed": "64", "wait": "-1", "lip": "16", "dmg": "0", "spawnflags": "2048"}),
    ]

    # 9) Multiplayer-safe baked light_spot portal wash (0 edicts, 0 ms DX9 GPU cost)
    #    + switchable env_sprite signal beacons (Red Start On -> HideSprite, Gold Start Off -> ShowSprite)
    red_name, gold_name = f"{prefix}_signal_red", f"{prefix}_signal_gold"
    spot_l_id = alloc_id(f"{prefix}_spot_l", used_ent_ids)
    spot_r_id = alloc_id(f"{prefix}_spot_r", used_ent_ids)
    red_pos = tuple(r2(c) for c in _local_pt(origin, u, v, u_mouth - 32.0, half_cw - 32.0, ch - 16.0))
    gold_pos = tuple(r2(c) for c in _local_pt(origin, u, v, u_mouth - 32.0, -(half_cw - 32.0), ch - 16.0))
    entities: list[AddedEntity] = [
        AddedEntity(
            entity_id=alloc_id(red_name, used_ent_ids), classname="env_sprite",
            origin=red_pos,  # type: ignore[arg-type]
            angles=(0.0, 0.0, 0.0),
            model="sprites/glow01.spr",
            keyvalues=(
                ("GlowProxySize", "16.0"), ("HDRColorScale", "1.0"), ("model", "sprites/glow01.spr"),
                ("renderamt", "230"), ("rendercolor", "255 56 44"), ("rendermode", "9"),
                ("scale", "1.25"), ("spawnflags", "1"), ("targetname", red_name),
            ),
            kind="entity",
        ),
        AddedEntity(
            entity_id=alloc_id(gold_name, used_ent_ids), classname="env_sprite",
            origin=gold_pos,  # type: ignore[arg-type]
            angles=(0.0, 0.0, 0.0),
            model="sprites/glow01.spr",
            keyvalues=(
                ("GlowProxySize", "16.0"), ("HDRColorScale", "1.0"), ("model", "sprites/glow01.spr"),
                ("renderamt", "230"), ("rendercolor", "255 196 72"), ("rendermode", "9"),
                ("scale", "1.25"), ("spawnflags", "0"), ("targetname", gold_name),
            ),
            kind="entity",
        ),
        AddedEntity(
            entity_id=spot_l_id, classname="light_spot",
            origin=red_pos,  # type: ignore[arg-type]
            angles=(0.0, yaw_deg % 360.0, 0.0),
            keyvalues=(
                ("_cone", "72"), ("_exponent", "1"), ("_fifty_percent_distance", "192"), ("_inner_cone", "40"),
                ("_light", "255 96 68 135"), ("_lightHDR", "-1 -1 -1 1"), ("_lightscaleHDR", "1"),
                ("_zero_percent_distance", "384"), ("pitch", "-55"),
            ),
            kind="light",
        ),
        AddedEntity(
            entity_id=spot_r_id, classname="light_spot",
            origin=gold_pos,  # type: ignore[arg-type]
            angles=(0.0, yaw_deg % 360.0, 0.0),
            keyvalues=(
                ("_cone", "72"), ("_exponent", "1"), ("_fifty_percent_distance", "192"), ("_inner_cone", "40"),
                ("_light", "255 204 110 155"), ("_lightHDR", "-1 -1 -1 1"), ("_lightscaleHDR", "1"),
                ("_zero_percent_distance", "384"), ("pitch", "-55"),
            ),
            kind="light",
        ),
    ]
    relay_name: str | None = None
    if wire_relay:
        relay_name = f"{prefix}_unlock_relay"
        entities.append(
            AddedEntity(
                entity_id=alloc_id(relay_name, used_ent_ids), classname="logic_relay",
                origin=tuple(r2(c) for c in _local_pt(origin, u, v, 0.0, 0.0, ch + 32.0)),  # type: ignore[arg-type]
                angles=(0.0, 0.0, 0.0),
                keyvalues=(("targetname", relay_name), ("spawnflags", "1")),
                kind="entity",
                connections=(
                    ("OnTrigger", f"{door_l_name},Unlock,,0,1"),
                    ("OnTrigger", f"{door_r_name},Unlock,,0,1"),
                    ("OnTrigger", f"{door_l_name},Open,,0.05,1"),
                    ("OnTrigger", f"{door_r_name},Open,,0.05,1"),
                    ("OnTrigger", f"{red_name},HideSprite,,0.05,1"),
                    ("OnTrigger", f"{gold_name},ShowSprite,,0.05,1"),
                ),
            )
        )

    brushes = [
        p_l_plinth, p_r_plinth, p_l_wall, p_r_wall,
        wl_plinth, wl_wall, wr_plinth, wr_wall,
        lintel, *vault_slabs, apron,
        sealer_l, sealer_r, sealer_top,
        door_l, door_r, clip_l, clip_r,
    ]
    foundation_ids = [p_l_plinth.brush_id, p_r_plinth.brush_id, wl_plinth.brush_id, wr_plinth.brush_id, apron.brush_id]
    info = {
        "gate_id_prefix": prefix,
        "clear_width_hu": r2(cw),
        "clear_height_hu": r2(ch),
        "recess_depth_hu": r2(recess),
        "door_spawnflags": "2048",
        "door_wait": "-1",
        "door_targetnames": [door_l_name, door_r_name],
        "unlock_relay_targetname": relay_name,
        "vis_sealer_ids": [sealer_l.brush_id, sealer_r.brush_id, sealer_top.brush_id],
        "signal_light_ids": [entities[0].entity_id, entities[1].entity_id],
        "baked_light_ids": [spot_l_id, spot_r_id],
        "corridor_origin_hu": [r2(ox), r2(oy), r2(oz)],
        "corridor_forward_xy": [round(u[0], 4), round(u[1], 4)],
    }
    return brushes, door_ties, entities, foundation_ids, info


__all__ = [
    "MAT_BLASTDOOR",
    "MAT_FORMWORK",
    "MAT_LINER",
    "MAT_PLINTH",
    "MAT_TRIM",
    "build_mountain_tunnel_blast_gate_geometry",
]
