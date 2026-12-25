"""Pure-core 0-edict soft-alpha abyss cloud sea & 1:16 3D-skybox horizon sync (Etappe 7D).

Implements two deterministic Source-2013-compliant VMF batch operations:
- ``place_abyss_cloud_sea``: places 0-dynamic-edict soft-alpha cloud-sea strata
  (``func_detail`` brushes with ``terrain_generator/cloud_abyss_sea_l*`` + BVH
  ``cliff_clearance_hu`` trimming so clouds never slice bluntly into snow walls),
  0-edict ``$additive 1`` canyon mist cards (``terrain_generator/canyon_mist_card_*``)
  for viaduct arches/chasms (zero DX9 alpha-sorting flicker!), and optional BVH-cleared
  ``.mprefab`` cloud banks. Never emits ``func_dustcloud`` or dynamic edicts.
- ``sync_3d_skybox_horizon``: aligns 1:16 3D-skybox horizon peaks & cloud-sea rings
  (``group_id="skybox_3d"``) outside the playable boundary matching directional edge
  profiles (e.g. North ``cloud_abyss`` vs South ``mountain_massif`` under ``mirror_x``)
  and synchronizes ``sky_camera`` with undivided world-unit ``fogstart``/``fogend``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .build_recipes_geom import r2
from .convex_brush import ConvexBrush, make_box_brush, make_convex_brush_from_points, make_oriented_box_brush, next_convex_brush_id
from .convex_brush_uv import TOOL_NODRAW, normalize_brush_material
from .mprefab import MprefabDefinition, VmfMprefabInstance, next_vmf_mprefab_id, upsert_vmf_mprefab
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .scene.vmf_atmosphere import DEFAULT_SAFE_FARZ_HU, resolve_vmf_atmosphere
from .scene.vmf_math import fmt_vec3 as _fmt_vec3
from .skybox_settings import parse_rgb
from .symmetry_transform import (
    SymmetryTransformMode,
    resolve_step_symmetry_mode,
    transform_convex_brush,
    transform_point_xy,
    transform_yaw_deg,
)
from .terrain.cloud_abyss_ring import CLOUD_ABYSS_FOG_LAYERS, CLOUD_ABYSS_SEA_TEX_SIZE_PX
from .terrain.noise import smooth_value_noise_at

ABYSS_AND_SKYBOX_BATCH_OPS: frozenset[str] = frozenset(("place_abyss_cloud_sea", "sync_3d_skybox_horizon"))
DEFAULT_ABYSS_FOG_COLOR: str = "118 140 166"
DEFAULT_SKYBOX_PEAK_MATERIAL: str = "nature/rockwall006a"
ALPINE_SKYBOX_PEAK_MATERIAL: str = "mapire_alpine_moon/alpine_slate_01"


def synthesize_canyon_mist_card_rgba(
    r: int, g: int, b: int, *, size: int = CLOUD_ABYSS_SEA_TEX_SIZE_PX,
) -> np.ndarray:
    """Synthesize a soft-radial-alpha BGRA/RGBA ``$additive 1`` canyon mist card texture (0 at all edges)."""
    n = max(32, int(size))
    coords = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)
    # Elliptical radial quintic envelope: 1 at core, 0 strictly before border.
    rad = np.hypot(xx * 1.04, yy * 1.12)
    t = np.clip((rad - 0.12) / (0.94 - 0.12), 0.0, 1.0)
    quintic = 1.0 - t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    n0 = smooth_value_noise_at(xx, yy, seed=7517, stream=19, wavelength_hu=0.45, origin_x=-1.0, origin_y=-1.0, span_x=2.0, span_y=2.0)
    n1 = smooth_value_noise_at(xx, yy, seed=7517, stream=27, wavelength_hu=0.22, origin_x=-1.0, origin_y=-1.0, span_x=2.0, span_y=2.0)
    n2 = smooth_value_noise_at(xx, yy, seed=7517, stream=35, wavelength_hu=0.11, origin_x=-1.0, origin_y=-1.0, span_x=2.0, span_y=2.0)
    wisp = np.clip(0.50 * n0 + 0.32 * n1 + 0.18 * n2, 0.0, 1.0)
    wisp = wisp * wisp * (3.0 - 2.0 * wisp)
    alpha_01 = np.clip(quintic * (0.42 + 0.58 * wisp), 0.0, 1.0)
    # Soft cool moonlit mist color modulated smoothly by radial envelope (ideal for $additive 1).
    fr, fg, fb = float(max(0, min(255, int(r)))), float(max(0, min(255, int(g)))), float(max(0, min(255, int(b))))
    boost = 0.65 + 0.35 * wisp
    rgba = np.empty((n, n, 4), dtype=np.uint8)
    rgba[..., 0] = np.round(np.clip((fr * 0.72 + 56.0) * boost * alpha_01, 0.0, 255.0)).astype(np.uint8)
    rgba[..., 1] = np.round(np.clip((fg * 0.74 + 64.0) * boost * alpha_01, 0.0, 255.0)).astype(np.uint8)
    rgba[..., 2] = np.round(np.clip((fb * 0.78 + 78.0) * boost * alpha_01, 0.0, 255.0)).astype(np.uint8)
    rgba[..., 3] = np.round(alpha_01 * 255.0).astype(np.uint8)
    rgba[:3, :, 3] = 0
    rgba[-3:, :, 3] = 0
    rgba[:, :3, 3] = 0
    rgba[:, -3:, 3] = 0
    rgba[:3, :, :3] = 0
    rgba[-3:, :, :3] = 0
    rgba[:, :3, :3] = 0
    rgba[:, -3:, :3] = 0
    return rgba


def _fog_hex(fog_color: str) -> tuple[str, tuple[int, int, int]]:
    r, g, b = parse_rgb(fog_color)
    return f"{r:02x}{g:02x}{b:02x}", (r, g, b)


def _resolve_default_skybox_peak_material(backend: Any) -> str:
    """Choose a guaranteed-existing 3D-skybox rock material (never missing ``nature/cliff01``)."""
    base = getattr(backend, "base_data", None)
    skyname = str(getattr(base, "skyname", "") or "").strip().lower()
    if "alpine_moon" in skyname:
        return ALPINE_SKYBOX_PEAK_MATERIAL
    mesh = getattr(base, "mesh", None)
    for m in getattr(mesh, "material_names", ()) or ():
        if "mapire_alpine_moon" in str(m or "").lower():
            return ALPINE_SKYBOX_PEAK_MATERIAL
    return DEFAULT_SKYBOX_PEAK_MATERIAL


def _apply_centered_radial_uv(
    br: ConvexBrush,
    face_index: int,
    material: str,
    *,
    center_xyz: tuple[float, float, float],
    u_vec: tuple[float, float, float],
    v_vec: tuple[float, float, float],
    span_u_hu: float,
    span_v_hu: float,
    tex_size_px: int = CLOUD_ABYSS_SEA_TEX_SIZE_PX,
    lightmap_scale: int | None = None,
) -> ConvexBrush:
    """Map a radial soft-alpha ``CLAMPS|CLAMPT`` VTF cleanly across ``[0, tex_size_px]^2``."""
    size = max(32.0, float(tex_size_px))
    u_scale = max(float(span_u_hu), 32.0) / size
    v_scale = max(float(span_v_hu), 32.0) / size
    cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    u_off = size * 0.5 - (cx * u_vec[0] + cy * u_vec[1] + cz * u_vec[2]) / u_scale
    v_off = size * 0.5 - (cx * v_vec[0] + cy * v_vec[1] + cz * v_vec[2]) / v_scale
    faces = list(br.faces)
    orig = faces[face_index]
    faces[face_index] = replace(
        orig,
        material=normalize_brush_material(material),
        uaxis=(float(u_vec[0]), float(u_vec[1]), float(u_vec[2]), float(u_off)),
        vaxis=(float(v_vec[0]), float(v_vec[1]), float(v_vec[2]), float(v_off)),
        u_scale=float(u_scale),
        v_scale=float(v_scale),
        lightmap_scale=int(lightmap_scale) if lightmap_scale is not None else orig.lightmap_scale,
    )
    return replace(br, faces=tuple(faces))


def _make_cloud_deck_brush(
    bid: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_top: float,
    material: str,
    *,
    thickness: float = 4.0,
    group_id: str = "cloud_abyss",
    uv_center_xy: tuple[float, float] | None = None,
    uv_half_extent_xy: tuple[float, float] | None = None,
    rotate_90: bool = False,
    lightmap_scale: int = 256,
) -> ConvexBrush:
    br = make_box_brush(bid, (x0, y0, z_top - thickness), (x1, y1, z_top), material=TOOL_NODRAW, target_class="func_detail", auto_nodraw_hidden=False, label="cloud_abyss_deck", group_id=group_id)
    geom = br.geometry()
    top_idx = max(range(br.face_count), key=lambda i: float(geom.faces[i].normal[2]))
    cx, cy = uv_center_xy if uv_center_xy is not None else (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    hx, hy = uv_half_extent_xy if uv_half_extent_xy is not None else (0.5 * (x1 - x0), 0.5 * (y1 - y0))
    u_vec = (0.0, 1.0, 0.0) if rotate_90 else (1.0, 0.0, 0.0)
    v_vec = (1.0, 0.0, 0.0) if rotate_90 else (0.0, -1.0, 0.0)
    span_u = 2.0 * (hy if rotate_90 else hx)
    span_v = 2.0 * (hx if rotate_90 else hy)
    return _apply_centered_radial_uv(
        br, top_idx, material,
        center_xyz=(cx, cy, z_top), u_vec=u_vec, v_vec=v_vec,
        span_u_hu=span_u, span_v_hu=span_v, lightmap_scale=lightmap_scale,
    )


def _make_mist_card_brush(
    bid: str, center_xyz: tuple[float, float, float], width_hu: float, height_hu: float, yaw_deg: float, material: str,
) -> ConvexBrush:
    rad = math.radians(float(yaw_deg))
    u_ax = (math.cos(rad), math.sin(rad), 0.0)
    v_ax = (-math.sin(rad), math.cos(rad), 0.0)
    thick = 4.0
    orig = (
        center_xyz[0] - 0.5 * (width_hu * u_ax[0] + thick * v_ax[0]),
        center_xyz[1] - 0.5 * (width_hu * u_ax[1] + thick * v_ax[1]),
        center_xyz[2] - 0.5 * height_hu,
    )
    br = make_oriented_box_brush(
        bid, orig, u_ax, v_ax, (0.0, 0.0, 1.0), width_hu, thick, height_hu,
        material=TOOL_NODRAW, target_class="func_detail", auto_nodraw_hidden=False,
        label="canyon_mist_card", group_id="cloud_abyss",
    )
    geom = br.geometry()
    # Map $additive 1 radial mist card cleanly onto [0, 1]^2 on both broad +/-V faces (alpha=0 at edges).
    for frec in geom.faces:
        if abs(frec.normal[0] * v_ax[0] + frec.normal[1] * v_ax[1]) > 0.7:
            br = _apply_centered_radial_uv(
                br, frec.face_index, material,
                center_xyz=center_xyz, u_vec=u_ax, v_vec=(0.0, 0.0, -1.0),
                span_u_hu=width_hu, span_v_hu=height_hu, lightmap_scale=64,
            )
    return br


def _terrain_is_clear_for_cloud(
    eff_surf: Any, x0: float, x1: float, y0: float, y1: float, layer_z: float, clearance_hu: float,
) -> tuple[bool, float]:
    """Probe terrain across padded cell footprint; return ``(clear, min_clearance_z_hu)``."""
    pad = max(0.0, float(clearance_hu))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    pts = ((cx, cy), (x0 - pad, y0 - pad), (x1 + pad, y0 - pad), (x1 + pad, y1 + pad), (x0 - pad, y1 + pad))
    min_margin = 1e9
    for px, py in pts:
        hit = eff_surf.sample_ground(float(px), float(py))
        if hit is None or str(getattr(hit, "surface_kind", "") or "").lower() == "skybox":
            continue
        margin = float(layer_z) - float(hit.z)
        if margin < min_margin:
            min_margin = margin
    if min_margin >= 1e8:
        return True, clearance_hu
    return min_margin >= -16.0, min_margin


def _make_skybox_peak_brush(
    bid: str, cx: float, cy: float, base_z: float, radius_xy: float, height_z: float, yaw_deg: float, material: str,
) -> ConvexBrush:
    """Build a crisp 1:16 faceted alpine peak prism in 3D-skybox space (``group_id='skybox_3d'``)."""
    rad0 = math.radians(float(yaw_deg))
    pts: list[tuple[float, float, float]] = []
    for k in range(6):
        ang = rad0 + k * (math.pi / 3.0)
        r_k = radius_xy * (1.08 if k % 2 == 0 else 0.86)
        pts.append((round(cx + math.cos(ang) * r_k, 2), round(cy + math.sin(ang) * r_k, 2), round(base_z, 2)))
    pts.append((round(cx, 2), round(cy, 2), round(base_z + height_z, 2)))
    return make_convex_brush_from_points(
        bid, pts, material=material, target_class="func_detail", auto_nodraw_hidden=True,
        label="skybox_alpine_peak", group_id="skybox_3d",
    )


def apply_abyss_and_skybox_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str] | None = None,
    mprefab_loader: Callable[[str], MprefabDefinition] | None = None,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
    mirror_axis: Any = None,
    surface_override: Any = None,
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Execute ``place_abyss_cloud_sea`` or ``sync_3d_skybox_horizon`` onto a VMF overlay."""
    eff_surf = surface_override if surface_override is not None else backend.surface
    try:
        sym_mode = resolve_step_symmetry_mode(step, fallback_axis=mirror_axis)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc

    fog_str = str(step.get("fog_color") or DEFAULT_ABYSS_FOG_COLOR).strip() or DEFAULT_ABYSS_FOG_COLOR
    hex_rgb, _rgb = _fog_hex(fog_str)

    if op == "place_abyss_cloud_sea":
        b = eff_surf.bounds
        raw_bounds = step.get("bounds_xy")
        raw_poly = step.get("region_polygon_hu") or step.get("polygon_hu")
        if isinstance(raw_poly, (list, tuple)) and len(raw_poly) >= 3:
            xs, ys = [float(p[0]) for p in raw_poly], [float(p[1]) for p in raw_poly]
            rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
        elif isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 4:
            rx0, ry0, rx1, ry1 = (float(raw_bounds[i]) for i in range(4))
        else:
            rx0, ry0, rx1, ry1 = float(b.min_x), float(b.min_y), float(b.max_x), float(b.max_y)
        if rx1 <= rx0 + 16.0 or ry1 <= ry0 + 16.0:
            raise fail_fn(idx, op, "INVALID_BOUNDS", "place_abyss_cloud_sea requires valid non-empty bounds_xy or region_polygon_hu.")

        raw_layers = step.get("layer_heights_hu")
        if isinstance(raw_layers, (list, tuple)) and raw_layers:
            layer_zs = [float(z) for z in raw_layers[:4]]
        else:
            base_z = float(step.get("base_z_hu", -260.0))
            layer_zs = [base_z - 580.0, base_z - 380.0, base_z - 180.0, base_z]
        clearance = max(0.0, float(step.get("cliff_clearance_hu", 192.0)))
        tile_hu = max(256.0, float(step.get("tile_size_hu", 2048.0)))
        add_mist = bool(step.get("add_canyon_mist_cards", True))
        mist_cnt = max(0, min(24, int(step.get("mist_card_count", 6))))
        mist_sz = step.get("mist_card_size_hu")
        mist_w = max(128.0, float(mist_sz[0])) if isinstance(mist_sz, (list, tuple)) and len(mist_sz) >= 2 else 1024.0
        mist_h = max(64.0, float(mist_sz[1])) if isinstance(mist_sz, (list, tuple)) and len(mist_sz) >= 2 else 384.0
        mist_mat = f"terrain_generator/canyon_mist_card_{hex_rgb}"

        cloud_brush_ids: list[str] = []
        mist_brush_ids: list[str] = []
        cloud_bank_ids: list[str] = []
        materials_used: set[str] = set()
        min_clear_seen = clearance

        nx = max(1, min(8, int(math.ceil((rx1 - rx0) / tile_hu))))
        ny = max(1, min(8, int(math.ceil((ry1 - ry0) / tile_hu))))
        dx_t, dy_t = (rx1 - rx0) / nx, (ry1 - ry0) / ny
        inset = min(0.25 * min(dx_t, dy_t), clearance * 0.5)

        open_cells: list[tuple[float, float, float]] = []
        for l_idx, lz in enumerate(sorted(layer_zs)):
            mat = f"terrain_generator/cloud_abyss_sea_l{min(3, l_idx)}_{hex_rgb}"
            placed_in_layer = False
            for ix in range(nx):
                for iy in range(ny):
                    tx0, tx1 = rx0 + ix * dx_t + inset, rx0 + (ix + 1) * dx_t - inset
                    ty0, ty1 = ry0 + iy * dy_t + inset, ry0 + (iy + 1) * dy_t - inset
                    if tx1 - tx0 < 64.0 or ty1 - ty0 < 64.0:
                        continue
                    ok_clr, margin = _terrain_is_clear_for_cloud(eff_surf, tx0, tx1, ty0, ty1, lz, clearance)
                    if not ok_clr:
                        continue
                    min_clear_seen = min(min_clear_seen, margin)
                    bid = next_convex_brush_id(doc.convex_brushes)
                    br = _make_cloud_deck_brush(bid, tx0, tx1, ty0, ty1, lz, mat, rotate_90=bool(l_idx % 2))
                    doc = doc.with_convex_brush(br)
                    cloud_brush_ids.append(bid)
                    materials_used.add(mat)
                    placed_in_layer = True
                    if l_idx == len(layer_zs) - 1:
                        open_cells.append((0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1), lz))
                    if sym_mode != "none":
                        mbid = next_convex_brush_id(doc.convex_brushes)
                        doc = doc.with_convex_brush(transform_convex_brush(br, sym_mode, new_brush_id=mbid))
                        cloud_brush_ids.append(mbid)
            if not placed_in_layer and l_idx == len(layer_zs) - 1:
                # Fallback: inset single central abyss patch strictly clear of outer border walls.
                cx0, cx1 = rx0 + clearance, rx1 - clearance
                cy0, cy1 = ry0 + clearance, ry1 - clearance
                if cx1 > cx0 + 64.0 and cy1 > cy0 + 64.0:
                    bid = next_convex_brush_id(doc.convex_brushes)
                    br = _make_cloud_deck_brush(bid, cx0, cx1, cy0, cy1, lz, mat)
                    doc = doc.with_convex_brush(br)
                    cloud_brush_ids.append(bid)
                    materials_used.add(mat)
                    open_cells.append((0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1), lz))

        # 0-Edict $additive 1 canyon mist cards (never flicker in Source DX9 sorting!).
        if add_mist and mist_cnt > 0:
            mist_z = float(step.get("mist_card_z_hu", max(layer_zs) + 0.45 * mist_h))
            anchors = open_cells if open_cells else [
                (rx0 + (k + 0.5) / mist_cnt * (rx1 - rx0), 0.5 * (ry0 + ry1), mist_z) for k in range(mist_cnt)
            ]
            for k in range(mist_cnt):
                ax, ay, _az = anchors[k % len(anchors)]
                yaw = (k * 47.0 + 18.0) % 180.0
                bid = next_convex_brush_id(doc.convex_brushes)
                card = _make_mist_card_brush(bid, (ax, ay, mist_z), mist_w, mist_h, yaw, mist_mat)
                doc = doc.with_convex_brush(card)
                mist_brush_ids.append(bid)
                materials_used.add(mist_mat)
                if sym_mode != "none":
                    mbid = next_convex_brush_id(doc.convex_brushes)
                    doc = doc.with_convex_brush(transform_convex_brush(card, sym_mode, new_brush_id=mbid))
                    mist_brush_ids.append(mbid)

        # Optional 0-edict prop_static .mprefab cloud banks placed in BVH-cleared chasm cells.
        mp_path = str(step.get("cloud_bank_mprefab_path") or "").strip()
        mp_aid = str(step.get("cloud_bank_asset_id") or "").strip()
        defn: MprefabDefinition | None = None
        if mp_path and mprefab_loader is not None:
            defn = mprefab_loader(mp_path)
        elif mp_aid and definitions_by_id:
            defn = definitions_by_id.get(mp_aid)
        if defn is not None and open_cells:
            max_banks = max(1, min(16, int(step.get("cloud_bank_count", 4))))
            for k, (cx, cy, cz) in enumerate(open_cells[:max_banks]):
                yaw = (k * 63.0 + 15.0) % 360.0
                mid = next_vmf_mprefab_id(doc)
                mp = VmfMprefabInstance.from_definition(mid, defn, (cx, cy, cz), yaw_degrees=yaw, scale=1.0, skin=0)
                doc = upsert_vmf_mprefab(doc, replace(mp, solid=False))
                cloud_bank_ids.append(mid)
                if sym_mode != "none":
                    mx, my = transform_point_xy(cx, cy, sym_mode)
                    mmid = next_vmf_mprefab_id(doc)
                    mmp = VmfMprefabInstance.from_definition(mmid, defn, (mx, my, cz), yaw_degrees=transform_yaw_deg(yaw, sym_mode), scale=1.0, skin=0)
                    doc = upsert_vmf_mprefab(doc, replace(mmp, solid=False))
                    cloud_bank_ids.append(mmid)

        all_ids = [*cloud_brush_ids, *mist_brush_ids, *cloud_bank_ids]
        if step_ids is not None and all_ids:
            step_ids[f"$step_{idx}"] = all_ids[0]
            step_ids[f"$step_{idx}.all"] = ",".join(all_ids)
        return doc, {
            "step_index": idx, "op": op, "symmetry_mode": sym_mode,
            "dynamic_edicts_added": 0, "cliff_clearance_hu": r2(clearance),
            "min_clearance_seen_hu": r2(min_clear_seen),
            "cloud_brush_ids": cloud_brush_ids, "mist_card_brush_ids": mist_brush_ids,
            "cloud_bank_ids": cloud_bank_ids, "created_ids": all_ids,
            "materials_used": sorted(materials_used),
        }

    if op == "sync_3d_skybox_horizon":
        scale = 16.0
        inv = 1.0 / scale
        half_world = max(2048.0, min(SOURCE_SAFE_COORD_LIMIT_HU, float(step.get("half_extent_hu", 12288.0))))
        raw_so = step.get("sky_origin_hu")
        base_sky_orig = getattr(getattr(backend, "base_data", None), "sky_camera_origin", None)
        if isinstance(raw_so, (list, tuple)) and len(raw_so) == 3:
            sky_orig = (float(raw_so[0]), float(raw_so[1]), float(raw_so[2]))
            reused_base_origin = False
        elif isinstance(base_sky_orig, (list, tuple)) and len(base_sky_orig) == 3:
            sky_orig = (float(base_sky_orig[0]), float(base_sky_orig[1]), float(base_sky_orig[2]))
            reused_base_origin = True
        else:
            sky_orig = (0.0, 0.0, -6144.0)
            reused_base_origin = False
        north_p = str(step.get("north_profile") or "cloud_abyss").strip().lower()
        south_p = str(step.get("south_profile") or "mountain_massif").strip().lower()
        east_p = str(step.get("east_profile") or "mountain_massif").strip().lower()
        west_p = east_p if sym_mode == "mirror_x" else str(step.get("west_profile") or east_p).strip().lower()
        profiles = {"north": north_p, "south": south_p, "east": east_p, "west": west_p}

        atm = resolve_vmf_atmosphere(backend)
        fog_start = float(step.get("fog_start_hu", getattr(atm, "fog_start_hu", 2400.0)))
        fog_end = float(step.get("fog_end_hu", max(float(getattr(atm, "fog_end_hu", 24000.0)), half_world * 2.0)))
        # Hard Source Engine Rule: sky_camera fogstart/fogend MUST stay undivided world units!
        sky_cam_kvs = (
            ("scale", "16"), ("fogenable", "1"), ("fogblend", "1"),
            ("fogcolor", fog_str), ("fogcolor2", fog_str),
            ("fogstart", str(int(round(fog_start)))), ("fogend", str(int(round(fog_end)))),
            ("fogmaxdensity", "0.85"), ("use_angles", "0"),
        )
        # Replace any previously added sky_camera cleanly (idempotent sync!).
        kept_ents = tuple(e for e in doc.added_entities if e.classname.strip().lower() != "sky_camera")
        doc = replace(doc, added_entities=kept_ents)
        cam_id = doc.next_added_entity_id()
        doc = doc.with_added_entity(AddedEntity(entity_id=cam_id, classname="sky_camera", origin=sky_orig, angles=(0.0, 0.0, 0.0), keyvalues=sky_cam_kvs, kind="entity"))

        # Clear old skybox_3d brushes before rebuilding cleanly synced horizon ring.
        kept_brushes = tuple(b for b in doc.convex_brushes if str(getattr(b, "group_id", "") or "").strip().lower() != "skybox_3d")
        doc = doc.with_convex_brushes(kept_brushes)

        peak_mat = str(step.get("peak_material") or _resolve_default_skybox_peak_material(backend))
        cloud_mat = f"terrain_generator/cloud_abyss_sea_l1_{hex_rgb}"
        map_h_sky = half_world * inv
        outer_sky = map_h_sky + 1536.0
        sx, sy, sz = sky_orig
        created_sky_ids: list[str] = [cam_id]

        # 1:16 Cloud-sea outer strips around all cloud_abyss edges (non-overlapping with playable cutout).
        strip_defs = {
            "north": (-outer_sky, outer_sky, map_h_sky, outer_sky),
            "south": (-outer_sky, outer_sky, -outer_sky, -map_h_sky),
            "east": (map_h_sky, outer_sky, -map_h_sky, map_h_sky),
            "west": (-outer_sky, -map_h_sky, -map_h_sky, map_h_sky),
        }
        cloud_z_sky = sz + (-440.0 * inv)
        for side_key, (x0, x1, y0, y1) in strip_defs.items():
            if profiles[side_key] == "cloud_abyss" or step.get("include_full_cloud_ring", True):
                bid = next_convex_brush_id(doc.convex_brushes)
                doc = doc.with_convex_brush(
                    _make_cloud_deck_brush(
                        bid, sx + x0, sx + x1, sy + y0, sy + y1, cloud_z_sky, cloud_mat,
                        thickness=1.0, group_id="skybox_3d",
                        uv_center_xy=(sx, sy), uv_half_extent_xy=(outer_sky, outer_sky),
                        lightmap_scale=64,
                    )
                )
                created_sky_ids.append(bid)

        # 1:16 Distant Alpine Massif peaks along every mountain_massif edge (symmetric under mirror_x!).
        peak_specs: list[tuple[float, float, float, float, float]] = []
        if south_p == "mountain_massif":
            peak_specs.extend([(380.0, -(map_h_sky + 520.0), 420.0, 310.0, 22.0), (1120.0, -(map_h_sky + 680.0), 520.0, 380.0, 58.0)])
        if north_p == "mountain_massif":
            peak_specs.extend([(520.0, (map_h_sky + 620.0), 440.0, 320.0, 14.0)])
        if east_p == "mountain_massif":
            peak_specs.extend([(map_h_sky + 580.0, -240.0, 460.0, 340.0, 35.0), (map_h_sky + 660.0, 520.0, 480.0, 360.0, 74.0)])
        if west_p == "mountain_massif" and sym_mode != "mirror_x":
            peak_specs.extend([(-(map_h_sky + 580.0), -240.0, 460.0, 340.0, 145.0)])

        base_peak_z = sz + (-720.0 * inv)
        for px_l, py_l, rad_l, h_l, yaw_l in peak_specs:
            bid = next_convex_brush_id(doc.convex_brushes)
            p_br = _make_skybox_peak_brush(bid, sx + px_l, sy + py_l, base_peak_z, rad_l, h_l, yaw_l, peak_mat)
            doc = doc.with_convex_brush(p_br)
            created_sky_ids.append(bid)
            if sym_mode != "none" and abs(px_l) > 16.0:
                mbid = next_convex_brush_id(doc.convex_brushes)
                doc = doc.with_convex_brush(transform_convex_brush(p_br, sym_mode, new_brush_id=mbid, center_x=sx, center_y=sy))
                created_sky_ids.append(mbid)

        if step_ids is not None and created_sky_ids:
            step_ids[f"$step_{idx}"] = cam_id
            step_ids[f"$step_{idx}.all"] = ",".join(created_sky_ids)
        return doc, {
            "step_index": idx, "op": op, "symmetry_mode": sym_mode,
            "sky_camera_id": cam_id, "sky_origin_hu": [r2(v) for v in sky_orig],
            "reuses_base_sky_camera_origin": reused_base_origin,
            "peak_material": peak_mat,
            "fogstart_world_hu": int(round(fog_start)), "fogend_world_hu": int(round(fog_end)),
            "border_profiles": profiles, "created_ids": created_sky_ids,
        }

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported abyss/skybox op {op!r}.")


__all__ = [
    "ABYSS_AND_SKYBOX_BATCH_OPS",
    "ALPINE_SKYBOX_PEAK_MATERIAL",
    "DEFAULT_ABYSS_FOG_COLOR",
    "DEFAULT_SKYBOX_PEAK_MATERIAL",
    "apply_abyss_and_skybox_vmf_step",
    "synthesize_canyon_mist_card_rgba",
]
