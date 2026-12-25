"""Export-time 3D-skybox perimeter & world cloud-sea sync for sculpted ``cloud_abyss`` VMF overlays.

When a ``clean_canvas`` (or any ``cloud_abyss``) VMF is sculpted via ``overlay.displacement_deltas``
so its playable perimeter drops into abyss chasms or rises into mountain cirques, the static
1:16 ``*_skybox3d`` perimeter displacements, interior floor underlay, and ``tg_cloud_sea_world_l*``
entities from initial creation would otherwise stay frozen at the pre-sculpt flat elevation
(causing a floating square skybox rim and an unfilled dark rectangular abyss cutout).

This module re-syncs all three deterministically on the exported ``srctools.VMF`` without
touching the original read-only base ``.vmf`` on disk.

Layer boundary: pure ``source/`` module (zero Qt, OpenGL, ``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
from srctools import Entity, Side, Solid, UVAxis, VMF, Vec

from core.terrain.cloud_abyss_ring import (
    ALPINE_VISTA_PEAK_ASSET_ID,
    _eval_cloud_abyss_surface,
)
from core.terrain.heightfield import HeightField

from .srctools_adapter import get_displacement_vertices

_WORLD_CLOUD_THICKNESS_HU: float = 4.0
_WORLD_CLOUD_LIGHTMAP_SCALE: int = 256
_NODRAW: str = "tools/toolsnodraw"
_SKYBOX_CLOUD_RE = re.compile(r"^tg_cloud_sea_sky_l(\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class SkyboxCloudSyncReport:
    """Telemetry returned by :func:`sync_sculpted_cloud_abyss_skybox_on_vmf`."""

    synced: bool = False
    skybox_disps_updated: int = 0
    underlay_solids_adjusted: int = 0
    world_cloud_entities_added: int = 0
    skybox_vista_props_added: int = 0


def _parse_vec3(raw: str) -> tuple[float, float, float] | None:
    parts = str(raw or "").strip().split()
    if len(parts) < 3:
        return None
    try:
        vals = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None
    return vals if all(math.isfinite(v) for v in vals) else None


def _side_xy_bounds(solid: Solid) -> tuple[float, float, float, float, float, float]:
    bmin, bmax = solid.get_bbox()
    return (
        float(bmin.x), float(bmax.x),
        float(bmin.y), float(bmax.y),
        float(bmin.z), float(bmax.z),
    )


def _find_sky_chamber_bounds(
    vmf: VMF, sky_origin: tuple[float, float, float]
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return interior ``((min_x, max_x), (min_y, max_y), (min_z, max_z))`` enclosing *sky_origin*."""
    sx, sy, sz = sky_origin
    floors, ceils = [], []
    west_xs, east_xs, south_ys, north_ys = [], [], [], []
    for solid in vmf.brushes:
        if any(s.is_disp for s in solid.sides):
            continue
        if not all("toolsskybox" in str(s.mat or "").lower() for s in solid.sides):
            continue
        x0, x1, y0, y1, z0, z1 = _side_xy_bounds(solid)
        if x0 <= sx <= x1 and y0 <= sy <= y1 and (x1 - x0) > 256.0 and (y1 - y0) > 256.0:
            if z1 <= sz + 1.0:
                floors.append(z1)
            elif z0 >= sz - 1.0:
                ceils.append(z0)
        elif z0 <= sz <= z1:
            if y0 <= sy <= y1 and (x1 - x0) <= 256.0:
                if x1 <= sx:
                    west_xs.append(x1)
                elif x0 >= sx:
                    east_xs.append(x0)
            elif x0 <= sx <= x1 and (y1 - y0) <= 256.0:
                if y1 <= sy:
                    south_ys.append(y1)
                elif y0 >= sy:
                    north_ys.append(y0)
    floor_z = max(floors) if floors else (sz - 512.0)
    ceil_z = min(ceils) if ceils else (sz + 1024.0)
    min_x = max(west_xs) if west_xs else (sx - 2720.0)
    max_x = min(east_xs) if east_xs else (sx + 2720.0)
    min_y = max(south_ys) if south_ys else (sy - 2720.0)
    max_y = min(north_ys) if north_ys else (sy + 2720.0)
    return ((min_x, max_x), (min_y, max_y), (floor_z, ceil_z))


def _sync_skybox_vista_props(
    vmf: VMF,
    *,
    h_field: HeightField,
    sky_origin: tuple[float, float, float],
    scale: float,
    z_offset_hu: float,
    chamber_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> int:
    """Populate distant 1:16 alpine horizon peak clusters buried deep beneath the cloud sea.

    Deliberately omits stacked 3D ``alpine_cloud_bank_01`` saucer props (the seamless 4-layer
    scrolling cloud sea handles atmospheric mist cleanly without hard floating cloud discs) and
    places asymmetric far-horizon mountain silhouettes deep in the atmospheric fog band
    (``r >= 28,000 HU``) with skirts sunk below the cloud layers so zero square plinths show.
    """
    del h_field
    ch_x, ch_y, ch_z = chamber_bounds
    for ent in vmf.entities:
        if str(ent.get("classname", "")).strip().lower() != "prop_static":
            continue
        orig = _parse_vec3(str(ent.get("origin", "")))
        if orig is not None and ch_z[0] <= orig[2] <= ch_z[1]:
            return 0

    from ..alpine_env_pack import discover_alpine_mprefab_bundles

    bundles = discover_alpine_mprefab_bundles((ALPINE_VISTA_PEAK_ASSET_ID,))
    ref = bundles.get(ALPINE_VISTA_PEAK_ASSET_ID)
    if ref is None:
        return 0
    sx, sy, sz = sky_origin
    inv_scale = 1.0 / max(scale, 1e-6)
    margin = 64.0
    max_r_sky = min(ch_x[1] - sx, sx - ch_x[0], ch_y[1] - sy, sy - ch_y[0]) - margin
    if max_r_sky < 256.0:
        return 0
    # Asymmetric far-horizon alpine massif clusters at 0.78..0.90 of outer skybox chamber radius
    # (on 24,576 HU maps -> 33,000..38,500 HU world-eq: veiled softly in moonlit fog with buried skirts!)
    # Format: (azimuth_deg, r_frac, world_z_base_hu, yaw_deg, pitch_deg, roll_deg)
    cluster_specs = (
        # Distant NW / N high-alpine chain beyond the viaduct abyss
        (118.0, 0.80, -780.0, 24.0, 2.0, -3.0),
        (134.0, 0.88, -680.0, 148.0, -2.0, 2.0),
        (152.0, 0.82, -820.0, 276.0, 1.5, 3.0),
        # Distant NE / E range behind NF massif
        (22.0, 0.83, -760.0, 88.0, -2.0, -2.0),
        (46.0, 0.90, -640.0, 212.0, 2.5, 1.5),
        # Distant SE / S glacial horizon massifs
        (-52.0, 0.84, -800.0, 315.0, -1.5, 2.5),
        (-74.0, 0.90, -720.0, 174.0, 2.0, -2.5),
        # Distant SW / W horizon ridge behind BE cirque
        (-146.0, 0.83, -740.0, 62.0, -2.0, 2.0),
        (-168.0, 0.88, -820.0, 244.0, 1.5, -1.5),
    )
    added = 0
    for az_deg, r_frac, wz_base, yaw_deg, pitch_deg, roll_deg in cluster_specs:
        rad = math.radians(az_deg)
        r_sky = max_r_sky * r_frac
        px = sx + math.cos(rad) * r_sky
        py = sy + math.sin(rad) * r_sky
        pz = max(ch_z[0] + 18.0, sz + (wz_base + float(z_offset_hu)) * inv_scale)
        if not (
            (ch_x[0] + margin) <= px <= (ch_x[1] - margin)
            and (ch_y[0] + margin) <= py <= (ch_y[1] - margin)
            and (ch_z[0] + 16.0) <= pz <= (ch_z[1] - 16.0)
        ):
            continue
        vmf.create_ent(
            classname="prop_static",
            model=ref.model_path,
            origin=f"{px:.2f} {py:.2f} {pz:.2f}",
            angles=f"{pitch_deg:.1f} {yaw_deg:.1f} {roll_deg:.1f}",
            skin="0",
            solid="0",
            fademindist="-1",
            fademaxdist="0",
            disableshadows="1",
            disableselfshadowing="1",
            disablevertexlighting="0",
            ignorenormals="0",
        )
        added += 1
    return added


def _extract_main_world_fields(
    main_disp_solids: list[tuple[Solid, Side]],
    *,
    z_offset_hu: float,
) -> tuple[HeightField, HeightField, tuple[float, float, float, float], float, float] | None:
    """Reconstruct exact sculpted ``(height_field, alpha_field, bounds_xy, min_wz, max_wz)``."""
    if not main_disp_solids:
        return None

    tile_infos: list[tuple[Side, float, float, float, float, int]] = []
    min_x, max_x = float("inf"), float("-inf")
    min_y, max_y = float("inf"), float("-inf")
    step_x_candidates: list[float] = []
    step_y_candidates: list[float] = []

    for solid, side in main_disp_solids:
        sz = int(getattr(side, "disp_size", 0) or 0)
        if sz < 3:
            continue
        x0, x1, y0, y1, _z0, _z1 = _side_xy_bounds(solid)
        dx_t = x1 - x0
        dy_t = y1 - y0
        if dx_t <= 1.0 or dy_t <= 1.0:
            continue
        min_x, max_x = min(min_x, x0), max(max_x, x1)
        min_y, max_y = min(min_y, y0), max(max_y, y1)
        step_x_candidates.append(dx_t / float(sz - 1))
        step_y_candidates.append(dy_t / float(sz - 1))
        tile_infos.append((side, x0, x1, y0, y1, sz))

    if not tile_infos or not (max_x > min_x + 64.0 and max_y > min_y + 64.0):
        return None

    step_x = max(16.0, float(np.median(step_x_candidates)))
    step_y = max(16.0, float(np.median(step_y_candidates)))
    cols = max(3, min(513, int(round((max_x - min_x) / step_x)) + 1))
    rows = max(3, min(513, int(round((max_y - min_y) / step_y)) + 1))

    z_sum = np.zeros((rows, cols), dtype=np.float64)
    a_sum = np.zeros((rows, cols), dtype=np.float64)
    counts = np.zeros((rows, cols), dtype=np.int32)
    min_wz = float("inf")
    max_wz = float("-inf")
    inv_span_x = float(cols - 1) / (max_x - min_x)
    inv_span_y = float(rows - 1) / (max_y - min_y)

    for side, x0, x1, y0, y1, sz in tile_infos:
        verts = get_displacement_vertices(side)
        if not verts:
            continue
        disp_pos = getattr(side, "disp_pos", None)
        base_z = float(disp_pos.z) if disp_pos is not None else float(side.planes[0].z)
        elev = float(getattr(side, "disp_elevation", 0.0) or 0.0)
        # Detect startposition orientation cleanly (canonical SW start has i->+X, j->+Y).
        sx_start = float(disp_pos.x) if disp_pos is not None else x0
        sy_start = float(disp_pos.y) if disp_pos is not None else y0
        flip_x = abs(sx_start - x1) < abs(sx_start - x0)
        flip_y = abs(sy_start - y1) < abs(sy_start - y0)
        dx = (x1 - x0) / float(sz - 1)
        dy = (y1 - y0) / float(sz - 1)

        for j in range(sz):
            vy = (y1 - j * dy) if flip_y else (y0 + j * dy)
            gy = max(0, min(rows - 1, int(round((vy - min_y) * inv_span_y))))
            row_off = j * sz
            for i in range(sz):
                vx = (x1 - i * dx) if flip_x else (x0 + i * dx)
                gx = max(0, min(cols - 1, int(round((vx - min_x) * inv_span_x))))
                dv = verts[row_off + i]
                wz = base_z + elev + float(dv.normal.z) * float(dv.distance) + float(dv.offset.z)
                if wz < min_wz:
                    min_wz = wz
                if wz > max_wz:
                    max_wz = wz
                z_sum[gy, gx] += wz - z_offset_hu
                a_sum[gy, gx] += max(0.0, min(1.0, float(dv.alpha) / 255.0))
                counts[gy, gx] += 1

    if not np.any(counts > 0):
        return None
    valid = counts > 0
    z_grid = np.zeros((rows, cols), dtype=np.float64)
    a_grid = np.zeros((rows, cols), dtype=np.float64)
    z_grid[valid] = z_sum[valid] / counts[valid]
    a_grid[valid] = a_sum[valid] / counts[valid]
    if not np.all(valid):
        med_z = float(np.median(z_grid[valid]))
        z_grid[~valid] = med_z

    width_hu = max_x - min_x
    height_hu = max_y - min_y
    h_field = HeightField(values=z_grid, world_width_hu=width_hu, world_height_hu=height_hu)
    a_field = HeightField(values=a_grid, world_width_hu=width_hu, world_height_hu=height_hu)
    return (h_field, a_field, (min_x, max_x, min_y, max_y), min_wz, max_wz)


def _sync_skybox_displacements(
    sky_disp_solids: list[tuple[Solid, Side]],
    *,
    h_field: HeightField,
    a_field: HeightField,
    sky_origin: tuple[float, float, float],
    scale: float,
    chamber_z: tuple[float, float],
) -> int:
    """Re-evaluate 1:16 ``*_skybox3d`` displacements against sculpted playable perimeter."""
    if not sky_disp_solids:
        return 0
    sx, sy, _sz = sky_origin
    outer_hx = max(
        max(abs(_side_xy_bounds(sol)[0] - sx), abs(_side_xy_bounds(sol)[1] - sx)) * scale
        for sol, _ in sky_disp_solids
    )
    outer_hy = max(
        max(abs(_side_xy_bounds(sol)[2] - sy), abs(_side_xy_bounds(sol)[3] - sy)) * scale
        for sol, _ in sky_disp_solids
    )
    min_safe_z = chamber_z[0] + 16.0
    max_safe_z = chamber_z[1] - 16.0
    updated = 0

    for solid, side in sky_disp_solids:
        sz = int(getattr(side, "disp_size", 0) or 0)
        verts = get_displacement_vertices(side)
        if sz < 3 or not verts:
            continue
        x0, x1, y0, y1, _z0, _z1 = _side_xy_bounds(solid)
        disp_pos = getattr(side, "disp_pos", None)
        if disp_pos is None:
            continue
        base_z = float(disp_pos.z)
        xs = np.linspace(x0, x1, sz, dtype=np.float64)
        ys = np.linspace(y0, y1, sz, dtype=np.float64)
        if abs(float(disp_pos.x) - x1) < abs(float(disp_pos.x) - x0):
            xs = xs[::-1]
        if abs(float(disp_pos.y) - y1) < abs(float(disp_pos.y) - y0):
            ys = ys[::-1]
        gx, gy = np.meshgrid(xs, ys)
        wx = (gx - sx) * scale
        wy = (gy - sy) * scale

        z_local, alpha_01 = _eval_cloud_abyss_surface(
            h_field,
            wx,
            wy,
            seed=77,
            inner_offset_hu=-48.0,
            outer_half_x=outer_hx,
            outer_half_y=outer_hy,
            border_alpha_field=a_field,
        )
        z_sky_target = np.clip(base_z + z_local / scale, min_safe_z, max_safe_z)
        dz_sky = z_sky_target - base_z

        for j in range(sz):
            row_off = j * sz
            for i in range(sz):
                dv = verts[row_off + i]
                d = float(dz_sky[j, i])
                if d >= 0.0:
                    dv.normal = Vec(0.0, 0.0, 1.0)
                    dv.distance = d
                else:
                    dv.normal = Vec(0.0, 0.0, -1.0)
                    dv.distance = -d
                dv.offset = Vec(0.0, 0.0, 0.0)
                dv.alpha = float(round(max(0.0, min(1.0, float(alpha_01[j, i]))) * 255.0))
        updated += 1
    return updated


def _sink_interior_underlay_solids(
    vmf: VMF,
    *,
    sky_origin: tuple[float, float, float],
    scale: float,
    bounds_xy: tuple[float, float, float, float],
    min_world_z: float,
    chamber_z: tuple[float, float],
) -> int:
    """Lower the 1:16 interior floor underlay solid so it stays below newly carved abyss chasms."""
    sx, sy, sz = sky_origin
    hx_sky = (bounds_xy[1] - bounds_xy[0]) * 0.5 / scale
    hy_sky = (bounds_xy[3] - bounds_xy[2]) * 0.5 / scale
    target_top = max(chamber_z[0] + 20.0, sz + (min_world_z - 512.0) / scale)
    adjusted = 0

    for solid in vmf.brushes:
        if any(s.is_disp for s in solid.sides):
            continue
        if not any("skybox3d" in str(s.mat or "").lower() for s in solid.sides):
            continue
        x0, x1, y0, y1, z0, z1 = _side_xy_bounds(solid)
        if not (chamber_z[0] <= z0 <= z1 <= chamber_z[1]):
            continue
        if abs(x0 - sx) <= hx_sky + 4.0 and abs(x1 - sx) <= hx_sky + 4.0 and abs(y0 - sy) <= hy_sky + 4.0 and abs(y1 - sy) <= hy_sky + 4.0:
            if z1 > target_top + 1.0:
                dz = target_top - z1
                if z0 + dz >= chamber_z[0] + 4.0:
                    solid.translate(Vec(0.0, 0.0, dz))
                    adjusted += 1
    return adjusted


def _sync_world_cloud_sea_entities(
    vmf: VMF,
    *,
    sky_cloud_entities: list[tuple[int, Entity]],
    sky_origin: tuple[float, float, float],
    scale: float,
    bounds_xy: tuple[float, float, float, float],
    min_world_z: float,
) -> int:
    """Emit bit-exact matching ``tg_cloud_sea_world_l*`` layers inside carved playable chasms."""
    existing_world_layers = {
        str(e.get("targetname", "")).strip().lower()
        for e in vmf.entities
        if str(e.get("classname", "")).strip().lower() == "func_brush"
    }
    min_x, max_x, min_y, max_y = bounds_xy
    mid_x = 0.5 * (min_x + max_x)
    mid_y = 0.5 * (min_y + max_y)
    quadrants = (
        (min_x, mid_x, min_y, mid_y),
        (mid_x, max_x, min_y, mid_y),
        (min_x, mid_x, mid_y, max_y),
        (mid_x, max_x, mid_y, max_y),
    )
    sx, sy, sz = sky_origin
    inv_scale = 1.0 / max(scale, 1e-6)
    hole_x0 = sx + min_x * inv_scale
    hole_x1 = sx + max_x * inv_scale
    hole_y0 = sy + min_y * inv_scale
    hole_y1 = sy + max_y * inv_scale
    added = 0

    for layer_idx, sky_ent in sorted(sky_cloud_entities, key=lambda item: item[0]):
        targetname = f"tg_cloud_sea_world_l{layer_idx}"
        if targetname in existing_world_layers or not sky_ent.solids:
            continue
        top_side: Side | None = None
        sky_z_top = float("-inf")
        sky_z_bot = float("inf")
        sky_x0, sky_x1 = float("inf"), float("-inf")
        sky_y0, sky_y1 = float("inf"), float("-inf")
        for sol in sky_ent.solids:
            bx0, bx1, by0, by1, bz0, bz1 = _side_xy_bounds(sol)
            sky_x0, sky_x1 = min(sky_x0, bx0), max(sky_x1, bx1)
            sky_y0, sky_y1 = min(sky_y0, by0), max(sky_y1, by1)
            sky_z_bot, sky_z_top = min(sky_z_bot, bz0), max(sky_z_top, bz1)
            if top_side is None:
                for side in sol.sides:
                    if "cloud_abyss_sea" in str(side.mat or "").lower():
                        top_side = side
                        break
        if top_side is None or not math.isfinite(sky_z_top):
            continue

        world_z_top = (sky_z_top - sz) * scale
        if world_z_top <= min_world_z + 8.0:
            continue

        # Cut out the exact playable interior hole [hole_x0..hole_x1] x [hole_y0..hole_y1] from the
        # 1:16 skybox cloud layer so translucent cloud alpha is rendered EXACTLY ONCE (1x) everywhere
        # — completely eliminating the double-blended bright square line at the +-12,288 map border!
        if sky_x0 < hole_x0 - 1.0 and sky_x1 > hole_x1 + 1.0 and sky_y0 < hole_y0 - 1.0 and sky_y1 > hole_y1 + 1.0:
            sky_u = top_side.uaxis.copy()
            sky_v = top_side.vaxis.copy()
            sky_mat = str(top_side.mat)
            sky_lm = int(getattr(top_side, "lightmap", 64) or 64)
            outer_strips = (
                (sky_x0, hole_x0, sky_y0, sky_y1),  # West outer wing
                (hole_x1, sky_x1, sky_y0, sky_y1),  # East outer wing
                (hole_x0, hole_x1, sky_y0, hole_y0),  # South outer bridge
                (hole_x0, hole_x1, hole_y1, sky_y1),  # North outer bridge
            )
            new_sky_solids: list[Solid] = []
            for rx0, rx1, ry0, ry1 in outer_strips:
                sp = vmf.make_prism(Vec(rx0, ry0, sky_z_bot), Vec(rx1, ry1, sky_z_top), mat=_NODRAW)
                sp.top.mat = sky_mat
                sp.top.uaxis = sky_u.copy()
                sp.top.vaxis = sky_v.copy()
                sp.top.lightmap = sky_lm
                new_sky_solids.append(sp.solid)
            sky_ent.solids = new_sky_solids

        world_u = UVAxis(
            top_side.uaxis.x,
            top_side.uaxis.y,
            top_side.uaxis.z,
            offset=float(top_side.uaxis.offset),
            scale=float(top_side.uaxis.scale) * scale,
        )
        world_v = UVAxis(
            top_side.vaxis.x,
            top_side.vaxis.y,
            top_side.vaxis.z,
            offset=float(top_side.vaxis.offset),
            scale=float(top_side.vaxis.scale) * scale,
        )
        mat_name = str(top_side.mat)

        ent = vmf.create_ent(
            classname="func_brush",
            targetname=targetname,
            origin=f"0 0 {world_z_top:.2f}",
            Solidity="1",
            solidbsp="0",
            disableshadows="1",
            disablereceiveshadows="1",
            vrad_brush_cast_shadows="0",
            StartDisabled="0",
        )
        for qx0, qx1, qy0, qy1 in quadrants:
            prism = vmf.make_prism(
                Vec(qx0, qy0, world_z_top - _WORLD_CLOUD_THICKNESS_HU),
                Vec(qx1, qy1, world_z_top),
                mat=_NODRAW,
            )
            prism.top.mat = mat_name
            prism.top.uaxis = world_u.copy()
            prism.top.vaxis = world_v.copy()
            prism.top.lightmap = _WORLD_CLOUD_LIGHTMAP_SCALE
            ent.solids.append(prism.solid)
        added += 1
    return added


def sync_sculpted_cloud_abyss_skybox_on_vmf(vmf: VMF) -> SkyboxCloudSyncReport:
    """Re-sync 1:16 ``cloud_abyss`` skybox rim, floor underlay, and world cloud sea on *vmf*."""
    sky_cams = [e for e in vmf.entities if str(e.get("classname", "")).strip().lower() == "sky_camera"]
    if len(sky_cams) != 1:
        return SkyboxCloudSyncReport()
    sky_origin = _parse_vec3(str(sky_cams[0].get("origin", "")))
    if sky_origin is None:
        return SkyboxCloudSyncReport()
    try:
        scale = float(sky_cams[0].get("scale", "16") or 16.0)
    except ValueError:
        scale = 16.0
    if not (math.isfinite(scale) and scale > 1.0):
        return SkyboxCloudSyncReport()

    sky_cloud_entities: list[tuple[int, Entity]] = []
    for ent in vmf.entities:
        if str(ent.get("classname", "")).strip().lower() != "func_brush":
            continue
        m = _SKYBOX_CLOUD_RE.match(str(ent.get("targetname", "")).strip())
        if m:
            sky_cloud_entities.append((int(m.group(1)), ent))
    if not sky_cloud_entities:
        return SkyboxCloudSyncReport()

    chamber_bounds = _find_sky_chamber_bounds(vmf, sky_origin)
    chamber_z = chamber_bounds[2]
    sky_disp_solids: list[tuple[Solid, Side]] = []
    main_disp_solids: list[tuple[Solid, Side]] = []
    for solid in vmf.brushes:
        for side in solid.sides:
            if not getattr(side, "is_disp", False):
                continue
            mat_l = str(side.mat or "").strip().lower()
            if "skybox3d" in mat_l:
                sky_disp_solids.append((solid, side))
            else:
                main_disp_solids.append((solid, side))
            break

    if not main_disp_solids:
        return SkyboxCloudSyncReport()

    if sky_disp_solids and getattr(sky_disp_solids[0][1], "disp_pos", None) is not None:
        sky_disp_base_z = float(sky_disp_solids[0][1].disp_pos.z)
        z_offset_hu = (sky_disp_base_z - sky_origin[2]) * scale
    else:
        z_offset_hu = 1024.0

    extracted = _extract_main_world_fields(main_disp_solids, z_offset_hu=z_offset_hu)
    if extracted is None:
        return SkyboxCloudSyncReport()
    h_field, a_field, bounds_xy, min_wz, _max_wz = extracted

    disps_updated = _sync_skybox_displacements(
        sky_disp_solids,
        h_field=h_field,
        a_field=a_field,
        sky_origin=sky_origin,
        scale=scale,
        chamber_z=chamber_z,
    )
    underlays_adjusted = _sink_interior_underlay_solids(
        vmf,
        sky_origin=sky_origin,
        scale=scale,
        bounds_xy=bounds_xy,
        min_world_z=min_wz,
        chamber_z=chamber_z,
    )
    world_clouds_added = _sync_world_cloud_sea_entities(
        vmf,
        sky_cloud_entities=sky_cloud_entities,
        sky_origin=sky_origin,
        scale=scale,
        bounds_xy=bounds_xy,
        min_world_z=min_wz,
    )
    vista_props_added = _sync_skybox_vista_props(
        vmf,
        h_field=h_field,
        sky_origin=sky_origin,
        scale=scale,
        z_offset_hu=z_offset_hu,
        chamber_bounds=chamber_bounds,
    )
    return SkyboxCloudSyncReport(
        synced=bool(disps_updated or underlays_adjusted or world_clouds_added or vista_props_added),
        skybox_disps_updated=disps_updated,
        underlay_solids_adjusted=underlays_adjusted,
        world_cloud_entities_added=world_clouds_added,
        skybox_vista_props_added=vista_props_added,
    )


__all__ = [
    "SkyboxCloudSyncReport",
    "sync_sculpted_cloud_abyss_skybox_on_vmf",
]
