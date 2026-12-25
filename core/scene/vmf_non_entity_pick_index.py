"""Pure-core revision-cached 3D non-entity OBB/prism picking index (Etappe 2.1).

Compiles ``VmfBrushStructure``, ``VmfMprefabInstance``, ``VmfPrefabInstance``,
``VmfBlockVolume``, ``VmfOverlayRoute``, and ``ProceduralZone`` entries once per
immutable ``VmfOverlayDocument`` revision so per-mouse-move hover picking never
re-parses overlay dicts.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..block_zones import VmfBlockVolume
from ..convex_brush import ConvexBrush
from ..convex_brush_uv import is_clip_tool_material
from ..mprefab import extract_vmf_mprefabs
from ..native_backend import get_native_submodule
from .vmf_routes import VmfOverlayRoute
from .vmf_structures import extract_vmf_instances, extract_vmf_structures

if TYPE_CHECKING:
    from .overlay import ProceduralZone, VmfOverlayDocument
    from .vmf_quick_hide import VmfQuickHideState
    from .vmf_selection import VmfSelectionRef

_MAX_RAY_T: float = 240000.0
_BROAD_PAD_HU: float = 1e-3
_VEC_THRESHOLD: int = 96


def _ray_aabb_t(
    rox: float,
    roy: float,
    roz: float,
    rdx: float,
    rdy: float,
    rdz: float,
    bx0: float,
    by0: float,
    bz0: float,
    bx1: float,
    by1: float,
    bz1: float,
    t_hi: float = _MAX_RAY_T,
) -> float | None:
    t_min = 0.0
    t_max = t_hi
    if -1e-9 < rdx < 1e-9:
        if rox < bx0 or rox > bx1:
            return None
    else:
        inv = 1.0 / rdx
        t1 = (bx0 - rox) * inv
        t2 = (bx1 - rox) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > t_min:
            t_min = t1
        if t2 < t_max:
            t_max = t2
        if t_min > t_max:
            return None

    if -1e-9 < rdy < 1e-9:
        if roy < by0 or roy > by1:
            return None
    else:
        inv = 1.0 / rdy
        t1 = (by0 - roy) * inv
        t2 = (by1 - roy) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > t_min:
            t_min = t1
        if t2 < t_max:
            t_max = t2
        if t_min > t_max:
            return None

    if -1e-9 < rdz < 1e-9:
        if roz < bz0 or roz > bz1:
            return None
    else:
        inv = 1.0 / rdz
        t1 = (bz0 - roz) * inv
        t2 = (bz1 - roz) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > t_min:
            t_min = t1
        if t2 < t_max:
            t_max = t2
        if t_min > t_max:
            return None

    return t_min


def _vectorized_aabb_candidates(
    bmin: np.ndarray,
    bmax: np.ndarray,
    rox: float,
    roy: float,
    roz: float,
    rdx: float,
    rdy: float,
    rdz: float,
) -> np.ndarray:
    """Return indices of AABBs intersected by ``(ro, rd)`` in ``[0, _MAX_RAY_T]``."""
    n = bmin.shape[0]
    t_min = np.zeros(n, dtype=np.float64)
    t_max = np.full(n, _MAX_RAY_T, dtype=np.float64)
    valid = np.ones(n, dtype=bool)
    for axis, o, d in ((0, rox, rdx), (1, roy, rdy), (2, roz, rdz)):
        if -1e-9 < d < 1e-9:
            valid &= (o >= bmin[:, axis]) & (o <= bmax[:, axis])
        else:
            inv = 1.0 / d
            t1 = (bmin[:, axis] - o) * inv
            t2 = (bmax[:, axis] - o) * inv
            lo = np.minimum(t1, t2)
            hi = np.maximum(t1, t2)
            t_min = np.maximum(t_min, lo)
            t_max = np.minimum(t_max, hi)
            valid &= t_min <= t_max
    return np.nonzero(valid)[0]


# Pre-unpacked OBB tuple layout:
# (wx0, wy0, wz0, wx1, wy1, wz1, ox, oy, oz, cos_nyaw, sin_nyaw, hx, hy, z_lo, z_hi, mp_cut_z, is_mprefab, ref)
_ObbEntry = tuple[
    float, float, float, float, float, float,
    float, float, float, float, float, float, float, float, float,
    float, bool, Any,
]

# Pre-unpacked block volume tuple layout:
# (bx0, by0, bz0, bx1, by1, bz1, vol, ref)
_VolEntry = tuple[float, float, float, float, float, float, VmfBlockVolume, Any]

# Pre-unpacked convex brush tuple layout:
# (bx0, by0, bz0, bx1, by1, bz1, brush, ref)
_BrushEntry = tuple[float, float, float, float, float, float, ConvexBrush, Any]


@dataclass(frozen=True)
class NonEntityPickIndex3D:
    """Revision-cached OBB, convex-brush, block-volume, route, and zone pick index for one ``VmfOverlayDocument``."""

    doc_revision: int
    obbs: tuple[_ObbEntry, ...]
    obb_bmin: np.ndarray  # (M, 3) float64 world AABB mins
    obb_bmax: np.ndarray  # (M, 3) float64 world AABB maxs
    obb_table: np.ndarray  # (M, 17) float64 packed native OBB table
    volumes: tuple[_VolEntry, ...]
    vol_bmin: np.ndarray  # (K, 3) float64
    vol_bmax: np.ndarray  # (K, 3) float64
    routes: tuple[VmfOverlayRoute, ...]
    procedural_zones: tuple["ProceduralZone", ...]
    brushes: tuple[_BrushEntry, ...] = ()

    @property
    def obb_count(self) -> int:
        return len(self.obbs)

    @property
    def volume_count(self) -> int:
        return len(self.volumes)

    def _pick_obb_exact(
        self,
        entry: _ObbEntry,
        rox: float,
        roy: float,
        roz: float,
        rdx: float,
        rdy: float,
        rdz: float,
        cut_z: float | None,
        qh_active: bool,
        quick_hide: "VmfQuickHideState | None",
        best_t: float,
    ) -> float | None:
        (
            _wx0, _wy0, _wz0, _wx1, _wy1, _wz1,
            ox, oy, oz, c, s, hx, hy, z_lo, z_hi, mp_cut_z, is_mp, ref,
        ) = entry
        if qh_active and quick_hide is not None and quick_hide.is_ref_hidden(ref):
            return None
        eff_z_hi = z_hi
        if cut_z is not None:
            if is_mp:
                if mp_cut_z > cut_z and oz > cut_z:
                    return None
            elif oz > cut_z:
                return None
            clipped = cut_z - oz
            if clipped < eff_z_hi:
                eff_z_hi = clipped
            if eff_z_hi < z_lo:
                return None
        dx = rox - ox
        dy = roy - oy
        dz = roz - oz
        l_rox = dx * c - dy * s
        l_roy = dx * s + dy * c
        l_rdx = rdx * c - rdy * s
        l_rdy = rdx * s + rdy * c
        t = _ray_aabb_t(l_rox, l_roy, dz, l_rdx, l_rdy, rdz, -hx, -hy, z_lo, hx, hy, eff_z_hi, best_t)
        return t

    def pick_ray(
        self,
        ro: tuple[float, float, float],
        rd: tuple[float, float, float],
        surface_hit_xyz: tuple[float, float, float] | None = None,
        *,
        max_z: float | None = None,
        quick_hide: "VmfQuickHideState | None" = None,
        hide_clip_volumes: bool = False,
    ) -> "VmfSelectionRef | None":
        """Exact 3D ray pick matching ``hit_test_vmf_non_entity_3d`` with zero overlay re-parsing."""
        from .vmf_selection import (
            VmfSelectionRef,
            _ray_polygon_prism_intersect,
            hit_test_overlay_route_2d,
            hit_test_procedural_zone_2d,
        )

        rox, roy, roz = float(ro[0]), float(ro[1]), float(ro[2])
        rdx, rdy, rdz = float(rd[0]), float(rd[1]), float(rd[2])
        cut_z = float(max_z) if max_z is not None else None
        qh_active = quick_hide is not None and quick_hide.is_active

        # 1) OBB + ConvexBrush group: nearest-t across structures, mprefabs, instances, and convex brushes
        best_solid_t = _MAX_RAY_T + 1.0
        best_solid_ref: VmfSelectionRef | None = None
        obbs = self.obbs
        n_obbs = len(obbs)
        if n_obbs > 0:
            spatial_native = get_native_submodule("spatial")
            if spatial_native is not None:
                hidden_mask = (
                    np.fromiter(
                        (1 if quick_hide.is_ref_hidden(e[17]) else 0 for e in obbs),
                        dtype=np.uint8,
                        count=n_obbs,
                    )
                    if (qh_active and quick_hide is not None)
                    else None
                )
                hit_idx, hit_t = spatial_native.pick_obbs_ray(
                    rox, roy, roz, rdx, rdy, rdz, self.obb_table, cut_z, hidden_mask
                )
                if hit_idx >= 0:
                    best_solid_t = float(hit_t)
                    best_solid_ref = obbs[int(hit_idx)][17]
            else:
                best_t = _MAX_RAY_T + 1.0
                best_ref: VmfSelectionRef | None = None
                if n_obbs > _VEC_THRESHOLD:
                    cand_indices = _vectorized_aabb_candidates(
                        self.obb_bmin, self.obb_bmax, rox, roy, roz, rdx, rdy, rdz
                    )
                    for idx in cand_indices.tolist():
                        entry = obbs[idx]
                        t = self._pick_obb_exact(entry, rox, roy, roz, rdx, rdy, rdz, cut_z, qh_active, quick_hide, best_t)
                        if t is not None and t < best_t:
                            best_t = t
                            best_ref = entry[17]
                else:
                    inv_x = (1.0 / rdx) if not (-1e-9 < rdx < 1e-9) else None
                    inv_y = (1.0 / rdy) if not (-1e-9 < rdy < 1e-9) else None
                    inv_z = (1.0 / rdz) if not (-1e-9 < rdz < 1e-9) else None
                    for entry in obbs:
                        wx0, wy0, wz0, wx1, wy1, wz1 = entry[0], entry[1], entry[2], entry[3], entry[4], entry[5]
                        t_lo = 0.0
                        t_hi = best_t if best_t <= _MAX_RAY_T else _MAX_RAY_T
                        if inv_x is None:
                            if rox < wx0 or rox > wx1:
                                continue
                        else:
                            t1 = (wx0 - rox) * inv_x
                            t2 = (wx1 - rox) * inv_x
                            if t1 > t2:
                                t1, t2 = t2, t1
                            if t1 > t_lo:
                                t_lo = t1
                            if t2 < t_hi:
                                t_hi = t2
                            if t_lo > t_hi:
                                continue
                        if inv_y is None:
                            if roy < wy0 or roy > wy1:
                                continue
                        else:
                            t1 = (wy0 - roy) * inv_y
                            t2 = (wy1 - roy) * inv_y
                            if t1 > t2:
                                t1, t2 = t2, t1
                            if t1 > t_lo:
                                t_lo = t1
                            if t2 < t_hi:
                                t_hi = t2
                            if t_lo > t_hi:
                                continue
                        if inv_z is None:
                            if roz < wz0 or roz > wz1:
                                continue
                        else:
                            t1 = (wz0 - roz) * inv_z
                            t2 = (wz1 - roz) * inv_z
                            if t1 > t2:
                                t1, t2 = t2, t1
                            if t1 > t_lo:
                                t_lo = t1
                            if t2 < t_hi:
                                t_hi = t2
                            if t_lo > t_hi:
                                continue
                        t = self._pick_obb_exact(entry, rox, roy, roz, rdx, rdy, rdz, cut_z, qh_active, quick_hide, best_t)
                        if t is not None and t < best_t:
                            best_t = t
                            best_ref = entry[17]
                if best_ref is not None:
                    best_solid_t = best_t
                    best_solid_ref = best_ref

        for bx0, by0, bz0, bx1, by1, bz1, brush, ref in self.brushes:
            if qh_active and quick_hide is not None and quick_hide.is_ref_hidden(ref):
                continue
            if hide_clip_volumes and all(is_clip_tool_material(f.material) for f in brush.faces):
                continue
            if cut_z is not None and bz0 > cut_z:
                continue
            aabb_t = _ray_aabb_t(rox, roy, roz, rdx, rdy, rdz, bx0, by0, bz0, bx1, by1, bz1, best_solid_t)
            if aabb_t is None:
                continue
            hit = brush.raycast_face((rox, roy, roz), (rdx, rdy, rdz), max_t=best_solid_t)
            if hit is not None:
                hit_t = float(hit[0])
                hit_z = roz + rdz * hit_t
                if cut_z is not None and hit_z > cut_z + 1e-2:
                    continue
                if hit_t < best_solid_t:
                    best_solid_t = hit_t
                    best_solid_ref = ref

        if best_solid_ref is not None:
            return best_solid_ref

        # 2) Surface-projected routes -> block volumes -> procedural zones
        surf_ok = surface_hit_xyz is not None and (cut_z is None or float(surface_hit_xyz[2]) <= cut_z + 1e-3)
        if surf_ok and surface_hit_xyz is not None:
            sx, sy = float(surface_hit_xyz[0]), float(surface_hit_xyz[1])
            if self.routes:
                rts = (
                    [r for r in self.routes if not quick_hide.is_ref_hidden(VmfSelectionRef("overlay_route", r.route_id))]
                    if (qh_active and quick_hide is not None)
                    else self.routes
                )
                rt = hit_test_overlay_route_2d(rts, sx, sy, tolerance_hu=96.0)
                if rt is not None:
                    return VmfSelectionRef("overlay_route", rt.route_id)

        # Block volumes tested both when surf_ok is True (after routes) and when surface_hit_xyz is None
        if self.volumes and (surf_ok or surface_hit_xyz is None):
            vol_ref = self._pick_volumes(ro, rd, rox, roy, roz, rdx, rdy, rdz, cut_z, qh_active, quick_hide, _ray_polygon_prism_intersect)
            if vol_ref is not None:
                return vol_ref

        if surf_ok and surface_hit_xyz is not None and self.procedural_zones:
            sx, sy = float(surface_hit_xyz[0]), float(surface_hit_xyz[1])
            pzs = (
                [z for z in self.procedural_zones if not quick_hide.is_ref_hidden(VmfSelectionRef("procedural_zone", z.zone_id))]
                if (qh_active and quick_hide is not None)
                else self.procedural_zones
            )
            pz = hit_test_procedural_zone_2d(pzs, sx, sy)
            if pz is not None:
                return VmfSelectionRef("procedural_zone", pz.zone_id)

        return None

    def _pick_volumes(
        self,
        ro: tuple[float, float, float],
        rd: tuple[float, float, float],
        rox: float,
        roy: float,
        roz: float,
        rdx: float,
        rdy: float,
        rdz: float,
        cut_z: float | None,
        qh_active: bool,
        quick_hide: "VmfQuickHideState | None",
        prism_fn: Any,
    ) -> "VmfSelectionRef | None":
        vols = self.volumes
        best_t: float | None = None
        best_ref = None
        inv_x = (1.0 / rdx) if not (-1e-9 < rdx < 1e-9) else None
        inv_y = (1.0 / rdy) if not (-1e-9 < rdy < 1e-9) else None
        inv_z = (1.0 / rdz) if not (-1e-9 < rdz < 1e-9) else None
        for bx0, by0, bz0, bx1, by1, bz1, vol, ref in vols:
            if qh_active and quick_hide is not None and quick_hide.is_ref_hidden(ref):
                continue
            z_lo = bz0
            z_hi = bz1
            if cut_z is not None:
                if z_lo > cut_z:
                    continue
                if cut_z < z_hi:
                    z_hi = cut_z
                if z_hi < z_lo:
                    continue
            # Cheap AABB pre-filter before polygon prism test
            t_lo = 0.0
            t_hi = best_t if best_t is not None else _MAX_RAY_T
            if inv_x is None:
                if rox < bx0 or rox > bx1:
                    continue
            else:
                t1 = (bx0 - rox) * inv_x
                t2 = (bx1 - rox) * inv_x
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_lo:
                    t_lo = t1
                if t2 < t_hi:
                    t_hi = t2
                if t_lo > t_hi:
                    continue
            if inv_y is None:
                if roy < by0 or roy > by1:
                    continue
            else:
                t1 = (by0 - roy) * inv_y
                t2 = (by1 - roy) * inv_y
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_lo:
                    t_lo = t1
                if t2 < t_hi:
                    t_hi = t2
                if t_lo > t_hi:
                    continue
            if inv_z is None:
                if roz < z_lo or roz > z_hi:
                    continue
            else:
                t1 = (z_lo - roz) * inv_z
                t2 = (z_hi - roz) * inv_z
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_lo:
                    t_lo = t1
                if t2 < t_hi:
                    t_hi = t2
                if t_lo > t_hi:
                    continue
            t = prism_fn(ro, rd, vol, z_lo, z_hi)
            if t is not None and (best_t is None or t < best_t):
                best_t = t
                best_ref = ref
        return best_ref


def _make_obb_entry(
    ox: float,
    oy: float,
    oz: float,
    yaw_deg: float,
    hx: float,
    hy: float,
    z_lo: float,
    z_hi: float,
    mp_cut_z: float,
    is_mprefab: bool,
    ref: Any,
) -> _ObbEntry:
    rad = math.radians(-float(yaw_deg))
    c = math.cos(rad)
    s = math.sin(rad)
    whx = abs(c) * hx + abs(s) * hy + _BROAD_PAD_HU
    why = abs(s) * hx + abs(c) * hy + _BROAD_PAD_HU
    return (
        ox - whx,
        oy - why,
        oz + z_lo - _BROAD_PAD_HU,
        ox + whx,
        oy + why,
        oz + z_hi + _BROAD_PAD_HU,
        ox,
        oy,
        oz,
        c,
        s,
        hx,
        hy,
        z_lo,
        z_hi,
        mp_cut_z,
        is_mprefab,
        ref,
    )


def build_non_entity_pick_index_3d(overlay: "VmfOverlayDocument") -> NonEntityPickIndex3D:
    """Compile a fresh :class:`NonEntityPickIndex3D` from *overlay*."""
    from .vmf_selection import VmfSelectionRef

    obb_list: list[_ObbEntry] = []
    if overlay.brush_group_ops:
        for st in extract_vmf_structures(overlay):
            ox, oy = float(st.origin[0]), float(st.origin[1])
            oz = float(st.origin[2]) + float(st.z_offset_hu)
            obb_list.append(
                _make_obb_entry(
                    ox, oy, oz,
                    float(st.yaw_degrees),
                    float(st.length_hu) * 0.5 + 12.0,
                    float(st.width_hu) * 0.5 + 12.0,
                    -16.0,
                    float(st.height_hu) + 16.0,
                    oz,
                    False,
                    VmfSelectionRef("structure", st.structure_id),
                )
            )
    if overlay.prefab_instances:
        for mp in extract_vmf_mprefabs(overlay):
            bmin = mp.scaled_bounds_min_hu
            bmax = mp.scaled_bounds_max_hu
            yaw = float(mp.angles[1])
            lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
            lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
            rad_w = math.radians(yaw)
            cw, sw = math.cos(rad_w), math.sin(rad_w)
            ox = float(mp.origin[0]) + lcx * cw - lcy * sw
            oy = float(mp.origin[1]) + lcx * sw + lcy * cw
            oz = float(mp.origin[2])
            hx = max(24.0, 0.5 * (float(bmax[0]) - float(bmin[0]))) + 12.0
            hy = max(24.0, 0.5 * (float(bmax[1]) - float(bmin[1]))) + 12.0
            z_lo = min(-8.0, float(bmin[2]) - 8.0)
            z_hi = max(48.0, float(bmax[2]) + 12.0)
            obb_list.append(
                _make_obb_entry(
                    ox, oy, oz,
                    yaw,
                    hx, hy, z_lo, z_hi,
                    oz + float(bmin[2]),
                    True,
                    VmfSelectionRef("mprefab", mp.instance_id),
                )
            )
        for inst in extract_vmf_instances(overlay):
            ox, oy, oz = float(inst.origin[0]), float(inst.origin[1]), float(inst.origin[2])
            hx, hy, hz = inst.bounds_half_extents
            obb_list.append(
                _make_obb_entry(
                    ox, oy, oz,
                    float(inst.angles[1]),
                    float(hx) + 12.0,
                    float(hy) + 12.0,
                    -8.0,
                    float(hz) * 2.0 + 12.0,
                    oz,
                    False,
                    VmfSelectionRef("instance", inst.instance_id),
                )
            )

    vol_list: list[_VolEntry] = []
    if overlay.helper_volumes:
        for vol in overlay.block_volumes():
            vol_list.append(
                (
                    float(vol.bounds_min[0]),
                    float(vol.bounds_min[1]),
                    float(vol.bounds_min[2]),
                    float(vol.bounds_max[0]),
                    float(vol.bounds_max[1]),
                    float(vol.bounds_max[2]),
                    vol,
                    VmfSelectionRef("block_volume", vol.volume_id),
                )
            )

    if obb_list:
        obb_bmin = np.ascontiguousarray(np.array([(e[0], e[1], e[2]) for e in obb_list], dtype=np.float64))
        obb_bmax = np.ascontiguousarray(np.array([(e[3], e[4], e[5]) for e in obb_list], dtype=np.float64))
        obb_table = np.ascontiguousarray(
            np.array(
                [
                    (
                        e[0], e[1], e[2], e[3], e[4], e[5],
                        e[6], e[7], e[8], e[9], e[10], e[11], e[12], e[13], e[14], e[15],
                        1.0 if e[16] else 0.0,
                    )
                    for e in obb_list
                ],
                dtype=np.float64,
            )
        )
    else:
        obb_bmin = np.zeros((0, 3), dtype=np.float64)
        obb_bmax = np.zeros((0, 3), dtype=np.float64)
        obb_table = np.zeros((0, 17), dtype=np.float64)

    if vol_list:
        vol_bmin = np.ascontiguousarray(np.array([(e[0], e[1], e[2]) for e in vol_list], dtype=np.float64))
        vol_bmax = np.ascontiguousarray(np.array([(e[3], e[4], e[5]) for e in vol_list], dtype=np.float64))
    else:
        vol_bmin = np.zeros((0, 3), dtype=np.float64)
        vol_bmax = np.zeros((0, 3), dtype=np.float64)

    brush_list: list[_BrushEntry] = []
    for brush in overlay.convex_brushes:
        bmin, bmax = brush.bounds_min, brush.bounds_max
        brush_list.append(
            (
                float(bmin[0]),
                float(bmin[1]),
                float(bmin[2]),
                float(bmax[0]),
                float(bmax[1]),
                float(bmax[2]),
                brush,
                VmfSelectionRef("convex_brush", brush.brush_id),
            )
        )

    return NonEntityPickIndex3D(
        doc_revision=int(getattr(overlay, "_doc_revision", 0)),
        obbs=tuple(obb_list),
        obb_bmin=obb_bmin,
        obb_bmax=obb_bmax,
        obb_table=obb_table,
        volumes=tuple(vol_list),
        vol_bmin=vol_bmin,
        vol_bmax=vol_bmax,
        routes=tuple(overlay.routes),
        procedural_zones=tuple(overlay.procedural_zones),
        brushes=tuple(brush_list),
    )


def get_non_entity_pick_index_3d(overlay: "VmfOverlayDocument") -> NonEntityPickIndex3D:
    """Return the cached :class:`NonEntityPickIndex3D` for immutable *overlay* by monotonic revision."""
    doc_rev = int(getattr(overlay, "_doc_revision", 0))
    cached = getattr(overlay, "_non_entity_pick_index_3d", None)
    if isinstance(cached, NonEntityPickIndex3D) and cached.doc_revision == doc_rev and doc_rev > 0:
        return cached
    index = build_non_entity_pick_index_3d(overlay)
    try:
        object.__setattr__(overlay, "_non_entity_pick_index_3d", index)
    except (AttributeError, TypeError):
        pass
    return index


__all__ = [
    "NonEntityPickIndex3D",
    "build_non_entity_pick_index_3d",
    "get_non_entity_pick_index_3d",
]
