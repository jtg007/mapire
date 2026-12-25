"""Read-only Source VMF loader using ``srctools`` (D-160).

Compiles an existing Empires/Source VMF into an immutable ``VmfBaseSceneData``
and ``VmfOverlaySceneBackend``:
- Never modifies or overwrites the original VMF.
- Detects ``sky_camera`` and isolates the entire 3D skybox room from playable
  bounds, terrain mesh, heightfield, entities, and analyses.
- Separates structural ``worldspawn`` brushes, ``func_detail``, displacements
  (Power 2/3/4), water, and tool textures (including custom prefixes like
  ``common/tools/toolsskybox``).
- Exposes clip/playerclip/blockbullets/trigger/areaportal/occluder/hint/restrict
  brushes as toggleable ``InspectionVolume`` layers (never counted as floor).
- Recognizes ``func_instance`` cleanly with warning + marker (no crash).
- Robust to BSPSource decompiles: skips micro-brushes (< 1 HU) and degenerate
  triangles with non-fatal ``SceneWarning`` diagnostics.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
import time

import numpy as np
from srctools import Keyvalues, VMF
from srctools.vmf import Entity, Side, Solid

from core.native_backend import get_native_submodule
from core.scene import (
    CompositeBVH,
    InspectionCategory,
    InspectionVolume,
    RestrictionZone2D,
    SceneAnchor,
    SceneAnchors,
    SceneBounds,
    SceneObject,
    SceneWarning,
    SkyCameraFogSnapshot,
    TriangleMeshData,
    VmfBaseSceneData,
    VmfDisplacementPatch,
    VmfLoadStats,
    VmfOverlaySceneBackend,
)
from core.scene.vmf_math import aabb_overlaps as _math_aabb_overlaps, parse_vec3 as _parse_vec3

from .asset_bounds import ModelBoundsResolver
from .fgd_mapping import EmpiresEntityMapping
from ._locale import c_numeric_locale
from .srctools_adapter import get_displacement_vertices
from .visgroups import extract_vmf_visgroup_index
from ..brush_entity_vmf import build_base_vmf_solid_snapshots

# Normalized tool-material basenames (matched regardless of folder prefix, e.g. common/tools/toolsskybox).
_SKYBOX_TOKENS = frozenset({"toolsskybox", "toolsskybox2d"})
_NODRAW_TOKENS = frozenset({"toolsnodraw", "toolsskip", "toolsblack", "toolsblocklight", "toolsblocklos"})
_HINT_TOKENS = frozenset({"toolshint"})
_AREAPORTAL_TOKENS = frozenset({"toolsareaportal"})
_OCCLUDER_TOKENS = frozenset({"toolsoccluder"})
_PLAYERCLIP_TOKENS = frozenset({"toolsplayerclip"})
_CLIP_TOKENS = frozenset({"toolsclip", "toolsnpcclip", "toolsinvisible", "toolsinvisibleladder"})
_BLOCKBULLETS_TOKENS = frozenset({"toolsblockbullets"})
_TRIGGER_TOKENS = frozenset({"toolstrigger"})

_ALL_NON_SOLID_TOOL_TOKENS = (
    _SKYBOX_TOKENS
    | _NODRAW_TOKENS
    | _HINT_TOKENS
    | _AREAPORTAL_TOKENS
    | _OCCLUDER_TOKENS
    | _PLAYERCLIP_TOKENS
    | _CLIP_TOKENS
    | _BLOCKBULLETS_TOKENS
    | _TRIGGER_TOKENS
)

_SKIP_SOLID_ENTITY_CLASSES = frozenset({
    "func_areaportal",
    "func_areaportalwindow",
    "func_occluder",
    "func_viscluster",
    "func_precipitation",
    "func_dustmotes",
    "func_dustcloud",
    "func_smokevolume",
    "func_ladder",
    "func_useableladder",
    "trigger_multiple",
    "trigger_once",
    "trigger_hurt",
    "trigger_push",
    "trigger_teleport",
    "trigger_soundscape",
    "trigger_portal",
    "emp_cap_point",
    "emp_comm_restrict",
    "emp_eng_restrict",
    "emp_infantry_restrict",
    "emp_mine_restrict",
    "emp_vehicle_repair_brush",
    "emp_vehicle_spawn_brush",
    "emp_env_embers",
})


@dataclass
class _ReconstructedSolid:
    solid: Solid
    owner_classname: str  # "worldspawn", "func_detail", etc.
    owner_entity_id: int | None
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]
    face_polys: list[tuple[Side, np.ndarray]]
    has_disp: bool
    is_micro: bool
    degenerate_faces: int


def _material_token(material: str) -> str:
    norm = material.strip().replace("\\", "/").lower()
    if not norm:
        return ""
    return norm.rsplit("/", 1)[-1]


def _is_water_material(material: str) -> bool:
    norm = material.strip().replace("\\", "/").lower()
    if not norm:
        return False
    tok = _material_token(norm)
    if tok in _ALL_NON_SOLID_TOOL_TOKENS:
        return False
    return "water" in norm and "underwater" not in tok and "water_lod" not in tok


def _classify_tool_category(material: str) -> InspectionCategory | None:
    tok = _material_token(material)
    if tok in _SKYBOX_TOKENS:
        return "skybox"
    if tok in _PLAYERCLIP_TOKENS:
        return "playerclip"
    if tok in _CLIP_TOKENS:
        return "clip"
    if tok in _BLOCKBULLETS_TOKENS:
        return "blockbullets"
    if tok in _TRIGGER_TOKENS:
        return "trigger"
    if tok in _AREAPORTAL_TOKENS:
        return "areaportal"
    if tok in _OCCLUDER_TOKENS:
        return "occluder"
    if tok in _HINT_TOKENS:
        return "hint"
    return None


def _is_non_floor_tool_material(material: str) -> bool:
    return _material_token(material) in _ALL_NON_SOLID_TOOL_TOKENS


def _material_display_rgb(material: str, surface_kind: int) -> tuple[float, float, float]:
    """Deterministic muted RGB tint (0..1) for 2D/3D display of VMF surfaces."""
    norm = material.strip().replace("\\", "/").lower()
    if surface_kind == TriangleMeshData.KIND_WATER:
        return (0.16, 0.44, 0.62)
    if any(k in norm for k in ("sand", "beach", "desert")):
        return (0.72, 0.64, 0.46)
    if any(k in norm for k in ("grass", "foliage", "moss", "jungle", "forest")):
        return (0.34, 0.48, 0.27)
    if any(k in norm for k in ("snow", "ice", "winter")):
        return (0.78, 0.82, 0.86)
    if any(k in norm for k in ("dirt", "mud", "ground", "earth", "soil")):
        return (0.48, 0.40, 0.31)
    if any(k in norm for k in ("rock", "cliff", "stone", "slate", "gravel")):
        return (0.46, 0.45, 0.43)
    if any(k in norm for k in ("road", "asphalt", "pave", "tar")):
        return (0.30, 0.31, 0.33)
    if any(k in norm for k in ("wood", "plank", "timber", "dock")):
        return (0.50, 0.37, 0.24)
    if any(k in norm for k in ("metal", "steel", "iron", "roof")):
        return (0.44, 0.47, 0.51)
    if any(k in norm for k in ("brick", "plaster", "tile")):
        return (0.58, 0.41, 0.35)
    if any(k in norm for k in ("concrete", "wall", "bunker", "floor", "dev")):
        return (0.55, 0.56, 0.54)
    if surface_kind == TriangleMeshData.KIND_DISPLACEMENT:
        return (0.42, 0.49, 0.34)
    if surface_kind == TriangleMeshData.KIND_DETAIL_BRUSH:
        return (0.56, 0.52, 0.48)
    return (0.50, 0.51, 0.50)


def _reconstruct_solid_faces(
    solid: Solid,
    owner_classname: str,
    owner_entity_id: int | None,
) -> _ReconstructedSolid | None:
    """Reconstruct convex face polygons for ``solid`` via 3D half-space plane clipping."""
    sides = solid.sides
    if len(sides) < 4:
        return None

    # Precompute inward unit normals and plane offsets (srctools Side.normal() points INWARD).
    planes: list[tuple[Side, np.ndarray, np.ndarray, float]] = []
    degenerate = 0
    for side in sides:
        try:
            n_vec = side.normal()
            n_in = np.array([float(n_vec.x), float(n_vec.y), float(n_vec.z)], dtype=np.float64)
            n_len = float(np.linalg.norm(n_in))
            if not math.isfinite(n_len) or n_len < 1e-7:
                degenerate += 1
                continue
            n_in /= n_len
            p0_vec = side.planes[0]
            p0 = np.array([float(p0_vec.x), float(p0_vec.y), float(p0_vec.z)], dtype=np.float64)
            if not np.all(np.isfinite(p0)):
                degenerate += 1
                continue
            d_in = float(np.dot(n_in, p0))
            planes.append((side, n_in, p0, d_in))
        except (ValueError, TypeError, ZeroDivisionError):
            degenerate += 1

    if len(planes) < 4:
        return None

    face_polys: list[tuple[Side, np.ndarray]] = []
    all_pts: list[np.ndarray] = []
    has_disp = any(side.is_disp for side, _, _, _ in planes)
    R = 65536.0

    for i, (side, n_in, p0, _d_in) in enumerate(planes):
        n_out = -n_in
        ref = np.array([0.0, 0.0, 1.0]) if abs(n_out[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(ref, n_out)
        u_len = float(np.linalg.norm(u))
        if u_len < 1e-9:
            degenerate += 1
            continue
        u /= u_len
        v = np.cross(n_out, u)

        # CCW quad when viewed from outside (along -n_out): (p1-p0) x (p2-p0) = +n_out
        poly: list[np.ndarray] = [
            p0 - u * R - v * R,
            p0 + u * R - v * R,
            p0 + u * R + v * R,
            p0 - u * R + v * R,
        ]
        for j, (_os, sn, _op0, sd) in enumerate(planes):
            if j == i:
                continue
            if not poly:
                break
            out: list[np.ndarray] = []
            prev = poly[-1]
            prev_d = float(np.dot(sn, prev)) - sd
            for curr in poly:
                curr_d = float(np.dot(sn, curr)) - sd
                if curr_d >= -1e-3:
                    if prev_d < -1e-3:
                        denom = prev_d - curr_d
                        if abs(denom) > 1e-12:
                            t = prev_d / denom
                            out.append(prev + t * (curr - prev))
                    out.append(curr)
                elif prev_d >= -1e-3:
                    denom = prev_d - curr_d
                    if abs(denom) > 1e-12:
                        t = prev_d / denom
                        out.append(prev + t * (curr - prev))
                prev = curr
                prev_d = curr_d
            poly = out

        if len(poly) < 3:
            degenerate += 1
            continue

        arr = np.asarray(poly, dtype=np.float64)
        # Filter near-duplicate consecutive vertices
        keep = [0]
        for k in range(1, arr.shape[0]):
            if float(np.linalg.norm(arr[k] - arr[keep[-1]])) > 1e-3:
                keep.append(k)
        if len(keep) >= 2 and float(np.linalg.norm(arr[keep[-1]] - arr[keep[0]])) <= 1e-3:
            keep.pop()
        if len(keep) < 3:
            degenerate += 1
            continue
        arr = arr[keep]
        if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > 65000.0:
            degenerate += 1
            continue

        face_polys.append((side, arr))
        all_pts.append(arr)

    if not all_pts:
        return None

    stacked = np.vstack(all_pts)
    bmin_v = stacked.min(axis=0)
    bmax_v = stacked.max(axis=0)
    extents = bmax_v - bmin_v
    is_micro = bool(extents[0] < 1.0 and extents[1] < 1.0 and extents[2] < 1.0)
    return _ReconstructedSolid(
        solid=solid,
        owner_classname=owner_classname,
        owner_entity_id=owner_entity_id,
        bmin=(float(bmin_v[0]), float(bmin_v[1]), float(bmin_v[2])),
        bmax=(float(bmax_v[0]), float(bmax_v[1]), float(bmax_v[2])),
        face_polys=face_polys,
        has_disp=has_disp,
        is_micro=is_micro,
        degenerate_faces=degenerate,
    )


def _reconstruct_solids_batch(
    solid_specs: list[tuple[Solid, str, int | None]],
) -> list[_ReconstructedSolid | None]:
    """Reconstruct all brush solids in one flat GIL-free native batch (or Python reference fallback)."""
    n_solids = len(solid_specs)
    if n_solids == 0:
        return []

    native = get_native_submodule("geometry")
    if native is None:
        return [
            _reconstruct_solid_faces(solid, owner_cls, owner_eid)
            for solid, owner_cls, owner_eid in solid_specs
        ]

    offsets = np.empty((n_solids + 1,), dtype=np.uint32)
    offsets[0] = 0
    total_sides = 0
    for idx, (solid, _, _) in enumerate(solid_specs):
        total_sides += len(solid.sides)
        offsets[idx + 1] = total_sides

    planes_3pt = np.empty((total_sides, 9), dtype=np.float64)
    all_sides: list[Side] = []
    cursor = 0
    for solid, _, _ in solid_specs:
        for side in solid.sides:
            all_sides.append(side)
            try:
                p0, p1, p2 = side.planes
                planes_3pt[cursor, 0] = float(p0.x)
                planes_3pt[cursor, 1] = float(p0.y)
                planes_3pt[cursor, 2] = float(p0.z)
                planes_3pt[cursor, 3] = float(p1.x)
                planes_3pt[cursor, 4] = float(p1.y)
                planes_3pt[cursor, 5] = float(p1.z)
                planes_3pt[cursor, 6] = float(p2.x)
                planes_3pt[cursor, 7] = float(p2.y)
                planes_3pt[cursor, 8] = float(p2.z)
            except (ValueError, TypeError, IndexError, AttributeError):
                planes_3pt[cursor, :] = np.nan
            cursor += 1

    (
        poly_verts,
        _poly_uvs,
        poly_vert_offsets,
        poly_side_indices,
        solid_poly_offsets,
        solid_bmin,
        solid_bmax,
        solid_degen,
        solid_flags,
        _side_normals_out,
    ) = native.reconstruct_solids_batch(planes_3pt, offsets)

    pvo = poly_vert_offsets.tolist()
    psi = poly_side_indices.tolist()
    spo = solid_poly_offsets.tolist()
    sflags = solid_flags.tolist()
    sdegen = solid_degen.tolist()

    results: list[_ReconstructedSolid | None] = [None] * n_solids
    for s_idx, (solid, owner_cls, owner_eid) in enumerate(solid_specs):
        flag = sflags[s_idx]
        if (flag & 1) == 0:
            continue
        f_start = spo[s_idx]
        f_end = spo[s_idx + 1]
        face_polys: list[tuple[Side, np.ndarray]] = []
        has_disp = False
        for f_idx in range(f_start, f_end):
            side = all_sides[psi[f_idx]]
            if side.is_disp:
                has_disp = True
            vs = pvo[f_idx]
            ve = pvo[f_idx + 1]
            face_polys.append((side, poly_verts[vs:ve]))
        if not has_disp:
            # Match Python reference: has_disp checks all valid planes of solid (even if a disp face clipped degenerate).
            has_disp = any(
                all_sides[k].is_disp
                for k in range(int(offsets[s_idx]), int(offsets[s_idx + 1]))
            )
        results[s_idx] = _ReconstructedSolid(
            solid=solid,
            owner_classname=owner_cls,
            owner_entity_id=owner_eid,
            bmin=(
                float(solid_bmin[s_idx, 0]),
                float(solid_bmin[s_idx, 1]),
                float(solid_bmin[s_idx, 2]),
            ),
            bmax=(
                float(solid_bmax[s_idx, 0]),
                float(solid_bmax[s_idx, 1]),
                float(solid_bmax[s_idx, 2]),
            ),
            face_polys=face_polys,
            has_disp=has_disp,
            is_micro=bool(flag & 2),
            degenerate_faces=int(sdegen[s_idx]),
        )
    return results


def _project_source_uvs(side: Side, verts: np.ndarray) -> np.ndarray:
    """Project 3D world vertices onto Source raw texel UVs via ``side.uaxis`` / ``side.vaxis``."""
    n = int(verts.shape[0])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    uax = side.uaxis
    vax = side.vaxis
    u_vec = np.array([float(uax.x), float(uax.y), float(uax.z)], dtype=np.float64)
    v_vec = np.array([float(vax.x), float(vax.y), float(vax.z)], dtype=np.float64)
    u_scale = float(uax.scale) if abs(float(uax.scale)) > 1e-6 else 0.25
    v_scale = float(vax.scale) if abs(float(vax.scale)) > 1e-6 else 0.25
    u = (verts @ u_vec) / u_scale + float(uax.offset)
    v = (verts @ v_vec) / v_scale + float(vax.offset)
    return np.stack((u, v), axis=1).astype(np.float32)


def _displacement_triangles(
    side: Side, face_poly_ccw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Build exact SDK-2013 displacement mesh: ``(verts, indices, smooth_normals, uvs, alphas)``."""
    verts_list = get_displacement_vertices(side)
    if verts_list is None:
        return None
    if face_poly_ccw.shape[0] != 4:
        if face_poly_ccw.shape[0] < 4:
            return None
        pts = face_poly_ccw
        n = pts.shape[0]
        scores = []
        for k in range(n):
            e_prev = pts[k] - pts[(k - 1) % n]
            e_next = pts[(k + 1) % n] - pts[k]
            l1 = float(np.linalg.norm(e_prev))
            l2 = float(np.linalg.norm(e_next))
            if l1 < 1e-6 or l2 < 1e-6:
                scores.append((1.0, k))
            else:
                scores.append((float(np.dot(e_prev, e_next) / (l1 * l2)), k))
        keep4 = sorted(k for _score, k in sorted(scores)[:4])
        face_poly_ccw = pts[keep4]

    # Source builddisp.cpp uses clockwise corner order when viewed from outside.
    poly_cw = face_poly_ccw[::-1]
    start_pos = np.array([float(side.disp_pos.x), float(side.disp_pos.y), float(side.disp_pos.z)], dtype=np.float64)
    idx0 = int(np.argmin(np.linalg.norm(poly_cw - start_pos, axis=1)))
    c = np.roll(poly_cw, -idx0, axis=0)

    size = int(side.disp_size)
    if size < 3 or len(verts_list) != size * size:
        return None

    n_in = np.array([float(side.normal().x), float(side.normal().y), float(side.normal().z)], dtype=np.float64)
    n_len = float(np.linalg.norm(n_in))
    n_out = (-n_in / n_len) if n_len > 1e-9 else np.array([0.0, 0.0, 1.0])
    elev = float(side.disp_elevation)

    # Vectorized base grid interpolation: row y along c0->c1, col x along c0->c3
    t = np.linspace(0.0, 1.0, size, dtype=np.float64)
    fy = t[:, None, None]  # (size, 1, 1)
    fx = t[None, :, None]  # (1, size, 1)
    left = c[0] * (1.0 - fy) + c[1] * fy
    right = c[3] * (1.0 - fy) + c[2] * fy
    base = left * (1.0 - fx) + right * fx  # (size, size, 3)

    # Extract per-vertex displacement normal*distance + offset AND blend alpha (0..255 -> 0..1)
    disp_offsets = np.empty((size * size, 3), dtype=np.float64)
    alphas = np.empty((size * size,), dtype=np.float32)
    for idx_v, dv in enumerate(verts_list):
        d = float(dv.distance)
        disp_offsets[idx_v, 0] = float(dv.normal.x) * d + float(dv.offset.x)
        disp_offsets[idx_v, 1] = float(dv.normal.y) * d + float(dv.offset.y)
        disp_offsets[idx_v, 2] = float(dv.normal.z) * d + float(dv.offset.z)
        alphas[idx_v] = min(1.0, max(0.0, float(dv.alpha) / 255.0))

    grid_verts = base.reshape(size * size, 3) + (n_out * elev)[None, :] + disp_offsets
    if not np.all(np.isfinite(grid_verts)):
        return None

    # Compute smooth per-vertex normals on the (size, size, 3) displacement grid
    g3 = grid_verts.reshape(size, size, 3)
    du = np.empty_like(g3)
    dv_g = np.empty_like(g3)
    du[:, 1:-1, :] = g3[:, 2:, :] - g3[:, :-2, :]
    du[:, 0, :] = g3[:, 1, :] - g3[:, 0, :]
    du[:, -1, :] = g3[:, -1, :] - g3[:, -2, :]
    dv_g[1:-1, :, :] = g3[2:, :, :] - g3[:-2, :, :]
    dv_g[0, :, :] = g3[1, :, :] - g3[0, :, :]
    dv_g[-1, :, :] = g3[-1, :, :] - g3[-2, :, :]
    # Row y runs along c0->c1, col x along c0->c3 (CW from outside) -> dv x du points outward (+n_out)
    smooth_n = np.cross(dv_g, du).reshape(size * size, 3)
    sn_len = np.linalg.norm(smooth_n, axis=1, keepdims=True)
    smooth_n = np.where(sn_len > 1e-6, smooth_n / np.maximum(sn_len, 1e-6), n_out[None, :])
    # Orient consistently with outward base face normal when needed
    if float(np.mean(smooth_n @ n_out)) < 0.0:
        smooth_n = -smooth_n

    uvs = _project_source_uvs(side, base.reshape(size * size, 3))

    # Triangulate (size-1)x(size-1) quads with SDK alternating diagonal pattern
    n_quad = size - 1
    yy, xx = np.meshgrid(np.arange(n_quad, dtype=np.int32), np.arange(n_quad, dtype=np.int32), indexing="ij")
    yy_f = yy.ravel()
    xx_f = xx.ravel()
    tl = yy_f * size + xx_f
    tr = tl + 1
    bl = tl + size
    br = bl + 1
    odd = ((yy_f * size + xx_f) & 1) == 1

    t1 = np.empty((n_quad * n_quad, 3), dtype=np.int32)
    t2 = np.empty((n_quad * n_quad, 3), dtype=np.int32)
    t1[odd] = np.stack((tl[odd], tr[odd], bl[odd]), axis=1)
    t2[odd] = np.stack((tr[odd], br[odd], bl[odd]), axis=1)
    t1[~odd] = np.stack((tl[~odd], br[~odd], bl[~odd]), axis=1)
    t2[~odd] = np.stack((tl[~odd], tr[~odd], br[~odd]), axis=1)
    indices = np.vstack((t1, t2))
    return (
        grid_verts.astype(np.float32),
        indices,
        smooth_n.astype(np.float32),
        uvs,
        alphas,
    )


def _aabb_overlap(
    a_min: tuple[float, float, float],
    a_max: tuple[float, float, float],
    b_min: tuple[float, float, float],
    b_max: tuple[float, float, float],
    pad: float = 0.0,
) -> bool:
    return _math_aabb_overlaps(a_min, a_max, b_min, b_max, pad=pad, inclusive=True)


def _point_in_aabb(
    pt: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    pad: float = 0.0,
) -> bool:
    return (
        bmin[0] - pad <= pt[0] <= bmax[0] + pad
        and bmin[1] - pad <= pt[1] <= bmax[1] + pad
        and bmin[2] - pad <= pt[2] <= bmax[2] + pad
    )


def _detect_skybox_solids_and_bounds(
    reconstructed: list[_ReconstructedSolid],
    sky_camera_origin: tuple[float, float, float] | None,
) -> tuple[set[int], tuple[tuple[float, float, float], tuple[float, float, float]] | None]:
    """Identify the isolated 3D-skybox room around ``sky_camera`` without guessing a Z cutoff.

    In Source, a 3D skybox MUST reside in a sealed room separated by empty void from the
    playable world.  We find the connected component of solids enclosing/nearby ``sky_camera``
    (via 3D AABB adjacency with a small pad) and reject the match only if it accidentally
    swallows > 65% of all solids (safety guard against malformed maps).
    """
    if sky_camera_origin is None or not reconstructed:
        return set(), None

    n = len(reconstructed)
    # Seed BFS with solids close to sky_camera_origin (gradually widening if sky_camera floats in center of room).
    seeds: list[int] = []
    for pad in (128.0, 512.0, 1536.0, 3072.0):
        seeds = [
            idx
            for idx, rec in enumerate(reconstructed)
            if _point_in_aabb(sky_camera_origin, rec.bmin, rec.bmax, pad=pad)
        ]
        if seeds:
            break
    if not seeds:
        return set(), None

    # Build lightweight 3D spatial hash for fast AABB adjacency BFS (O(N) instead of O(N^2))
    cell_size = 512.0
    pad_adj = 96.0
    grid: dict[tuple[int, int, int], list[int]] = {}
    for idx, rec in enumerate(reconstructed):
        x0 = math.floor((rec.bmin[0] - pad_adj) / cell_size)
        x1 = math.floor((rec.bmax[0] + pad_adj) / cell_size)
        y0 = math.floor((rec.bmin[1] - pad_adj) / cell_size)
        y1 = math.floor((rec.bmax[1] + pad_adj) / cell_size)
        z0 = math.floor((rec.bmin[2] - pad_adj) / cell_size)
        z1 = math.floor((rec.bmax[2] + pad_adj) / cell_size)
        # Skip huge world-spanning shells from indexing every cell
        if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 4096:
            continue
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for gz in range(z0, z1 + 1):
                    grid.setdefault((gx, gy, gz), []).append(idx)

    visited: set[int] = set(seeds)
    queue: deque[int] = deque(seeds)
    while queue:
        cur = queue.popleft()
        rec_c = reconstructed[cur]
        x0 = math.floor((rec_c.bmin[0] - pad_adj) / cell_size)
        x1 = math.floor((rec_c.bmax[0] + pad_adj) / cell_size)
        y0 = math.floor((rec_c.bmin[1] - pad_adj) / cell_size)
        y1 = math.floor((rec_c.bmax[1] + pad_adj) / cell_size)
        z0 = math.floor((rec_c.bmin[2] - pad_adj) / cell_size)
        z1 = math.floor((rec_c.bmax[2] + pad_adj) / cell_size)
        if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 4096:
            continue
        candidates: set[int] = set()
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for gz in range(z0, z1 + 1):
                    bucket = grid.get((gx, gy, gz))
                    if bucket:
                        candidates.update(bucket)
        for nb in candidates:
            if nb in visited:
                continue
            if _aabb_overlap(rec_c.bmin, rec_c.bmax, reconstructed[nb].bmin, reconstructed[nb].bmax, pad=pad_adj):
                visited.add(nb)
                queue.append(nb)

    # Safety check: a 3D skybox is a minority sub-room, not the whole map.
    if len(visited) > max(16, int(0.65 * n)):
        return set(), None

    sx0 = min(reconstructed[i].bmin[0] for i in visited)
    sy0 = min(reconstructed[i].bmin[1] for i in visited)
    sz0 = min(reconstructed[i].bmin[2] for i in visited)
    sx1 = max(reconstructed[i].bmax[0] for i in visited)
    sy1 = max(reconstructed[i].bmax[1] for i in visited)
    sz1 = max(reconstructed[i].bmax[2] for i in visited)
    # Include any solids fully contained inside the skybox room's AABB (e.g. floating skybox islands/props).
    sky_min = (min(sx0, sky_camera_origin[0] - 64.0), min(sy0, sky_camera_origin[1] - 64.0), min(sz0, sky_camera_origin[2] - 64.0))
    sky_max = (max(sx1, sky_camera_origin[0] + 64.0), max(sy1, sky_camera_origin[1] + 64.0), max(sz1, sky_camera_origin[2] + 64.0))
    for idx, rec in enumerate(reconstructed):
        if idx not in visited and _aabb_overlap(rec.bmin, rec.bmax, sky_min, sky_max, pad=0.0):
            # Only absorb solids strictly contained inside the skybox AABB (avoid touching main world)
            if (
                rec.bmin[0] >= sky_min[0] - 32.0 and rec.bmax[0] <= sky_max[0] + 32.0
                and rec.bmin[1] >= sky_min[1] - 32.0 and rec.bmax[1] <= sky_max[1] + 32.0
                and rec.bmin[2] >= sky_min[2] - 32.0 and rec.bmax[2] <= sky_max[2] + 32.0
            ):
                visited.add(idx)
    return visited, (sky_min, sky_max)


def _sun_direction_from_light_env(ent: Entity) -> tuple[float, float, float] | None:
    from core.scene.vmf_lights import resolve_source_light_direction

    angles = _parse_vec3(ent.get("angles", "0 0 0"))
    light_dir, _pitch, _yaw = resolve_source_light_direction(angles, ent.get("pitch"))
    # Source light_environment shines in direction of light_dir; sun vector points TOWARD sun.
    return (-light_dir[0], -light_dir[1], -light_dir[2])


def _poly_to_triangles(poly: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if poly.shape[0] < 3:
        return tris
    p0 = poly[0]
    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    for k in range(1, poly.shape[0] - 1):
        p1 = poly[k]
        p2 = poly[k + 1]
        e1x, e1y, e1z = float(p1[0]) - p0x, float(p1[1]) - p0y, float(p1[2]) - p0z
        e2x, e2y, e2z = float(p2[0]) - p0x, float(p2[1]) - p0y, float(p2[2]) - p0z
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        if cx * cx + cy * cy + cz * cz > 1e-6:
            tris.append((p0, p1, p2))
    return tris


def _entity_kv_tuple(ent: Entity) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for k in ent:
        pairs.append((str(k), str(ent[k])))
    return tuple(pairs)


def _entity_connections_tuple(ent: Entity) -> tuple[tuple[str, str], ...]:
    conns: list[tuple[str, str]] = []
    for out in ent.outputs:
        delay_val = round(float(out.delay), 4)
        delay_str = str(int(round(delay_val))) if abs(delay_val - round(delay_val)) < 1e-6 else f"{delay_val:.4f}".rstrip("0").rstrip(".")
        conns.append((str(out.output), f"{out.target},{out.input},{out.params},{delay_str},{int(out.times)}"))
    return tuple(conns)


def _entity_id_int(ent: Entity) -> int | None:
    try:
        return int(ent.id)
    except (TypeError, ValueError):
        return None


def _solid_id_int(solid: Solid) -> int:
    try:
        return int(solid.id)
    except (TypeError, ValueError):
        return -1


def _side_id_int(side: Side) -> int:
    try:
        return int(side.id)
    except (TypeError, ValueError):
        return -1


def load_vmf_scene(
    vmf_path: str | Path,
    *,
    game_dir: str | Path | None = None,
    fgd_path: str | Path | None = None,
    bsp_path: str | Path | None = None,
    extra_asset_dirs: tuple[str | Path, ...] = (),
    cache_path: str | Path | None = None,
    use_disk_cache: bool = True,
    primary_grid_size: int = 257,
    load_sidecar: bool = True,
    sidecar_path: str | Path | None = None,
) -> VmfOverlaySceneBackend:
    """Parse a Source VMF via ``srctools`` and compile a non-destructive ``VmfOverlaySceneBackend``."""

    t_start = time.perf_counter()
    path = Path(vmf_path)
    raw_bytes = path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")

    with c_numeric_locale():
        kv = Keyvalues.parse(text, str(path))
        vmf = VMF.parse(kv)

    mapping = EmpiresEntityMapping.from_fgd(fgd_path)
    bounds_resolver = ModelBoundsResolver(
        vmf_path=path,
        bsp_path=bsp_path,
        extra_asset_dirs=extra_asset_dirs,
        game_dir=game_dir,
        cache_path=cache_path,
        use_disk_cache=use_disk_cache,
    )

    warnings: list[SceneWarning] = []
    sky_camera_origin: tuple[float, float, float] | None = None
    sky_camera_scale: float | None = None
    sky_camera_fog: SkyCameraFogSnapshot | None = None
    sun_direction: tuple[float, float, float] | None = None
    skyname: str | None = str(vmf.spawn.get("skyname", "")).strip() or None
    sun_rgb: tuple[float, float, float] | None = None
    sun_brightness: float | None = None
    ambient_rgb: tuple[float, float, float] | None = None
    ambient_brightness: float | None = None
    fog_rgb: tuple[float, float, float] | None = None
    fog_start: float | None = None
    fog_end: float | None = None

    def _parse_light_rgba(raw: str) -> tuple[tuple[float, float, float], float] | None:
        parts = raw.strip().split()
        if len(parts) < 3:
            return None
        try:
            r = max(0.0, min(1.0, float(parts[0]) / 255.0))
            g = max(0.0, min(1.0, float(parts[1]) / 255.0))
            b = max(0.0, min(1.0, float(parts[2]) / 255.0))
            br = float(parts[3]) if len(parts) >= 4 else 250.0
            if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b) and math.isfinite(br)):
                return None
            return (r, g, b), br
        except ValueError:
            return None

    for ent in vmf.entities:
        cls_l = str(ent.get("classname", "")).strip().lower()
        if cls_l == "sky_camera" and sky_camera_origin is None:
            sky_camera_origin = _parse_vec3(str(ent.get("origin", "0 0 0")))
            try:
                sky_camera_scale = float(ent.get("scale", "16"))
            except ValueError:
                sky_camera_scale = 16.0
            def _opt_sky_f(raw_s: str) -> float | None:
                s = raw_s.strip()
                if not s:
                    return None
                try:
                    val = float(s)
                    return val if math.isfinite(val) else None
                except ValueError:
                    return None
            try:
                cam_hid = int(str(ent.id))
            except (TypeError, ValueError, AttributeError):
                cam_hid = None
            sky_camera_fog = SkyCameraFogSnapshot(
                hammer_id=cam_hid,
                scale=float(sky_camera_scale),
                fogenable=str(ent.get("fogenable", "0")).strip() not in ("", "0"),
                fogcolor=str(ent.get("fogcolor", "")).strip(),
                fogstart=_opt_sky_f(str(ent.get("fogstart", ""))),
                fogend=_opt_sky_f(str(ent.get("fogend", ""))),
                fogmaxdensity=_opt_sky_f(str(ent.get("fogmaxdensity", ""))),
            )
        elif cls_l == "light_environment" and sun_direction is None:
            sun_direction = _sun_direction_from_light_env(ent)
            parsed_sun = _parse_light_rgba(str(ent.get("_light", "")))
            if parsed_sun is not None:
                sun_rgb, sun_brightness = parsed_sun
            parsed_amb = _parse_light_rgba(str(ent.get("_ambient", "")))
            if parsed_amb is not None:
                ambient_rgb, ambient_brightness = parsed_amb
        elif cls_l == "env_fog_controller" and fog_rgb is None:
            parsed_fog = _parse_light_rgba(str(ent.get("fogcolor", "")))
            if parsed_fog is not None:
                fog_rgb = parsed_fog[0]
            try:
                fs = float(ent.get("fogstart", ""))
                fe = float(ent.get("fogend", ""))
                if math.isfinite(fs) and math.isfinite(fe) and fe > fs:
                    fog_start, fog_end = fs, fe
            except ValueError:
                pass

    # 1. Reconstruct all worldspawn and brush-entity solids in one flat deterministic batch
    reconstructed: list[_ReconstructedSolid] = []
    micro_skipped = 0
    degenerate_faces_skipped = 0

    solid_specs: list[tuple[Solid, str, int | None]] = [
        (solid, "worldspawn", None) for solid in vmf.brushes
    ]
    for ent in vmf.entities:
        if not ent.solids:
            continue
        cls_l = str(ent.get("classname", "")).strip().lower()
        eid = _entity_id_int(ent)
        for solid in ent.solids:
            solid_specs.append((solid, cls_l, eid))

    batch_recs = _reconstruct_solids_batch(solid_specs)
    entity_solids_map: dict[int, list[_ReconstructedSolid]] = {}
    for (solid, _cls_l, eid), rec in zip(solid_specs, batch_recs):
        if rec is None:
            degenerate_faces_skipped += len(solid.sides)
            continue
        degenerate_faces_skipped += rec.degenerate_faces
        if rec.is_micro:
            micro_skipped += 1
            continue
        reconstructed.append(rec)
        if eid is not None:
            entity_solids_map.setdefault(eid, []).append(rec)

    # 2. Detect and filter 3D skybox room
    skybox_solid_indices, skybox_aabb = _detect_skybox_solids_and_bounds(reconstructed, sky_camera_origin)
    skybox_solid_ids = {_solid_id_int(reconstructed[i].solid) for i in skybox_solid_indices}

    # 3. Classify playable solids into 3D mesh triangles vs. inspection volumes
    vert_chunks: list[np.ndarray] = []
    norm_chunks: list[np.ndarray] = []
    uv_chunks: list[np.ndarray] = []
    alpha_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    kind_chunks: list[np.ndarray] = []
    sid_chunks: list[np.ndarray] = []
    mat_chunks: list[np.ndarray] = []
    color_chunks: list[np.ndarray] = []
    material_name_to_id: dict[str, int] = {}
    material_names_list: list[str] = []
    vert_offset = 0

    def _mat_id(material: str) -> int:
        norm = material.strip().replace("\\", "/").lstrip("/").lower()
        found = material_name_to_id.get(norm)
        if found is None:
            found = len(material_names_list)
            material_name_to_id[norm] = found
            material_names_list.append(norm)
        return found

    inspection_volumes: list[InspectionVolume] = []
    volume_visgroups: dict[str, set[int]] = {}
    ent_vgs_by_id = {
        eid: {int(v) for v in getattr(ent, "visgroup_ids", ()) if str(v).lstrip("-").isdigit()}
        for ent in vmf.entities
        if (eid := _entity_id_int(ent)) is not None and getattr(ent, "visgroup_ids", ())
    }
    comm_restrictions: list[RestrictionZone2D] = []
    disp_powers: Counter[int] = Counter()
    world_brush_count = 0
    detail_brush_count = 0
    disp_count = 0
    disp_patches: list[VmfDisplacementPatch] = []
    solid_side_groups: list[tuple[int, tuple[int, ...]]] = []

    def _append_mesh_chunk(
        verts: np.ndarray,
        tris: np.ndarray,
        surface_kind: int,
        source_id: int,
        rgb: tuple[float, float, float],
        *,
        normals: np.ndarray,
        uvs: np.ndarray,
        alphas: np.ndarray,
        material: str,
    ) -> None:
        nonlocal vert_offset
        n_tris = int(tris.shape[0])
        if n_tris == 0 or verts.shape[0] == 0:
            return
        vert_chunks.append(verts.astype(np.float32, copy=False))
        norm_chunks.append(normals.astype(np.float32, copy=False))
        uv_chunks.append(uvs.astype(np.float32, copy=False))
        alpha_chunks.append(alphas.astype(np.float32, copy=False))
        idx_chunks.append((tris + vert_offset).astype(np.int32, copy=False))
        kind_chunks.append(np.full((n_tris,), surface_kind, dtype=np.uint8))
        sid_chunks.append(np.full((n_tris,), source_id, dtype=np.int32))
        mat_chunks.append(np.full((n_tris,), _mat_id(material), dtype=np.int32))
        color_chunks.append(np.tile(np.asarray(rgb, dtype=np.float32), (n_tris, 1)))
        vert_offset += int(verts.shape[0])

    for idx_rec, rec in enumerate(reconstructed):
        if idx_rec in skybox_solid_indices:
            continue

        owner = rec.owner_classname
        solid_id = _solid_id_int(rec.solid)

        # Handle dedicated brush entity volumes (restrict / trigger / areaportal / occluder / cap_point)
        if owner in _SKIP_SOLID_ENTITY_CLASSES:
            cat: InspectionCategory | None = None
            if owner == "emp_comm_restrict":
                cat = "comm_restrict"
                comm_restrictions.append(
                    RestrictionZone2D(
                        zone_id=f"comm_restrict:{rec.owner_entity_id or solid_id}:{solid_id}",
                        kind="comm_restrict",
                        min_x=rec.bmin[0],
                        max_x=rec.bmax[0],
                        min_y=rec.bmin[1],
                        max_y=rec.bmax[1],
                        min_z=rec.bmin[2],
                        max_z=rec.bmax[2],
                    )
                )
            elif owner == "emp_eng_restrict":
                cat = "eng_restrict"
            elif owner.startswith("trigger_"):
                cat = "trigger"
            elif owner in ("func_areaportal", "func_areaportalwindow"):
                cat = "areaportal"
            elif owner == "func_occluder":
                cat = "occluder"
            if cat is not None:
                vid = f"{cat}:{solid_id}"
                inspection_volumes.append(
                    InspectionVolume(
                        volume_id=vid, category=cat, classname=owner, bounds_min=rec.bmin, bounds_max=rec.bmax,
                        label=owner, hammer_id=rec.owner_entity_id or solid_id,
                    )
                )
                eff_vgs = {int(v) for v in getattr(rec.solid, "visgroup_ids", ())} | ent_vgs_by_id.get(rec.owner_entity_id or -1, set())
                if eff_vgs:
                    volume_visgroups[vid] = eff_vgs
            continue

        # Classify worldspawn / func_detail / solid brush entities
        if rec.has_disp:
            disp_sids: list[int] = []
            for side, poly_ccw in rec.face_polys:
                if not side.is_disp:
                    continue
                res_disp = _displacement_triangles(side, poly_ccw)
                if res_disp is None:
                    degenerate_faces_skipped += 1
                    continue
                d_verts, d_tris, d_norms, d_uvs, d_alphas = res_disp
                disp_count += 1
                disp_powers[int(side.disp_power)] += 1
                side_id_val = _side_id_int(side)
                disp_sids.append(side_id_val)
                patch_vstart = vert_offset
                sn_in = side.normal()
                n_out_vec = np.array([-float(sn_in.x), -float(sn_in.y), -float(sn_in.z)], dtype=np.float64)
                nl = float(np.linalg.norm(n_out_vec))
                if nl > 1e-6:
                    n_out_vec /= nl
                else:
                    n_out_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                _append_mesh_chunk(
                    d_verts, d_tris, TriangleMeshData.KIND_DISPLACEMENT, side_id_val,
                    _material_display_rgb(side.mat, TriangleMeshData.KIND_DISPLACEMENT),
                    normals=d_norms, uvs=d_uvs, alphas=d_alphas, material=side.mat,
                )
                disp_patches.append(
                    VmfDisplacementPatch(
                        side_id=side_id_val, size=int(side.disp_size), power=int(side.disp_power),
                        vertex_start=patch_vstart,
                        base_normal=(float(n_out_vec[0]), float(n_out_vec[1]), float(n_out_vec[2])),
                        material_name=side.mat.strip().replace("\\", "/").lower(),
                        lightmapscale=max(4, int(getattr(side, "lightmap", 16) or 16)),
                        uaxis_vec=(float(side.uaxis.x), float(side.uaxis.y), float(side.uaxis.z)),
                        vaxis_vec=(float(side.vaxis.x), float(side.vaxis.y), float(side.vaxis.z)),
                    )
                )
            if disp_sids:
                solid_side_groups.append((int(solid_id), tuple(disp_sids)))
            continue

        # Check if the whole solid is a clip / trigger / hint / areaportal / occluder / skybox brush
        face_cats = [_classify_tool_category(side.mat) for side, _ in rec.face_polys]
        non_none_cats = [c for c in face_cats if c is not None]
        all_tool_or_nodraw = all(_is_non_floor_tool_material(side.mat) for side, _ in rec.face_polys)
        if all_tool_or_nodraw:
            if non_none_cats:
                dominant = Counter(non_none_cats).most_common(1)[0][0]
                vid = f"{dominant}:{solid_id}"
                inspection_volumes.append(
                    InspectionVolume(
                        volume_id=vid, category=dominant, classname=owner, bounds_min=rec.bmin, bounds_max=rec.bmax,
                        label=f"{dominant} (solid {solid_id})", hammer_id=rec.owner_entity_id or solid_id,
                    )
                )
                eff_vgs = {int(v) for v in getattr(rec.solid, "visgroup_ids", ())} | ent_vgs_by_id.get(rec.owner_entity_id or -1, set())
                if eff_vgs:
                    volume_visgroups[vid] = eff_vgs
            continue

        if owner == "worldspawn":
            world_brush_count += 1
            brush_kind = TriangleMeshData.KIND_WORLD_BRUSH
        else:
            detail_brush_count += 1
            brush_kind = TriangleMeshData.KIND_DETAIL_BRUSH

        has_water_face = False
        emitted_sids: list[int] = []
        for side, poly_ccw in rec.face_polys:
            mat = side.mat
            if _is_non_floor_tool_material(mat):
                continue
            is_water = _is_water_material(mat)
            if is_water:
                has_water_face = True
            tris = _poly_to_triangles(poly_ccw)
            if not tris:
                degenerate_faces_skipped += 1
                continue
            flat_verts = np.asarray([p for tri in tris for p in tri], dtype=np.float32)
            tri_idx = np.arange(flat_verts.shape[0], dtype=np.int32).reshape(-1, 3)
            skind = TriangleMeshData.KIND_WATER if is_water else brush_kind
            sn_in = side.normal()
            n_out_vec = np.array([-float(sn_in.x), -float(sn_in.y), -float(sn_in.z)], dtype=np.float32)
            nl = float(np.linalg.norm(n_out_vec))
            if nl > 1e-6:
                n_out_vec /= nl
            else:
                n_out_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            f_norms = np.tile(n_out_vec, (flat_verts.shape[0], 1))
            f_uvs = _project_source_uvs(side, flat_verts.astype(np.float64))
            f_alphas = np.zeros((flat_verts.shape[0],), dtype=np.float32)
            side_id_val = _side_id_int(side)
            emitted_sids.append(side_id_val)
            _append_mesh_chunk(
                flat_verts,
                tri_idx,
                skind,
                side_id_val,
                _material_display_rgb(mat, skind),
                normals=f_norms,
                uvs=f_uvs,
                alphas=f_alphas,
                material=mat,
            )
        if emitted_sids:
            solid_side_groups.append((int(solid_id), tuple(emitted_sids)))
        if has_water_face:
            vid = f"water:{solid_id}"
            inspection_volumes.append(
                InspectionVolume(
                    volume_id=vid, category="water", classname=owner, bounds_min=rec.bmin, bounds_max=rec.bmax,
                    label=f"water (solid {solid_id})", hammer_id=rec.owner_entity_id or solid_id,
                )
            )
            eff_vgs = {int(v) for v in getattr(rec.solid, "visgroup_ids", ())} | ent_vgs_by_id.get(rec.owner_entity_id or -1, set())
            if eff_vgs:
                volume_visgroups[vid] = eff_vgs

    if vert_chunks:
        mesh = TriangleMeshData(
            vertices=np.vstack(vert_chunks),
            indices=np.vstack(idx_chunks),
            surface_kinds=np.concatenate(kind_chunks),
            source_ids=np.concatenate(sid_chunks),
            face_colors=np.vstack(color_chunks),
            vertex_normals=np.vstack(norm_chunks),
            vertex_uvs=np.vstack(uv_chunks),
            vertex_alphas=np.concatenate(alpha_chunks),
            material_ids=np.concatenate(mat_chunks),
            material_names=tuple(material_names_list),
        )
    else:
        mesh = TriangleMeshData(
            vertices=np.zeros((0, 3), dtype=np.float32),
            indices=np.zeros((0, 3), dtype=np.int32),
            surface_kinds=np.zeros((0,), dtype=np.uint8),
            source_ids=np.zeros((0,), dtype=np.int32),
            face_colors=np.zeros((0, 3), dtype=np.float32),
            vertex_normals=np.zeros((0, 3), dtype=np.float32),
            vertex_uvs=np.zeros((0, 2), dtype=np.float32),
            vertex_alphas=np.zeros((0,), dtype=np.float32),
            material_ids=np.zeros((0,), dtype=np.int32),
            material_names=(),
        )

    # 4. Build split 3D CompositeBVH (static world + dynamic displacements) and derive playable bounds + primary 2D HeightField
    t_bvh = time.perf_counter()
    bvh = CompositeBVH.from_mesh(mesh)
    bvh_build_ms = (time.perf_counter() - t_bvh) * 1000.0

    # 5. Extract playable entities, props, Empires anchors, and func_instance warnings
    scene_objects: list[SceneObject] = []
    base_anchors: list[SceneAnchor] = []
    resource_anchors: list[SceneAnchor] = []
    cap_anchors: list[SceneAnchor] = []
    skybox_entities_filtered = 0
    prop_count = 0
    func_instance_count = 0
    missing_models: Counter[str] = Counter()

    for ent in vmf.entities:
        raw_cls = str(ent.get("classname", "")).strip()
        cls_l = raw_cls.lower()
        eid = _entity_id_int(ent)

        # Skip pure brush entities whose solids were all in skybox
        ent_recs = entity_solids_map.get(eid, []) if eid is not None else []
        if ent_recs and all(_solid_id_int(r.solid) in skybox_solid_ids for r in ent_recs):
            skybox_entities_filtered += 1
            continue

        # Determine entity origin (point origin or solid centroid for brush entities like emp_cap_point)
        if ent_recs:
            ex0 = min(r.bmin[0] for r in ent_recs)
            ey0 = min(r.bmin[1] for r in ent_recs)
            ez0 = min(r.bmin[2] for r in ent_recs)
            ex1 = max(r.bmax[0] for r in ent_recs)
            ey1 = max(r.bmax[1] for r in ent_recs)
            ez1 = max(r.bmax[2] for r in ent_recs)
            origin = (0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1), 0.5 * (ez0 + ez1))
            solid_bmin = (ex0 - origin[0], ey0 - origin[1], ez0 - origin[2])
            solid_bmax = (ex1 - origin[0], ey1 - origin[1], ez1 - origin[2])
        else:
            origin = _parse_vec3(str(ent.get("origin", "0 0 0")))
            solid_bmin = None
            solid_bmax = None

        # Filter point entities inside the 3D skybox room
        if cls_l == "sky_camera":
            skybox_entities_filtered += 1
            continue
        if skybox_aabb is not None and _point_in_aabb(origin, skybox_aabb[0], skybox_aabb[1], pad=64.0):
            skybox_entities_filtered += 1
            continue

        spec = mapping.classify(raw_cls, has_solids=bool(ent.solids))
        angles = _parse_vec3(str(ent.get("angles", "0 0 0")))

        if spec.role == "instance":
            func_instance_count += 1
            inst_file = str(ent.get("file", "")).strip()
            inst_label = f"func_instance: {inst_file or '(no file)'}"
            vid = f"func_instance:{eid or func_instance_count}"
            inspection_volumes.append(
                InspectionVolume(
                    volume_id=vid, category="func_instance", classname=raw_cls,
                    bounds_min=(origin[0] - 64.0, origin[1] - 64.0, origin[2] - 64.0),
                    bounds_max=(origin[0] + 64.0, origin[1] + 64.0, origin[2] + 64.0),
                    label=inst_label, hammer_id=eid,
                )
            )
            if eid is not None and eid in ent_vgs_by_id:
                volume_visgroups[vid] = set(ent_vgs_by_id[eid])
            warnings.append(
                SceneWarning(
                    code="FUNC_INSTANCE_DETECTED",
                    message=f"func_instance detected ({inst_file or 'no file specified'}) — external instance geometry is marked as a notice.",
                    severity="warning",
                    source_id=eid,
                    detail=inst_file,
                )
            )
            scene_objects.append(
                SceneObject(
                    object_id=f"vmf:{eid}" if eid is not None else f"vmf:inst:{func_instance_count}",
                    kind="instance",
                    classname=raw_cls,
                    origin=origin,
                    angles=angles,
                    bounds_min=(-64.0, -64.0, -64.0),
                    bounds_max=(64.0, 64.0, 64.0),
                    bounds_is_fallback=True,
                    kv=_entity_kv_tuple(ent),
                    connections=_entity_connections_tuple(ent),
                    hammer_id=eid,
                    label=inst_label,
                )
            )
            continue

        # Skip pure brush structure entities from ObjectStore in Wave 1 (still in mesh/inspection layers)
        if cls_l in ("func_detail", "func_brush", "func_wall", "func_wall_toggle", "func_breakable", "func_door", "func_rotating", "func_physbox") or (
            ent.solids and spec.role not in ("cap_point",)
        ):
            continue

        model_path = str(ent.get("model", "")).strip()
        if not model_path and spec.default_model and not spec.default_model.lower().startswith("models/editor/"):
            model_path = spec.default_model
        bmin: tuple[float, float, float] | None = solid_bmin
        bmax: tuple[float, float, float] | None = solid_bmax
        is_fallback = False

        if model_path and not model_path.startswith("*"):
            mb = bounds_resolver.resolve(model_path)
            bmin = mb.bounds_min
            bmax = mb.bounds_max
            is_fallback = mb.is_fallback
            if is_fallback:
                missing_models[mb.model_path] += 1

        if spec.role == "prop":
            prop_count += 1

        obj_id = f"vmf:{eid}" if eid is not None else f"vmf:ent:{len(scene_objects)}"
        targetname = str(ent.get("targetname", "")).strip()
        label = targetname or (Path(model_path).stem if model_path and not model_path.startswith("*") else raw_cls)
        scene_objects.append(
            SceneObject(
                object_id=obj_id,
                kind=spec.role,
                classname=raw_cls,
                origin=origin,
                angles=angles,
                bounds_min=bmin,
                bounds_max=bmax,
                bounds_is_fallback=is_fallback,
                origin_layer="base",
                faction=spec.faction,
                model=model_path or None,
                kv=_entity_kv_tuple(ent),
                connections=_entity_connections_tuple(ent),
                hammer_id=eid,
                label=label,
            )
        )

        # Populate gameplay analysis anchors
        if spec.role == "commander":
            base_anchors.append(
                SceneAnchor(
                    anchor_id=f"commander-{spec.faction or obj_id}",
                    kind="base",
                    x=origin[0],
                    y=origin[1],
                    z=origin[2],
                    faction=spec.faction,
                )
            )
        elif spec.role == "resource":
            resource_anchors.append(
                SceneAnchor(
                    anchor_id=targetname or f"resource-{eid or len(resource_anchors) + 1}",
                    kind="resource",
                    x=origin[0],
                    y=origin[1],
                    z=origin[2],
                )
            )
        elif cls_l == "emp_cap_point":
            cap_name = str(ent.get("locationName", "")).strip() or targetname or f"cap-{eid or len(cap_anchors) + 1}"
            cap_anchors.append(
                SceneAnchor(
                    anchor_id=cap_name,
                    kind="cap_point",
                    x=origin[0],
                    y=origin[1],
                    z=origin[2],
                )
            )

    bounds_resolver.close()

    # Fallback base anchors from team spawns if map has no commander entities (e.g. infantry-only maps)
    if not base_anchors:
        for faction_tag in ("BE", "NF"):
            spawns = [o for o in scene_objects if o.kind == "spawn" and o.faction == faction_tag]
            if spawns:
                mx = sum(o.origin[0] for o in spawns) / len(spawns)
                my = sum(o.origin[1] for o in spawns) / len(spawns)
                mz = sum(o.origin[2] for o in spawns) / len(spawns)
                base_anchors.append(
                    SceneAnchor(f"spawns-{faction_tag}", "base", mx, my, mz, faction=faction_tag)
                )

    # Determine playable SceneBounds (strictly excluding 3D skybox)
    if bvh.triangle_count > 0:
        bounds = bvh.bounds
    elif scene_objects:
        xs = [o.origin[0] for o in scene_objects]
        ys = [o.origin[1] for o in scene_objects]
        zs = [o.origin[2] for o in scene_objects]
        bounds = SceneBounds(min(xs) - 256.0, max(xs) + 256.0, min(ys) - 256.0, max(ys) + 256.0, min(zs), max(zs))
    else:
        bounds = SceneBounds(-1024.0, 1024.0, -1024.0, 1024.0, 0.0, 0.0)

    t_hf = time.perf_counter()
    # Keep aspect ratio roughly proportional while capping grid resolution
    aspect = bounds.width_hu / max(1.0, bounds.height_hu)
    if aspect >= 1.0:
        gw = primary_grid_size
        gh = max(17, int(round(primary_grid_size / aspect)))
    else:
        gh = primary_grid_size
        gw = max(17, int(round(primary_grid_size * aspect)))
    primary_hf = bvh.derive_primary_heightfield(bounds, grid_width=gw, grid_height=gh)
    heightfield_ms = (time.perf_counter() - t_hf) * 1000.0

    # Structured non-fatal warnings
    if micro_skipped > 0:
        warnings.append(
            SceneWarning(
                code="MICRO_BRUSHES_SKIPPED",
                message=f"Skipped {micro_skipped} micro-brushes (< 1 HU; typical for BSPSource decompiles).",
                severity="info",
            )
        )
    if degenerate_faces_skipped > 0:
        warnings.append(
            SceneWarning(
                code="DEGENERATE_FACES_SKIPPED",
                message=f"Safely skipped {degenerate_faces_skipped} degenerate/collinear faces.",
                severity="info",
            )
        )
    if disp_powers.get(4, 0) > 0:
        warnings.append(
            SceneWarning(
                code="POWER_4_DISPLACEMENTS_PRESENT",
                message=f"Loaded {disp_powers[4]} power-4 displacement(s) from source VMF (note: verify Empires server compatibility).",
                severity="warning",
            )
        )
    if missing_models:
        sample = ", ".join(sorted(missing_models.keys())[:5])
        more = f" (+{len(missing_models) - 5} more)" if len(missing_models) > 5 else ""
        warnings.append(
            SceneWarning(
                code="MISSING_MDL_ASSETS",
                message=f"{len(missing_models)} model path(s) ({sum(missing_models.values())} instances) not found in map folder/BSP/VPK — marked with fallback box: {sample}{more}.",
                severity="warning",
            )
        )
    if sky_camera_origin is not None and skybox_solid_indices:
        warnings.append(
            SceneWarning(
                code="SKYBOX_3D_FILTERED",
                message=f"Detected and filtered 3D skybox around sky_camera ({len(skybox_solid_indices)} solids, {skybox_entities_filtered} entities).",
                severity="info",
            )
        )

    load_time_ms = (time.perf_counter() - t_start) * 1000.0
    stats = VmfLoadStats(
        world_brushes=world_brush_count,
        detail_brushes=detail_brush_count,
        displacements=disp_count,
        displacement_powers=tuple(sorted(disp_powers.items())),
        entities=len(vmf.entities),
        props=prop_count,
        skybox_solids_filtered=len(skybox_solid_indices),
        skybox_entities_filtered=skybox_entities_filtered,
        degenerate_faces_skipped=degenerate_faces_skipped,
        micro_brushes_skipped=micro_skipped,
        func_instances=func_instance_count,
        inspection_volumes=len(inspection_volumes),
        triangles=bvh.triangle_count,
        load_time_ms=load_time_ms,
        bvh_build_ms=bvh_build_ms,
        heightfield_ms=heightfield_ms,
    )

    anchors = SceneAnchors(
        bases=tuple(base_anchors),
        resources=tuple(resource_anchors),
        cap_points=tuple(cap_anchors),
        comm_restrictions=tuple(comm_restrictions),
    )

    visgroups_index = extract_vmf_visgroup_index(
        vmf,
        excluded_solid_ids=frozenset(skybox_solid_ids),
        volume_visgroups=volume_visgroups,
    )
    base_solids = build_base_vmf_solid_snapshots(
        reconstructed,
        vmf.entities,
        skybox_solid_indices=skybox_solid_indices,
    )
    base_data = VmfBaseSceneData(
        scene_name=path.stem, source_vmf_path=str(path.resolve()), source_vmf_sha256=sha256_hex,
        bounds=bounds, mesh=mesh, primary_heightfield=primary_hf, objects=tuple(scene_objects),
        anchors=anchors, inspection_volumes=tuple(inspection_volumes), warnings=tuple(warnings), stats=stats,
        has_sky_camera=sky_camera_origin is not None, sky_camera_origin=sky_camera_origin,
        sky_camera_scale=sky_camera_scale, sky_camera_fog=sky_camera_fog, sun_direction=sun_direction, skyname=skyname,
        sun_rgb=sun_rgb, sun_brightness=sun_brightness, ambient_rgb=ambient_rgb,
        ambient_brightness=ambient_brightness, fog_rgb=fog_rgb, fog_start=fog_start, fog_end=fog_end,
        bsp_path=str(bounds_resolver._bsp_path) if bounds_resolver._bsp_path is not None else None,
        displacement_patches=tuple(disp_patches), bvh=bvh, visgroups=visgroups_index,
        solid_side_groups=tuple(solid_side_groups), base_solids=base_solids,
    )
    from core.scene.overlay import default_sidecar_path, load_overlay_sidecar
    from .zone_catalog import resolve_empires_zone_models

    initial_overlay = None
    sc_path = Path(sidecar_path) if sidecar_path is not None else (default_sidecar_path(path) if load_sidecar else None)
    if sc_path is not None and sc_path.is_file():
        try:
            initial_overlay = load_overlay_sidecar(sc_path)
        except (OSError, ValueError) as exc:
            warnings.append(
                SceneWarning(
                    code="SIDECAR_LOAD_FAILED",
                    message=f"Could not load sidecar {sc_path.name} (empty overlay active): {exc}",
                    severity="warning",
                )
            )
            base_data = replace(base_data, warnings=tuple(warnings))

    return VmfOverlaySceneBackend(
        base_data,
        initial_overlay=initial_overlay,
        zone_model_resolver=resolve_empires_zone_models,
    )


__all__ = ["load_vmf_scene"]
