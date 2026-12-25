"""Pure-core watertight 3D voxel-barrier & vectorized wavefront BFS engine (Etappe 4b).

Shared by :mod:`core.vis_and_portal_guardian` (pre-compile ``func_areaportal`` seal check)
and :mod:`core.live_leak_radar` (instant void-leak detector without invoking ``vbsp.exe``).

Design invariants:
- **100% VBSP sealing truth**: only non-displacement ``worldspawn`` solids (excluding
  non-sealing tool textures like ``toolshint``, ``toolsskip``, ``toolstrigger``,
  ``toolsclip``, ``toolsplayerclip``, ``toolsinvisible``) seal against void. Displacements,
  ``func_detail``, other brush entities, ``.mprefab``s, and ``prop_static``s are 100% air.
- **Zero false diagonal leaks on thin 16-HU walls**: uses strictly 6-connected orthogonal
  transitions with exact center-to-center segment blocking (``block_x``, ``block_y``,
  ``block_z``) plus a deterministic sub-HU origin offset so voxel centers and orthogonal
  segments never graze integer-grid brush seams.
- **Pure Python + NumPy**: deterministic and bit-identical under ``MAPIRE_BACKEND=native``
  and ``MAPIRE_BACKEND=python``. Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or
  ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from .brush_entities import BrushEntityRecord, brush_entities_map
from .convex_brush import ConvexBrush
from .convex_brush_uv import material_basename
from .scene.vmf_world_brush_thaw import (
    AREAPORTAL_CLASSNAMES,
    BaseVmfSolidSnapshot,
    SKYBOX_TOOL_BASENAMES,
)

# Tool materials that NEVER seal against the void in Source Engine VBSP.
NON_SEALING_TOOL_BASENAMES: frozenset[str] = frozenset(
    (
        "toolshint",
        "toolsskip",
        "toolstrigger",
        "toolsclip",
        "toolsplayerclip",
        "toolsnpcclip",
        "toolsblockbullets",
        "toolsblocklight",
        "toolsblocklos",
        "toolsoccluder",
        "toolsinvisible",
        "toolsinvisibleladder",
        "toolsfog",
        "toolsareaportal",
    )
)

# Deterministic sub-HU offset so voxel centers & segments never graze integer Hammer seams.
_GRID_JITTER_HU: tuple[float, float, float] = (0.37, 0.41, 0.43)


@dataclass(frozen=True)
class SealingSolid:
    """Convex half-space solid participating in VBSP sealing or areaportal closure."""

    solid_key: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    normals: np.ndarray  # (F, 3) float64 unit outward normals
    dists: np.ndarray  # (F,) float64 plane distances dot(n, x) <= d
    is_axis_aligned_box: bool = False
    is_areaportal: bool = False


def make_aabb_sealing_solid(
    solid_key: str,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    is_areaportal: bool = False,
) -> SealingSolid:
    """Build an axis-aligned box :class:`SealingSolid`."""
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    dists = np.array([x1, -x0, y1, -y0, z1, -z0], dtype=np.float64)
    return SealingSolid(
        solid_key=solid_key,
        bounds_min=(x0, y0, z0),
        bounds_max=(x1, y1, z1),
        normals=normals,
        dists=dists,
        is_axis_aligned_box=True,
        is_areaportal=bool(is_areaportal),
    )


def _faces_to_sealing_solid(
    solid_key: str,
    faces: Sequence[Any],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    is_areaportal: bool = False,
) -> SealingSolid | None:
    if len(faces) < 4:
        return None
    normals = np.empty((len(faces), 3), dtype=np.float64)
    dists = np.empty((len(faces),), dtype=np.float64)
    all_axial = True
    for i, f in enumerate(faces):
        nx, ny, nz = float(f.normal[0]), float(f.normal[1]), float(f.normal[2])
        normals[i, 0] = nx
        normals[i, 1] = ny
        normals[i, 2] = nz
        dists[i] = float(f.dist)
        if max(abs(nx), abs(ny), abs(nz)) < 0.9995:
            all_axial = False
    is_box = bool(all_axial and len(faces) == 6)
    return SealingSolid(
        solid_key=solid_key,
        bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        normals=normals,
        dists=dists,
        is_axis_aligned_box=is_box,
        is_areaportal=bool(is_areaportal),
    )


def is_solid_vbsp_sealing_materials(materials: Sequence[str]) -> bool:
    """Return True if a worldspawn solid's face materials actually seal in VBSP."""
    if not materials:
        return False
    # Pure hint/skip/trigger/clip/invisible/areaportal brushes never seal worldspawn void.
    for m in materials:
        if m == "tools/toolsnodraw" or m == "tools/toolsskybox":
            return True
        if "tools" not in m and m.islower():
            return True
        if material_basename(m) not in NON_SEALING_TOOL_BASENAMES:
            return True
    return False


def _faces_contain_areaportal(faces: Sequence[Any]) -> bool:
    for face in faces:
        mat = face.material
        if mat == "tools/toolsareaportal":
            return True
        if "areaportal" in mat:
            if material_basename(mat) == "toolsareaportal":
                return True
        elif not mat.islower() and "areaportal" in mat.lower():
            if material_basename(mat) == "toolsareaportal":
                return True
    return False


def is_areaportal_brush(
    brush: ConvexBrush,
    ent_map: dict[str, BrushEntityRecord],
) -> bool:
    """Return True if *brush* is a ``func_areaportal`` / ``func_areaportalwindow``."""
    rec = ent_map.get(brush.brush_entity_id) if brush.brush_entity_id else None
    if rec is not None and rec.classname in AREAPORTAL_CLASSNAMES:
        return True
    return _faces_contain_areaportal(brush.faces)


def is_areaportal_base_solid(snap: BaseVmfSolidSnapshot) -> bool:
    """Return True if base VMF solid *snap* is a ``func_areaportal`` / ``func_areaportalwindow``."""
    if snap.owner_classname in AREAPORTAL_CLASSNAMES:
        return True
    if snap.has_displacement:
        return False
    return _faces_contain_areaportal(snap.faces)


def collect_vbsp_sealing_solids(
    *,
    convex_brushes: Sequence[ConvexBrush] = (),
    brush_entities: Sequence[BrushEntityRecord] = (),
    base_solids: Sequence[BaseVmfSolidSnapshot] = (),
    replaced_world_solid_ids: Sequence[int] | frozenset[int] = (),
    include_areaportals: bool = False,
    exclude_solid_keys: frozenset[str] = frozenset(),
    extra_solids: Sequence[SealingSolid] = (),
) -> list[SealingSolid]:
    """Collect strictly VBSP-sealing solids (worldspawn only; never func_detail/displacements/props)."""
    replaced = frozenset(int(s) for s in replaced_world_solid_ids)
    ent_map = brush_entities_map(brush_entities)
    out: list[SealingSolid] = []

    for snap in base_solids:
        if snap.solid_id in replaced or snap.has_displacement:
            continue
        key = f"base:{snap.solid_id}"
        if key in exclude_solid_keys:
            continue
        is_ap = is_areaportal_base_solid(snap)
        if is_ap:
            if not include_areaportals:
                continue
        else:
            if snap.owner_classname != "worldspawn":
                continue
            if not is_solid_vbsp_sealing_materials([f.material for f in snap.faces]):
                continue
        ss = _faces_to_sealing_solid(key, snap.faces, snap.bounds_min, snap.bounds_max, is_areaportal=is_ap)
        if ss is not None:
            out.append(ss)

    for br in convex_brushes:
        key = f"brush:{br.brush_id}"
        if key in exclude_solid_keys:
            continue
        is_ap = is_areaportal_brush(br, ent_map)
        if is_ap:
            if not include_areaportals:
                continue
        else:
            if br.brush_entity_id or br.target_class != "worldspawn":
                continue
            if not is_solid_vbsp_sealing_materials([f.material for f in br.faces]):
                continue
        ss = _faces_to_sealing_solid(key, br.faces, br.bounds_min, br.bounds_max, is_areaportal=is_ap)
        if ss is not None:
            out.append(ss)

    for extra in extra_solids:
        if extra.solid_key not in exclude_solid_keys:
            out.append(extra)
    return out


class VoxelSealGrid:
    """Watertight 6-connected 3D voxel & orthogonal-barrier grid for instant flood-fill."""

    def __init__(
        self,
        bounds_min: tuple[float, float, float],
        bounds_max: tuple[float, float, float],
        cell_hu: float,
        *,
        pad_cells: int = 2,
    ) -> None:
        h = max(4.0, float(cell_hu))
        pad = max(1, int(pad_cells))
        self.cell_hu: float = h
        self.origin: tuple[float, float, float] = (
            math.floor(float(bounds_min[0]) / h) * h - pad * h + _GRID_JITTER_HU[0],
            math.floor(float(bounds_min[1]) / h) * h - pad * h + _GRID_JITTER_HU[1],
            math.floor(float(bounds_min[2]) / h) * h - pad * h + _GRID_JITTER_HU[2],
        )
        nx = int(math.ceil((float(bounds_max[0]) - self.origin[0]) / h)) + pad + 1
        ny = int(math.ceil((float(bounds_max[1]) - self.origin[1]) / h)) + pad + 1
        nz = int(math.ceil((float(bounds_max[2]) - self.origin[2]) / h)) + pad + 1
        self.nx: int = max(4, nx)
        self.ny: int = max(4, ny)
        self.nz: int = max(4, nz)
        self.cx: np.ndarray = self.origin[0] + (np.arange(self.nx, dtype=np.float64) + 0.5) * h
        self.cy: np.ndarray = self.origin[1] + (np.arange(self.ny, dtype=np.float64) + 0.5) * h
        self.cz: np.ndarray = self.origin[2] + (np.arange(self.nz, dtype=np.float64) + 0.5) * h
        self.solid: np.ndarray = np.zeros((self.nx, self.ny, self.nz), dtype=np.bool_)
        # Orthogonal center-to-center segment barriers:
        # block_x[i, j, k] blocks transition (i, j, k) <-> (i+1, j, k)
        self.block_x: np.ndarray = np.zeros((self.nx - 1, self.ny, self.nz), dtype=np.bool_)
        self.block_y: np.ndarray = np.zeros((self.nx, self.ny - 1, self.nz), dtype=np.bool_)
        self.block_z: np.ndarray = np.zeros((self.nx, self.ny, self.nz - 1), dtype=np.bool_)

    def world_to_cell(self, pt: tuple[float, float, float]) -> tuple[int, int, int] | None:
        ix = int(math.floor((float(pt[0]) - self.origin[0]) / self.cell_hu))
        iy = int(math.floor((float(pt[1]) - self.origin[1]) / self.cell_hu))
        iz = int(math.floor((float(pt[2]) - self.origin[2]) / self.cell_hu))
        if 0 <= ix < self.nx and 0 <= iy < self.ny and 0 <= iz < self.nz:
            return (ix, iy, iz)
        return None

    def cell_center(self, ix: int, iy: int, iz: int) -> tuple[float, float, float]:
        return (float(self.cx[ix]), float(self.cy[iy]), float(self.cz[iz]))

    def rasterize_solid(self, solid: SealingSolid) -> None:
        """Rasterize *solid* conservatively into ``solid`` cells and orthogonal segment barriers."""
        x0, y0, z0 = solid.bounds_min
        x1, y1, z1 = solid.bounds_max
        if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4 or z1 <= z0 + 1e-4:
            return
        if solid.is_axis_aligned_box:
            self._rasterize_aabb(x0, y0, z0, x1, y1, z1)
            return
        self._rasterize_convex(solid)

    def _rasterize_aabb(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
    ) -> None:
        eps = 1e-5
        # Solid cell centers strictly inside AABB
        ix0 = int(np.searchsorted(self.cx, x0 + eps, side="left"))
        ix1 = int(np.searchsorted(self.cx, x1 - eps, side="right"))
        iy0 = int(np.searchsorted(self.cy, y0 + eps, side="left"))
        iy1 = int(np.searchsorted(self.cy, y1 - eps, side="right"))
        iz0 = int(np.searchsorted(self.cz, z0 + eps, side="left"))
        iz1 = int(np.searchsorted(self.cz, z1 - eps, side="right"))
        if ix0 < ix1 and iy0 < iy1 and iz0 < iz1:
            self.solid[ix0:ix1, iy0:iy1, iz0:iz1] = True

        # X segments [cx[i], cx[i+1]] intersecting [x0, x1] at (cy[j], cz[k]) in [y0,y1]x[z0,z1]
        if iy0 < iy1 and iz0 < iz1:
            # Need cx[i+1] > x0 + eps and cx[i] < x1 - eps
            bx0 = max(0, int(np.searchsorted(self.cx, x0 + eps, side="right")) - 1)
            bx1 = min(self.nx - 1, int(np.searchsorted(self.cx, x1 - eps, side="left")))
            if bx0 < bx1:
                self.block_x[bx0:bx1, iy0:iy1, iz0:iz1] = True

        # Y segments [cy[j], cy[j+1]] intersecting [y0, y1]
        if ix0 < ix1 and iz0 < iz1:
            by0 = max(0, int(np.searchsorted(self.cy, y0 + eps, side="right")) - 1)
            by1 = min(self.ny - 1, int(np.searchsorted(self.cy, y1 - eps, side="left")))
            if by0 < by1:
                self.block_y[ix0:ix1, by0:by1, iz0:iz1] = True

        # Z segments [cz[k], cz[k+1]] intersecting [z0, z1]
        if ix0 < ix1 and iy0 < iy1:
            bz0 = max(0, int(np.searchsorted(self.cz, z0 + eps, side="right")) - 1)
            bz1 = min(self.nz - 1, int(np.searchsorted(self.cz, z1 - eps, side="left")))
            if bz0 < bz1:
                self.block_z[ix0:ix1, iy0:iy1, bz0:bz1] = True

    def _rasterize_convex(self, solid: SealingSolid) -> None:
        x0, y0, z0 = solid.bounds_min
        x1, y1, z1 = solid.bounds_max
        h = self.cell_hu
        # Expand slice by 1 cell on each side so segments entering/exiting the convex solid are caught.
        ix0 = max(0, int(np.searchsorted(self.cx, x0 - h, side="left")))
        ix1 = min(self.nx, int(np.searchsorted(self.cx, x1 + h, side="right")))
        iy0 = max(0, int(np.searchsorted(self.cy, y0 - h, side="left")))
        iy1 = min(self.ny, int(np.searchsorted(self.cy, y1 + h, side="right")))
        iz0 = max(0, int(np.searchsorted(self.cz, z0 - h, side="left")))
        iz1 = min(self.nz, int(np.searchsorted(self.cz, z1 + h, side="right")))
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            return

        xs = self.cx[ix0:ix1]
        ys = self.cy[iy0:iy1]
        zs = self.cz[iz0:iz1]
        n = solid.normals  # (F, 3)
        d = solid.dists  # (F,)

        # Evaluate signed distance s_f = n_x*x + n_y*y + n_z*z - d_f over local sub-box: (F, lx, ly, lz)
        sx = n[:, 0:1] * xs[None, :]  # (F, lx)
        sy = n[:, 1:2] * ys[None, :]  # (F, ly)
        sz = n[:, 2:3] * zs[None, :]  # (F, lz)
        sd = sx[:, :, None, None] + sy[:, None, :, None] + sz[:, None, None, :] - d[:, None, None, None]
        inside = np.all(sd <= 1e-4, axis=0)
        if np.any(inside):
            self.solid[ix0:ix1, iy0:iy1, iz0:iz1] |= inside

        # Clip orthogonal segments along +X, +Y, +Z against all half-spaces:
        # s(t) = s0 + t * (s1 - s0) <= 0, t in [0, 1].
        self._clip_axis_segments(sd, axis=0, target=self.block_x[ix0 : ix1 - 1, iy0:iy1, iz0:iz1])
        self._clip_axis_segments(sd, axis=1, target=self.block_y[ix0:ix1, iy0 : iy1 - 1, iz0:iz1])
        self._clip_axis_segments(sd, axis=2, target=self.block_z[ix0:ix1, iy0:iy1, iz0 : iz1 - 1])

    @staticmethod
    def _clip_axis_segments(sd: np.ndarray, *, axis: int, target: np.ndarray) -> None:
        if target.size == 0:
            return
        if axis == 0:
            s0, s1 = sd[:, :-1, :, :], sd[:, 1:, :, :]
        elif axis == 1:
            s0, s1 = sd[:, :, :-1, :], sd[:, :, 1:, :]
        else:
            s0, s1 = sd[:, :, :, :-1], sd[:, :, :, 1:]
        ds = s1 - s0
        t_lo = np.zeros(target.shape, dtype=np.float64)
        t_hi = np.ones(target.shape, dtype=np.float64)
        n_faces = sd.shape[0]
        eps = 1e-9
        for fi in range(n_faces):
            a = s0[fi]
            delta = ds[fi]
            # Parallel to plane: if a > 1e-4 then entirely outside
            par_out = (np.abs(delta) <= eps) & (a > 1e-4)
            t_hi = np.where(par_out, -1.0, t_hi)
            # Exiting (delta > eps): t <= -a / delta
            pos = delta > eps
            t_exit = np.where(pos, -a / np.where(pos, delta, 1.0), 1.0)
            t_hi = np.minimum(t_hi, t_exit)
            # Entering (delta < -eps): t >= -a / delta
            neg = delta < -eps
            t_enter = np.where(neg, -a / np.where(neg, delta, -1.0), 0.0)
            t_lo = np.maximum(t_lo, t_enter)
        hit = (t_lo <= t_hi + 1e-6) & (t_hi >= -1e-6) & (t_lo <= 1.0 + 1e-6)
        if np.any(hit):
            target |= hit

    def find_shortest_path(
        self,
        starts: Sequence[tuple[int, int, int]],
        goal_mask: np.ndarray,
        *,
        max_steps: int = 2048,
    ) -> tuple[list[tuple[int, int, int]] | None, np.ndarray]:
        """Vectorized NumPy 3D 6-connected BFS returning ``(path_cells_or_None, visited_mask)``."""
        visited = np.zeros((self.nx, self.ny, self.nz), dtype=np.bool_)
        parent = np.zeros((self.nx, self.ny, self.nz), dtype=np.uint8)
        frontier = np.zeros((self.nx, self.ny, self.nz), dtype=np.bool_)

        seeded = False
        for sx, sy, sz in starts:
            if 0 <= sx < self.nx and 0 <= sy < self.ny and 0 <= sz < self.nz and not self.solid[sx, sy, sz]:
                frontier[sx, sy, sz] = True
                visited[sx, sy, sz] = True
                seeded = True
        if not seeded:
            return None, visited

        # Immediate hit on start cell
        init_hit = frontier & goal_mask
        if np.any(init_hit):
            hits = np.argwhere(init_hit)
            h0 = (int(hits[0, 0]), int(hits[0, 1]), int(hits[0, 2]))
            return [h0], visited

        # Precompute open-edge masks once (C-speed bool arrays)
        open_x = ~self.block_x
        open_y = ~self.block_y
        open_z = ~self.block_z
        air = ~self.solid

        # Direction codes stored in `parent` indicate where we came FROM to backtrack:
        # 1: came from (i-1) (+X move), 2: came from (i+1) (-X move),
        # 3: came from (j-1) (+Y move), 4: came from (j+1) (-Y move),
        # 5: came from (k-1) (+Z move), 6: came from (k+1) (-Z move).
        goal_cell: tuple[int, int, int] | None = None
        for _step in range(max(1, int(max_steps))):
            nxt = np.zeros((self.nx, self.ny, self.nz), dtype=np.bool_)
            unvis_air = air & ~visited

            # +X: i -> i+1
            m = frontier[:-1, :, :] & open_x & unvis_air[1:, :, :]
            if np.any(m):
                visited[1:, :, :] |= m
                parent[1:, :, :][m] = 1
                nxt[1:, :, :] |= m
                unvis_air[1:, :, :] &= ~m

            # -X: i+1 -> i
            m = frontier[1:, :, :] & open_x & unvis_air[:-1, :, :]
            if np.any(m):
                visited[:-1, :, :] |= m
                parent[:-1, :, :][m] = 2
                nxt[:-1, :, :] |= m
                unvis_air[:-1, :, :] &= ~m

            # +Y: j -> j+1
            m = frontier[:, :-1, :] & open_y & unvis_air[:, 1:, :]
            if np.any(m):
                visited[:, 1:, :] |= m
                parent[:, 1:, :][m] = 3
                nxt[:, 1:, :] |= m
                unvis_air[:, 1:, :] &= ~m

            # -Y: j+1 -> j
            m = frontier[:, 1:, :] & open_y & unvis_air[:, :-1, :]
            if np.any(m):
                visited[:, :-1, :] |= m
                parent[:, :-1, :][m] = 4
                nxt[:, :-1, :] |= m
                unvis_air[:, :-1, :] &= ~m

            # +Z: k -> k+1
            m = frontier[:, :, :-1] & open_z & unvis_air[:, :, 1:]
            if np.any(m):
                visited[:, :, 1:] |= m
                parent[:, :, 1:][m] = 5
                nxt[:, :, 1:] |= m
                unvis_air[:, :, 1:] &= ~m

            # -Z: k+1 -> k
            m = frontier[:, :, 1:] & open_z & unvis_air[:, :, :-1]
            if np.any(m):
                visited[:, :, :-1] |= m
                parent[:, :, :-1][m] = 6
                nxt[:, :, :-1] |= m

            if not np.any(nxt):
                break
            hit = nxt & goal_mask
            if np.any(hit):
                hits = np.argwhere(hit)
                goal_cell = (int(hits[0, 0]), int(hits[0, 1]), int(hits[0, 2]))
                break
            frontier = nxt

        if goal_cell is None:
            return None, visited

        # Backtrack shortest cell path
        path: list[tuple[int, int, int]] = []
        cx, cy, cz = goal_cell
        guard = self.nx * self.ny * self.nz
        while guard > 0:
            guard -= 1
            path.append((cx, cy, cz))
            pdir = int(parent[cx, cy, cz])
            if pdir == 0:
                break
            if pdir == 1:
                cx -= 1
            elif pdir == 2:
                cx += 1
            elif pdir == 3:
                cy -= 1
            elif pdir == 4:
                cy += 1
            elif pdir == 5:
                cz -= 1
            elif pdir == 6:
                cz += 1
            else:
                break
        path.reverse()
        return path, visited


def simplify_polyline_3d(
    points: Sequence[tuple[float, float, float]],
    *,
    collinear_tol_hu: float = 0.5,
) -> tuple[tuple[float, float, float], ...]:
    """Remove redundant collinear intermediate points from a 3D world-space polyline."""
    if len(points) <= 2:
        return tuple((round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)) for p in points)
    cleaned: list[tuple[float, float, float]] = [
        (float(points[0][0]), float(points[0][1]), float(points[0][2]))
    ]
    for p in points[1:]:
        q = (float(p[0]), float(p[1]), float(p[2]))
        dx = q[0] - cleaned[-1][0]
        dy = q[1] - cleaned[-1][1]
        dz = q[2] - cleaned[-1][2]
        if dx * dx + dy * dy + dz * dz > 1e-4:
            cleaned.append(q)
    if len(cleaned) <= 2:
        return tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in cleaned)

    out: list[tuple[float, float, float]] = [cleaned[0]]
    tol_sq = float(collinear_tol_hu) * float(collinear_tol_hu)
    for i in range(1, len(cleaned) - 1):
        a = out[-1]
        b = cleaned[i]
        c = cleaned[i + 1]
        abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        ac_len_sq = acx * acx + acy * acy + acz * acz
        if ac_len_sq < 1e-6:
            continue
        # Squared perpendicular distance from b to line a->c
        crx = aby * acz - abz * acy
        cry = abz * acx - abx * acz
        crz = abx * acy - aby * acx
        dist_sq = (crx * crx + cry * cry + crz * crz) / ac_len_sq
        if dist_sq > tol_sq:
            out.append(b)
    out.append(cleaned[-1])
    return tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in out)


def choose_adaptive_cell_hu(
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    *,
    min_cell_hu: float = 16.0,
    max_voxels: int = 240_000,
    pad_cells: int = 2,
) -> float:
    """Choose the finest power-of-two voxel size keeping total cells <= *max_voxels*."""
    sx = max(64.0, float(bounds_max[0]) - float(bounds_min[0]))
    sy = max(64.0, float(bounds_max[1]) - float(bounds_min[1]))
    sz = max(64.0, float(bounds_max[2]) - float(bounds_min[2]))
    h = max(4.0, float(min_cell_hu))
    while h < 512.0:
        nx = int(math.ceil(sx / h)) + 2 * pad_cells + 2
        ny = int(math.ceil(sy / h)) + 2 * pad_cells + 2
        nz = int(math.ceil(sz / h)) + 2 * pad_cells + 2
        if nx * ny * nz <= max_voxels:
            return h
        h *= 2.0
    return h


__all__ = [
    "NON_SEALING_TOOL_BASENAMES",
    "SKYBOX_TOOL_BASENAMES",
    "SealingSolid",
    "VoxelSealGrid",
    "choose_adaptive_cell_hu",
    "collect_vbsp_sealing_solids",
    "is_areaportal_base_solid",
    "is_areaportal_brush",
    "is_solid_vbsp_sealing_materials",
    "make_aabb_sealing_solid",
    "simplify_polyline_3d",
]
