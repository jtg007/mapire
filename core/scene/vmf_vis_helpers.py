"""Pure-core VMF VIS-Helper volumes (``toolsnodraw`` blockers, ``toolshint`` planes, ``func_viscluster``)
and Auto-``env_cubemap`` plan DTOs (VMF 5c).

Pure Python + NumPy only — zero Qt, ``srctools``, or ``source.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence

import numpy as np

from ..block_zones import SOURCE_SAFE_COORD_LIMIT_HU, clamp_source_span
from .interfaces import TriangleMeshData
from .vmf_math import snap_down as _math_snap_down, snap_up as _math_snap_up

if TYPE_CHECKING:
    from .overlay import AddedEntity, VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

VisHelperKind = Literal["vis_blocker", "hint_plane", "func_viscluster"]
_VALID_VIS_HELPER_KINDS = frozenset(("vis_blocker", "hint_plane", "func_viscluster"))

VIS_HELPER_MIN_THICKNESS_HU: float = 16.0
VIS_HELPER_HINT_THICKNESS_HU: float = 64.0
VIS_HELPER_GRID_SNAP_HU: float = 64.0
VIS_HELPER_HINT_SNAP_HU: float = 128.0
VIS_HELPER_BSP_GRID_HU: float = 1024.0
AUTO_CUBEMAP_MARKER_KEY: str = "_mapire_auto_cubemap"


def _snap_down(value: float, step: float) -> float:
    return _math_snap_down(value, step, eps=1e-6)


def _snap_up(value: float, step: float) -> float:
    return _math_snap_up(value, step, eps=1e-6)


@dataclass(frozen=True)
class VmfVisHelperVolume:
    """One non-destructive axis-aligned VIS optimization volume stored in ``vis_helper_volumes``."""

    volume_id: str
    kind: VisHelperKind
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    label: str = ""
    clearance_hu: float = 0.0

    def __post_init__(self) -> None:
        vid = str(self.volume_id or "").strip()
        if not vid:
            raise ValueError("VmfVisHelperVolume requires non-empty volume_id")
        kd = str(self.kind).strip().lower()
        if kd not in _VALID_VIS_HELPER_KINDS:
            raise ValueError(f"Unsupported VmfVisHelperVolume kind: {self.kind!r}")
        x0, x1 = clamp_source_span(
            float(self.bounds_min[0]),
            float(self.bounds_max[0]),
            limit=SOURCE_SAFE_COORD_LIMIT_HU,
            min_span=VIS_HELPER_MIN_THICKNESS_HU,
        )
        y0, y1 = clamp_source_span(
            float(self.bounds_min[1]),
            float(self.bounds_max[1]),
            limit=SOURCE_SAFE_COORD_LIMIT_HU,
            min_span=VIS_HELPER_MIN_THICKNESS_HU,
        )
        z0, z1 = clamp_source_span(
            float(self.bounds_min[2]),
            float(self.bounds_max[2]),
            limit=SOURCE_SAFE_COORD_LIMIT_HU,
            min_span=VIS_HELPER_MIN_THICKNESS_HU,
        )
        object.__setattr__(self, "volume_id", vid)
        object.__setattr__(self, "kind", kd)
        object.__setattr__(self, "bounds_min", (round(x0, 2), round(y0, 2), round(z0, 2)))
        object.__setattr__(self, "bounds_max", (round(x1, 2), round(y1, 2), round(z1, 2)))
        object.__setattr__(self, "label", str(self.label or "").strip())
        object.__setattr__(self, "clearance_hu", max(0.0, round(float(self.clearance_hu), 2)))

    @property
    def center_xyz(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        )

    @property
    def size_xyz(self) -> tuple[float, float, float]:
        return (
            self.bounds_max[0] - self.bounds_min[0],
            self.bounds_max[1] - self.bounds_min[1],
            self.bounds_max[2] - self.bounds_min[2],
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.volume_id,
            "kind": self.kind,
            "bounds_min": [self.bounds_min[0], self.bounds_min[1], self.bounds_min[2]],
            "bounds_max": [self.bounds_max[0], self.bounds_max[1], self.bounds_max[2]],
        }
        if self.label:
            out["label"] = self.label
        if self.clearance_hu > 0.0:
            out["clearance_hu"] = self.clearance_hu
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VmfVisHelperVolume":
        if not isinstance(data, Mapping):
            raise ValueError("VIS helper volume entry must be a JSON object")
        bmin = data.get("bounds_min")
        bmax = data.get("bounds_max")
        if not isinstance(bmin, (list, tuple)) or len(bmin) != 3:
            raise ValueError("VIS helper volume requires 3-element bounds_min")
        if not isinstance(bmax, (list, tuple)) or len(bmax) != 3:
            raise ValueError("VIS helper volume requires 3-element bounds_max")
        return cls(
            volume_id=str(data.get("id") or data.get("volume_id") or ""),
            kind=str(data.get("kind") or "func_viscluster"),  # type: ignore[arg-type]
            bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            label=str(data.get("label") or ""),
            clearance_hu=float(data.get("clearance_hu", 0.0)),
        )


@dataclass(frozen=True)
class VmfVisHelperPlan:
    """Deterministic auto-generated VIS helper plan for a loaded VMF scene."""

    volumes: tuple[VmfVisHelperVolume, ...]
    blocker_count: int
    hint_count: int
    viscluster_count: int
    min_blocker_clearance_hu: float | None = None
    hint_plane_z_hu: float | None = None

    def format_summary(self) -> str:
        parts = [
            f"{self.blocker_count} buried nodraw blocker{'s' if self.blocker_count != 1 else ''}",
            f"{self.hint_count} horizontal toolshint plane{'s' if self.hint_count != 1 else ''}",
            f"{self.viscluster_count} upper-air func_viscluster{'s' if self.viscluster_count != 1 else ''}",
        ]
        if self.min_blocker_clearance_hu is not None:
            parts.append(f"min clearance {self.min_blocker_clearance_hu:.0f} HU")
        if self.hint_plane_z_hu is not None:
            parts.append(f"hint Z={self.hint_plane_z_hu:.0f}")
        return " · ".join(parts)


@dataclass(frozen=True)
class VmfCubemapProposal:
    """Pure-core DTO for one planned ``env_cubemap`` placement on a VMF scene."""

    x: int
    y: int
    z: int
    category: str
    cubemap_size: int = 0
    label: str = ""
    surface_z_hu: float = 0.0

    @property
    def origin(self) -> tuple[float, float, float]:
        return (float(self.x), float(self.y), float(self.z))


@dataclass(frozen=True)
class VmfAutoCubemapPlan:
    """Complete deterministic Auto-``env_cubemap`` placement plan for a VMF scene."""

    proposals: tuple[VmfCubemapProposal, ...]
    existing_cubemap_count: int = 0
    skipped_near_existing: int = 0
    min_spacing_hu: float = 0.0
    water_level_hu: float | None = None

    @property
    def count(self) -> int:
        return len(self.proposals)

    def format_summary(self) -> str:
        msg = f"Planned {self.count} env_cubemap{'s' if self.count != 1 else ''}"
        if self.existing_cubemap_count:
            msg += f" ({self.existing_cubemap_count} existing in VMF"
            if self.skipped_near_existing:
                msg += f", {self.skipped_near_existing} skipped near existing"
            msg += ")"
        return msg


def _largest_rectangle_in_mask(mask: np.ndarray) -> tuple[int, int, int, int, int] | None:
    """Return ``(south, north, west, east, area)`` of the largest True rectangle in 2D *mask*."""
    rows, cols = mask.shape
    heights = [0] * cols
    best: tuple[int, int, int, int, int] | None = None
    best_area = 0
    for r in range(rows):
        row = mask[r]
        for c in range(cols):
            heights[c] = heights[c] + 1 if row[c] else 0
        stack: list[tuple[int, int]] = []
        for c in range(cols + 1):
            cur_h = heights[c] if c < cols else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                prev_c, prev_h = stack.pop()
                area = prev_h * (c - prev_c)
                if area > best_area:
                    best_area = area
                    best = (r - prev_h + 1, r + 1, prev_c, c, area)
                start = prev_c
            if not stack or stack[-1][1] < cur_h:
                stack.append((start, cur_h))
    return best


def _decompose_mask_rectangles(
    mask: np.ndarray,
    *,
    min_cells: int = 2,
    max_rects: int = 64,
) -> list[tuple[int, int, int, int]]:
    remaining = np.array(mask, dtype=bool, copy=True)
    rects: list[tuple[int, int, int, int]] = []
    while len(rects) < max_rects and remaining.any():
        hit = _largest_rectangle_in_mask(remaining)
        if hit is None or hit[4] < min_cells:
            break
        r0, r1, c0, c1, _area = hit
        rects.append((r0, r1, c0, c1))
        remaining[r0:r1, c0:c1] = False
    return rects


def _grid_aligned_spans(lo: float, hi: float, max_span: float, max_segments: int) -> list[tuple[float, float]]:
    total = hi - lo
    if total < VIS_HELPER_GRID_SNAP_HU:
        return []
    step = max(VIS_HELPER_BSP_GRID_HU, _snap_down(max_span, VIS_HELPER_BSP_GRID_HU))
    count = min(max(1, int(math.ceil(total / step))), max(1, int(max_segments)))
    if count == 1:
        return [(lo, hi)]
    edges: list[float] = [lo]
    for i in range(1, count):
        raw = lo + total * (i / float(count))
        snapped = round(raw / VIS_HELPER_BSP_GRID_HU) * VIS_HELPER_BSP_GRID_HU
        if snapped <= edges[-1] + 256.0 or snapped >= hi - 256.0:
            snapped = _snap_down(raw, VIS_HELPER_GRID_SNAP_HU)
        if edges[-1] + 128.0 < snapped < hi - 128.0:
            edges.append(float(snapped))
    edges.append(hi)
    return list(zip(edges[:-1], edges[1:]))


def plan_vmf_vis_helpers(
    backend: "VmfOverlaySceneBackend",
    *,
    include_blockers: bool = True,
    include_hint_plane: bool = True,
    include_visclusters: bool = True,
    blocker_clearance_hu: float = 32.0,
    blocker_min_relief_hu: float = 192.0,
    blocker_max_solids: int = 96,
    hint_plane_z_override: float | None = None,
    viscluster_max_span_hu: float = 8192.0,
    viscluster_max_entities: int = 16,
    sky_ceiling_headroom_hu: float = 1536.0,
) -> VmfVisHelperPlan:
    """Plan buried ``toolsnodraw`` blockers, horizontal ``toolshint`` plane, and sky ``func_viscluster``s.

    Uses both the VMF ``primary_heightfield`` and raw ``TriangleMeshData`` vertex minima so
    buried ``toolsnodraw`` cores never poke through displacements or world brushes.
    """
    bounds = backend.surface.bounds
    hf = backend.surface.primary_heightfield
    clearance = max(16.0, float(blocker_clearance_hu))
    min_relief = max(32.0, float(blocker_min_relief_hu))
    max_solids = max(1, int(blocker_max_solids))

    x_lo = _snap_up(max(-SOURCE_SAFE_COORD_LIMIT_HU + 64.0, bounds.min_x + 64.0), VIS_HELPER_GRID_SNAP_HU)
    x_hi = _snap_down(min(SOURCE_SAFE_COORD_LIMIT_HU - 64.0, bounds.max_x - 64.0), VIS_HELPER_GRID_SNAP_HU)
    y_lo = _snap_up(max(-SOURCE_SAFE_COORD_LIMIT_HU + 64.0, bounds.min_y + 64.0), VIS_HELPER_GRID_SNAP_HU)
    y_hi = _snap_down(min(SOURCE_SAFE_COORD_LIMIT_HU - 64.0, bounds.max_y - 64.0), VIS_HELPER_GRID_SNAP_HU)
    if x_hi - x_lo < 128.0 or y_hi - y_lo < 128.0:
        return VmfVisHelperPlan((), 0, 0, 0)

    water_vols = [v for v in backend.inspection_volumes() if v.category == "water"]
    water_level_hu: float | None = (
        float(max(v.bounds_max[2] for v in water_vols)) if water_vols else None
    )

    # Choose conservative grid cell size (256..512 HU) aligned to 64-HU Source grid
    extent = max(x_hi - x_lo, y_hi - y_lo)
    cell_hu = 256.0 if extent <= 12288.0 else (384.0 if extent <= 20480.0 else 512.0)
    cols = max(2, min(64, int(round((x_hi - x_lo) / cell_hu))))
    rows = max(2, min(64, int(round((y_hi - y_lo) / cell_hu))))
    xs = np.linspace(x_lo, x_hi, cols + 1)
    ys = np.linspace(y_lo, y_hi, rows + 1)
    xs = np.array([_snap_down(float(v), 16.0) for v in xs], dtype=np.float64)
    ys = np.array([_snap_down(float(v), 16.0) for v in ys], dtype=np.float64)
    xs[-1], ys[-1] = x_hi, y_hi

    # Sample conservative cell minimum Z from heightfield (3x3 samples per cell) + mesh vertices
    cell_min = np.full((rows, cols), np.inf, dtype=np.float64)
    cell_max = np.full((rows, cols), -np.inf, dtype=np.float64)
    sx = np.linspace(x_lo, x_hi, cols * 3 + 1)
    sy = np.linspace(y_lo, y_hi, rows * 3 + 1)
    hf_grid = np.asarray(hf.sample_world_grid(sx, sy), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            patch = hf_grid[r * 3 : (r + 1) * 3 + 1, c * 3 : (c + 1) * 3 + 1]
            cell_min[r, c] = float(patch.min())
            cell_max[r, c] = float(patch.max())

    # Tighten cell_min using actual non-water displacement/world mesh vertices inside each cell
    mesh = backend.surface.triangle_mesh
    if mesh is not None and mesh.triangle_count > 0:
        non_water = mesh.surface_kinds != TriangleMeshData.KIND_WATER
        if np.any(non_water):
            nw_vidx = np.unique(mesh.indices[non_water].ravel())
            nw_verts = mesh.vertices[nw_vidx]
            vx = nw_verts[:, 0]
            vy = nw_verts[:, 1]
            vz = nw_verts[:, 2]
            ci = np.searchsorted(xs, vx, side="right") - 1
            ri = np.searchsorted(ys, vy, side="right") - 1
            valid = (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < rows)
            if np.any(valid):
                np.minimum.at(cell_min, (ri[valid], ci[valid]), vz[valid])
                np.maximum.at(cell_max, (ri[valid], ci[valid]), vz[valid])

    if water_level_hu is not None:
        dry = cell_min[cell_min >= water_level_hu]
        valley_floor = max(float(np.percentile(dry, 10.0)) if dry.size else water_level_hu, water_level_hu)
    else:
        valley_floor = float(np.percentile(cell_min, 10.0))
    peak_min_z = float(np.max(cell_min))
    max_peak_z = float(max(bounds.max_z, float(np.max(cell_max))))
    if water_level_hu is not None:
        max_peak_z = max(max_peak_z, water_level_hu)
    blocker_floor_z = max(
        -SOURCE_SAFE_COORD_LIMIT_HU + 64.0,
        _snap_down(min(bounds.min_z, float(cell_min.min())) - 64.0, 32.0),
    )

    volumes: list[VmfVisHelperVolume] = []
    blockers: list[VmfVisHelperVolume] = []
    min_clr: float | None = None

    # 1) Buried toolsnodraw VIS blockers
    relief = peak_min_z - valley_floor
    if include_blockers and relief >= min_relief:
        z_snap = 32.0
        tiers = (0.86, 0.62, 0.38, 0.18)
        levels: list[float] = []
        for frac in tiers:
            lv = _snap_down(valley_floor + relief * frac, z_snap)
            if lv > valley_floor and lv - blocker_floor_z >= VIS_HELPER_GRID_SNAP_HU:
                if not levels or lv < levels[-1] - 1e-6:
                    levels.append(lv)

        valid_mask = np.ones((rows, cols), dtype=bool)
        if water_level_hu is not None:
            valid_mask &= cell_min >= (water_level_hu + clearance)
        raw_top = cell_min - clearance
        q_top = np.full((rows, cols), -np.inf, dtype=np.float64)
        for lv in levels:
            q_top[valid_mask & (q_top == -np.inf) & (raw_top >= lv - 1e-6)] = lv

        used = np.zeros((rows, cols), dtype=bool)
        blk_idx = 0
        for min_cells in (4, 2, 1):
            if min_cells == 1 and blockers:
                break
            for lv in levels:
                rem = max_solids - len(blockers)
                if rem <= 0:
                    break
                eligible = (q_top >= lv - 1e-6) & (~used) & valid_mask
                if not eligible.any():
                    continue
                for r0, r1, c0, c1 in _decompose_mask_rectangles(eligible, min_cells=min_cells, max_rects=rem):
                    rect_min_z = float(cell_min[r0:r1, c0:c1].min())
                    safe_top = _snap_down(rect_min_z - clearance, z_snap)
                    if safe_top <= valley_floor or safe_top - blocker_floor_z < VIS_HELPER_GRID_SNAP_HU:
                        continue
                    bx0, bx1 = float(xs[c0]), float(xs[c1])
                    by0, by1 = float(ys[r0]), float(ys[r1])
                    if bx1 - bx0 < 32.0 or by1 - by0 < 32.0:
                        continue
                    act_clr = rect_min_z - safe_top
                    if act_clr < clearance - 1e-6:
                        continue
                    blk_idx += 1
                    vol = VmfVisHelperVolume(
                        volume_id=f"vis_blk_{blk_idx:03d}",
                        kind="vis_blocker",
                        bounds_min=(bx0, by0, blocker_floor_z),
                        bounds_max=(bx1, by1, safe_top),
                        label=f"VIS Blocker #{blk_idx} (Z≤{safe_top:.0f})",
                        clearance_hu=act_clr,
                    )
                    blockers.append(vol)
                    used[r0:r1, c0:c1] = True
                    min_clr = act_clr if min_clr is None else min(min_clr, act_clr)
        volumes.extend(blockers)

    # Determine sky ceiling from skybox inspection volumes if present, else terrain peak + headroom
    sky_vols = [v for v in backend.inspection_volumes() if v.category == "skybox"]
    if sky_vols:
        ceiling_z = min(SOURCE_SAFE_COORD_LIMIT_HU - 64.0, float(max(v.bounds_max[2] for v in sky_vols)) - 64.0)
    else:
        ceiling_z = min(
            SOURCE_SAFE_COORD_LIMIT_HU - 64.0,
            _snap_up(max_peak_z + max(512.0, float(sky_ceiling_headroom_hu)), VIS_HELPER_HINT_SNAP_HU),
        )

    # 2) Horizontal tools/toolshint separation plane
    hint_plane_z: float | None = None
    hint_count = 0
    if include_hint_plane:
        if hint_plane_z_override is not None and math.isfinite(float(hint_plane_z_override)):
            cand_z = _snap_down(float(hint_plane_z_override), VIS_HELPER_HINT_SNAP_HU)
        elif blockers:
            tops = np.array([b.bounds_max[2] for b in blockers], dtype=np.float64)
            areas = np.array(
                [max(1.0, (b.bounds_max[0] - b.bounds_min[0]) * (b.bounds_max[1] - b.bounds_min[1])) for b in blockers],
                dtype=np.float64,
            )
            order = np.argsort(tops, kind="mergesort")
            cum = np.cumsum(areas[order])
            med_top = float(tops[order[int(np.searchsorted(cum, 0.50 * float(cum[-1])))]])
            cand = max(
                _snap_down(min(med_top - VIS_HELPER_HINT_SNAP_HU, valley_floor + 0.45 * relief), VIS_HELPER_HINT_SNAP_HU),
                _snap_up(valley_floor + 256.0, VIS_HELPER_HINT_SNAP_HU),
            )
            cand_z = cand if cand < float(tops.max()) - VIS_HELPER_GRID_SNAP_HU else _snap_up(max_peak_z + 128.0, VIS_HELPER_HINT_SNAP_HU)
        else:
            cand_z = _snap_up(max_peak_z + 128.0, VIS_HELPER_HINT_SNAP_HU)

        if cand_z + VIS_HELPER_HINT_THICKNESS_HU <= ceiling_z - VIS_HELPER_GRID_SNAP_HU:
            hint_plane_z = cand_z
            volumes.append(
                VmfVisHelperVolume(
                    volume_id="vis_hint_001",
                    kind="hint_plane",
                    bounds_min=(x_lo, y_lo, cand_z),
                    bounds_max=(x_hi, y_hi, cand_z + VIS_HELPER_HINT_THICKNESS_HU),
                    label=f"Horizontal Hint Plane (Z={cand_z:.0f})",
                )
            )
            hint_count = 1

    # 3) Upper-air func_viscluster volumes strictly above terrain peak, hint plane & tall objects
    viscluster_count = 0
    if include_visclusters:
        obj_top_z = max_peak_z
        for obj in backend.objects.active_objects():
            if obj.bounds_max is not None:
                obj_top_z = max(obj_top_z, float(obj.origin[2]) + float(obj.bounds_max[2]))
            else:
                obj_top_z = max(obj_top_z, float(obj.origin[2]) + 128.0)
        sky_floor_z = _snap_up(obj_top_z + 128.0, VIS_HELPER_HINT_SNAP_HU)
        if hint_plane_z is not None:
            sky_floor_z = max(sky_floor_z, _snap_up(hint_plane_z + VIS_HELPER_HINT_THICKNESS_HU, VIS_HELPER_GRID_SNAP_HU))
        sky_top_z = _snap_down(ceiling_z - 128.0, VIS_HELPER_GRID_SNAP_HU)
        if sky_top_z - sky_floor_z < 256.0:
            sky_top_z = min(SOURCE_SAFE_COORD_LIMIT_HU - 64.0, sky_floor_z + 512.0)
        if sky_top_z - sky_floor_z >= 128.0:
            span = max(VIS_HELPER_BSP_GRID_HU, float(viscluster_max_span_hu))
            nx = max(1, int(math.ceil((x_hi - x_lo) / span)))
            ny = max(1, int(math.ceil((y_hi - y_lo) / span)))
            max_e = max(1, int(viscluster_max_entities))
            while nx * ny > max_e:
                if nx >= ny and nx > 1:
                    nx -= 1
                elif ny > 1:
                    ny -= 1
                else:
                    break
            x_spans = _grid_aligned_spans(x_lo, x_hi, span, nx)
            y_spans = _grid_aligned_spans(y_lo, y_hi, span, ny)
            cidx = 0
            for sy0, sy1 in y_spans:
                cy0, cy1 = _snap_up(sy0 + 64.0, VIS_HELPER_GRID_SNAP_HU), _snap_down(sy1 - 64.0, VIS_HELPER_GRID_SNAP_HU)
                if cy1 - cy0 < VIS_HELPER_GRID_SNAP_HU:
                    continue
                for sx0, sx1 in x_spans:
                    cx0, cx1 = _snap_up(sx0 + 64.0, VIS_HELPER_GRID_SNAP_HU), _snap_down(sx1 - 64.0, VIS_HELPER_GRID_SNAP_HU)
                    if cx1 - cx0 < VIS_HELPER_GRID_SNAP_HU:
                        continue
                    cidx += 1
                    volumes.append(
                        VmfVisHelperVolume(
                            volume_id=f"vis_clu_{cidx:03d}",
                            kind="func_viscluster",
                            bounds_min=(cx0, cy0, sky_floor_z),
                            bounds_max=(cx1, cy1, sky_top_z),
                            label=f"Sky Viscluster #{cidx} (Z={sky_floor_z:.0f}–{sky_top_z:.0f})",
                        )
                    )
            viscluster_count = cidx

    return VmfVisHelperPlan(
        volumes=tuple(volumes),
        blocker_count=len(blockers),
        hint_count=hint_count,
        viscluster_count=viscluster_count,
        min_blocker_clearance_hu=min_clr,
        hint_plane_z_hu=hint_plane_z,
    )


# ------------------------------------------------------------------ Immutable Overlay Mutations


def next_vis_helper_id(existing: Sequence[VmfVisHelperVolume], kind: VisHelperKind) -> str:
    prefix = {"vis_blocker": "vis_blk", "hint_plane": "vis_hint", "func_viscluster": "vis_clu"}[kind]
    used = {v.volume_id for v in existing}
    idx = 1
    while f"{prefix}_{idx:03d}" in used:
        idx += 1
    return f"{prefix}_{idx:03d}"


def upsert_vis_helper_volumes(
    overlay: "VmfOverlayDocument",
    volumes: Sequence[VmfVisHelperVolume],
    *,
    replace_existing: bool = False,
) -> "VmfOverlayDocument":
    """Insert/update or replace ``vis_helper_volumes`` in ``overlay`` (1 Undo)."""
    by_id: dict[str, VmfVisHelperVolume] = (
        {} if replace_existing else {v.volume_id: v for v in overlay.vis_helper_volumes}
    )
    for vol in volumes:
        by_id[vol.volume_id] = vol
    ordered = tuple(by_id[k] for k in sorted(by_id.keys()))
    return overlay.with_vis_helper_volumes(ordered)


def remove_vis_helper_volumes(
    overlay: "VmfOverlayDocument",
    volume_ids: Iterable[str],
) -> "VmfOverlayDocument":
    drop = frozenset(str(v) for v in volume_ids)
    if not drop:
        return overlay
    kept = tuple(v for v in overlay.vis_helper_volumes if v.volume_id not in drop)
    if len(kept) == len(overlay.vis_helper_volumes):
        return overlay
    return overlay.with_vis_helper_volumes(kept)


def clear_vis_helper_volumes(overlay: "VmfOverlayDocument") -> "VmfOverlayDocument":
    if not overlay.vis_helper_volumes:
        return overlay
    return overlay.with_vis_helper_volumes(())


def is_auto_cubemap_entity(added: "AddedEntity") -> bool:
    if added.classname.strip().lower() != "env_cubemap":
        return False
    return any(k == AUTO_CUBEMAP_MARKER_KEY and v == "1" for k, v in added.keyvalues)


def apply_auto_cubemap_plan_to_overlay(
    overlay: "VmfOverlayDocument",
    plan: VmfAutoCubemapPlan,
    *,
    replace_previous_auto: bool = True,
) -> tuple["VmfOverlayDocument", tuple[str, ...]]:
    """Materialize a :class:`VmfAutoCubemapPlan` into overlay ``AddedEntity`` cubemaps (1 Undo)."""
    from .overlay import AddedEntity

    doc = overlay
    if replace_previous_auto:
        for ent in list(doc.added_entities):
            if is_auto_cubemap_entity(ent):
                doc = doc.without_added_entity(ent.entity_id)

    created_ids: list[str] = []
    for prop in plan.proposals:
        eid = doc.next_added_entity_id()
        kvs: list[tuple[str, str]] = [
            ("cubemapsize", str(int(prop.cubemap_size))),
            (AUTO_CUBEMAP_MARKER_KEY, "1"),
        ]
        if prop.label:
            kvs.append(("_mapire_cubemap_label", prop.label))
        ent = AddedEntity(
            entity_id=eid,
            classname="env_cubemap",
            origin=(float(prop.x), float(prop.y), float(prop.z)),
            angles=(0.0, 0.0, 0.0),
            kind="cubemap",
            keyvalues=tuple(kvs),
        )
        doc = doc.with_added_entity(ent)
        created_ids.append(eid)
    return doc, tuple(created_ids)


def clear_auto_cubemaps_from_overlay(overlay: "VmfOverlayDocument") -> tuple["VmfOverlayDocument", int]:
    """Remove all Mapire auto-placed ``env_cubemap`` entities while keeping manual/base cubemaps."""
    doc = overlay
    removed = 0
    for ent in list(doc.added_entities):
        if is_auto_cubemap_entity(ent):
            doc = doc.without_added_entity(ent.entity_id)
            removed += 1
    return doc, removed


__all__ = [
    "AUTO_CUBEMAP_MARKER_KEY",
    "VIS_HELPER_BSP_GRID_HU",
    "VIS_HELPER_GRID_SNAP_HU",
    "VIS_HELPER_HINT_SNAP_HU",
    "VIS_HELPER_HINT_THICKNESS_HU",
    "VIS_HELPER_MIN_THICKNESS_HU",
    "VisHelperKind",
    "VmfAutoCubemapPlan",
    "VmfCubemapProposal",
    "VmfVisHelperPlan",
    "VmfVisHelperVolume",
    "apply_auto_cubemap_plan_to_overlay",
    "clear_auto_cubemaps_from_overlay",
    "clear_vis_helper_volumes",
    "is_auto_cubemap_entity",
    "next_vis_helper_id",
    "plan_vmf_vis_helpers",
    "remove_vis_helper_volumes",
    "upsert_vis_helper_volumes",
]
