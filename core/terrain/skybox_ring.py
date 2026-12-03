"""Deterministic 3D-skybox mountain/horizon ring heightfield in pure NumPy.

Generates 3 concentric, axis-aligned rings of ``power 2`` (5x5 vertex) tiles
around a main map's ``HeightField`` (plus a matching isotropic subdivided
surface evaluator for the 3D viewport so Preview = Export).

Key design guarantees:
- Exact seamless elevation connection at ``dist_out == 0``, dissolving all
  high-frequency border detail completely into a strongly low-passed azimuthal
  macro perimeter height within ``0..512 HU`` (zero 1D rectangle-clamping
  stripes anywhere past 512 HU).
- High rock cliff borders continue directly into ascending, stratified,
  eroded mountain massifs (no green moat or downward trench behind cliffs).
- Hidden sightline lip applies only locally in low, flat vista valley openings
  and flat coastal meadows—never behind tall cliff walls.
- Open-ocean sides remain strictly submerged seabed; lateral Coast shorelines
  continue organically into coves, rocky headlands, and connected coastal
  mountain ranges.
- Outer skybox trees grow only in dense, natural valley/forest-edge clusters
  on gentle, concave dry terrain (never uniformly peppered, never in water).

No Qt, Source, or VMF imports belong in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from .canyon import VistaOpening
from .geology import apply_outer_horizon_lip, radial_horizon_falloff
from .heightfield import HeightField
from .noise import _rng, domain_warped_ridged_multifractal, smooth_value_noise_at

DEFAULT_INNER_SEGMENTS_X = 14
DEFAULT_INNER_SEGMENTS_Y = 10
# Ring 1 docks directly behind the main map border: width 1024 HU = 4 * 256 HU so
# vertex column/row #1/#3 of every power-2 (5x5) Ring-1 tile lands on ±half_x / ±half_y
# while vertex #0/#4 stays tucked 256 HU inside and 48 HU below the map surface.
# Ring 2 (5120 HU) gives crisp near-to-mid mountain relief; Ring 3 (16384 HU) carries
# layered alpine silhouettes cleanly to the distant horizon fog.
DEFAULT_RING_WIDTHS_HU: tuple[float, ...] = (1024.0, 5120.0, 16384.0)
DEFAULT_INNER_OVERLAP_HU = 256.0
DEFAULT_INNER_OFFSET_HU = -48.0
DEFAULT_HIDDEN_LIP_DROP_HU = 32.0
DEFAULT_HIDDEN_LIP_TROUGH_HU = 640.0
DEFAULT_RIDGE_HEIGHT_HU = 5200.0
MAX_SKYBOX_PROPS = 260
SKYBOX_PROP_MAX_SLOPE_DEGREES = 22.0
SKYBOX_PROP_MAX_CONVEXITY_HU = 18.0
BORDER_DISSOLVE_DIST_HU = 512.0


@dataclass(frozen=True)
class SkyboxRingSettings:
    """Explicit, deterministic parameters for the 3D-skybox terrain ring."""

    inner_segments_x: int = DEFAULT_INNER_SEGMENTS_X
    inner_segments_y: int = DEFAULT_INNER_SEGMENTS_Y
    ring_widths_hu: tuple[float, ...] = DEFAULT_RING_WIDTHS_HU
    inner_overlap_hu: float = DEFAULT_INNER_OVERLAP_HU
    inner_offset_hu: float = DEFAULT_INNER_OFFSET_HU
    ridge_height_hu: float = DEFAULT_RIDGE_HEIGHT_HU
    hidden_lip_drop_hu: float = DEFAULT_HIDDEN_LIP_DROP_HU
    hidden_lip_trough_hu: float = DEFAULT_HIDDEN_LIP_TROUGH_HU

    def __post_init__(self) -> None:
        for name, value in (("inner_segments_x", self.inner_segments_x), ("inner_segments_y", self.inner_segments_y)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if not self.ring_widths_hu or len(self.ring_widths_hu) > 4:
            raise ValueError("ring_widths_hu must contain 1 to 4 positive ring widths")
        widths = tuple(float(w) for w in self.ring_widths_hu)
        if any(not math.isfinite(w) or w <= 0.0 for w in widths):
            raise ValueError("ring_widths_hu values must be finite and > 0")
        object.__setattr__(self, "ring_widths_hu", widths)
        for name in ("inner_overlap_hu", "ridge_height_hu", "hidden_lip_drop_hu", "hidden_lip_trough_hu"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if not math.isfinite(float(self.inner_offset_hu)):
            raise ValueError("inner_offset_hu must be finite")

    @property
    def total_reach_hu(self) -> float:
        return float(sum(self.ring_widths_hu))


@dataclass(frozen=True)
class SkyboxRingTile:
    """One axis-aligned 5x5 (power 2) tile of the 3D-skybox horizon ring in world HU."""

    col: int
    row: int
    ring_index: int
    min_x_hu: float
    max_x_hu: float
    min_y_hu: float
    max_y_hu: float
    heights_hu: np.ndarray  # shape (5, 5), row 0 = south (min_y_hu), col 0 = west (min_x_hu)
    alpha_0_255: np.ndarray  # shape (5, 5), uint8 blend weight (higher = more rock)
    normals: np.ndarray | None = None  # optional shape (5, 5, 3) continuous unit normals


@dataclass(frozen=True)
class SkyboxPreviewPatch:
    """Isotropic subdivided preview patch evaluated from the exact same skybox ring field."""

    col: int
    row: int
    ring_index: int
    xs_hu: np.ndarray        # shape (nx,)
    ys_hu: np.ndarray        # shape (ny,)
    heights_hu: np.ndarray   # shape (ny, nx) float64
    alpha_0_1: np.ndarray    # shape (ny, nx) float32
    normals: np.ndarray      # shape (ny, nx, 3) float32


@dataclass(frozen=True)
class SkyboxPropPlacement:
    """One deterministic 3D-skybox conifer or tree-card placement in world-scale HU."""

    kind: str  # "skybox_tree" (near crest, Ring 1) or "skybox_card" (mid/distant slopes)
    variant: int
    x_hu: float
    y_hu: float
    z_hu: float
    yaw_degrees: float


@dataclass(frozen=True)
class SkyboxRingResult:
    """Complete deterministic 3D-skybox ring geometry in world-scale HU."""

    tiles: tuple[SkyboxRingTile, ...]
    inner_half_x_hu: float
    inner_half_y_hu: float
    outer_half_x_hu: float
    outer_half_y_hu: float
    min_z_hu: float
    max_z_hu: float
    props: tuple[SkyboxPropPlacement, ...] = ()

    def sample_heights(self, wx: np.ndarray, wy: np.ndarray, *, default_z: float | None = None) -> np.ndarray:
        """Bilinearly sample ring elevations at arbitrary world coordinates ``(wx, wy)``."""

        qx = np.asarray(wx, dtype=np.float64)
        qy = np.asarray(wy, dtype=np.float64)
        fill = float(default_z) if default_z is not None else float(self.min_z_hu)
        out = np.full(qx.shape, fill, dtype=np.float64)
        if not self.tiles or qx.size == 0:
            return out
        for tile in self.tiles:
            in_tile = (
                (qx >= tile.min_x_hu - 1e-6)
                & (qx <= tile.max_x_hu + 1e-6)
                & (qy >= tile.min_y_hu - 1e-6)
                & (qy <= tile.max_y_hu + 1e-6)
            )
            if not np.any(in_tile):
                continue
            tx_span = max(tile.max_x_hu - tile.min_x_hu, 1e-6)
            ty_span = max(tile.max_y_hu - tile.min_y_hu, 1e-6)
            u = np.clip((qx[in_tile] - tile.min_x_hu) / tx_span * 4.0, 0.0, 4.0)
            v = np.clip((qy[in_tile] - tile.min_y_hu) / ty_span * 4.0, 0.0, 4.0)
            x0 = np.minimum(np.floor(u).astype(np.int64), 3)
            y0 = np.minimum(np.floor(v).astype(np.int64), 3)
            fx = u - x0
            fy = v - y0
            h = tile.heights_hu
            south = h[y0, x0] * (1.0 - fx) + h[y0, x0 + 1] * fx
            north = h[y0 + 1, x0] * (1.0 - fx) + h[y0 + 1, x0 + 1] * fx
            out[in_tile] = south * (1.0 - fy) + north * fy
        return out


def _smooth_noise_at(
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    seed: int,
    stream: int,
    wavelength_hu: float,
    origin_x: float,
    origin_y: float,
    span_x: float,
    span_y: float,
) -> np.ndarray:
    """Evaluate deterministic C2 quintic value noise in [0, 1] at arbitrary world (wx, wy)."""

    return smooth_value_noise_at(
        wx,
        wy,
        seed=seed,
        stream=stream,
        wavelength_hu=wavelength_hu,
        origin_x=origin_x,
        origin_y=origin_y,
        span_x=span_x,
        span_y=span_y,
    )


def apply_outer_terrain_lip(
    field: HeightField,
    *,
    lip_width_hu: float = 384.0,
    lip_drop_hu: float = 40.0,
    water_level_hu: float | None = None,
    open_water_edges: tuple[str, ...] = (),
    seed: int = 0,
) -> HeightField:
    """Return a copy of ``field`` whose low/flat outermost meters roll into a natural hidden lip."""

    updated = apply_outer_horizon_lip(
        field.values,
        field.world_width_hu,
        field.world_height_hu,
        lip_width_hu=lip_width_hu,
        lip_drop_hu=lip_drop_hu,
        water_level_hu=water_level_hu,
        open_water_edges=open_water_edges,
        seed=seed,
    )
    return HeightField(
        values=updated,
        world_width_hu=field.world_width_hu,
        world_height_hu=field.world_height_hu,
    )


def procedural_vista_openings(
    field: HeightField,
    *,
    seed: int,
    count: int | None = None,
    open_water_edges: tuple[str, ...] = (),
    existing_openings: tuple[VistaOpening, ...] = (),
) -> tuple[VistaOpening, ...]:
    """Select 2 to 4 deterministic valley/gorge vista openings along closed terrain borders."""

    open_set = frozenset(open_water_edges)
    closed_edges = tuple(e for e in ("north", "south", "east", "west") if e not in open_set)
    if not closed_edges:
        return tuple(existing_openings)

    rng = _rng(int(seed), 379)
    if count is None:
        target = 2 + int(rng.integers(0, 3))
    else:
        target = max(2, min(4, int(count)))

    result: list[VistaOpening] = list(existing_openings)
    if len(result) >= target:
        return tuple(result)

    vals = np.asarray(field.values, dtype=np.float64)
    half_x = field.world_width_hu / 2.0
    half_y = field.world_height_hu / 2.0
    edge_profiles: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
        "south": (np.linspace(-half_x, half_x, vals.shape[1]), vals[0, :], field.world_width_hu),
        "north": (np.linspace(-half_x, half_x, vals.shape[1]), vals[-1, :], field.world_width_hu),
        "west": (np.linspace(-half_y, half_y, vals.shape[0]), vals[:, 0], field.world_height_hu),
        "east": (np.linspace(-half_y, half_y, vals.shape[0]), vals[:, -1], field.world_height_hu),
    }

    candidates: list[tuple[float, str, float, float]] = []
    for edge in closed_edges:
        coords, profile, edge_len = edge_profiles[edge]
        n = len(profile)
        if n < 5:
            candidates.append((float(np.mean(profile)), edge, 0.0, edge_len))
            continue
        k = max(3, min(11, (n // 16) * 2 + 1))
        kernel = np.ones(k, dtype=np.float64) / float(k)
        smooth = np.convolve(np.pad(profile, k // 2, mode="edge"), kernel, mode="valid")
        lo_idx = max(1, int(round(n * 0.18)))
        hi_idx = min(n - 1, int(round(n * 0.82)))
        if hi_idx <= lo_idx:
            lo_idx, hi_idx = 0, n
        buckets = np.array_split(np.arange(lo_idx, hi_idx), min(5, max(1, hi_idx - lo_idx)))
        edge_bias = float(rng.uniform(-12.0, 12.0))
        for bucket in buckets:
            if bucket.size == 0:
                continue
            best_local = int(bucket[int(np.argmin(smooth[bucket]))])
            score = float(smooth[best_local]) + edge_bias + float(rng.uniform(0.0, 8.0))
            candidates.append((score, edge, float(coords[best_local]), edge_len))

    candidates.sort(key=lambda item: item[0])
    used_edges = {op.edge for op in result}

    def _far_enough(edge: str, center: float, edge_len: float) -> bool:
        min_sep = max(1536.0, edge_len * 0.28)
        return all(op.edge != edge or abs(op.center_hu - center) >= min_sep for op in result)

    for prefer_new_edge in (True, False):
        for _score, edge, center, edge_len in candidates:
            if len(result) >= target:
                break
            if prefer_new_edge and edge in used_edges:
                continue
            if not _far_enough(edge, center, edge_len):
                continue
            half_w = max(512.0, min(1408.0, edge_len * float(rng.uniform(0.060, 0.088))))
            half_w = round(half_w / 64.0) * 64.0
            trans = round((half_w * 0.75) / 64.0) * 64.0
            margin = half_w + trans + 256.0
            limit = max(0.0, edge_len * 0.5 - margin)
            clamped_center = max(-limit, min(limit, round(center / 64.0) * 64.0))
            depth_hu = round(max(1024.0, min(2560.0, edge_len * 0.14)) / 64.0) * 64.0
            result.append(
                VistaOpening(
                    edge=edge,
                    center_hu=clamped_center,
                    half_width_hu=half_w,
                    transition_hu=trans,
                    depth_hu=depth_hu,
                )
            )
            used_edges.add(edge)

    return tuple(result)


def _sample_field_vectorized(field: HeightField, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    """Bilinearly sample ``field`` at arrays of world coordinates clamped to the map bounds."""

    values = np.asarray(field.values, dtype=np.float64)
    rows, cols = values.shape
    half_x = field.world_width_hu / 2.0
    half_y = field.world_height_hu / 2.0
    gx = np.clip((wx + half_x) / field.world_width_hu * (cols - 1), 0.0, float(cols - 1))
    gy = np.clip((wy + half_y) / field.world_height_hu * (rows - 1), 0.0, float(rows - 1))
    x0 = np.minimum(np.floor(gx).astype(np.int64), max(cols - 2, 0))
    y0 = np.minimum(np.floor(gy).astype(np.int64), max(rows - 2, 0))
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    tx = gx - x0
    ty = gy - y0
    south = values[y0, x0] * (1.0 - tx) + values[y0, x1] * tx
    north = values[y1, x0] * (1.0 - tx) + values[y1, x1] * tx
    return south * (1.0 - ty) + north * ty


def _ring_edges(inner_half: float, inner_segments: int, ring_widths: tuple[float, ...]) -> np.ndarray:
    """Return sorted 1-D tile boundary coordinates from outer west/south to outer east/north."""

    offsets = np.cumsum(ring_widths)
    neg_outer = -(inner_half + offsets[::-1])
    inner = np.linspace(-inner_half, inner_half, inner_segments + 1)
    pos_outer = inner_half + offsets
    return np.concatenate((neg_outer, inner, pos_outer))


def _circular_gaussian_1d(values: np.ndarray, sigma_bins: float) -> np.ndarray:
    """Periodic 1-D Gaussian low-pass filter on a closed ring array."""

    n = len(values)
    if n < 3 or sigma_bins <= 0.0:
        return values.copy()
    radius = min(n // 2, max(2, int(math.ceil(3.5 * sigma_bins))))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_bins) ** 2)
    kernel /= float(kernel.sum())
    padded = np.pad(values, radius, mode="wrap")
    return np.convolve(padded, kernel, mode="valid")


@dataclass(frozen=True)
class _RingEvalContext:
    half_x: float
    half_y: float
    in_x: float
    in_y: float
    outer_half_x: float
    outer_half_y: float
    x_edges: np.ndarray
    y_edges: np.ndarray
    n_rings: int
    anchor_border_z: float
    floor_ref_z: float
    open_sea_set: frozenset[str]
    eval_elevation: Callable[..., tuple[np.ndarray, ...]]
    eval_gradient_and_curvature: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]
    eval_slope_degrees: Callable[[np.ndarray, np.ndarray], np.ndarray]
    eval_convexity_hu: Callable[..., np.ndarray]
    eval_elevation_alpha_and_normals: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]


def _build_ring_eval_context(
    field: HeightField,
    *,
    seed: int,
    settings: SkyboxRingSettings,
    openings: tuple[VistaOpening, ...],
    water_level_hu: float | None,
    open_water_edges: tuple[str, ...],
) -> _RingEvalContext:
    half_x = field.world_width_hu / 2.0
    half_y = field.world_height_hu / 2.0
    overlap = min(float(settings.inner_overlap_hu), half_x * 0.25, half_y * 0.25)
    in_x = half_x - overlap
    in_y = half_y - overlap
    n_rings = len(settings.ring_widths_hu)
    open_sea_set = frozenset(open_water_edges)

    x_edges = _ring_edges(in_x, settings.inner_segments_x, settings.ring_widths_hu)
    y_edges = _ring_edges(in_y, settings.inner_segments_y, settings.ring_widths_hu)
    outer_half_x = float(x_edges[-1])
    outer_half_y = float(y_edges[-1])
    span_x = outer_half_x * 2.0
    span_y = outer_half_y * 2.0

    border_values = np.concatenate(
        (field.values[0, :], field.values[-1, :], field.values[:, 0], field.values[:, -1])
    )
    mean_border_z = float(np.mean(border_values))
    if open_sea_set and water_level_hu is not None:
        wl_ref = float(water_level_hu)
        dry_border = border_values[border_values > wl_ref + 48.0]
        anchor_border_z = float(np.median(dry_border)) if dry_border.size > 0 else mean_border_z
        floor_ref_z = wl_ref
    else:
        anchor_border_z = float(np.percentile(border_values, 65.0))
        floor_ref_z = float(np.percentile(field.values, 20.0))

    def _smoothstep(v: np.ndarray) -> np.ndarray:
        c = np.clip(v, 0.0, 1.0)
        return c * c * (3.0 - 2.0 * c)

    # Precompute strongly low-passed periodic azimuthal macro perimeter profiles so that
    # within 0..512 HU every high-frequency border detail dissolves completely into an
    # isotropic polar macro elevation (zero 1D rectangle-clamping stripes past 512 HU).
    # We replace low vista-valley / ocean gaps by circular interpolation of surrounding dry
    # cliff heights before Gaussian filtering so low openings never drag neighboring high
    # cliffs downward into a notch/moat right behind the border.
    n_perim = 256
    thetas = np.linspace(-math.pi, math.pi, n_perim, endpoint=False, dtype=np.float64)
    ray_dx = np.cos(thetas)
    ray_dy = np.sin(thetas)
    ray_scale = 1.0 / np.maximum(np.abs(ray_dx), np.abs(ray_dy))
    perim_x = ray_dx * ray_scale * half_x
    perim_y = ray_dy * ray_scale * half_y
    raw_perim_z = _sample_field_vectorized(field, perim_x, perim_y)

    def _fill_low_gaps_periodic(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        if np.all(valid_mask) or not np.any(valid_mask):
            return arr.copy()
        idx_valid = np.flatnonzero(valid_mask)
        # Tile periodically so circular interpolation wraps seamlessly across -pi/+pi.
        n = len(arr)
        xp = np.concatenate((idx_valid - n, idx_valid, idx_valid + n))
        fp = np.concatenate((arr[idx_valid], arr[idx_valid], arr[idx_valid]))
        return np.interp(np.arange(n, dtype=np.float64), xp, fp)

    if open_sea_set and water_level_hu is not None:
        dry_mask = raw_perim_z > float(water_level_hu) + 64.0
        filled_perim = _fill_low_gaps_periodic(raw_perim_z, dry_mask)
        macro_dry_ring = _circular_gaussian_1d(filled_perim, sigma_bins=11.0)
        ultra_dry_ring = _circular_gaussian_1d(filled_perim, sigma_bins=28.0)
        macro_perim_ring = _circular_gaussian_1d(raw_perim_z, sigma_bins=11.0)
        ultra_perim_ring = _circular_gaussian_1d(raw_perim_z, sigma_bins=28.0)
    else:
        # Exclude deep vista-pass notches from the high-cliff macro envelope so cliffs flanking
        # a vista opening stay elevated instead of dropping into a step right behind the border.
        high_mask = raw_perim_z > (floor_ref_z + 240.0)
        filled_perim = _fill_low_gaps_periodic(raw_perim_z, high_mask) if openings else raw_perim_z
        macro_perim_ring = _circular_gaussian_1d(filled_perim, sigma_bins=11.0)
        ultra_perim_ring = _circular_gaussian_1d(filled_perim, sigma_bins=28.0)
        macro_dry_ring = macro_perim_ring
        ultra_dry_ring = ultra_perim_ring

    def _sample_periodic(ring_arr: np.ndarray, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        ang = np.arctan2(wy / max(half_y, 1.0), wx / max(half_x, 1.0))
        u = ((ang + math.pi) / (2.0 * math.pi)) * float(n_perim)
        u_floor = np.floor(u)
        i0 = u_floor.astype(np.int64) % n_perim
        i1 = (i0 + 1) % n_perim
        frac = u - u_floor
        return ring_arr[i0] * (1.0 - frac) + ring_arr[i1] * frac

    # Locate exact shoreline crossings on perpendicular borders for partial open-sea (Coast).
    partial_coast_edge: str | None = None
    shore_neg_coord = 0.0
    shore_pos_coord = 0.0
    if len(open_sea_set) == 1 and water_level_hu is not None:
        partial_coast_edge = next(iter(open_sea_set))
        wl_scan = float(water_level_hu)
        vals = np.asarray(field.values, dtype=np.float64)
        nrows_f, ncols_f = vals.shape
        ys_f = np.linspace(-half_y, half_y, nrows_f)
        xs_f = np.linspace(-half_x, half_x, ncols_f)

        def _find_shore_crossing(coords: np.ndarray, profile: np.ndarray, *, from_high: bool = False) -> float:
            c = coords[::-1] if from_high else coords
            p = profile[::-1] if from_high else profile
            for idx in range(len(p) - 1):
                if p[idx] < wl_scan <= p[idx + 1]:
                    frac = (wl_scan - p[idx]) / max(p[idx + 1] - p[idx], 1e-6)
                    return float(c[idx] + frac * (c[idx + 1] - c[idx]))
            return float(c[int(len(c) * 0.30)])

        if partial_coast_edge == "south":
            shore_neg_coord = _find_shore_crossing(ys_f, vals[:, 0], from_high=False)
            shore_pos_coord = _find_shore_crossing(ys_f, vals[:, -1], from_high=False)
        elif partial_coast_edge == "north":
            shore_neg_coord = _find_shore_crossing(ys_f, vals[:, 0], from_high=True)
            shore_pos_coord = _find_shore_crossing(ys_f, vals[:, -1], from_high=True)
        elif partial_coast_edge == "west":
            shore_neg_coord = _find_shore_crossing(xs_f, vals[0, :], from_high=False)
            shore_pos_coord = _find_shore_crossing(xs_f, vals[-1, :], from_high=False)
        else:
            shore_neg_coord = _find_shore_crossing(xs_f, vals[0, :], from_high=True)
            shore_pos_coord = _find_shore_crossing(xs_f, vals[-1, :], from_high=True)

    def _coast_inland_distance(
        wx: np.ndarray,
        wy: np.ndarray,
        *,
        n_macro: np.ndarray,
        n_ridge: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance (HU) inland from the meandering extended coastline + lateral distance."""

        if partial_coast_edge is None:
            z0 = np.zeros_like(wx, dtype=np.float64)
            return z0, z0
        if partial_coast_edge in ("south", "north"):
            side_out = np.maximum(0.0, np.abs(wx) - half_x)
            u_side = np.clip((wx + half_x) / max(2.0 * half_x, 1.0), 0.0, 1.0)
            base_shore = shore_neg_coord * (1.0 - u_side) + shore_pos_coord * u_side
            # Organic curving coves and rocky coastal capes, gently sweeping back toward horizon.
            flank_t = _smoothstep(side_out / 2600.0)
            meander = (
                (n_macro - 0.5) * 5800.0
                + (n_ridge - 0.5) * 2400.0
                + 0.14 * side_out * (0.35 + 0.65 * n_macro)
            ) * flank_t
            if partial_coast_edge == "south":
                coast_line = np.maximum(base_shore + meander, -half_y + 384.0)
                return wy - coast_line, side_out
            coast_line = np.minimum(base_shore - meander, half_y - 384.0)
            return coast_line - wy, side_out
        else:
            side_out = np.maximum(0.0, np.abs(wy) - half_y)
            u_side = np.clip((wy + half_y) / max(2.0 * half_y, 1.0), 0.0, 1.0)
            base_shore = shore_neg_coord * (1.0 - u_side) + shore_pos_coord * u_side
            flank_t = _smoothstep(side_out / 2600.0)
            meander = (
                (n_macro - 0.5) * 5800.0
                + (n_ridge - 0.5) * 2400.0
                + 0.14 * side_out * (0.35 + 0.65 * n_macro)
            ) * flank_t
            if partial_coast_edge == "west":
                coast_line = np.maximum(base_shore + meander, -half_x + 384.0)
                return wx - coast_line, side_out
            coast_line = np.minimum(base_shore - meander, half_x - 384.0)
            return coast_line - wx, side_out

    def _open_sea_weight(
        wx: np.ndarray,
        wy: np.ndarray,
        *,
        edge_z_raw: np.ndarray,
        dist_out: np.ndarray,
        t_edge: np.ndarray,
        n_macro: np.ndarray,
        n_ridge: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(sea_w, coast_inland_hu, side_out_hu)`` with zero clamped-edge leakage past 512 HU."""

        if not open_sea_set or water_level_hu is None:
            z0 = np.zeros_like(wx, dtype=np.float64)
            return z0, z0, z0
        if len(open_sea_set) == 4:
            z0 = np.zeros_like(wx, dtype=np.float64)
            return np.ones_like(wx, dtype=np.float64), z0, z0
        wl = float(water_level_hu)
        if partial_coast_edge is not None:
            coast_inland, side_out = _coast_inland_distance(wx, wy, n_macro=n_macro, n_ridge=n_ridge)
            # Directly seaward of the open-ocean edge stays 100% open ocean immediately at the border.
            if partial_coast_edge == "south":
                direct_sea = _smoothstep(((-half_y + 256.0) - wy) / 256.0)
            elif partial_coast_edge == "north":
                direct_sea = _smoothstep((wy - (half_y - 256.0)) / 256.0)
            elif partial_coast_edge == "west":
                direct_sea = _smoothstep(((-half_x + 256.0) - wx) / 256.0)
            else:
                direct_sea = _smoothstep((wx - (half_x - 256.0)) / 256.0)
            # Within 0..512 HU honor exact border shoreline, then dissolve 100% into 2D coast_inland.
            # Keep every submerged border point (edge_z_raw <= wl) strictly underwater so zero
            # inland elevation ever bleeds into the shallow surf zone at the map corners.
            shore_sea_border = 1.0 - _smoothstep((edge_z_raw - (wl - 8.0)) / 42.0)
            coast_sea_far = 1.0 - _smoothstep((coast_inland + 140.0) / 420.0)
            flank_sea = shore_sea_border * (1.0 - t_edge) + coast_sea_far * t_edge
            return np.maximum(direct_sea, flank_sea), coast_inland, side_out

        # Fallback for 2- or 3-edge open sea layouts.
        weight = np.zeros_like(wx, dtype=np.float64)
        blend_span = 3200.0
        meander = (n_ridge - 0.5) * 1600.0 * _smoothstep(dist_out / 3200.0)
        for edge in open_sea_set:
            if edge == "south":
                t = np.clip(((-half_y + 1200.0 + meander) - wy) / blend_span, 0.0, 1.0)
            elif edge == "north":
                t = np.clip((wy - (half_y - 1200.0 + meander)) / blend_span, 0.0, 1.0)
            elif edge == "east":
                t = np.clip((wx - (half_x - 1200.0 + meander)) / blend_span, 0.0, 1.0)
            else:
                t = np.clip(((-half_x + 1200.0 + meander) - wx) / blend_span, 0.0, 1.0)
            weight = np.maximum(weight, t * t * (3.0 - 2.0 * t))
        shore_sea = (1.0 - _smoothstep((edge_z_raw - (wl - 18.0)) / 120.0)) * (1.0 - t_edge)
        z0 = np.zeros_like(wx, dtype=np.float64)
        return np.maximum(weight, shore_sea), z0, z0

    def _vista_valley_weight(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """0..1 weight for a wide, meandering alpine basin/valley beyond an open canyon pass."""

        if not openings:
            return np.zeros_like(wx, dtype=np.float64)
        n_meander = _smooth_noise_at(
            wx, wy, seed=seed, stream=319, wavelength_hu=8200.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        n_gorge_mid = _smooth_noise_at(
            wx, wy, seed=seed, stream=323, wavelength_hu=3400.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        n_gorge_fine = _smooth_noise_at(
            wx, wy, seed=seed, stream=329, wavelength_hu=1650.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        gorge_crag = (n_gorge_mid - 0.5) * 1850.0 + (n_gorge_fine - 0.5) * 850.0
        weight = np.zeros_like(wx, dtype=np.float64)
        for opening in openings:
            if opening.edge == "north":
                dist_out_edge = np.maximum(0.0, wy - half_y)
                in_side = wy >= half_y - overlap - 64.0
                bend = (
                    2600.0 * np.sin(dist_out_edge / 4200.0)
                    + 1900.0 * (n_meander - 0.5) * _smoothstep(dist_out_edge / 2600.0)
                )
                along = np.abs(wx - (opening.center_hu + bend))
            elif opening.edge == "south":
                dist_out_edge = np.maximum(0.0, -wy - half_y)
                in_side = wy <= -half_y + overlap + 64.0
                bend = (
                    2600.0 * np.sin(dist_out_edge / 4200.0)
                    + 1900.0 * (n_meander - 0.5) * _smoothstep(dist_out_edge / 2600.0)
                )
                along = np.abs(wx - (opening.center_hu - bend))
            elif opening.edge == "east":
                dist_out_edge = np.maximum(0.0, wx - half_x)
                in_side = wx >= half_x - overlap - 64.0
                bend = (
                    2600.0 * np.sin(dist_out_edge / 4200.0)
                    + 1900.0 * (n_meander - 0.5) * _smoothstep(dist_out_edge / 2600.0)
                )
                along = np.abs(wy - (opening.center_hu + bend))
            else:
                dist_out_edge = np.maximum(0.0, -wx - half_x)
                in_side = wx <= -half_x + overlap + 64.0
                bend = (
                    2600.0 * np.sin(dist_out_edge / 4200.0)
                    + 1900.0 * (n_meander - 0.5) * _smoothstep(dist_out_edge / 2600.0)
                )
                along = np.abs(wy - (opening.center_hu - bend))

            jag_ramp = _smoothstep((dist_out_edge - 128.0) / 1100.0)
            width_here = np.maximum(
                opening.half_width_hu * 0.95 + 0.18 * np.minimum(dist_out_edge, 12000.0) + gorge_crag * jag_ramp,
                320.0,
            )
            trans_here = np.maximum(
                (opening.transition_hu * 1.15 + 0.24 * np.minimum(dist_out_edge, 13000.0))
                * (0.65 + 0.70 * n_gorge_mid),
                384.0,
            )
            tw = np.clip((along - width_here) / trans_here, 0.0, 1.0)
            w_factor = 1.0 - tw * tw * (3.0 - 2.0 * tw)
            far_fade = 1.0 - np.clip((dist_out_edge - 8500.0) / 10500.0, 0.0, 1.0) ** 2
            weight = np.maximum(weight, np.where(in_side, w_factor * far_fade, 0.0))
        return weight

    def _safe_border_z(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """Sample border elevation conservatively across vista openings so coarse quads never bridge high."""

        z_center = _sample_field_vectorized(field, wx, wy)
        if not openings:
            return z_center
        z_min = z_center
        for dx, dy in ((-384.0, 0.0), (384.0, 0.0), (0.0, -384.0), (0.0, 384.0)):
            z_min = np.minimum(z_min, _sample_field_vectorized(field, wx + dx, wy + dy))
        valley = _vista_valley_weight(wx, wy)
        return z_center * (1.0 - valley) + z_min * valley

    def eval_elevation(
        wx: np.ndarray, wy: np.ndarray, *, include_tuck: bool = True, apply_strata: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dx_out = np.maximum(0.0, np.abs(wx) - half_x)
        dy_out = np.maximum(0.0, np.abs(wy) - half_y)
        dist_out = np.hypot(dx_out, dy_out)
        # Complete dissolution of 1D clamped border heights into smooth polar macro height within 0..512 HU!
        t_edge = _smoothstep(dist_out / BORDER_DISSOLVE_DIST_HU)

        valley = _vista_valley_weight(wx, wy)
        _radial_t, radial_taper = radial_horizon_falloff(
            wx,
            wy,
            inner_half_x=half_x,
            inner_half_y=half_y,
            outer_half_x=outer_half_x,
            outer_half_y=outer_half_y,
            outer_taper_start=0.66,
            outer_floor=0.26,
        )

        n_macro = _smooth_noise_at(
            wx, wy, seed=seed, stream=301, wavelength_hu=14000.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        n_ridge = _smooth_noise_at(
            wx, wy, seed=seed, stream=307, wavelength_hu=6200.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        n_detail = _smooth_noise_at(
            wx, wy, seed=seed, stream=313, wavelength_hu=2600.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        # Primary asymmetric domain-warped ridged multifractal mountain chains.
        ridged_mf = domain_warped_ridged_multifractal(
            wx,
            wy,
            seed=seed,
            stream=331,
            origin_x=-outer_half_x,
            origin_y=-outer_half_y,
            span_x=span_x,
            span_y=span_y,
            base_wavelength_hu=11600.0,
            octaves=4,
            lacunarity=2.09,
            gain=0.52,
            warp_strength_hu=3500.0,
            asymmetry=0.42,
        )
        # Secondary sharper rock spurs, crags & erosion ribs (strongest in near/mid Ring 1-2).
        ridged_crag = domain_warped_ridged_multifractal(
            wx,
            wy,
            seed=seed,
            stream=359,
            origin_x=-outer_half_x,
            origin_y=-outer_half_y,
            span_x=span_x,
            span_y=span_y,
            base_wavelength_hu=4400.0,
            octaves=3,
            lacunarity=2.12,
            gain=0.48,
            warp_strength_hu=1350.0,
            asymmetry=0.36,
        )
        ridged_detail = 1.0 - np.abs(2.0 * n_detail - 1.0)

        # Sample raw border ONLY where dist_out < 512 HU (t_edge < 1.0); past 512 HU weight is strictly 0.0!
        edge_z_raw = _sample_field_vectorized(field, wx, wy)
        base_edge = _safe_border_z(wx, wy) if openings else edge_z_raw

        # Smooth isotropic polar macro perimeter height (zero 1D rectangle clamping!).
        macro_near = _sample_periodic(macro_dry_ring if open_sea_set else macro_perim_ring, wx, wy)
        macro_far = _sample_periodic(ultra_dry_ring if open_sea_set else ultra_perim_ring, wx, wy)
        far_macro_t = _smoothstep((dist_out - BORDER_DISSOLVE_DIST_HU) / 5600.0)
        macro_ref_z = macro_near * (1.0 - far_macro_t) + macro_far * far_macro_t

        edge_z = base_edge * (1.0 - t_edge) + macro_ref_z * t_edge

        sea_w, coast_inland, side_out = _open_sea_weight(
            wx, wy,
            edge_z_raw=edge_z_raw,
            dist_out=dist_out,
            t_edge=t_edge,
            n_macro=n_macro,
            n_ridge=n_ridge,
        )

        # High-cliff detector: 1 where the map border is a tall rock cliff wall well above the playable
        # floor (Canyon rims, Coast inland cliffs, Highlands/Mesa rims); 0 in low flat vista valleys,
        # low coastal beaches/meadows, open sea, and flat synthetic heightfields.
        cliff_above_floor = edge_z - floor_ref_z
        high_cliff_w = _smoothstep((cliff_above_floor - 320.0) / 340.0) * (1.0 - valley) * (1.0 - sea_w)

        # Hidden Lip ("Verdeckte Horizont-Naht"):
        # Applied ONLY locally in low flat vista openings / low coastal meadows (high_cliff_w == 0)
        # where the player can look across low terrain toward the 1:16 seam. High rock cliffs
        # weld flush (eff_lip_drop == 0) and continue directly upward as mountain massifs.
        lip_drop = float(settings.hidden_lip_drop_hu)
        lip_trough = float(settings.hidden_lip_trough_hu)
        if open_sea_set and water_level_hu is not None:
            dry_lip_w = _smoothstep((edge_z_raw - (float(water_level_hu) - 8.0)) / 56.0) * (1.0 - t_edge) + (1.0 - sea_w) * t_edge
            eff_lip_drop = lip_drop * dry_lip_w * (1.0 - high_cliff_w)
        else:
            eff_lip_drop = lip_drop * (1.0 - high_cliff_w)

        if include_tuck:
            tuck_depth = np.maximum(0.0, np.minimum(half_x - np.abs(wx), half_y - np.abs(wy)))
            tuck_t = _smoothstep(tuck_depth / max(overlap, 1.0)) if overlap > 0.0 else np.zeros_like(dist_out)
            inner_seam = float(settings.inner_offset_hu) * tuck_t + (-eff_lip_drop) * (1.0 - tuck_t)
            trough_release = _smoothstep((dist_out - max(lip_trough * 0.45, 192.0)) / max(lip_trough * 1.15, 512.0))
            trough_dip = (
                -14.0
                * np.sin(np.pi * np.clip(dist_out / max(lip_trough, 256.0), 0.0, 1.0))
                * (eff_lip_drop / max(lip_drop, 1.0))
                if lip_drop > 0.0
                else 0.0
            )
            outer_seam = (-eff_lip_drop + trough_dip) * (1.0 - trough_release)
            seam_offset = np.where(dist_out <= 0.0, inner_seam, outer_seam)
        else:
            seam_offset = np.zeros_like(dist_out)

        # Mountain silhouette: dramatic interlocking alpine chains, diagonal spurs, and deep
        # winding valleys/cols between peaks (NEVER a uniform 48-degree rectangular dam wall!).
        far_detail_damp = 1.0 - 0.50 * _smoothstep((dist_out - 8500.0) / 11000.0)
        # Secondary diagonal massif-cluster mask creates distinct mountain groups & passes.
        n_group = _smooth_noise_at(
            wx + (n_ridge - 0.5) * 3200.0,
            wy + (n_macro - 0.5) * 3200.0,
            seed=seed,
            stream=367,
            wavelength_hu=11500.0,
            origin_x=-outer_half_x - 3200.0,
            origin_y=-outer_half_y - 3200.0,
            span_x=span_x + 6400.0,
            span_y=span_y + 6400.0,
        )
        chain_mask = _smoothstep((0.52 * n_group + 0.48 * ridged_mf - 0.24) / 0.54)
        peak_spine = np.power(np.clip(ridged_mf, 0.0, 1.0), 1.32)
        crag_spine = np.power(np.clip(ridged_crag, 0.0, 1.0), 1.22)
        silhouette = (
            0.56 * peak_spine * (0.28 + 0.72 * chain_mask)
            + 0.32 * crag_spine * (0.30 + 0.70 * chain_mask) * far_detail_damp
            + 0.12 * (ridged_detail ** 1.25) * (0.32 + 0.68 * chain_mask)
        )
        # Balanced alpine gain: peaks soar +2600..+4600 HU above rim at realistic 22-34 deg mountain slopes.
        ridge_gain = 1.20

        # Equal-HU rounded-corner outward distance (identical HU scale on North, South, East, AND West,
        # with smooth circular corner arcs -> ZERO 45-degree corner miters and ZERO 1.4x north compression!).
        fillet_r = 0.36 * min(half_x, half_y)
        # Domain-warp the query point smoothly past the border so mountain fronts meander organically.
        warp_ramp = _smoothstep(dist_out / 3000.0)
        q_wx = wx + (n_macro - 0.5) * 3800.0 * warp_ramp + (n_ridge - 0.5) * 1800.0 * warp_ramp
        q_wy = wy + (n_ridge - 0.5) * 3800.0 * warp_ramp - (n_macro - 0.5) * 1800.0 * warp_ramp
        rqx = np.maximum(0.0, np.abs(q_wx) - (half_x - fillet_r))
        rqy = np.maximum(0.0, np.abs(q_wy) - (half_y - fillet_r))
        rounded_out = np.maximum(0.0, np.hypot(rqx, rqy) - fillet_r)
        org_dist = dist_out * (1.0 - warp_ramp) + np.maximum(rounded_out, dist_out * 0.42) * warp_ramp

        # Organic onset distance: behind high rock cliffs, rocky mountain spurs climb right out
        # of the cliff rim (eliminating any green moat behind Canyon or Coast cliffs!) while still
        # letting organic diagonal alpine cols weave between neighboring peaks.
        spur_advance = _smoothstep((0.55 * ridged_crag + 0.45 * chain_mask - 0.18) / 0.44)
        low_rise_start = max(lip_trough, 768.0) + 1500.0 * (0.55 * n_macro + 0.45 * (1.0 - spur_advance))
        cliff_rise_start = 0.0 + (480.0 if open_sea_set else 320.0) * (1.0 - spur_advance) + (260.0 if open_sea_set else 180.0) * (1.0 - n_group)
        rise_start = low_rise_start * (1.0 - high_cliff_w) + cliff_rise_start * high_cliff_w
        rise_span = 9000.0 * (1.0 - high_cliff_w) + (6200.0 if open_sea_set else 5400.0) * high_cliff_w
        rise = _smoothstep((org_dist - rise_start) / rise_span)

        # Near-rim rocky massif shoulders: continuous, organically-warped rising mountain flanks
        # directly behind high cliff rims (zero flat green shelf and zero rectangular ridge crease!).
        # Modulate ramp span with 2D crag noise so the shoulder onset weaves naturally in 2D instead
        # of tracing a straight rectangular frame around the map.
        shoulder_span = (2600.0 if open_sea_set else 2100.0) * (0.72 + 0.56 * (1.0 - spur_advance))
        shoulder_t = _smoothstep(org_dist / shoulder_span)
        near_spur_form = 0.50 * crag_spine + 0.36 * peak_spine + 0.14 * ridged_detail
        # Ensure even gentle cols between spurs climb softly (+280..+420 HU) rather than staying a flat shelf.
        cliff_massif_lift = (
            high_cliff_w
            * shoulder_t
            * radial_taper
            * ((360.0 if open_sea_set else 460.0) + (1650.0 if open_sea_set else 2150.0) * (0.36 + 0.64 * spur_advance) * near_spur_form)
        )

        # Vista valley floor continues seamlessly from the pass saddle without a vertical step at the border.
        valley_floor_z = np.minimum(macro_near, floor_ref_z + 320.0) - 70.0 + 150.0 * (n_macro - 0.5)
        valley_drop = -110.0 * valley * _smoothstep((dist_out - 256.0) / 3600.0) * (1.0 - 0.40 * n_detail)

        if partial_coast_edge is not None and water_level_hu is not None:
            wl = float(water_level_hu)
            # Along lateral coastlines, rocky headlands alternate with sandy bays right behind the surf,
            # while inland coastal mountains connect directly & seamlessly to the map's inland cliffs.
            headland_w = _smoothstep((0.52 * ridged_crag + 0.48 * n_macro - 0.34) / 0.36)
            shore_rise = _smoothstep(np.maximum(coast_inland, 0.0) / (1550.0 * (1.0 - 0.55 * headland_w) + 420.0))
            coastal_bluff_z = wl + 18.0 + (110.0 + 380.0 * headland_w + 180.0 * ridged_crag) * shore_rise
            inland_mtn_t = np.maximum(
                _smoothstep((coast_inland - 520.0 + 900.0 * (n_group - 0.5)) / 3600.0),
                high_cliff_w,
            )
            inland_anchor_t = np.maximum(
                _smoothstep((coast_inland - 420.0) / 2800.0),
                high_cliff_w,
            )
            # Immediate coastal-bluff anchor right at the low beach flank (even at dist_out = 0..256 HU)
            # so inland cliff height (macro_dry_ring) NEVER bleeds into low sandy beaches or surf!
            low_shore_zone = (1.0 - inland_anchor_t) * (1.0 - high_cliff_w)
            flank_far_t = np.maximum(_smoothstep(side_out / 1600.0) * (1.0 - high_cliff_w), low_shore_zone)
            inland_ref_z = np.maximum(macro_ref_z, anchor_border_z * 0.85)
            effective_anchor_z = (
                macro_ref_z * (1.0 - flank_far_t)
                + (coastal_bluff_z * (1.0 - inland_anchor_t) + inland_ref_z * inland_anchor_t) * flank_far_t
            )
            # Mild alpine cols ONLY well into the distant mountain range (never a flat moat near the rim!).
            coast_col = -180.0 * _smoothstep((org_dist - 3800.0) / 4200.0) * (1.0 - chain_mask) * (1.0 - spur_advance) * inland_mtn_t
            target_anchor_z = (effective_anchor_z + coast_col) * (1.0 - valley) + valley_floor_z * valley
            base_z = edge_z * (1.0 - t_edge) + target_anchor_z * t_edge + seam_offset + valley_drop
            coastal_rise = rise * inland_mtn_t
            mountains = (
                settings.ridge_height_hu
                * ridge_gain
                * (coastal_rise ** 1.12)
                * radial_taper
                * silhouette
                * (1.0 - 0.72 * valley)
            )
            z = base_z + cliff_massif_lift * inland_mtn_t + mountains
        else:
            # Enclosed mountain ranges (Canyon / Highlands / Mesa):
            # High cliffs stay elevated at macro_ref_z and rise directly into rugged stepped rock
            # spurs, with natural alpine cols/valleys weaving only between distant peaks (zero green moat).
            col_relief = -220.0 * _smoothstep((org_dist - 3800.0) / 4400.0) * (1.0 - chain_mask) * (1.0 - spur_advance)
            target_anchor_z = (macro_ref_z + col_relief) * (1.0 - valley) + valley_floor_z * valley
            base_z = edge_z * (1.0 - t_edge) + target_anchor_z * t_edge + seam_offset + valley_drop
            mountains = (
                settings.ridge_height_hu
                * ridge_gain
                * (rise ** 1.12)
                * radial_taper
                * silhouette
                * (1.0 - 0.72 * valley)
            )
            z = base_z + cliff_massif_lift + mountains

        # Unified geological rock stratification & crag/erosion flutes (matching main map cliffs!).
        # Strictly 0 at dist_out <= 128 HU so border welds stay exact, ramping organically over
        # 128..1400 HU (modulated by 2D noise so NO rectangular terrace step outlines the map box!).
        if apply_strata:
            organic_onset = 950.0 + 700.0 * (1.0 - spur_advance)
            strata_dist_w = _smoothstep((dist_out - 128.0) / organic_onset) * (1.0 - 0.50 * _smoothstep((dist_out - 8500.0) / 9500.0))
            strata_elev_w = _smoothstep((z - (floor_ref_z + 240.0)) / 320.0)
            dry_rock_zone = strata_elev_w * (1.0 - sea_w) * (1.0 - 0.85 * valley)

            # Zero-mean crisp mid-scale crags & erosion chutes carved into near/mid mountain slopes.
            crag_dist_w = _smoothstep((dist_out - 128.0) / (organic_onset * 1.15)) * (1.0 - 0.65 * _smoothstep((dist_out - 7000.0) / 9000.0))
            erosion_chute = np.power(np.clip(1.0 - ridged_detail, 0.0, 1.0), 1.65)
            z = z + crag_dist_w * dry_rock_zone * ((ridged_crag - 0.44) * 420.0 - (erosion_chute - 0.30) * 165.0)

            # Sedimentary/metamorphic stepped rock ledges (same tilted terrace law as canyon.py / coast.py),
            # concentrated on actual rising mountain flanks (rise + shoulder_t) so flat benches never snap.
            strata_step = 320.0
            strata_drift = (n_macro - 0.5) * 320.0 + (n_ridge - 0.5) * 180.0
            s_level = (z + strata_drift) / strata_step
            s_base = np.floor(s_level)
            s_t = np.clip((s_level - s_base - 0.22) / 0.56, 0.0, 1.0)
            z_strata = (s_base + s_t * s_t * (3.0 - 2.0 * s_t)) * strata_step - strata_drift
            slope_activity = np.clip(0.35 + 0.65 * np.maximum(rise, shoulder_t * high_cliff_w), 0.0, 1.0)
            strata_strength = (0.34 if open_sea_set else 0.46) * strata_dist_w * dry_rock_zone * slope_activity
            z = z * (1.0 - strata_strength) + z_strata * strata_strength

        # Open-ocean seabed & distant archipelago silhouettes:
        # Match main map's deep seabed elevation seamlessly across the border (zero shallow sandbar
        # ridge or rectangular depth glow in the ocean!).
        if open_sea_set and water_level_hu is not None:
            wl = float(water_level_hu)
            all_ocean = len(open_sea_set) == 4
            near_seabed_z = np.minimum(base_edge + seam_offset, wl - 12.0 * _smoothstep(dist_out / 384.0))
            if all_ocean:
                # Match ISLANDS_SEABED_MIN_HU (~48 HU -> depth ~232 HU) smoothly with zero border bump.
                deep_seabed = wl - 234.0
                seabed_target = near_seabed_z * (1.0 - t_edge) + deep_seabed * t_edge
                far_band = _smoothstep((dist_out - 8800.0) / 6200.0) * radial_taper
                isle_n = _smooth_noise_at(
                    wx, wy, seed=seed, stream=337, wavelength_hu=8200.0,
                    origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
                )
                isle_warp = _smooth_noise_at(
                    wx, wy, seed=seed, stream=349, wavelength_hu=4600.0,
                    origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
                )
                isle_field = 0.68 * isle_n + 0.32 * isle_warp
                isle_t = np.clip((isle_field - 0.69) / 0.22, 0.0, 1.0)
                volcanic_profile = np.power(isle_t, 1.65) * (0.35 + 0.65 * (ridged_mf ** 1.45) * (0.60 + 0.40 * ridged_detail))
                peak_amp = 1350.0 + 0.16 * settings.ridge_height_hu
                ocean_z = seabed_target + volcanic_profile * far_band * peak_amp
            elif partial_coast_edge is not None:
                # Match coast.py's exact coastal shelf profile (24 HU at surf -> 224 HU deep ocean)
                # so ocean depth flows seamlessly from the main map into the horizon with zero box line!
                shelf_t = _smoothstep(np.maximum(-coast_inland, 0.0) / 2200.0)
                shelf_z = wl - (24.0 + 202.0 * np.power(shelf_t, 0.85))
                seabed_target = near_seabed_z * (1.0 - t_edge) + shelf_z * t_edge
                ocean_z = seabed_target
            else:
                deep_seabed = wl - 228.0
                ocean_z = near_seabed_z * (1.0 - t_edge) + deep_seabed * t_edge
            z = z * (1.0 - sea_w) + ocean_z * sea_w
            if not all_ocean:
                z = np.where(sea_w >= 0.90, np.minimum(z, wl - 12.0), z)

        return z, rise, ridged_mf, ridged_crag, valley, n_detail, sea_w, high_cliff_w

    def eval_gradient_and_curvature(
        wx: np.ndarray, wy: np.ndarray, *, step: float = 224.0, apply_strata: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zc = eval_elevation(wx, wy, include_tuck=False, apply_strata=apply_strata)[0]
        zx1 = eval_elevation(wx + step, wy, include_tuck=False, apply_strata=apply_strata)[0]
        zx0 = eval_elevation(wx - step, wy, include_tuck=False, apply_strata=apply_strata)[0]
        zy1 = eval_elevation(wx, wy + step, include_tuck=False, apply_strata=apply_strata)[0]
        zy0 = eval_elevation(wx, wy - step, include_tuck=False, apply_strata=apply_strata)[0]
        gx = (zx1 - zx0) / (2.0 * step)
        gy = (zy1 - zy0) / (2.0 * step)
        laplacian = (zx1 + zx0 + zy1 + zy0 - 4.0 * zc) / (step * step)
        return gx, gy, laplacian

    def eval_slope_degrees(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        gx, gy, _lap = eval_gradient_and_curvature(wx, wy)
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    def eval_convexity_hu(wx: np.ndarray, wy: np.ndarray, *, step: float) -> np.ndarray:
        """Positive = convex ridge crest / peak above neighbors; negative = concave basin/valley."""

        zc = eval_elevation(wx, wy, include_tuck=False)[0]
        zx1 = eval_elevation(wx + step, wy, include_tuck=False)[0]
        zx0 = eval_elevation(wx - step, wy, include_tuck=False)[0]
        zy1 = eval_elevation(wx, wy + step, include_tuck=False)[0]
        zy0 = eval_elevation(wx, wy - step, include_tuck=False)[0]
        return zc - 0.25 * (zx1 + zx0 + zy1 + zy0)

    def eval_elevation_alpha_and_normals(
        wx: np.ndarray, wy: np.ndarray, *, grad_step: float = 224.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z, _rise, ridged, ridged_crag, valley, n_detail, sea_w, high_cliff_w = eval_elevation(wx, wy)
        gx, gy, laplacian = eval_gradient_and_curvature(wx, wy, step=grad_step, apply_strata=True)
        # Also evaluate un-stratified macro slope so sedimentary terrace ledges keep crisp 3D
        # lighting normals WITHOUT painting horizontal green grass zebra stripes on every ledge!
        gx_m, gy_m, lap_m = eval_gradient_and_curvature(wx, wy, step=max(grad_step, 320.0), apply_strata=False)
        slope_deg_detail = np.degrees(np.arctan(np.hypot(gx, gy)))
        slope_deg_macro = np.degrees(np.arctan(np.hypot(gx_m, gy_m)))
        slope_deg = np.maximum(slope_deg_macro, 0.72 * slope_deg_detail)
        eff_lap = np.minimum(laplacian, lap_m)

        nx = -gx
        ny = -gy
        nz = np.ones_like(z)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        normals = np.stack((nx * inv, ny * inv, nz * inv), axis=-1).astype(np.float32)

        dx_out = np.maximum(0.0, np.abs(wx) - half_x)
        dy_out = np.maximum(0.0, np.abs(wy) - half_y)
        dist_out = np.hypot(dx_out, dy_out)

        # Unified slope-driven rock-vs-grass blend matching main-map cliffs 1:1!
        # Gentle benches, plateau shoulders & alpine meadows share the exact same lush grass as the
        # main map's cliff tops, while steep stratified mountain faces & sharp arêtes expose crisp rock.
        # NO rectangular forced-rock band outside the border (zero picture-frame tiling!).
        slope_rock = _smoothstep((slope_deg - 15.0) / 14.0)
        crest_rock = _smoothstep((-eff_lap - 2.2e-5) / 1.2e-4) * 0.44
        rel_h = np.clip((z - anchor_border_z) / max(settings.ridge_height_hu * 0.56, 1.0), 0.0, 1.0)
        alt_rock = _smoothstep((rel_h - 0.30) / 0.38) * 0.46
        rock_vein = _smoothstep((ridged_crag - 0.38) / 0.38) * 0.24 * _smoothstep((slope_deg - 9.0) / 12.0)

        if open_sea_set:
            coast_slope_rock = _smoothstep((slope_deg - 19.0) / 16.0)
            coast_rock_vein = _smoothstep((ridged_crag - 0.42) / 0.38) * 0.20 * _smoothstep((slope_deg - 14.0) / 13.0)
            base_rock = np.clip(
                0.94 * coast_slope_rock
                + crest_rock * (0.18 + 0.82 * coast_slope_rock)
                + alt_rock * (0.28 + 0.72 * coast_slope_rock)
                + coast_rock_vein,
                0.0,
                1.0,
            )
            # Keep Ring-1 coastal transitions softly blended below 250 on low shores, full rock on steep inland peaks.
            low_near_cap = 0.94 + 0.06 * _smoothstep((dist_out - 512.0) / 768.0)
            base_rock = np.minimum(base_rock, low_near_cap)
            if water_level_hu is not None:
                shore_dry = _smoothstep((z - (float(water_level_hu) + 52.0)) / 88.0)
                rock_factor = base_rock * shore_dry * (1.0 - 0.90 * sea_w * (1.0 - coast_slope_rock))
            else:
                rock_factor = base_rock
        else:
            # Exact alpha=1.0 ONLY on the tucked inner seam strictly inside the map (dist_out <= 0.0)
            # so zero flat rectangular brown picture-frame outlines the 22k x 16k border!
            tuck_inside = (dist_out <= 1e-3).astype(np.float64) * (1.0 - valley)
            terrain_rock = np.clip(
                0.04
                + 0.94 * slope_rock
                + crest_rock * (0.34 + 0.66 * slope_rock)
                + alt_rock * (0.38 + 0.62 * slope_rock)
                + rock_vein
                - 0.24 * valley,
                0.02,
                1.0,
            )
            rock_factor = np.maximum(tuck_inside, terrain_rock)
        alpha = np.round(np.clip(rock_factor, 0.0, 1.0) * 255.0).astype(np.uint8)
        return z, alpha, normals

    return _RingEvalContext(
        half_x=half_x,
        half_y=half_y,
        in_x=in_x,
        in_y=in_y,
        outer_half_x=outer_half_x,
        outer_half_y=outer_half_y,
        x_edges=x_edges,
        y_edges=y_edges,
        n_rings=n_rings,
        anchor_border_z=anchor_border_z,
        floor_ref_z=floor_ref_z,
        open_sea_set=open_sea_set,
        eval_elevation=eval_elevation,
        eval_gradient_and_curvature=eval_gradient_and_curvature,
        eval_slope_degrees=eval_slope_degrees,
        eval_convexity_hu=eval_convexity_hu,
        eval_elevation_alpha_and_normals=eval_elevation_alpha_and_normals,
    )


def _subdivision_counts(edges: np.ndarray, *, inner_start: int, inner_stop: int) -> tuple[int, ...]:
    """Return per-band quad subdivision counts so preview meshes stay ~1:1 square & watertight."""

    counts: list[int] = []
    n_bands = len(edges) - 1
    for idx in range(n_bands):
        span = float(edges[idx + 1] - edges[idx])
        if inner_start <= idx < inner_stop:
            # Inner segments (~1500 HU): ~320-390 HU quads (matches Ring-1/2 spacing).
            n = max(4, min(6, int(round(span / 320.0))))
        else:
            ring_dist = max(inner_start - idx, idx - inner_stop + 1)
            if ring_dist == 1:
                # Ring 1 (1024 HU): exact 256 HU step so border vertex lands directly on ±half_x/y.
                n = 4
            elif ring_dist == 2:
                # Ring 2 (~5120 HU): ~320 HU quads (16 segments -> isotropic with inner segments!).
                n = max(8, min(18, int(round(span / 320.0))))
            else:
                # Ring 3 (~16384 HU): ~820 HU quads (20 segments -> smooth alpine horizon, zero noodles!).
                n = max(10, min(22, int(round(span / 820.0))))
        counts.append(n)
    return tuple(counts)


def build_skybox_ring_preview_patches(
    field: HeightField,
    *,
    seed: int,
    settings: SkyboxRingSettings = SkyboxRingSettings(),
    openings: tuple[VistaOpening, ...] = (),
    water_level_hu: float | None = None,
    open_water_edges: tuple[str, ...] = (),
) -> tuple[SkyboxRingResult, tuple[SkyboxPreviewPatch, ...]]:
    """Return ``(ring_result, preview_patches)`` evaluated from the exact same heightfield.

    ``ring_result`` holds the canonical 5x5 power-2 VMF tiles + clustered skybox props, while
    ``preview_patches`` evaluates the exact same deterministic surface on an isotropic,
    T-junction-free subdivided grid so near/mid mountains show crisp rock stratification and
    zero stretched-quad striping in the 3D viewport.
    """

    ctx = _build_ring_eval_context(
        field,
        seed=seed,
        settings=settings,
        openings=openings,
        water_level_hu=water_level_hu,
        open_water_edges=open_water_edges,
    )
    ring = _assemble_ring_result(ctx, field, seed=seed, settings=settings, water_level_hu=water_level_hu)

    cols_total = len(ctx.x_edges) - 1
    rows_total = len(ctx.y_edges) - 1
    inner_col_start = ctx.n_rings
    inner_col_stop = ctx.n_rings + settings.inner_segments_x
    inner_row_start = ctx.n_rings
    inner_row_stop = ctx.n_rings + settings.inner_segments_y

    sub_x = _subdivision_counts(ctx.x_edges, inner_start=inner_col_start, inner_stop=inner_col_stop)
    sub_y = _subdivision_counts(ctx.y_edges, inner_start=inner_row_start, inner_stop=inner_row_stop)

    patches: list[SkyboxPreviewPatch] = []
    for row in range(rows_total):
        y0, y1 = float(ctx.y_edges[row]), float(ctx.y_edges[row + 1])
        ys = np.linspace(y0, y1, sub_y[row] + 1)
        for col in range(cols_total):
            if inner_col_start <= col < inner_col_stop and inner_row_start <= row < inner_row_stop:
                continue
            dx_ring = max(inner_col_start - col, col - inner_col_stop + 1, 0)
            dy_ring = max(inner_row_start - row, row - inner_row_stop + 1, 0)
            ring_index = max(dx_ring, dy_ring)

            x0, x1 = float(ctx.x_edges[col]), float(ctx.x_edges[col + 1])
            xs = np.linspace(x0, x1, sub_x[col] + 1)
            grid_x, grid_y = np.meshgrid(xs, ys)
            # Continuous uniform grad_step across shared edges guarantees identical edge normals.
            heights, alpha_u8, normals = ctx.eval_elevation_alpha_and_normals(grid_x, grid_y, grad_step=192.0)
            patches.append(
                SkyboxPreviewPatch(
                    col=col,
                    row=row,
                    ring_index=ring_index,
                    xs_hu=xs,
                    ys_hu=ys,
                    heights_hu=heights,
                    alpha_0_1=(alpha_u8.astype(np.float32) * np.float32(1.0 / 255.0)),
                    normals=normals,
                )
            )
    return ring, tuple(patches)


def _assemble_ring_result(
    ctx: _RingEvalContext,
    field: HeightField,
    *,
    seed: int,
    settings: SkyboxRingSettings,
    water_level_hu: float | None,
) -> SkyboxRingResult:
    tiles: list[SkyboxRingTile] = []
    min_z = math.inf
    max_z = -math.inf
    cols_total = len(ctx.x_edges) - 1
    rows_total = len(ctx.y_edges) - 1
    inner_col_start = ctx.n_rings
    inner_col_stop = ctx.n_rings + settings.inner_segments_x
    inner_row_start = ctx.n_rings
    inner_row_stop = ctx.n_rings + settings.inner_segments_y

    for row in range(rows_total):
        for col in range(cols_total):
            if inner_col_start <= col < inner_col_stop and inner_row_start <= row < inner_row_stop:
                continue
            dx_ring = max(inner_col_start - col, col - inner_col_stop + 1, 0)
            dy_ring = max(inner_row_start - row, row - inner_row_stop + 1, 0)
            ring_index = max(dx_ring, dy_ring)

            x0, x1 = float(ctx.x_edges[col]), float(ctx.x_edges[col + 1])
            y0, y1 = float(ctx.y_edges[row]), float(ctx.y_edges[row + 1])
            xs = np.linspace(x0, x1, 5)
            ys = np.linspace(y0, y1, 5)
            grid_x, grid_y = np.meshgrid(xs, ys)
            heights, alpha, normals = ctx.eval_elevation_alpha_and_normals(grid_x, grid_y, grad_step=224.0)
            min_z = min(min_z, float(heights.min()))
            max_z = max(max_z, float(heights.max()))
            tiles.append(
                SkyboxRingTile(
                    col=col,
                    row=row,
                    ring_index=ring_index,
                    min_x_hu=x0,
                    max_x_hu=x1,
                    min_y_hu=y0,
                    max_y_hu=y1,
                    heights_hu=heights,
                    alpha_0_255=alpha,
                    normals=normals,
                )
            )

    # Natural, dense valley / forest-edge tree clusters (NEVER uniformly peppered across open grass,
    # NEVER on steep rock faces or sharp crests, and NEVER in or near water!).
    prelim_ring = SkyboxRingResult(
        tiles=tuple(tiles),
        inner_half_x_hu=ctx.in_x,
        inner_half_y_hu=ctx.in_y,
        outer_half_x_hu=ctx.outer_half_x,
        outer_half_y_hu=ctx.outer_half_y,
        min_z_hu=min_z,
        max_z_hu=max_z,
        props=(),
    )
    props = _generate_clustered_skybox_trees(
        ctx,
        prelim_ring,
        tiles=tiles,
        seed=seed,
        settings=settings,
        water_level_hu=water_level_hu,
    )

    return SkyboxRingResult(
        tiles=tuple(tiles),
        inner_half_x_hu=ctx.in_x,
        inner_half_y_hu=ctx.in_y,
        outer_half_x_hu=ctx.outer_half_x,
        outer_half_y_hu=ctx.outer_half_y,
        min_z_hu=min_z,
        max_z_hu=max_z,
        props=tuple(props),
    )


def _generate_clustered_skybox_trees(
    ctx: _RingEvalContext,
    ring_geom: SkyboxRingResult,
    *,
    tiles: list[SkyboxRingTile],
    seed: int,
    settings: SkyboxRingSettings,
    water_level_hu: float | None,
) -> list[SkyboxPropPlacement]:
    """Place outer skybox conifers only in dense, organic valley/forest-edge groves."""

    rng = _rng(int(seed), 353)
    max_tree_dist = float(settings.ring_widths_hu[0]) + (
        float(settings.ring_widths_hu[1]) * 0.85 if len(settings.ring_widths_hu) > 1 else 0.0
    )
    max_tree_z = ctx.anchor_border_z + 0.36 * float(settings.ridge_height_hu)
    wl = float(water_level_hu) if water_level_hu is not None else None

    # 1. Sample candidate grove seed sites across Ring 1-2 foothills & valleys.
    seed_xy: list[tuple[float, float]] = []
    for tile in tiles:
        if tile.ring_index > 2:
            continue
        n_samp = 6 if tile.ring_index == 1 else 9
        for _ in range(n_samp):
            px = tile.min_x_hu + float(rng.random()) * (tile.max_x_hu - tile.min_x_hu)
            py = tile.min_y_hu + float(rng.random()) * (tile.max_y_hu - tile.min_y_hu)
            dist = math.hypot(max(0.0, abs(px) - ctx.half_x), max(0.0, abs(py) - ctx.half_y))
            if dist < 384.0 or dist > max_tree_dist:
                continue
            seed_xy.append((px, py))

    if not seed_xy:
        return []

    sx = np.array([p[0] for p in seed_xy], dtype=np.float64)
    sy = np.array([p[1] for p in seed_xy], dtype=np.float64)
    sz, _rise, _rmf, _rcrag, sval, _ndet, ssea, _shc = ctx.eval_elevation(sx, sy)
    _sz2, salpha, _snorm = ctx.eval_elevation_alpha_and_normals(sx, sy)
    sslope = ctx.eval_slope_degrees(sx, sy)
    sconv = ctx.eval_convexity_hu(sx, sy, step=384.0)
    sconv_mid = ctx.eval_convexity_hu(sx, sy, step=768.0)

    # Prefer sheltered valley pockets, vista margins, and concave woodland foothills (NOT open flat lawns or peaks).
    # Forest-edge affinity peaks around gentle-to-moderate slopes (5..16 deg) or inside concave hollows/valleys.
    foothill_bonus = np.abs(sslope - 9.5) * 0.65
    valley_bonus = -14.0 * sval
    hollow_bonus = np.clip(sconv, -40.0, 40.0) * 0.55
    score = foothill_bonus + valley_bonus + hollow_bonus + rng.random(len(seed_xy)) * 8.0
    order = np.argsort(score)

    grove_centers: list[tuple[float, float, float]] = []  # (gx, gy, radius_hu)
    target_groves = 15
    grove_min_sep = 2300.0
    for idx in order:
        if len(grove_centers) >= target_groves:
            break
        ii = int(idx)
        px, py, pz = float(sx[ii]), float(sy[ii]), float(sz[ii])
        if wl is not None and (pz < wl + 128.0 or float(ssea[ii]) > 0.01):
            continue
        if float(sslope[ii]) > 18.0 or pz > max_tree_z:
            continue
        if float(sconv[ii]) > 8.0 or float(sconv_mid[ii]) > 22.0:
            continue
        if int(salpha[ii]) > 135:
            continue
        if any(math.hypot(px - gx, py - gy) < grove_min_sep for gx, gy, _gr in grove_centers):
            continue
        grove_r = float(rng.uniform(440.0, 920.0))
        grove_centers.append((px, py, grove_r))

    if not grove_centers:
        # Fallback: relax slightly for flat synthetic test worlds so skybox props still form a cluster.
        for idx in order:
            if len(grove_centers) >= 6:
                break
            ii = int(idx)
            px, py, pz = float(sx[ii]), float(sy[ii]), float(sz[ii])
            if wl is not None and (pz < wl + 96.0 or float(ssea[ii]) > 0.02):
                continue
            if float(sslope[ii]) > SKYBOX_PROP_MAX_SLOPE_DEGREES or pz > max_tree_z:
                continue
            if float(sconv[ii]) > SKYBOX_PROP_MAX_CONVEXITY_HU or float(sconv_mid[ii]) > SKYBOX_PROP_MAX_CONVEXITY_HU * 2.2:
                continue
            if any(math.hypot(px - gx, py - gy) < 1800.0 for gx, gy, _gr in grove_centers):
                continue
            grove_centers.append((px, py, float(rng.uniform(420.0, 820.0))))

    if not grove_centers:
        return []

    # 2. Spawn dense, natural multi-tree clusters around each selected grove center.
    cand_x: list[float] = []
    cand_y: list[float] = []
    for gx, gy, grove_r in grove_centers:
        # Slightly elliptical organic grove footprint oriented along a deterministic local angle.
        ang = float(rng.uniform(0.0, math.pi))
        ca, sa = math.cos(ang), math.sin(ang)
        elong = float(rng.uniform(1.25, 1.85))
        attempts = int(rng.integers(18, 30))
        for _ in range(attempts):
            # Concentrated near grove core with ragged woodland fringe.
            r_norm = math.sqrt(float(rng.random())) * (0.45 + 0.55 * float(rng.random()))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            lx = r_norm * grove_r * elong * math.cos(theta)
            ly = r_norm * grove_r * math.sin(theta)
            px = gx + lx * ca - ly * sa
            py = gy + lx * sa + ly * ca
            if abs(px) >= ctx.outer_half_x - 256.0 or abs(py) >= ctx.outer_half_y - 256.0:
                continue
            dist = math.hypot(max(0.0, abs(px) - ctx.half_x), max(0.0, abs(py) - ctx.half_y))
            if dist < 320.0 or dist > max_tree_dist + 400.0:
                continue
            cand_x.append(px)
            cand_y.append(py)

    if not cand_x:
        return []

    cx = np.array(cand_x, dtype=np.float64)
    cy = np.array(cand_y, dtype=np.float64)
    cz, _r, _rmf, _rcr, _val, _nd, csea, _hc = ctx.eval_elevation(cx, cy)
    _cz2, calpha, _cnorm = ctx.eval_elevation_alpha_and_normals(cx, cy)
    cslope = ctx.eval_slope_degrees(cx, cy)
    cconv_near = ctx.eval_convexity_hu(cx, cy, step=384.0)
    cconv_mid = ctx.eval_convexity_hu(cx, cy, step=768.0)

    # Also verify against the discrete 5x5 tile surface so 100% of placed trees pass filter_skybox_props.
    h1 = 384.0
    h2 = 768.0
    dz_c = ring_geom.sample_heights(cx, cy)
    dz_xp1 = ring_geom.sample_heights(cx + h1, cy)
    dz_xm1 = ring_geom.sample_heights(cx - h1, cy)
    dz_yp1 = ring_geom.sample_heights(cx, cy + h1)
    dz_ym1 = ring_geom.sample_heights(cx, cy - h1)
    dz_xp2 = ring_geom.sample_heights(cx + h2, cy)
    dz_xm2 = ring_geom.sample_heights(cx - h2, cy)
    dz_yp2 = ring_geom.sample_heights(cx, cy + h2)
    dz_ym2 = ring_geom.sample_heights(cx, cy - h2)
    disc_gx = (dz_xp1 - dz_xm1) / (2.0 * h1)
    disc_gy = (dz_yp1 - dz_ym1) / (2.0 * h1)
    disc_slope = np.degrees(np.arctan(np.hypot(disc_gx, disc_gy)))
    disc_conv_near = dz_c - 0.25 * (dz_xp1 + dz_xm1 + dz_yp1 + dz_ym1)
    disc_conv_mid = dz_c - 0.25 * (dz_xp2 + dz_xm2 + dz_yp2 + dz_ym2)

    if wl is not None:
        # Strict shoreline clearance: center AND all 4 surrounding probes strictly dry above water!
        nbr_min_z = np.minimum(
            np.minimum(ctx.eval_elevation(cx + 256.0, cy)[0], ctx.eval_elevation(cx - 256.0, cy)[0]),
            np.minimum(ctx.eval_elevation(cx, cy + 256.0)[0], ctx.eval_elevation(cx, cy - 256.0)[0]),
        )
    else:
        nbr_min_z = cz

    props: list[SkyboxPropPlacement] = []
    placed_xy: list[tuple[float, float]] = []
    for ii in range(len(cand_x)):
        if len(props) >= MAX_SKYBOX_PROPS:
            break
        px = float(cx[ii])
        py = float(cy[ii])
        pz = float(cz[ii])
        if wl is not None:
            if pz < wl + 104.0 or float(nbr_min_z[ii]) < wl + 56.0 or float(csea[ii]) > 0.01:
                continue
            if float(dz_c[ii]) < wl + 88.0:
                continue
        if float(cslope[ii]) > 19.5 or float(disc_slope[ii]) > SKYBOX_PROP_MAX_SLOPE_DEGREES - 0.5:
            continue
        if pz > max_tree_z:
            continue
        if (
            float(cconv_near[ii]) > 14.0
            or float(cconv_mid[ii]) > 34.0
            or float(disc_conv_near[ii]) > SKYBOX_PROP_MAX_CONVEXITY_HU - 0.5
            or float(disc_conv_mid[ii]) > SKYBOX_PROP_MAX_CONVEXITY_HU * 2.4
        ):
            continue
        if int(calpha[ii]) > 140:
            continue
        dist = math.hypot(max(0.0, abs(px) - ctx.half_x), max(0.0, abs(py) - ctx.half_y))
        # Tight natural grove spacing (165..250 HU inside each forest cluster).
        min_gap = 170.0 if dist <= 1800.0 else 235.0
        if any(math.hypot(px - ox, py - oy) < min_gap for ox, oy in placed_xy):
            continue
        kind = "skybox_tree" if dist <= 1650.0 else "skybox_card"
        props.append(
            SkyboxPropPlacement(
                kind=kind,
                variant=int(rng.integers(0, 1 << 16)),
                x_hu=px,
                y_hu=py,
                z_hu=pz,
                yaw_degrees=float(rng.random() * 360.0),
            )
        )
        placed_xy.append((px, py))

    return props


def generate_skybox_ring(
    field: HeightField,
    *,
    seed: int,
    settings: SkyboxRingSettings = SkyboxRingSettings(),
    openings: tuple[VistaOpening, ...] = (),
    water_level_hu: float | None = None,
    open_water_edges: tuple[str, ...] = (),
) -> SkyboxRingResult:
    """Build concentric horizon tiles anchored seamlessly to ``field``'s outer rim.

    Supports enclosed mountain rings (Canyon/Highlands/Mesa), half-open coastal
    oceans (Coast), and 360-degree open-sea horizons with distant silhouette
    islands (Islands).
    """

    ctx = _build_ring_eval_context(
        field,
        seed=seed,
        settings=settings,
        openings=openings,
        water_level_hu=water_level_hu,
        open_water_edges=open_water_edges,
    )
    return _assemble_ring_result(ctx, field, seed=seed, settings=settings, water_level_hu=water_level_hu)


__all__ = [
    "BORDER_DISSOLVE_DIST_HU",
    "DEFAULT_HIDDEN_LIP_DROP_HU",
    "DEFAULT_HIDDEN_LIP_TROUGH_HU",
    "DEFAULT_INNER_OFFSET_HU",
    "DEFAULT_INNER_OVERLAP_HU",
    "DEFAULT_INNER_SEGMENTS_X",
    "DEFAULT_INNER_SEGMENTS_Y",
    "DEFAULT_RIDGE_HEIGHT_HU",
    "DEFAULT_RING_WIDTHS_HU",
    "MAX_SKYBOX_PROPS",
    "SKYBOX_PROP_MAX_CONVEXITY_HU",
    "SKYBOX_PROP_MAX_SLOPE_DEGREES",
    "SkyboxPreviewPatch",
    "SkyboxPropPlacement",
    "SkyboxRingResult",
    "SkyboxRingSettings",
    "SkyboxRingTile",
    "apply_outer_terrain_lip",
    "build_skybox_ring_preview_patches",
    "generate_skybox_ring",
    "procedural_vista_openings",
]
