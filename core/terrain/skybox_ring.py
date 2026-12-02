"""Deterministic 3D-skybox mountain/horizon ring heightfield in pure NumPy.

Generates 3 concentric, axis-aligned rings of ``power 2`` (5x5 vertex) tiles
around a main map's ``HeightField``.  The inner boundary is tucked slightly
behind the main map edge and anchored to its sampled border elevations so
that 1:16 3D-skybox export leaves no horizon cracks, while outer rings rise
into layered canyon/mountain silhouettes and taper softly into the horizon fog.

No Qt, Source, or VMF imports belong in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .canyon import VistaOpening
from .heightfield import HeightField
from .noise import _rng

DEFAULT_INNER_SEGMENTS_X = 14
DEFAULT_INNER_SEGMENTS_Y = 10
# Ring 1 docks directly to the main map's outer cliff crest (tucked 256 HU inside and
# 48 HU below the crest so there is no gap, floating slab, or z-fighting from any angle);
# Rings 2-3 rise smoothly into distant layered mountain ranges with true parallax.
DEFAULT_RING_WIDTHS_HU: tuple[float, ...] = (2048.0, 8192.0, 16384.0)
DEFAULT_INNER_OVERLAP_HU = 256.0
DEFAULT_INNER_OFFSET_HU = -48.0
DEFAULT_RIDGE_HEIGHT_HU = 5200.0
MAX_SKYBOX_PROPS = 320
SKYBOX_PROP_MAX_SLOPE_DEGREES = 32.0


@dataclass(frozen=True)
class SkyboxRingSettings:
    """Explicit, deterministic parameters for the 3D-skybox terrain ring."""

    inner_segments_x: int = DEFAULT_INNER_SEGMENTS_X
    inner_segments_y: int = DEFAULT_INNER_SEGMENTS_Y
    ring_widths_hu: tuple[float, ...] = DEFAULT_RING_WIDTHS_HU
    inner_overlap_hu: float = DEFAULT_INNER_OVERLAP_HU
    inner_offset_hu: float = DEFAULT_INNER_OFFSET_HU
    ridge_height_hu: float = DEFAULT_RIDGE_HEIGHT_HU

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
        for name in ("inner_overlap_hu", "ridge_height_hu"):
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
    """Evaluate deterministic smoothstep value noise in [0, 1] at arbitrary world (wx, wy)."""

    cells_x = max(2, math.ceil(span_x / wavelength_hu))
    cells_y = max(2, math.ceil(span_y / wavelength_hu))
    lattice = _rng(seed, stream).random((cells_y + 3, cells_x + 3))
    u = np.clip((wx - origin_x) / wavelength_hu, 0.0, float(cells_x))
    v = np.clip((wy - origin_y) / wavelength_hu, 0.0, float(cells_y))
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    tx = u - x0
    ty = v - y0
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    a = lattice[y0, x0]
    b = lattice[y0, x0 + 1]
    c = lattice[y0 + 1, x0]
    d = lattice[y0 + 1, x0 + 1]
    top = a * (1.0 - tx) + b * tx
    bottom = c * (1.0 - tx) + d * tx
    return top * (1.0 - ty) + bottom * ty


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

    half_x = field.world_width_hu / 2.0
    half_y = field.world_height_hu / 2.0
    overlap = min(float(settings.inner_overlap_hu), half_x * 0.25, half_y * 0.25)
    in_x = half_x - overlap
    in_y = half_y - overlap
    reach = settings.total_reach_hu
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

    def _open_sea_weight(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """0..1 weight for open-ocean horizon zones (1 on open water sides, 0 behind inland ridges)."""

        if not open_sea_set or water_level_hu is None:
            return np.zeros_like(wx, dtype=np.float64)
        if len(open_sea_set) == 4:
            return np.ones_like(wx, dtype=np.float64)
        weight = np.zeros_like(wx, dtype=np.float64)
        blend_span = 4600.0
        for edge in open_sea_set:
            if edge == "south":
                t = np.clip(((-half_y + 2200.0) - wy) / blend_span, 0.0, 1.0)
            elif edge == "north":
                t = np.clip((wy - (half_y - 2200.0)) / blend_span, 0.0, 1.0)
            elif edge == "east":
                t = np.clip((wx - (half_x - 2200.0)) / blend_span, 0.0, 1.0)
            else:
                t = np.clip(((-half_x + 2200.0) - wx) / blend_span, 0.0, 1.0)
            weight = np.maximum(weight, t * t * (3.0 - 2.0 * t))
        return weight

    def _vista_valley_weight(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """0..1 weight for a wide, meandering alpine basin/valley beyond an open canyon pass.

        Curves strongly behind interlocking mountain spurs so it never reads as a straight canal.
        """

        if not openings:
            return np.zeros_like(wx, dtype=np.float64)
        n_meander = _smooth_noise_at(
            wx, wy, seed=seed, stream=319, wavelength_hu=9000.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        weight = np.zeros_like(wx, dtype=np.float64)
        for opening in openings:
            if opening.edge == "north":
                dist_out_edge = np.maximum(0.0, wy - half_y)
                in_side = wy >= half_y - overlap - 64.0
                bend = 3400.0 * np.sin(dist_out_edge / 5200.0) + 1600.0 * (n_meander - 0.5) * np.clip(dist_out_edge / 4000.0, 0.0, 1.0)
                along = np.abs(wx - (opening.center_hu + bend))
            elif opening.edge == "south":
                dist_out_edge = np.maximum(0.0, -wy - half_y)
                in_side = wy <= -half_y + overlap + 64.0
                bend = 3400.0 * np.sin(dist_out_edge / 5200.0) + 1600.0 * (n_meander - 0.5) * np.clip(dist_out_edge / 4000.0, 0.0, 1.0)
                along = np.abs(wx - (opening.center_hu - bend))
            elif opening.edge == "east":
                dist_out_edge = np.maximum(0.0, wx - half_x)
                in_side = wx >= half_x - overlap - 64.0
                bend = 3400.0 * np.sin(dist_out_edge / 5200.0) + 1600.0 * (n_meander - 0.5) * np.clip(dist_out_edge / 4000.0, 0.0, 1.0)
                along = np.abs(wy - (opening.center_hu + bend))
            else:
                dist_out_edge = np.maximum(0.0, -wx - half_x)
                in_side = wx <= -half_x + overlap + 64.0
                bend = 3400.0 * np.sin(dist_out_edge / 5200.0) + 1600.0 * (n_meander - 0.5) * np.clip(dist_out_edge / 4000.0, 0.0, 1.0)
                along = np.abs(wy - (opening.center_hu - bend))

            # Broad rolling valley floor fanning smoothly into interlocking mountain foothills.
            width_here = opening.half_width_hu * 1.15 + 0.34 * np.minimum(dist_out_edge, 14000.0)
            trans_here = opening.transition_hu * 1.60 + 0.45 * np.minimum(dist_out_edge, 16000.0)
            tw = np.clip((along - width_here) / np.maximum(trans_here, 1.0), 0.0, 1.0)
            w_factor = 1.0 - tw * tw * (3.0 - 2.0 * tw)
            # Fade out beyond ~11k HU so distant mountain ranges close the horizon naturally.
            far_fade = 1.0 - np.clip((dist_out_edge - 8500.0) / 11500.0, 0.0, 1.0) ** 2
            weight = np.maximum(weight, np.where(in_side, w_factor * far_fade, 0.0))
        return weight

    def _safe_border_z(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """Sample border elevation conservatively so coarse Ring-1 quads never float above a dip."""

        z_center = _sample_field_vectorized(field, wx, wy)
        # Across a vista opening, take the minimum across ±384 HU along the border so no coarse
        # skybox triangle can bridge high across the pass floor and float above the main map.
        if not openings:
            return z_center
        z_min = z_center
        for dx, dy in ((-384.0, 0.0), (384.0, 0.0), (0.0, -384.0), (0.0, 384.0)):
            z_min = np.minimum(z_min, _sample_field_vectorized(field, wx + dx, wy + dy))
        valley = _vista_valley_weight(wx, wy)
        return z_center * (1.0 - valley) + z_min * valley

    def eval_elevation(wx: np.ndarray, wy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Distance strictly outside the exact map border (0 on/inside the map).
        dx_out = np.maximum(0.0, np.abs(wx) - half_x)
        dy_out = np.maximum(0.0, np.abs(wy) - half_y)
        dist_out = np.hypot(dx_out, dy_out)
        outer_reach = max(reach - overlap, 1.0)
        t = np.clip(dist_out / outer_reach, 0.0, 1.0)
        valley = _vista_valley_weight(wx, wy)

        # Dock Ring 1 strictly beneath the main map's outer rim/saddle inside the overlap strip
        # so there is never a floating edge or dark gap from player or spectator angles.
        edge_z = _safe_border_z(wx, wy)
        rise_raw = np.clip((dist_out - 384.0) / 7200.0, 0.0, 1.0)
        rise = rise_raw * rise_raw * (3.0 - 2.0 * rise_raw)
        anchor_raw = np.clip(dist_out / 5500.0, 0.0, 1.0)
        anchor_blend = anchor_raw * anchor_raw * (3.0 - 2.0 * anchor_raw) * (1.0 - 0.65 * valley)
        outer_taper = 1.0 - 0.45 * np.clip((t - 0.78) / 0.22, 0.0, 1.0) ** 2

        n_macro = _smooth_noise_at(
            wx, wy, seed=seed, stream=301, wavelength_hu=14000.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        n_ridge = _smooth_noise_at(
            wx, wy, seed=seed, stream=307, wavelength_hu=6500.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )
        n_detail = _smooth_noise_at(
            wx, wy, seed=seed, stream=313, wavelength_hu=2800.0,
            origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
        )

        # Ridged multifractal silhouette + interlocking foothills inside the distant valley.
        ridged = 1.0 - np.abs(2.0 * n_ridge - 1.0)
        ridged_detail = 1.0 - np.abs(2.0 * n_detail - 1.0)
        silhouette = (0.38 + 0.62 * n_macro) * (0.68 * (ridged ** 1.35) + 0.32 * ridged_detail)

        # Always keep inner_offset_hu negative at the overlap strip (including across vista pass).
        seam_offset = float(settings.inner_offset_hu) * (1.0 - rise)
        valley_drop = -220.0 * valley * np.clip(dist_out / 4000.0, 0.0, 1.0) * (1.0 - 0.5 * n_detail)
        base_z = (
            edge_z * (1.0 - anchor_blend)
            + mean_border_z * anchor_blend
            + seam_offset
            + valley_drop
        )
        mountains = settings.ridge_height_hu * (rise ** 1.15) * outer_taper * silhouette * (1.0 - 0.72 * valley)
        z = base_z + mountains
        if open_sea_set and water_level_hu is not None:
            sea_w = _open_sea_weight(wx, wy)
            wl = float(water_level_hu)
            # Distant misty horizon islets far offshore so the foreground ocean bay stays expansive and
            # unobstructed (never bulky dome mounds sitting directly off the beach).
            all_ocean = len(open_sea_set) == 4
            isle_start = 6800.0 if all_ocean else 9200.0
            far_band = np.clip((dist_out - isle_start) / 6400.0, 0.0, 1.0)
            far_band = far_band * far_band * (3.0 - 2.0 * far_band) * outer_taper
            isle_n = _smooth_noise_at(
                wx, wy, seed=seed, stream=337, wavelength_hu=8200.0,
                origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
            )
            isle_warp = _smooth_noise_at(
                wx, wy, seed=seed, stream=349, wavelength_hu=4600.0,
                origin_x=-outer_half_x, origin_y=-outer_half_y, span_x=span_x, span_y=span_y,
            )
            isle_field = 0.68 * isle_n + 0.32 * isle_warp
            isle_thresh = 0.68 if all_ocean else 0.75
            isle_t = np.clip((isle_field - isle_thresh) / 0.22, 0.0, 1.0)
            volcanic_profile = np.power(isle_t, 1.65) * (0.35 + 0.65 * (ridged ** 1.6) * (0.60 + 0.40 * ridged_detail))
            peak_amp = (1350.0 + 0.16 * settings.ridge_height_hu) if all_ocean else (1050.0 + 0.12 * settings.ridge_height_hu)
            distant_islands_z = (wl - 260.0) + volcanic_profile * far_band * peak_amp
            z = z * (1.0 - sea_w) + distant_islands_z * sea_w
        return z, rise, ridged, valley

    def eval_slope_degrees(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        step = 256.0
        zx1 = eval_elevation(wx + step, wy)[0]
        zx0 = eval_elevation(wx - step, wy)[0]
        zy1 = eval_elevation(wx, wy + step)[0]
        zy0 = eval_elevation(wx, wy - step)[0]
        gx = (zx1 - zx0) / (2.0 * step)
        gy = (zy1 - zy0) / (2.0 * step)
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    def eval_elevation_and_alpha(wx: np.ndarray, wy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z, rise, ridged, valley = eval_elevation(wx, wy)
        slope_deg = eval_slope_degrees(wx, wy)
        dx_out = np.maximum(0.0, np.abs(wx) - half_x)
        dy_out = np.maximum(0.0, np.abs(wy) - half_y)
        dist_out = np.hypot(dx_out, dy_out)

        # Natural grass -> rock transition driven by slope and altitude (matching main map):
        # gentle valleys & lower slopes stay forested/green, steep flanks & alpine peaks turn rocky.
        slope_t = np.clip((slope_deg - 20.0) / 20.0, 0.0, 1.0)
        slope_rock = slope_t * slope_t * (3.0 - 2.0 * slope_t)
        rel_h = np.clip((z - mean_border_z) / max(settings.ridge_height_hu * 0.65, 1.0), 0.0, 1.0)
        alt_rock = np.clip((rel_h - 0.30) / 0.45, 0.0, 1.0)
        # Keep closed perimeter seams rocky directly behind the main-map crest; open vista valleys stay green.
        seam_rock = np.clip(1.0 - np.maximum(dist_out - 512.0, 0.0) / 1024.0, 0.0, 1.0) * (1.0 - valley)
        rock_factor = np.maximum(
            seam_rock,
            np.clip(0.12 + 0.72 * slope_rock + 0.35 * alt_rock + 0.12 * (ridged - 0.5) - 0.18 * valley, 0.05, 1.0),
        )
        alpha = np.round(rock_factor * 255.0).astype(np.uint8)
        return z, alpha

    tiles: list[SkyboxRingTile] = []
    min_z = math.inf
    max_z = -math.inf
    cols_total = len(x_edges) - 1
    rows_total = len(y_edges) - 1
    inner_col_start = n_rings
    inner_col_stop = n_rings + settings.inner_segments_x
    inner_row_start = n_rings
    inner_row_stop = n_rings + settings.inner_segments_y

    for row in range(rows_total):
        for col in range(cols_total):
            if inner_col_start <= col < inner_col_stop and inner_row_start <= row < inner_row_stop:
                continue
            # Ring index 1..n_rings based on Chebyshev tile distance outside the inner hole.
            dx_ring = max(inner_col_start - col, col - inner_col_stop + 1, 0)
            dy_ring = max(inner_row_start - row, row - inner_row_stop + 1, 0)
            ring_index = max(dx_ring, dy_ring)

            x0, x1 = float(x_edges[col]), float(x_edges[col + 1])
            y0, y1 = float(y_edges[row]), float(y_edges[row + 1])
            xs = np.linspace(x0, x1, 5)
            ys = np.linspace(y0, y1, 5)
            grid_x, grid_y = np.meshgrid(xs, ys)
            heights, alpha = eval_elevation_and_alpha(grid_x, grid_y)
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
                )
            )

    # Deterministic 3D-skybox trees (Ring 1 right behind crest) and tree-cards (Ring 1-2 slopes).
    props: list[SkyboxPropPlacement] = []
    rng = _rng(int(seed), 353)
    max_tree_dist = float(settings.ring_widths_hu[0]) + (
        float(settings.ring_widths_hu[1]) * 0.75 if len(settings.ring_widths_hu) > 1 else 0.0
    )
    max_tree_z = mean_border_z + 0.55 * float(settings.ridge_height_hu)
    candidates: list[tuple[float, float, int]] = []
    for tile in tiles:
        if tile.ring_index > 2:
            continue
        samples_per_tile = 7 if tile.ring_index == 1 else 5
        for _ in range(samples_per_tile):
            px = tile.min_x_hu + float(rng.random()) * (tile.max_x_hu - tile.min_x_hu)
            py = tile.min_y_hu + float(rng.random()) * (tile.max_y_hu - tile.min_y_hu)
            dist = math.hypot(max(0.0, abs(px) - half_x), max(0.0, abs(py) - half_y))
            if dist < 192.0 or dist > max_tree_dist:
                continue
            candidates.append((px, py, tile.ring_index))

    if candidates:
        cx = np.array([c[0] for c in candidates], dtype=np.float64)
        cy = np.array([c[1] for c in candidates], dtype=np.float64)
        cz = eval_elevation(cx, cy)[0]
        cslope = eval_slope_degrees(cx, cy)
        order = rng.permutation(len(candidates))
        placed_xy: list[tuple[float, float]] = []
        for idx in order:
            if len(props) >= MAX_SKYBOX_PROPS:
                break
            px, py, ring_idx = candidates[int(idx)]
            pz = float(cz[int(idx)])
            if water_level_hu is not None and pz < float(water_level_hu) + 64.0:
                continue
            if float(cslope[int(idx)]) > SKYBOX_PROP_MAX_SLOPE_DEGREES or pz > max_tree_z:
                continue
            min_gap = 420.0 if ring_idx == 1 else 760.0
            if any(math.hypot(px - ox, py - oy) < min_gap for ox, oy in placed_xy):
                continue
            dist = math.hypot(max(0.0, abs(px) - half_x), max(0.0, abs(py) - half_y))
            kind = "skybox_tree" if (ring_idx == 1 and dist <= 1600.0) else "skybox_card"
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

    return SkyboxRingResult(
        tiles=tuple(tiles),
        inner_half_x_hu=in_x,
        inner_half_y_hu=in_y,
        outer_half_x_hu=outer_half_x,
        outer_half_y_hu=outer_half_y,
        min_z_hu=min_z,
        max_z_hu=max_z,
        props=tuple(props),
    )


__all__ = [
    "DEFAULT_INNER_OFFSET_HU",
    "DEFAULT_INNER_OVERLAP_HU",
    "DEFAULT_INNER_SEGMENTS_X",
    "DEFAULT_INNER_SEGMENTS_Y",
    "DEFAULT_RIDGE_HEIGHT_HU",
    "DEFAULT_RING_WIDTHS_HU",
    "MAX_SKYBOX_PROPS",
    "SKYBOX_PROP_MAX_SLOPE_DEGREES",
    "SkyboxPropPlacement",
    "SkyboxRingResult",
    "SkyboxRingSettings",
    "SkyboxRingTile",
    "generate_skybox_ring",
]
