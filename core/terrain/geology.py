"""State-of-the-art geomorphological & constrained-layout terrain algorithms (pure NumPy).

Provides shared, deterministic, symmetry-preserving algorithms for all Mapire landscape styles:

1. Polynomial smooth-minimum SDF union (:func:`smooth_min`) and symmetric coordinate domain
   warping (:func:`organic_coordinate_warp`) so routes, junctions, bases, resources, and build
   plots merge into continuous natural valley networks without circular stamps or sharp corners.
2. Symmetric domain-warped Worley / Voronoi cellular fields (:func:`worley_cellular_field`) for
   fractured sandstone mesas, canyon rock blocks, coastal headlands, and alpine arêtes.
3. 3-level Multigrid Harmonic PDE pad embedding (:func:`harmonic_embed_pads`, solving
   ``∇²(Δz) = 0``) so flat gameplay pads sit at exact target elevations inside ``radius_hu``
   while surrounding hills, ridges, and coasts flow smoothly into them with zero circular rims.
4. Vectorized thermal talus mass-wasting (:func:`thermal_erosion`) and iterative analytical
   Stream-Power Law fluvial erosion (:func:`stream_power_erosion`, ``Δz = -K · A^m · S^n``)
   strictly masked outside playable surfaces.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from ..layout import Base, Faction, Junction, Point2D, Resource, RouteEndpoint, SymmetryMode
from ..terrain_settings import TerrainSettings, TerrainStyle
from .heightfield import GridSampling
from .noise import _rng, smooth_value_noise

if TYPE_CHECKING:
    from ..project_state import ProjectState


def smoothstep(t: np.ndarray) -> np.ndarray:
    """Cubic Hermite smoothstep clamped to ``[0, 1]``."""

    c = np.clip(t, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def smooth_min(a: np.ndarray, b: np.ndarray, k: float | np.ndarray) -> np.ndarray:
    """C1-smooth polynomial minimum of two signed distance fields (never exceeds ``min(a, b)``).

    Used to fillet straight route bends, intersections, bases, junctions, and resource alcoves
    into one continuous organic canyon/valley SDF without narrowing any gameplay corridor.
    """

    k_safe = np.maximum(k, 1e-6)
    h = np.maximum(k_safe - np.abs(a - b), 0.0) / k_safe
    return np.minimum(a, b) - 0.25 * h * h * k_safe


def apply_symmetry(values: np.ndarray, mode: str) -> np.ndarray:
    """Symmetrize a 2-D field deterministically (``point``, ``mirror_x``, ``mirror_y``, or ``none``)."""

    if mode == "point":
        return 0.5 * (values + values[::-1, ::-1])
    if mode == "mirror_x":
        return 0.5 * (values + values[:, ::-1])
    if mode == "mirror_y":
        return 0.5 * (values + values[::-1, :])
    if mode == "none":
        return values
    raise ValueError(f"unsupported symmetry mode: {mode!r}")


def _world_grid(world_width_hu: float, world_height_hu: float, sampling: GridSampling) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-world_width_hu / 2.0, world_width_hu / 2.0, sampling.grid_width, dtype=np.float64)
    ys = np.linspace(-world_height_hu / 2.0, world_height_hu / 2.0, sampling.grid_height, dtype=np.float64)
    return np.meshgrid(xs, ys)


def organic_coordinate_warp(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    symmetry: str = "point",
    amplitude_hu: float | None = None,
    stream: int = 853,
) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric ``(warp_dx_hu, warp_dy_hu)`` displacement fields for organic geology.

    Preserves exact symmetry under ``point`` (odd in both axes), ``mirror_x`` (odd in X, even in Y),
    ``mirror_y`` (even in X, odd in Y), or ``none``.
    """

    min_dim = min(float(world_width_hu), float(world_height_hu))
    amp = float(amplitude_hu) if amplitude_hu is not None else min(min_dim * 0.085, 1150.0)
    cols, rows = sampling.grid_width, sampling.grid_height
    raw_x = (
        0.58 * smooth_value_noise(seed, stream, world_width_hu, world_height_hu, cols, rows, 5200.0)
        + 0.28 * smooth_value_noise(seed, stream + 3, world_width_hu, world_height_hu, cols, rows, 2300.0)
        + 0.14 * smooth_value_noise(seed, stream + 7, world_width_hu, world_height_hu, cols, rows, 1050.0)
    )
    raw_y = (
        0.58 * smooth_value_noise(seed, stream + 13, world_width_hu, world_height_hu, cols, rows, 5200.0)
        + 0.28 * smooth_value_noise(seed, stream + 17, world_width_hu, world_height_hu, cols, rows, 2300.0)
        + 0.14 * smooth_value_noise(seed, stream + 19, world_width_hu, world_height_hu, cols, rows, 1050.0)
    )

    if symmetry == "point":
        wx = 0.5 * (raw_x - raw_x[::-1, ::-1])
        wy = 0.5 * (raw_y - raw_y[::-1, ::-1])
    elif symmetry == "mirror_x":
        wx = 0.5 * (raw_x - raw_x[:, ::-1])
        wy = 0.5 * (raw_y + raw_y[:, ::-1])
        wy = wy - float(np.mean(wy))
    elif symmetry == "mirror_y":
        wx = 0.5 * (raw_x + raw_x[::-1, :])
        wx = wx - float(np.mean(wx))
        wy = 0.5 * (raw_y - raw_y[::-1, :])
    elif symmetry == "none":
        wx = raw_x - float(np.mean(raw_x))
        wy = raw_y - float(np.mean(raw_y))
    else:
        raise ValueError(f"unsupported symmetry mode: {symmetry!r}")

    std_x = max(float(np.std(wx)), 0.05)
    std_y = max(float(np.std(wy)), 0.05)
    return np.tanh((wx / std_x) * 0.90) * amp, np.tanh((wy / std_y) * 0.90) * amp


def worley_cellular_field(
    seed: int,
    stream: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    cell_size_hu: float = 3400.0,
    symmetry: str = "point",
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
    warp_gain: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized, exact-symmetry domain-warped Worley / Voronoi cellular fields ``(f1, f2_minus_f1)`` in ``[0, 1]``.

    Reflects jittered Voronoi feature sites under the requested symmetry so cell ridges
    (``f2 - f1``) stay razor-sharp and exact without ghosting or averaging artifacts.
    """

    grid_x, grid_y = _world_grid(world_width_hu, world_height_hu, sampling)
    if warp_fields is not None and warp_gain > 0.0:
        wx, wy = warp_fields
        px = grid_x + warp_gain * wx
        py = grid_y + warp_gain * wy
    else:
        px, py = grid_x, grid_y

    cell = max(float(cell_size_hu), 256.0)
    half_x = world_width_hu / 2.0 + cell
    half_y = world_height_hu / 2.0 + cell
    nx = max(3, int(math.ceil((2.0 * half_x) / cell)))
    ny = max(3, int(math.ceil((2.0 * half_y) / cell)))

    rng = _rng(int(seed), int(stream))
    # Generate jittered feature sites in one half-domain and mirror/reflect them for exact sharp symmetry!
    sites_x: list[float] = []
    sites_y: list[float] = []
    xs_edges = np.linspace(-half_x, half_x, nx + 1)
    ys_edges = np.linspace(-half_y, half_y, ny + 1)
    for j in range(ny):
        for i in range(nx):
            cx = float(xs_edges[i] + rng.uniform(0.15, 0.85) * (xs_edges[i + 1] - xs_edges[i]))
            cy = float(ys_edges[j] + rng.uniform(0.15, 0.85) * (ys_edges[j + 1] - ys_edges[j]))
            if symmetry == "point":
                if cx < 0.0 or (cx == 0.0 and cy <= 0.0):
                    sites_x.extend((cx, -cx))
                    sites_y.extend((cy, -cy))
            elif symmetry == "mirror_x":
                if cx <= 0.0:
                    sites_x.extend((cx, -cx))
                    sites_y.extend((cy, cy))
            elif symmetry == "mirror_y":
                if cy <= 0.0:
                    sites_x.extend((cx, cx))
                    sites_y.extend((cy, -cy))
            else:
                sites_x.append(cx)
                sites_y.append(cy)

    sx = np.asarray(sites_x, dtype=np.float64)
    sy = np.asarray(sites_y, dtype=np.float64)

    f1_sq = np.full(px.shape, np.inf, dtype=np.float64)
    f2_sq = np.full(px.shape, np.inf, dtype=np.float64)
    # Chunked vectorized distance sweep (low peak memory, ~3-5 ms on 257x193).
    chunk = 16
    for start in range(0, sx.size, chunk):
        bx = sx[start : start + chunk, None, None]
        by = sy[start : start + chunk, None, None]
        d_sq = (px[None, :, :] - bx) ** 2 + (py[None, :, :] - by) ** 2
        for idx in range(d_sq.shape[0]):
            d = d_sq[idx]
            closer1 = d < f1_sq
            f2_sq = np.where(closer1, f1_sq, np.minimum(f2_sq, d))
            f1_sq = np.where(closer1, d, f1_sq)

    f1 = np.sqrt(np.maximum(f1_sq, 0.0)) / cell
    f2 = np.sqrt(np.maximum(f2_sq, 0.0)) / cell
    edge = f2 - f1

    def _norm(arr: np.ndarray) -> np.ndarray:
        sym = apply_symmetry(arr, symmetry)
        lo, hi = float(np.percentile(sym, 2.0)), float(np.percentile(sym, 98.0))
        if hi - lo > 1e-9:
            return np.clip((sym - lo) / (hi - lo), 0.0, 1.0)
        return np.clip(sym, 0.0, 1.0)

    return _norm(f1), _norm(edge)


def _downsample_2d(arr: np.ndarray) -> np.ndarray:
    """Symmetry-preserving 2x restriction operator."""

    r, c = arr.shape
    nr = max(3, (r + 1) // 2)
    nc = max(3, (c + 1) // 2)
    ys = np.linspace(0.0, r - 1.0, nr)
    xs = np.linspace(0.0, c - 1.0, nc)
    return _bilinear_resize(arr, xs, ys)


def _bilinear_resize(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    r, c = arr.shape
    gx, gy = np.meshgrid(xs, ys)
    x0 = np.minimum(np.floor(gx).astype(np.intp), max(c - 2, 0))
    y0 = np.minimum(np.floor(gy).astype(np.intp), max(r - 2, 0))
    x1 = np.minimum(x0 + 1, c - 1)
    y1 = np.minimum(y0 + 1, r - 1)
    tx = gx - x0
    ty = gy - y0
    south = arr[y0, x0] * (1.0 - tx) + arr[y0, x1] * tx
    north = arr[y1, x0] * (1.0 - tx) + arr[y1, x1] * tx
    return south * (1.0 - ty) + north * ty


def _upsample_2d(arr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    tr, tc = target_shape
    r, c = arr.shape
    ys = np.linspace(0.0, r - 1.0, tr)
    xs = np.linspace(0.0, c - 1.0, tc)
    return _bilinear_resize(arr, xs, ys)


def _harmonic_relax(
    u: np.ndarray,
    lock_mask: np.ndarray,
    lock_values: np.ndarray,
    anchor_weight: np.ndarray,
    iterations: int,
    *,
    omega: float = 0.85,
) -> np.ndarray:
    """Isotropic 9-point damped Jacobi harmonic relaxation (unconditionally stable for ``omega <= 1``)."""

    out = np.array(u, dtype=np.float64, copy=True)
    free = ~lock_mask
    keep = 1.0 - anchor_weight
    w = min(float(omega), 0.95)
    if out.shape[0] < 3 or out.shape[1] < 3:
        out[lock_mask] = lock_values[lock_mask]
        return out * keep
    out[lock_mask] = lock_values[lock_mask]
    for _ in range(int(iterations)):
        padded = np.pad(out, 1, mode="edge")
        avg = (
            0.20 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
            + 0.05 * (padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:])
        )
        updated = (out + w * (avg - out)) * keep
        out = np.where(free, updated, lock_values)
    return out


def asymmetric_pad_angle_factor(
    dx: np.ndarray,
    dy: np.ndarray,
    point: Point2D,
    *,
    symmetry: str,
    phi_a: float,
    phi_b: float,
    pt_phase: float,
    is_small_pad: bool = False,
) -> np.ndarray:
    """Return a symmetry-exact ``[0, 1]`` angular alcove profile with odd+even harmonics.

    For off-center pads (like resource points, flank plots, and bases), constructs a
    symmetry-invariant local angle ``theta_local`` so asymmetric 3-lobe and 5-lobe harmonics
    break oval/centrosymmetric shapes while keeping exact ``point``, ``mirror_x``, and
    ``mirror_y`` symmetry between paired nodes.
    """

    px = float(point.x)
    py = float(point.y)
    if symmetry == "point" and math.hypot(px, py) > 1.0:
        theta_local = np.arctan2(dy, dx) - math.atan2(py, px)
        use_odd = True
    elif symmetry == "mirror_x" and abs(px) > 1.0:
        sx = 1.0 if px >= 0.0 else -1.0
        theta_local = np.arctan2(dy, dx * sx)
        use_odd = True
    elif symmetry == "mirror_y" and abs(py) > 1.0:
        sy = 1.0 if py >= 0.0 else -1.0
        theta_local = np.arctan2(dy * sy, dx)
        use_odd = True
    elif symmetry == "none":
        theta_local = np.arctan2(dy, dx)
        use_odd = True
    else:
        theta_local = np.arctan2(dy, dx)
        use_odd = False

    if use_odd and is_small_pad:
        # Resource points (r <= 800 HU): strong asymmetric 3-lobe + 5-lobe + 2-lobe rock-niche profile!
        ang = (
            0.38 * np.cos(3.0 * (theta_local - (phi_a + pt_phase)))
            + 0.28 * np.cos(2.0 * (theta_local - (phi_b - pt_phase)))
            + 0.20 * np.sin(5.0 * theta_local + phi_a)
            + 0.14 * np.cos(4.0 * (theta_local + pt_phase))
        )
    elif use_odd:
        # Off-center bases, build plots, barracks spots, and junctions: asymmetric 1+2+3+5-lobe
        # valley/alcove profile breaks both circularity AND oval symmetry while preserving exact symmetry!
        ang = (
            0.34 * np.cos(3.0 * (theta_local - (phi_a + pt_phase)))
            + 0.28 * np.cos(2.0 * (theta_local - (phi_b - pt_phase)))
            + 0.22 * np.cos(theta_local - (phi_a - 0.5 * pt_phase))
            + 0.16 * np.sin(5.0 * theta_local + phi_b)
        )
    else:
        # Exact center/axis nodes keep the proven even-harmonic angular backbone.
        theta = np.arctan2(dy, dx)
        if symmetry in ("mirror_x", "mirror_y"):
            ang = 0.48 * np.cos(2.0 * theta) + 0.34 * np.cos(4.0 * theta) + 0.18 * np.cos(6.0 * theta)
        else:
            ang = (
                0.48 * np.cos(2.0 * (theta - (phi_a + pt_phase)))
                + 0.34 * np.cos(4.0 * (theta - (phi_b - pt_phase)))
                + 0.18 * np.cos(6.0 * (theta - 0.5 * (phi_a + phi_b)))
            )
    return np.clip(0.5 + 0.5 * ang, 0.0, 1.0)


def harmonic_embed_pads(
    heights: np.ndarray,
    stamps: tuple[tuple[Point2D, float, float], ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    seed: int,
    symmetry: str = "point",
    pad_fields: tuple[np.ndarray, np.ndarray] | None = None,
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
    anchor_mask: np.ndarray | None = None,
    outward_damp: np.ndarray | None = None,
    compact_outward_damp: np.ndarray | None = None,
    reach_scale: float = 1.65,
    reach_scales: Sequence[float] | None = None,
    outward_scale: float = 1.0,
) -> np.ndarray:
    """Embed flat gameplay pads seamlessly via C2-smooth Organic-Boundary Multigrid Harmonic PDE.

    Combines:
    1. Per-pad domain-warped, anisotropically elongated, multi-harmonic C1 organic masks ``w_i``
       (strictly 1.0 inside an irregular geological alcove containing ``raw_r <= radius_hu``)
       merged via probabilistic smooth union ``W = 1 - prod(1 - w_i)`` and C1-smooth target
       elevation blend ``T = sum(w_i^2 * z_i) / sum(w_i^2)`` — zero circles and zero Voronoi seams!
    2. Unconditionally stable 3-level Multigrid Harmonic PDE (``∇²(Δz) = 0``, damped Jacobi
       ``omega = 0.85``) adapting surrounding hills smoothly out to an irregular geological anchor.
    3. C2 Hermite + Harmonic combination ``(1 - W) * (base + Δz) + W * T`` guaranteeing exact
       ``target_z`` inside every pad's gameplay radius with zero circular silhouette or shadow crease.
    """

    if not stamps:
        return heights
    if reach_scales is not None and len(reach_scales) != len(stamps):
        raise ValueError(f"reach_scales length ({len(reach_scales)}) must match stamps length ({len(stamps)})")

    grid_x, grid_y = _world_grid(world_width_hu, world_height_hu, sampling)
    base = np.asarray(heights, dtype=np.float64)
    warp_dx, warp_dy = (
        warp_fields
        if warp_fields is not None
        else organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry=symmetry)
    )
    if pad_fields is not None:
        lobe, crag = pad_fields
    else:
        raw_l = smooth_value_noise(seed, 811, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 3400.0)
        lobe = apply_symmetry(raw_l, symmetry)
        raw_c = smooth_value_noise(seed, 827, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 1200.0)
        crag = apply_symmetry(raw_c, symmetry)

    lobe_shaped = np.power(np.clip(lobe, 0.0, 1.0), 1.40)
    # Fine-scale rock-crag field (~520 HU wavelength) so small resource pads (r ~ 512 HU)
    # get genuine multi-feature rock alcoves instead of seeing only a constant low-frequency wave!
    micro_raw = smooth_value_noise(
        seed, 887, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 540.0
    )
    micro_sym = apply_symmetry(micro_raw, symmetry)
    micro_std = max(float(np.std(micro_sym)), 0.08)
    micro_crag = np.clip(0.5 + 0.5 * np.tanh(((micro_sym - float(np.mean(micro_sym))) / micro_std) * 1.10), 0.0, 1.0)

    rng = _rng(int(seed), 881)
    phi_a = float(rng.uniform(0.0, math.pi))
    phi_b = float(rng.uniform(0.0, math.pi))
    strike = float(rng.uniform(0.0, math.pi))
    aspect = float(rng.uniform(1.28, 1.46))
    use_axis = symmetry in ("mirror_x", "mirror_y")
    cell = max(world_width_hu / max(sampling.grid_width - 1, 1), world_height_hu / max(sampling.grid_height - 1, 1))
    out_scale = float(outward_scale)

    # 1. Build smooth probabilistic union of per-pad organic non-circular alcoves + C1 target field.
    complement = np.ones(base.shape, dtype=np.float64)
    target_num = np.zeros(base.shape, dtype=np.float64)
    target_den = np.zeros(base.shape, dtype=np.float64)
    envelope = np.zeros(base.shape, dtype=np.float64)
    any_pad = False

    for stamp_idx, (point, radius, target_z) in enumerate(stamps):
        r = float(radius)
        if r <= 0.0:
            continue
        any_pad = True
        r_scale = float(reach_scale) if reach_scales is None else float(reach_scales[stamp_idx])
        is_small = r <= 800.0
        is_medium = 800.0 < r <= 1650.0
        pad_damp = (
            compact_outward_damp
            if (compact_outward_damp is not None and r <= 1280.0)
            else outward_damp
        )
        tz = float(target_z)
        dx = grid_x - float(point.x)
        dy = grid_y - float(point.y)
        raw_r = np.hypot(dx, dy)

        # Guaranteed gameplay core radius (+0.35 cell for exact bilinear sample_world inside r).
        core_r = r + 0.35 * cell

        # Symmetric per-pad strike & lobe variation (invariant under point, mirror_x, mirror_y).
        pt_phase = math.sin(abs(float(point.x)) * 0.00037 + abs(float(point.y)) * 0.00053) * 0.85
        if symmetry == "mirror_x" and abs(float(point.x)) > 1.0:
            ang = (strike + pt_phase) * (1.0 if float(point.x) >= 0.0 else -1.0)
        elif symmetry == "mirror_y" and abs(float(point.y)) > 1.0:
            ang = (strike + pt_phase) * (1.0 if float(point.y) >= 0.0 else -1.0)
        else:
            ang = 0.0 if use_axis else (strike + pt_phase)
        ca, sa = math.cos(ang), math.sin(ang)
        ramp = smoothstep(raw_r / max(r * 1.05, 420.0))
        if pad_damp is not None:
            ramp = ramp * pad_damp
        warp_gain = (0.38 if is_small else (0.38 if is_medium else 0.46)) * out_scale
        w_dx = dx + warp_gain * warp_dx * ramp
        w_dy = dy + warp_gain * warp_dy * ramp
        along = w_dx * ca + w_dy * sa
        across = -w_dx * sa + w_dy * ca
        pad_aspect = (aspect * 1.14) if is_small else (1.0 + (aspect - 1.0) * (0.62 if is_medium else 0.68))
        eff_aspect = 1.0 + (pad_aspect - 1.0) * out_scale
        stretched_r = np.hypot(along / eff_aspect, across)
        # Strictly <= raw_r inside core_r so organic flat alcove ALWAYS strictly contains raw_r <= r!
        min_eff = raw_r * (0.76 if is_small else 0.84)
        eff_r = np.where(raw_r <= core_r, raw_r, np.maximum(np.minimum(stretched_r, raw_r * 1.04), min_eff))
        if pad_damp is not None:
            eff_r = raw_r + (eff_r - raw_r) * pad_damp

        ang_01 = asymmetric_pad_angle_factor(
            dx, dy, point, symmetry=symmetry, phi_a=phi_a, phi_b=phi_b, pt_phase=pt_phase, is_small_pad=is_small
        )
        ang_shaped = np.power(ang_01, 1.45)
        if is_small:
            # Small resource pads need local asymmetric harmonics + fine micro-crags so they carve
            # jagged natural rock niches instead of small round/oval bulbs!
            outward = r * out_scale * (
                0.06
                + 0.62 * (0.28 * lobe_shaped + 0.52 * ang_shaped + 0.20 * micro_crag)
                + 0.24 * crag
            )
            local_crag = 0.50 * crag + 0.50 * micro_crag
        elif is_medium:
            # Barracks spots (896 HU), build plots (1536 HU), and junctions: high-contrast coves & spurs.
            alcove = np.power(np.clip(0.36 * lobe + 0.50 * ang_01 + 0.14 * micro_crag, 0.0, 1.0), 1.65)
            local_crag = 0.58 * crag + 0.42 * micro_crag
            outward = r * out_scale * (0.01 + 0.44 * alcove + 0.13 * local_crag * (0.25 + 0.75 * alcove))
        else:
            # Large base basins (2048 HU): crisp asymmetric coves with tight rock spurs (no bloated circles).
            alcove = np.power(np.clip(0.42 * lobe + 0.46 * ang_01 + 0.12 * micro_crag, 0.0, 1.0), 1.75)
            local_crag = 0.62 * crag + 0.38 * micro_crag
            outward = r * out_scale * (0.01 + 0.38 * alcove + 0.11 * local_crag * (0.25 + 0.75 * alcove))
        if pad_damp is not None:
            outward = outward * pad_damp
        local_flat_r = core_r + outward
        pad_sdf = eff_r - local_flat_r

        if is_small:
            pad_rim = np.maximum(r * max(0.68, r_scale * 0.58) * (0.60 + 0.80 * local_crag), 280.0)
        else:
            pad_rim = np.maximum(r * max(0.68, r_scale * 0.58) * (0.60 + 0.80 * local_crag), 340.0)
        w_i = 1.0 - smoothstep(np.maximum(pad_sdf, 0.0) / pad_rim)

        # Smooth probabilistic union (never sharp creases, never Voronoi seams!).
        complement = complement * (1.0 - w_i)
        # Squared weight ensures exact target_z inside each non-overlapping alcove and C1 ramp between pads!
        w_sq = w_i * w_i
        target_num += w_sq * tz
        target_den += w_sq

        outer_span = max(r * max(r_scale * 1.25, 1.05), 820.0) * (0.72 + 0.56 * lobe_shaped + 0.22 * crag)
        env = 1.0 - smoothstep(np.maximum(pad_sdf, 0.0) / np.maximum(outer_span, 340.0))
        envelope = np.maximum(envelope, env)

    if not any_pad:
        return base

    org_w = 1.0 - complement
    if anchor_mask is not None:
        anc_clip = np.clip(np.asarray(anchor_mask, dtype=np.float64), 0.0, 1.0)
        org_w = org_w * (1.0 - anc_clip)

    has_target = target_den > 1e-12
    target_field = np.where(has_target, target_num / np.maximum(target_den, 1e-12), base)

    # 2. Unconditionally stable 3-level Multigrid Harmonic PDE (omega = 0.85) for regional hillside adaptation!
    lock_mask = org_w >= 0.995
    lock_delta = np.where(lock_mask, target_field - base, 0.0)
    far_anchor = np.power(np.clip(1.0 - envelope, 0.0, 1.0), 1.5)
    if anchor_mask is not None:
        far_anchor = np.maximum(far_anchor, np.clip(np.asarray(anchor_mask, dtype=np.float64), 0.0, 1.0))
    far_anchor = np.where(lock_mask, 0.0, far_anchor)

    rows, cols = base.shape
    if rows >= 33 and cols >= 33:
        l1_lock = _downsample_2d(lock_mask.astype(np.float64)) >= 0.45
        l1_val = _downsample_2d(lock_delta)
        l1_anc = np.where(l1_lock, 0.0, _downsample_2d(far_anchor))

        l2_lock = _downsample_2d(l1_lock.astype(np.float64)) >= 0.45
        l2_val = _downsample_2d(l1_val)
        l2_anc = np.where(l2_lock, 0.0, _downsample_2d(l1_anc))

        u2 = _harmonic_relax(np.zeros_like(l2_val), l2_lock, l2_val, l2_anc, iterations=45, omega=0.85)
        u1 = _upsample_2d(u2, l1_val.shape)
        u1 = _harmonic_relax(u1, l1_lock, l1_val, l1_anc, iterations=28, omega=0.85)
        u0 = _upsample_2d(u1, base.shape)
        delta = _harmonic_relax(u0, lock_mask, lock_delta, far_anchor, iterations=20, omega=0.85)
    else:
        delta = _harmonic_relax(np.zeros_like(base), lock_mask, lock_delta, far_anchor, iterations=40, omega=0.85)

    # 3. C2-smooth Hermite + Harmonic combination: zero checkerboard, zero circles, zero seams!
    adapted = base + delta * (1.0 - far_anchor)
    return adapted * (1.0 - org_w) + target_field * org_w


def thermal_erosion(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    erode_mask: np.ndarray,
    *,
    talus_angle_deg: float = 42.0,
    iterations: int = 8,
    rate: float = 0.28,
    symmetry: str = "point",
    min_height_hu: float = 0.0,
) -> np.ndarray:
    """Vectorized 8-neighbor thermal weathering (talus / angle-of-repose mass wasting).

    Strictly weighted by ``erode_mask`` (0 on pads/routes/water) so gameplay areas remain
    100% untouched while cliff walls develop realistic concave scree aprons and lose digital spikes.
    """

    rows, cols = heights.shape
    if rows < 3 or cols < 3 or iterations <= 0:
        return heights
    mask = np.clip(np.asarray(erode_mask, dtype=np.float64), 0.0, 1.0)
    if float(mask.max()) <= 0.0:
        return heights

    out = np.array(heights, dtype=np.float64, copy=True)
    dx = world_width_hu / max(cols - 1, 1)
    dy = world_height_hu / max(rows - 1, 1)
    dd = math.hypot(dx, dy)
    tan_t = math.tan(math.radians(float(talus_angle_deg)))
    t_x = tan_t * dx
    t_y = tan_t * dy
    t_d = tan_t * dd

    offsets = (
        (-1, 0, t_y), (1, 0, t_y), (0, -1, t_x), (0, 1, t_x),
        (-1, -1, t_d), (-1, 1, t_d), (1, -1, t_d), (1, 1, t_d),
    )

    for _ in range(int(iterations)):
        padded = np.pad(out, 1, mode="edge")
        pad_m = np.pad(mask, 1, mode="edge")
        net = np.zeros_like(out)
        for dr, dc, talus in offsets:
            nbr = padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
            nbr_m = pad_m[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
            pair_m = np.minimum(mask, nbr_m)
            diff = out - nbr
            # Transfer from higher cell to lower cell when slope exceeds talus threshold.
            excess = np.sign(diff) * np.maximum(np.abs(diff) - talus, 0.0)
            net -= (float(rate) * 0.125) * pair_m * excess
        out = np.maximum(out + net, float(min_height_hu))

    if symmetry != "none":
        sym = apply_symmetry(out, symmetry)
        out = heights * (1.0 - mask) + sym * mask
    return out


def _d8_drainage_area(heights: np.ndarray) -> np.ndarray:
    """Fast D8 upstream catchment accumulation normalized to ``[0, 1]``."""

    rows, cols = heights.shape
    padded = np.pad(heights, 1, mode="edge")
    # Find steepest descent among 8 neighbors in vectorized NumPy.
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    dists = (math.sqrt(2.0), 1.0, math.sqrt(2.0), 1.0, 1.0, math.sqrt(2.0), 1.0, math.sqrt(2.0))
    best_slope = np.zeros((rows, cols), dtype=np.float64)
    best_dr = np.zeros((rows, cols), dtype=np.int8)
    best_dc = np.zeros((rows, cols), dtype=np.int8)
    for (dr, dc), d in zip(offsets, dists):
        nbr = padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
        s = (heights - nbr) / d
        better = s > best_slope
        best_slope = np.where(better, s, best_slope)
        best_dr = np.where(better, dr, best_dr)
        best_dc = np.where(better, dc, best_dc)

    order = np.argsort(heights, axis=None)[::-1]
    n_cells = rows * cols
    rr = np.repeat(np.arange(rows, dtype=np.intp), cols)
    cc = np.tile(np.arange(cols, dtype=np.intp), rows)
    nr = rr + best_dr.ravel().astype(np.intp)
    nc = cc + best_dc.ravel().astype(np.intp)
    valid = (best_slope.ravel() > 0.0) & (nr >= 0) & (nr < rows) & (nc >= 0) & (nc < cols)
    dst_flat = nr * cols + nc
    active_order = order[valid[order]].tolist()
    dst_list = dst_flat.tolist()
    area_list = [1.0] * n_cells
    for idx in active_order:
        area_list[dst_list[idx]] += area_list[idx]
    logged = np.log1p(np.array(area_list, dtype=np.float64)).reshape(rows, cols)
    top = float(logged.max())
    return logged / top if top > 0.0 else logged


def stream_power_erosion(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    erode_mask: np.ndarray,
    *,
    strength_hu: float,
    passes: int = 3,
    talus_angle_deg: float = 44.0,
    symmetry: str = "point",
    min_height_hu: float = 0.0,
) -> np.ndarray:
    """Iterative analytical Stream-Power Law fluvial erosion (``Δz = -K · A^m · S^n``) + thermal wall shaping.

    Carves realistic hierarchical dendritic gullies and watershed ridges into cliffs, peaks,
    and coastal bluffs while leaving ``erode_mask == 0`` (all gameplay floors/pads/routes) untouched.
    """

    if strength_hu <= 0.0 or passes <= 0:
        return heights
    mask = np.clip(np.asarray(erode_mask, dtype=np.float64), 0.0, 1.0)
    if float(mask.max()) <= 0.0:
        return heights

    out = np.array(heights, dtype=np.float64, copy=True)
    rows, cols = out.shape
    dx = world_width_hu / max(cols - 1, 1)
    dy = world_height_hu / max(rows - 1, 1)
    per_pass = float(strength_hu) / max(float(passes), 1.0)

    for _ in range(int(passes)):
        area = _d8_drainage_area(out)
        if symmetry != "none":
            area = apply_symmetry(area, symmetry)
        gy, gx = np.gradient(out, dy, dx)
        slope = np.hypot(gx, gy)
        # Stream power law: A^0.55 * S^0.75 (clamped to prevent single-cell pits).
        stream_power = np.power(np.clip(area * 1.85, 0.0, 1.0), 0.55) * np.clip(np.power(slope, 0.75), 0.0, 1.6)
        carve = np.minimum(per_pass * stream_power, per_pass * 1.15) * mask
        out = np.maximum(out - carve, float(min_height_hu))
        # Micro thermal talus step gives V-shaped eroded valley walls instead of 1-pixel scratches.
        out = thermal_erosion(
            out,
            world_width_hu,
            world_height_hu,
            mask,
            talus_angle_deg=talus_angle_deg,
            iterations=2,
            rate=0.25,
            symmetry=symmetry,
            min_height_hu=min_height_hu,
        )
    return out


def radial_horizon_falloff(
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    inner_half_x: float,
    inner_half_y: float,
    outer_half_x: float,
    outer_half_y: float,
    outer_taper_start: float = 0.68,
    outer_floor: float = 0.24,
) -> tuple[np.ndarray, np.ndarray]:
    """Return smooth elliptical-radial ``(radial_t, outer_envelope)`` for distant horizon rings.

    Unlike axis-aligned ``max(|x|-hx, |y|-hy)`` distances that trace a rectangle into the skybox,
    elliptical-radial coordinates produce isotropic mountain belts that taper gently into the
    horizon fog in every azimuth direction.
    """

    px = np.asarray(wx, dtype=np.float64)
    py = np.asarray(wy, dtype=np.float64)
    # Elliptical distance measured against the inscribed/circumscribed map ellipse and outer ring.
    r_in = np.hypot(px / max(float(inner_half_x), 1.0), py / max(float(inner_half_y), 1.0))
    r_out = np.hypot(px / max(float(outer_half_x), 1.0), py / max(float(outer_half_y), 1.0))
    # Smoothly remap [r_in == 1 .. r_out == 1] into radial_t in [0, 1].
    in_excess = np.maximum(r_in - 1.0, 0.0)
    span_ratio = np.maximum(
        np.hypot(
            max(float(outer_half_x), 1.0) / max(float(inner_half_x), 1.0),
            max(float(outer_half_y), 1.0) / max(float(inner_half_y), 1.0),
        )
        / math.sqrt(2.0)
        - 1.0,
        1e-3,
    )
    radial_t = np.clip(0.55 * (in_excess / span_ratio) + 0.45 * np.clip((r_out - 0.22) / 0.78, 0.0, 1.0), 0.0, 1.0)
    taper_span = max(1.0 - float(outer_taper_start), 1e-3)
    taper_u = smoothstep((radial_t - float(outer_taper_start)) / taper_span)
    outer_envelope = 1.0 - (1.0 - float(outer_floor)) * taper_u
    return radial_t, outer_envelope


def apply_outer_horizon_lip(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    *,
    lip_width_hu: float = 384.0,
    lip_drop_hu: float = 40.0,
    water_level_hu: float | None = None,
    open_water_edges: tuple[str, ...] = (),
    seed: int = 0,
) -> np.ndarray:
    """Roll off the outermost meters of a heightfield into a natural hidden-horizon lip.

    Creates a gentle downward roll-off over the final ``lip_width_hu`` to the map perimeter so
    that a 3D-skybox ring starting just beneath this sightline crest stays occluded behind the
    lip, hiding the VRAD lighting discontinuity between main world and 3D skybox.
    """

    out = np.array(heights, dtype=np.float64, copy=True)
    if lip_width_hu <= 0.0 or lip_drop_hu <= 0.0 or out.shape[0] < 3 or out.shape[1] < 3:
        return out
    rows, cols = out.shape
    half_x = float(world_width_hu) / 2.0
    half_y = float(world_height_hu) / 2.0
    xs = np.linspace(-half_x, half_x, cols, dtype=np.float64)
    ys = np.linspace(-half_y, half_y, rows, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)

    open_set = frozenset(open_water_edges)
    # Distance inward from each non-open-water boundary.
    d_min = np.full(out.shape, np.inf, dtype=np.float64)
    if "west" not in open_set:
        d_min = np.minimum(d_min, gx + half_x)
    if "east" not in open_set:
        d_min = np.minimum(d_min, half_x - gx)
    if "south" not in open_set:
        d_min = np.minimum(d_min, gy + half_y)
    if "north" not in open_set:
        d_min = np.minimum(d_min, half_y - gy)

    if not np.any(np.isfinite(d_min)):
        return out

    # Gentle organic variation so the lip never looks machined.
    mod = smooth_value_noise(int(seed), 919, world_width_hu, world_height_hu, cols, rows, 1400.0)
    local_width = float(lip_width_hu) * (0.82 + 0.36 * mod)
    lip_u = 1.0 - smoothstep(d_min / np.maximum(local_width, 1.0))
    # Smooth quadratic-Hermite roll-off: flat slope at the inner shoulder, gentle drop at the edge.
    drop = float(lip_drop_hu) * (lip_u * lip_u) * (0.85 + 0.30 * mod)

    # Apply the hidden sightline lip ONLY on low, flat openings/terraces (never behind tall rock
    # cliff walls that already occlude the 1:16 skybox horizon seam).
    floor_ref = float(water_level_hu) if water_level_hu is not None else float(np.percentile(out, 20.0))
    cliff_above = out - floor_ref
    low_opening_w = 1.0 - smoothstep((cliff_above - 320.0) / 340.0)
    drop = drop * low_opening_w

    if water_level_hu is not None:
        wl = float(water_level_hu)
        # Never push beaches or submerged areas under/through the water plane.
        dry_w = smoothstep((out - (wl + 24.0)) / 96.0)
        drop = drop * dry_w
        return np.where(dry_w > 0.0, np.maximum(out - drop, wl + 16.0), out)
    return out - drop


def shape_inner_islands_as_mesas(
    heights: np.ndarray,
    floor_base_z: np.ndarray,
    route_clear_dist_hu: np.ndarray,
    outer_wall_mask: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    terrain_height_hu: float,
    seed: int,
    symmetry: str = "point",
) -> np.ndarray:
    """Cap and reshape interior canyon islands into flat-topped mesas and low rocky ridges.

    Strictly limits the height of interior landforms between routes/pads proportionally to
    their local half-width (inscribed clearance distance from surrounding corridors):
      - Narrow route dividers become low, broad-shouldered rock ridges / talus berms.
      - Wider interior islands become stepped, flat-topped table mountains (mesas) with a
        generous concave-to-convex talus foot apron instead of pointy sugarloaf cones.
      - Outer perimeter canyon walls connected to the map border remain at full height.
    """

    th = float(terrain_height_hu)
    rows, cols = heights.shape
    if th <= 1.0 or rows < 5 or cols < 5:
        return heights

    clear = np.maximum(np.asarray(route_clear_dist_hu, dtype=np.float64), 0.0)
    if float(clear.max()) <= 1.0:
        return heights

    dx_cell = float(world_width_hu) / max(cols - 1, 1)
    dy_cell = float(world_height_hu) / max(rows - 1, 1)
    cell_step = 0.5 * (dx_cell + dy_cell)

    # 1. Classify connected land components outside routes/pads using flat Python-list BFS
    #    (avoids 2D NumPy scalar indexing overhead while remaining 100% bit-exact).
    land = clear > 1.0
    n_cells = rows * cols
    land_flat = land.ravel().tolist()
    rim_flat = [False] * n_cells
    queue: deque[int] = deque()
    last_row_off = (rows - 1) * cols
    for c in range(cols):
        if land_flat[c]:
            rim_flat[c] = True
            queue.append(c)
        b_idx = last_row_off + c
        if land_flat[b_idx] and not rim_flat[b_idx]:
            rim_flat[b_idx] = True
            queue.append(b_idx)
    for r in range(1, rows - 1):
        l_idx = r * cols
        if land_flat[l_idx] and not rim_flat[l_idx]:
            rim_flat[l_idx] = True
            queue.append(l_idx)
        r_idx = l_idx + cols - 1
        if land_flat[r_idx] and not rim_flat[r_idx]:
            rim_flat[r_idx] = True
            queue.append(r_idx)
    last_col = cols - 1
    while queue:
        idx = queue.popleft()
        if idx >= cols:
            up = idx - cols
            if land_flat[up] and not rim_flat[up]:
                rim_flat[up] = True
                queue.append(up)
        if idx < last_row_off:
            dn = idx + cols
            if land_flat[dn] and not rim_flat[dn]:
                rim_flat[dn] = True
                queue.append(dn)
        col = idx % cols
        if col > 0:
            lt = idx - 1
            if land_flat[lt] and not rim_flat[lt]:
                rim_flat[lt] = True
                queue.append(lt)
        if col < last_col:
            rt = idx + 1
            if land_flat[rt] and not rim_flat[rt]:
                rim_flat[rt] = True
                queue.append(rt)

    rim_connected = np.array(rim_flat, dtype=bool).reshape(rows, cols)
    enclosed = land & (~rim_connected)

    # Measure local landform half-width R_local by propagating local peaks of `clear`
    # within land cells (a fast geodesic max-dilation of ~1250 HU radius).
    r_local = clear.copy()
    dilate_steps = max(2, min(14, int(round(1250.0 / max(cell_step, 1.0)))))
    for _ in range(dilate_steps):
        padded = np.pad(r_local, 1, mode="edge")
        nbr_max = np.maximum(
            np.maximum(padded[:-2, 1:-1], padded[2:, 1:-1]),
            np.maximum(padded[1:-1, :-2], padded[1:-1, 2:]),
        )
        r_local = np.where(land, np.maximum(r_local, nbr_max), 0.0)

    # Also measure each strictly enclosed island's maximum inscribed radius so thin flanks
    # reflect true landform scale while tapering cleanly at narrow tips.
    enc_flat = enclosed.ravel().tolist()
    clear_flat = clear.ravel().tolist()
    visited_flat = [False] * n_cells
    comp_max_flat = [0.0] * n_cells
    for start_idx in np.flatnonzero(enclosed).tolist():
        if visited_flat[start_idx]:
            continue
        visited_flat[start_idx] = True
        q: deque[int] = deque([start_idx])
        members: list[int] = [start_idx]
        peak_r = clear_flat[start_idx]
        while q:
            idx = q.popleft()
            if idx >= cols:
                nb = idx - cols
                if enc_flat[nb] and not visited_flat[nb]:
                    visited_flat[nb] = True
                    q.append(nb)
                    members.append(nb)
                    v = clear_flat[nb]
                    if v > peak_r:
                        peak_r = v
            if idx < last_row_off:
                nb = idx + cols
                if enc_flat[nb] and not visited_flat[nb]:
                    visited_flat[nb] = True
                    q.append(nb)
                    members.append(nb)
                    v = clear_flat[nb]
                    if v > peak_r:
                        peak_r = v
            col = idx % cols
            if col > 0:
                nb = idx - 1
                if enc_flat[nb] and not visited_flat[nb]:
                    visited_flat[nb] = True
                    q.append(nb)
                    members.append(nb)
                    v = clear_flat[nb]
                    if v > peak_r:
                        peak_r = v
            if col < last_col:
                nb = idx + 1
                if enc_flat[nb] and not visited_flat[nb]:
                    visited_flat[nb] = True
                    q.append(nb)
                    members.append(nb)
                    v = clear_flat[nb]
                    if v > peak_r:
                        peak_r = v
        for m_idx in members:
            comp_max_flat[m_idx] = peak_r
    comp_max_r = np.array(comp_max_flat, dtype=np.float64).reshape(rows, cols)

    # Smooth interior mask: 1.0 on strictly enclosed islands, plus smooth coverage on narrow
    # interior rock fingers protruding between routes well away from the outer perimeter cliff.
    grid_x, grid_y = _world_grid(world_width_hu, world_height_hu, sampling)
    to_edge = np.minimum(world_width_hu / 2.0 - np.abs(grid_x), world_height_hu / 2.0 - np.abs(grid_y))
    wall = np.clip(np.asarray(outer_wall_mask, dtype=np.float64), 0.0, 1.0)
    away_from_rim = (1.0 - smoothstep(wall / 0.05)) * smoothstep((to_edge - 2400.0) / 1100.0)
    narrow_peninsula_w = away_from_rim * (1.0 - smoothstep((r_local - 1350.0) / 950.0))
    island_w = np.where(enclosed, 1.0, narrow_peninsula_w)
    if float(island_w.max()) <= 1e-4:
        return heights
    for _ in range(2):
        p = np.pad(island_w, 1, mode="edge")
        avg_w = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        island_w = np.where(land, np.maximum(island_w, avg_w), island_w * 0.5)
    island_w = np.clip(island_w * (1.0 - smoothstep((wall - 0.04) / 0.14)), 0.0, 1.0)
    if symmetry != "none":
        island_w = apply_symmetry(island_w, symmetry)

    # Effective half-width blends local cross-section width with enclosed component scale
    # so narrow necks stay low ridges while broad island bellies form stepped mesas.
    eff_r = np.where(enclosed, 0.72 * r_local + 0.28 * comp_max_r, r_local)
    if symmetry != "none":
        eff_r = apply_symmetry(eff_r, symmetry)

    # 2. Width-proportional height ceiling keeping narrow dividers clearly drivable (<20 deg)
    #    while broader interior islands form crisp stepped mesas instead of ambiguous 30-42 deg mounds:
    #    - Narrow divider (R <= 750 HU): gentle grassy rolling hill (slope < 20 deg).
    #    - Broad island (R >= 1100 HU): up to 0.80 * terrain_height_hu flat-topped rocky mesa.
    max_mesa_cap = 0.80 * th
    mesa_regime = smoothstep((eff_r - 820.0) / 520.0)
    gentle_cap = np.maximum(0.18 * eff_r - 12.0, 0.0)
    tall_cap = np.maximum(0.46 * eff_r - 40.0, 0.0)
    linear_cap = gentle_cap * (1.0 - mesa_regime) + tall_cap * mesa_regime
    plateau_cap = smooth_min(linear_cap, np.full_like(linear_cap, max_mesa_cap), max(220.0, 0.18 * th))

    # 3. Gentle rolling slope on low dividers, crisp cliff-flank + flat table-top on wide mesas.
    gentle_run = np.clip(eff_r * 0.88, 320.0, 1200.0)
    mesa_run = np.clip(eff_r * 0.40, 240.0, 680.0)
    foot_run = gentle_run * (1.0 - mesa_regime) + mesa_run * mesa_regime
    u = np.clip(clear / np.maximum(foot_run, 1.0), 0.0, 1.0)
    s = smoothstep(u)
    bench_w = smoothstep((eff_r - 950.0) / 550.0)
    u_bench = (s - 0.48) / 0.16
    stepped_profile = np.clip(s - 0.11 * bench_w * u_bench * np.exp(-u_bench * u_bench), 0.0, 1.0)
    crown_n = (
        0.65 * smooth_value_noise(seed, 941, world_width_hu, world_height_hu, cols, rows, 2400.0)
        + 0.35 * smooth_value_noise(seed, 947, world_width_hu, world_height_hu, cols, rows, 960.0)
    )
    if symmetry != "none":
        crown_n = apply_symmetry(crown_n, symmetry)
    crown_mod = 0.93 + 0.14 * crown_n

    mesa_rel_h = plateau_cap * stepped_profile * crown_mod
    base_z = np.asarray(floor_base_z, dtype=np.float64)
    cur_rel_h = np.maximum(np.asarray(heights, dtype=np.float64) - base_z, 0.0)

    # Pull protruding cones down onto the clean rolling-hill or stepped-mesa envelope without
    # creating steep 30-42 deg skirts on narrow dividers.
    soft_env = plateau_cap * crown_mod * np.power(np.clip(u, 0.0, 1.0), 0.72)
    mesa_upper = np.maximum(mesa_rel_h, np.minimum(cur_rel_h, soft_env))
    blend_k = np.maximum(0.18 * plateau_cap, 48.0)
    capped_rel = smooth_min(cur_rel_h, mesa_upper, blend_k)
    shaped_rel = 0.55 * capped_rel + 0.45 * np.minimum(cur_rel_h, mesa_upper * 1.04)
    final_rel = cur_rel_h * (1.0 - island_w) + shaped_rel * island_w
    return base_z + final_rel


_RING_8_DIAG = math.sqrt(0.5)
_RING_8_DIRS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (_RING_8_DIAG, _RING_8_DIAG),
    (0.0, 1.0),
    (-_RING_8_DIAG, _RING_8_DIAG),
    (-1.0, 0.0),
    (-_RING_8_DIAG, -_RING_8_DIAG),
    (0.0, -1.0),
    (_RING_8_DIAG, -_RING_8_DIAG),
)


def _bilinear_sample_world(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    x_hu: float,
    y_hu: float,
) -> float:
    rows, cols = heights.shape
    half_w = float(world_width_hu) / 2.0
    half_h = float(world_height_hu) / 2.0
    cx = min(max(float(x_hu), -half_w), half_w)
    cy = min(max(float(y_hu), -half_h), half_h)
    gx = (cx + half_w) / max(float(world_width_hu), 1e-9) * max(cols - 1, 0)
    gy = (cy + half_h) / max(float(world_height_hu), 1e-9) * max(rows - 1, 0)
    x0 = min(int(math.floor(gx)), max(cols - 2, 0))
    y0 = min(int(math.floor(gy)), max(rows - 2, 0))
    x1 = min(x0 + 1, cols - 1)
    y1 = min(y0 + 1, rows - 1)
    tx = gx - x0
    ty = gy - y0
    south = float(heights[y0, x0]) * (1.0 - tx) + float(heights[y0, x1]) * tx
    north = float(heights[y1, x0]) * (1.0 - tx) + float(heights[y1, x1]) * tx
    return south * (1.0 - ty) + north * ty


def sample_raw_terrain_height(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    x_hu: float,
    y_hu: float,
    *,
    sample_radius_hu: float = 256.0,
) -> float:
    """Sample a representative raw terrain height around ``(x_hu, y_hu)`` via center + 8-ring median.

    Invariant under 180-degree, Mirror-X, Mirror-Y, and Quad-XY transforms and robust against
    isolated single-cell noise spikes.
    """

    arr = np.asarray(heights, dtype=np.float64)
    samples = [_bilinear_sample_world(arr, world_width_hu, world_height_hu, x_hu, y_hu)]
    r = float(sample_radius_hu)
    if r > 0.0:
        for ux, uy in _RING_8_DIRS:
            samples.append(
                _bilinear_sample_world(
                    arr,
                    world_width_hu,
                    world_height_hu,
                    float(x_hu) + r * ux,
                    float(y_hu) + r * uy,
                )
            )
    return float(np.median(samples))


def resolve_adaptive_base_heights(
    raw_heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    base_points: Sequence[Point2D],
    base_offsets_hu: Sequence[float],
    base_auto_flags: Sequence[bool],
    base_connected_flags: Sequence[bool],
    *,
    default_floor_z_hu: float,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    min_auto_z_hu: float | None = None,
    min_manual_z_hu: float | None = None,
    sample_radius_hu: float = 256.0,
) -> tuple[float, ...]:
    """Resolve per-base target pad elevations in HU from raw terrain + manual offsets.

    Isolated bases with ``auto_height=True`` sample ``raw_heights`` dynamically via
    :func:`sample_raw_terrain_height` (averaged across NF/BE when symmetry is active
    so seed changes stay symmetric without craters or towers), then add ``base_offsets_hu``.
    Connected or fixed (``auto_height=False``) bases use ``default_floor_z_hu + offset``.
    """

    n = len(base_points)
    if n == 0:
        return ()
    refs: list[float] = []
    isolated_auto: list[bool] = []
    for i, pt in enumerate(base_points):
        is_auto = bool(base_auto_flags[i]) if i < len(base_auto_flags) else True
        is_conn = bool(base_connected_flags[i]) if i < len(base_connected_flags) else True
        is_iso_auto = is_auto and not is_conn
        isolated_auto.append(is_iso_auto)
        if is_iso_auto:
            ref_z = sample_raw_terrain_height(
                raw_heights,
                world_width_hu,
                world_height_hu,
                float(pt.x),
                float(pt.y),
                sample_radius_hu=sample_radius_hu,
            )
            if min_auto_z_hu is not None:
                ref_z = max(ref_z, float(min_auto_z_hu))
        else:
            ref_z = float(default_floor_z_hu)
        refs.append(ref_z)

    if symmetry_mode is not SymmetryMode.OFF and n == 2 and isolated_auto[0] and isolated_auto[1]:
        avg_ref = 0.5 * (refs[0] + refs[1])
        if min_auto_z_hu is not None:
            avg_ref = max(avg_ref, float(min_auto_z_hu))
        refs[0] = avg_ref
        refs[1] = avg_ref

    targets: list[float] = []
    for i in range(n):
        offset = float(base_offsets_hu[i]) if i < len(base_offsets_hu) else 0.0
        target = refs[i] + offset
        if min_manual_z_hu is not None and offset < 0.0:
            target = max(float(min_manual_z_hu), target)
        targets.append(target)
    return tuple(targets)


@dataclass(frozen=True)
class PadRingRadii:
    """Concentric pad geometry in HU: exact 100% flat build pad + harmonic smoothing run-out."""

    flat_radius_hu: float
    smoothing_radius_hu: float
    reach_scale: float
    outward_scale: float = 1.0


def style_pad_reach_params(style: TerrainStyle, *, isolated_auto: bool = False) -> tuple[float, float]:
    """Return ``(reach_scale, outward_scale)`` used by :func:`harmonic_embed_pads` for ``style``."""

    if style is TerrainStyle.CANYON:
        return (2.4, 0.80) if isolated_auto else (0.58, 0.80)
    if style in (TerrainStyle.HIGHLANDS, TerrainStyle.MESA, TerrainStyle.MOUNTAIN_FORTRESS):
        return (2.4, 1.0) if isolated_auto else (1.65, 1.0)
    if style is TerrainStyle.COAST:
        return (2.3, 1.0) if isolated_auto else (1.65, 1.0)
    if style is TerrainStyle.ISLANDS:
        return (2.2, 1.0) if isolated_auto else (1.55, 1.0)
    return (0.0, 0.0)


def harmonic_pad_smoothing_radius_hu(
    flat_radius_hu: float,
    *,
    reach_scale: float = 1.65,
    outward_scale: float = 1.0,
) -> float:
    """Return the outer harmonic smoothing run-out radius (HU) matching :func:`harmonic_embed_pads`.

    Inside ``flat_radius_hu``, the pad is guaranteed 100% flat; between ``flat_radius_hu`` and the
    returned radius, surrounding slopes blend harmonically into natural terrain.
    """

    r = float(flat_radius_hu)
    if r <= 0.0:
        return 0.0
    r_scale = float(reach_scale)
    if r_scale <= 0.0:
        return r
    out_scale = max(0.0, float(outward_scale))
    out_frac = 0.45 if r <= 800.0 else (0.19 if r <= 1650.0 else 0.15)
    mean_outward = r * out_scale * out_frac
    min_rim = 280.0 if r <= 800.0 else 340.0
    mean_rim = max(r * max(0.68, r_scale * 0.58), min_rim)
    mean_outer_span = max(r * max(r_scale * 1.25, 1.05), 820.0) * 1.06
    return r + mean_outward + max(mean_rim, 0.55 * mean_outer_span)


def effective_base_radius_hu(
    base: Base,
    settings: TerrainSettings,
    *,
    fallback_custom_hu: float = 0.0,
) -> float:
    """Resolve one base's effective flat pad radius in HU (per-base override or global setting)."""

    if base.radius_hu is not None:
        return float(base.radius_hu)
    if settings.base_pad_radius_hu is not None:
        return float(settings.base_pad_radius_hu)
    return float(fallback_custom_hu)


def effective_resource_radius_hu(resource: Resource, settings: TerrainSettings) -> float:
    """Resolve one resource node's effective flat pad radius in HU (per-resource override or global setting)."""

    if resource.radius_hu is not None:
        return float(resource.radius_hu)
    if settings.resource_pad_radius_hu is not None:
        return float(settings.resource_pad_radius_hu)
    return 0.0


def effective_junction_radius_hu(
    junction: Junction,
    settings: TerrainSettings,
    *,
    apply_style_cap: bool = True,
) -> float:
    """Resolve one junction's effective flat basin radius in HU matching the active terrain style."""

    if junction.radius is not None:
        return float(junction.radius)
    raw = float(settings.junction_basin_radius_hu or 0.0)
    if raw <= 0.0 or not apply_style_cap:
        return raw
    if settings.style in (TerrainStyle.HIGHLANDS, TerrainStyle.MOUNTAIN_FORTRESS):
        return min(raw, 1500.0)
    if settings.style is TerrainStyle.MESA:
        return min(raw, 1600.0)
    if settings.style is TerrainStyle.COAST:
        return min(raw, 1400.0)
    if settings.style is TerrainStyle.ISLANDS:
        return min(max(raw * 0.50, 640.0), 740.0)
    return raw


def is_base_route_connected(state: "ProjectState", base: Base) -> bool:
    """Return True when ``base`` is connected to any route explicitly or via legacy unanchored endpoints."""

    target_ep = RouteEndpoint.base(base.faction)
    for route in state.routes:
        if route.start_endpoint == target_ep or route.end_endpoint == target_ep:
            return True
        if route.start_endpoint is None and route.end_endpoint is None and route.points:
            first = route.points[0]
            last = route.points[-1]
            if (
                math.hypot(float(first.x) - float(base.x), float(first.y) - float(base.y)) <= 1.0
                or math.hypot(float(last.x) - float(base.x), float(last.y) - float(base.y)) <= 1.0
            ):
                return True
    return False


def pad_ring_radii_for_state(
    state: "ProjectState",
    kind: str,
    object_id: str,
    *,
    flat_radius_override_hu: float | None = None,
) -> PadRingRadii | None:
    """Resolve exact concentric ``(flat_radius_hu, smoothing_radius_hu)`` for one layout pad."""

    settings = state.terrain_settings
    norm_kind = str(kind).upper()
    isolated_auto = False
    flat_r = 0.0

    if norm_kind == "BASE":
        base = state.be_base if object_id == Faction.BE.value else state.nf_base if object_id == Faction.NF.value else None
        if base is None:
            return None
        isolated_auto = bool(base.auto_height) and not is_base_route_connected(state, base)
        if flat_radius_override_hu is not None:
            flat_r = float(flat_radius_override_hu)
        else:
            fallback = 1280.0 if (abs(float(base.base_height)) > 1e-6 or isolated_auto) else 0.0
            flat_r = effective_base_radius_hu(base, settings, fallback_custom_hu=fallback)
    elif norm_kind == "BUILD_PLOT":
        plot = next((p for p in state.build_plots if p.plot_id == object_id), None)
        if plot is None:
            return None
        flat_r = float(flat_radius_override_hu) if flat_radius_override_hu is not None else float(plot.radius_hu)
        candidates = (
            (state.be_base,)
            if plot.faction is Faction.BE
            else ((state.nf_base,) if plot.faction is Faction.NF else (state.be_base, state.nf_base))
        )
        nearest_base: Base | None = None
        nearest_d = float("inf")
        for base in candidates:
            if base is None:
                continue
            base_reach = max(effective_base_radius_hu(base, settings), 1280.0)
            d = math.hypot(float(plot.x) - float(base.x), float(plot.y) - float(base.y))
            if d <= base_reach + flat_r and d < nearest_d:
                nearest_d = d
                nearest_base = base
        if nearest_base is not None:
            isolated_auto = bool(nearest_base.auto_height) and not is_base_route_connected(state, nearest_base)
    elif norm_kind == "RESOURCE":
        resource = next((r for r in state.resources if r.resource_id == object_id), None)
        if resource is None:
            return None
        flat_r = (
            float(flat_radius_override_hu)
            if flat_radius_override_hu is not None
            else effective_resource_radius_hu(resource, settings)
        )
    elif norm_kind == "JUNCTION":
        junction = next((j for j in state.junctions if j.junction_id == object_id), None)
        if junction is None:
            return None
        flat_r = (
            float(flat_radius_override_hu)
            if flat_radius_override_hu is not None
            else effective_junction_radius_hu(junction, settings)
        )
    else:
        return None

    if flat_r <= 0.0:
        return None
    r_scale, out_scale = style_pad_reach_params(settings.style, isolated_auto=isolated_auto)
    smooth_r = harmonic_pad_smoothing_radius_hu(flat_r, reach_scale=r_scale, outward_scale=out_scale)
    return PadRingRadii(
        flat_radius_hu=flat_r,
        smoothing_radius_hu=smooth_r,
        reach_scale=r_scale,
        outward_scale=out_scale,
    )


__all__ = [
    "PadRingRadii",
    "apply_outer_horizon_lip",
    "apply_symmetry",
    "asymmetric_pad_angle_factor",
    "effective_base_radius_hu",
    "effective_junction_radius_hu",
    "effective_resource_radius_hu",
    "harmonic_embed_pads",
    "harmonic_pad_smoothing_radius_hu",
    "is_base_route_connected",
    "organic_coordinate_warp",
    "pad_ring_radii_for_state",
    "radial_horizon_falloff",
    "resolve_adaptive_base_heights",
    "sample_raw_terrain_height",
    "shape_inner_islands_as_mesas",
    "smooth_min",
    "smoothstep",
    "stream_power_erosion",
    "style_pad_reach_params",
    "thermal_erosion",
    "worley_cellular_field",
]
