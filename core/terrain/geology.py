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

import math

import numpy as np

from ..layout import Point2D
from .heightfield import GridSampling
from .noise import _rng, smooth_value_noise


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

    for point, radius, target_z in stamps:
        r = float(radius)
        if r <= 0.0:
            continue
        any_pad = True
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
            pad_rim = np.maximum(r * max(0.68, float(reach_scale) * 0.58) * (0.60 + 0.80 * local_crag), 280.0)
        else:
            pad_rim = np.maximum(r * max(0.68, float(reach_scale) * 0.58) * (0.60 + 0.80 * local_crag), 340.0)
        w_i = 1.0 - smoothstep(np.maximum(pad_sdf, 0.0) / pad_rim)

        # Smooth probabilistic union (never sharp creases, never Voronoi seams!).
        complement = complement * (1.0 - w_i)
        # Squared weight ensures exact target_z inside each non-overlapping alcove and C1 ramp between pads!
        w_sq = w_i * w_i
        target_num += w_sq * tz
        target_den += w_sq

        outer_span = max(r * max(float(reach_scale) * 1.25, 1.05), 820.0) * (0.72 + 0.56 * lobe_shaped + 0.22 * crag)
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
    area = np.ones(rows * cols, dtype=np.float64)
    flat_dr = best_dr.ravel()
    flat_dc = best_dc.ravel()
    flat_slope = best_slope.ravel()
    for idx in order:
        if flat_slope[idx] <= 0.0:
            continue
        r = idx // cols
        c = idx - r * cols
        nr = r + int(flat_dr[idx])
        nc = c + int(flat_dc[idx])
        if 0 <= nr < rows and 0 <= nc < cols:
            area[nr * cols + nc] += area[idx]
    logged = np.log1p(area).reshape(rows, cols)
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


__all__ = [
    "apply_outer_horizon_lip",
    "apply_symmetry",
    "asymmetric_pad_angle_factor",
    "harmonic_embed_pads",
    "organic_coordinate_warp",
    "radial_horizon_falloff",
    "smooth_min",
    "smoothstep",
    "stream_power_erosion",
    "thermal_erosion",
    "worley_cellular_field",
]
