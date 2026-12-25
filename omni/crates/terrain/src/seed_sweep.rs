//! Pure deterministic multi-seed terrain evaluator with Pareto-frontier marking.
//!
//! All computations use `f64` algebraic math plus `glam` (`libm`-backed `DVec2::to_angle`)
//! and `omni-terrain`'s deterministic archetype/erosion pipeline so Linux and Windows/Wine
//! produce bit-identical scores and Pareto classifications.

use std::f64::consts::PI;

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::archetypes::{LandscapeArchetype, generate_archetype_heightfield};
use crate::erosion::{ErosionConfig, erode_heightfield};
use crate::heightfield::HeightField;

const RAD_TO_DEG: f64 = 180.0 / PI;
const SWEEP_GRID_SIZE: usize = 33;
const SWEEP_EROSION_DROPLETS: usize = 250;
const SWEEP_EROSION_MAX_STEPS: usize = 24;
const SWEEP_THERMAL_ITERS: usize = 2;
const BUILDABLE_FLAT_MAX_DEG: f64 = 12.0;
const VEHICLE_WALKABLE_MAX_DEG: f64 = 28.0;
const DEFAULT_SPAN_HU: f64 = 4096.0;
const MIN_SPAN_HU: f64 = 256.0;
const DEFAULT_AMPLITUDE_HU: f64 = 512.0;

const WEIGHT_FLAT: f64 = 0.35;
const WEIGHT_WALKABLE: f64 = 0.35;
const WEIGHT_SYMMETRY: f64 = 0.30;

/// Evaluated playability and balance metrics for a single candidate seed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedSweepCandidate {
    pub seed: u64,
    /// Percentage of terrain samples with slope `<= 12 deg` (`0..=100`).
    pub buildable_flat_pct: f64,
    /// Percentage of terrain samples with slope `<= 28 deg` (`0..=100`).
    pub vehicle_walkable_pct: f64,
    /// Vertical span `max_z - min_z` in Hammer Units.
    pub relief_hu: f64,
    /// Balance score between BE and NF halves (`0..=100`, `100` = perfectly balanced).
    pub symmetry_balance_pct: f64,
    /// Weighted playability score (`0..=100`).
    pub composite_score: f64,
    /// True when no other candidate dominates across `(flat, walkable, symmetry)`.
    pub is_pareto: bool,
}

/// Summary report returned by [`evaluate_seed_sweep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedSweepReport {
    pub archetype: LandscapeArchetype,
    pub world_span_hu: f64,
    pub amplitude_hu: f64,
    pub candidates: Vec<SeedSweepCandidate>,
    pub best_seed: u64,
}

/// Evaluates `count.clamp(2, 16)` deterministic seeds (`base_seed + i`) on a fast `33x33` grid.
///
/// Marks non-dominated Pareto-optimal candidates across `(buildable_flat_pct,
/// vehicle_walkable_pct, symmetry_balance_pct)` and selects `best_seed` by highest
/// `composite_score` (which is strictly monotone in all three objectives and thus guaranteed
/// to lie on the Pareto frontier).
pub fn evaluate_seed_sweep(
    archetype: LandscapeArchetype,
    base_seed: u64,
    count: usize,
    world_span_hu: f64,
    amplitude_hu: f64,
) -> SeedSweepReport {
    let n = count.clamp(2, 16);
    let span = if world_span_hu.is_finite() && world_span_hu > 0.0 {
        world_span_hu.max(MIN_SPAN_HU)
    } else {
        DEFAULT_SPAN_HU
    };
    let amp = if amplitude_hu.is_finite() {
        amplitude_hu.abs()
    } else {
        DEFAULT_AMPLITUDE_HU
    };

    let half = span * 0.5;
    let world_min = DVec2::new(-half, -half);
    let world_max = DVec2::new(half, half);

    let mut candidates = Vec::with_capacity(n);
    for i in 0..n {
        let seed = base_seed.wrapping_add(i as u64);
        candidates.push(evaluate_single_seed(
            archetype, seed, world_min, world_max, amp,
        ));
    }

    mark_pareto_front(&mut candidates);

    let mut best_idx = 0usize;
    for (i, cand) in candidates.iter().enumerate().skip(1) {
        if cand.composite_score > candidates[best_idx].composite_score {
            best_idx = i;
        }
    }
    let best_seed = candidates[best_idx].seed;

    SeedSweepReport {
        archetype,
        world_span_hu: span,
        amplitude_hu: amp,
        candidates,
        best_seed,
    }
}

fn evaluate_single_seed(
    archetype: LandscapeArchetype,
    seed: u64,
    world_min: DVec2,
    world_max: DVec2,
    amplitude_hu: f64,
) -> SeedSweepCandidate {
    let mut hf = generate_archetype_heightfield(
        archetype,
        SWEEP_GRID_SIZE,
        SWEEP_GRID_SIZE,
        world_min,
        world_max,
        0.0,
        amplitude_hu,
        seed,
    );
    let erosion = ErosionConfig {
        seed,
        droplets: SWEEP_EROSION_DROPLETS,
        max_steps: SWEEP_EROSION_MAX_STEPS,
        thermal_iterations: SWEEP_THERMAL_ITERS,
        ..ErosionConfig::default()
    };
    erode_heightfield(&mut hf, &erosion);

    let (min_z, max_z) = hf.min_max_height();
    let relief_hu = (max_z - min_z).max(0.0);
    let (buildable_flat_pct, vehicle_walkable_pct) = compute_slope_coverage(&hf);
    let symmetry_balance_pct = compute_symmetry_balance_pct(&hf, archetype, relief_hu);
    let composite_score = (WEIGHT_FLAT * buildable_flat_pct
        + WEIGHT_WALKABLE * vehicle_walkable_pct
        + WEIGHT_SYMMETRY * symmetry_balance_pct)
        .clamp(0.0, 100.0);

    SeedSweepCandidate {
        seed,
        buildable_flat_pct,
        vehicle_walkable_pct,
        relief_hu,
        symmetry_balance_pct,
        composite_score,
        is_pareto: false,
    }
}

fn compute_slope_coverage(hf: &HeightField) -> (f64, f64) {
    let w = hf.width;
    let h = hf.height;
    let cell = hf.cell_size();
    let dx_unit = cell.x.abs().max(1e-6);
    let dy_unit = cell.y.abs().max(1e-6);

    let mut flat_count = 0usize;
    let mut walkable_count = 0usize;
    let total = (w * h).max(1);

    for gy in 0..h {
        let y_lo = gy.saturating_sub(1);
        let y_hi = (gy + 1).min(h - 1);
        let dy = ((y_hi - y_lo).max(1) as f64) * dy_unit;
        for gx in 0..w {
            let x_lo = gx.saturating_sub(1);
            let x_hi = (gx + 1).min(w - 1);
            let dx = ((x_hi - x_lo).max(1) as f64) * dx_unit;

            let dz_dx = (hf.get(x_hi, gy) - hf.get(x_lo, gy)) / dx;
            let dz_dy = (hf.get(gx, y_hi) - hf.get(gx, y_lo)) / dy;
            let horiz_grad = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt();
            let slope_deg = DVec2::new(1.0, horiz_grad).to_angle() * RAD_TO_DEG;

            if slope_deg <= BUILDABLE_FLAT_MAX_DEG {
                flat_count += 1;
            }
            if slope_deg <= VEHICLE_WALKABLE_MAX_DEG {
                walkable_count += 1;
            }
        }
    }

    let denom = total as f64;
    let flat_pct = ((flat_count as f64) * 100.0 / denom).clamp(0.0, 100.0);
    let walkable_pct = ((walkable_count as f64) * 100.0 / denom).clamp(0.0, 100.0);
    (flat_pct, walkable_pct)
}

/// Measures height balance between mirrored BE/NF halves (`100` = perfectly balanced).
///
/// Five archetypes pair both bases through the map center; `Coast` mirrors them across the
/// north-west to south-east diagonal, so both teams share one sea side.
fn compute_symmetry_balance_pct(
    hf: &HeightField,
    archetype: LandscapeArchetype,
    relief_hu: f64,
) -> f64 {
    if relief_hu <= 1e-6 {
        return 100.0;
    }
    let w = hf.width;
    let h = hf.height;
    let mirrored = matches!(archetype, LandscapeArchetype::Coast) && w == h;
    let mut sum_abs_diff = 0.0f64;

    for gy in 0..h {
        for gx in 0..w {
            let (mx, my) = if mirrored {
                (w - 1 - gy, h - 1 - gx)
            } else {
                (w - 1 - gx, h - 1 - gy)
            };
            sum_abs_diff += (hf.get(gx, gy) - hf.get(mx, my)).abs();
        }
    }
    let mae = sum_abs_diff / ((w * h).max(1) as f64);
    ((1.0 - (mae / relief_hu).clamp(0.0, 1.0)) * 100.0).clamp(0.0, 100.0)
}

fn mark_pareto_front(candidates: &mut [SeedSweepCandidate]) {
    let n = candidates.len();
    for i in 0..n {
        let a = &candidates[i];
        let mut dominated = false;
        for (j, b) in candidates.iter().enumerate() {
            if i != j && dominates(b, a) {
                dominated = true;
                break;
            }
        }
        candidates[i].is_pareto = !dominated;
    }
}

#[inline]
fn dominates(b: &SeedSweepCandidate, a: &SeedSweepCandidate) -> bool {
    let ge_all = b.buildable_flat_pct >= a.buildable_flat_pct
        && b.vehicle_walkable_pct >= a.vehicle_walkable_pct
        && b.symmetry_balance_pct >= a.symmetry_balance_pct;
    let gt_any = b.buildable_flat_pct > a.buildable_flat_pct
        || b.vehicle_walkable_pct > a.vehicle_walkable_pct
        || b.symmetry_balance_pct > a.symmetry_balance_pct;
    ge_all && gt_any
}
