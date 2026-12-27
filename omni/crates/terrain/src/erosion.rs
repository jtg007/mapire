use std::f64::consts::PI;

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::heightfield::HeightField;
use crate::noise::SeededRng;

const DEG_TO_RAD: f64 = PI / 180.0;

/// Configuration for deterministic hydraulic, thermal, and alpine ridge erosion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErosionConfig {
    pub seed: u64,
    pub droplets: usize,
    pub max_steps: usize,
    pub inertia: f64,
    pub sediment_capacity: f64,
    pub min_slope: f64,
    pub deposit_speed: f64,
    pub erode_speed: f64,
    pub evaporate_speed: f64,
    pub gravity: f64,
    pub thermal_iterations: usize,
    pub talus_angle_deg: f64,
    pub alpine_sharpen: f64,
}

impl Default for ErosionConfig {
    fn default() -> Self {
        Self {
            seed: 1337,
            droplets: 2_500,
            max_steps: 36,
            inertia: 0.22,
            sediment_capacity: 4.0,
            min_slope: 0.01,
            deposit_speed: 0.25,
            erode_speed: 0.25,
            evaporate_speed: 0.02,
            gravity: 4.0,
            thermal_iterations: 4,
            talus_angle_deg: 40.0,
            alpine_sharpen: 0.12,
        }
    }
}

/// Runs hydraulic droplet erosion, thermal talus relaxation, and optional alpine ridge sharpening.
pub fn erode_heightfield(hf: &mut HeightField, cfg: &ErosionConfig) {
    if cfg.droplets > 0 {
        apply_hydraulic_erosion(hf, cfg);
    }
    if cfg.thermal_iterations > 0 {
        apply_thermal_erosion(hf, cfg.thermal_iterations, cfg.talus_angle_deg);
    }
    if cfg.alpine_sharpen > 1e-6 {
        apply_alpine_sharpen(hf, cfg.alpine_sharpen);
    }
}

/// Deterministic droplet-based hydraulic erosion in pure `f64` (zero `std::f64` trig).
pub fn apply_hydraulic_erosion(hf: &mut HeightField, cfg: &ErosionConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 {
        return;
    }

    let mut rng = SeededRng::from_seed(cfg.seed, "omni-terrain-hydraulic");
    let max_x = (w - 2) as f64;
    let max_y = (h - 2) as f64;
    let cell = hf.cell_size();
    let cell_scale = ((cell.x + cell.y) * 0.5).max(1.0);

    for _ in 0..cfg.droplets {
        let mut px = rng.next_range(1.0, max_x);
        let mut py = rng.next_range(1.0, max_y);
        let mut dx = 0.0f64;
        let mut dy = 0.0f64;
        let mut speed = 1.0f64;
        let mut water = 1.0f64;
        let mut sediment = 0.0f64;

        for _ in 0..cfg.max_steps {
            let ix = px.floor() as usize;
            let iy = py.floor() as usize;
            if ix >= w - 1 || iy >= h - 1 {
                break;
            }
            let u = px - (ix as f64);
            let v = py - (iy as f64);

            let (height_old, gx, gy) = sample_height_and_grad(hf, ix, iy, u, v);
            dx = dx * cfg.inertia - gx * (1.0 - cfg.inertia);
            dy = dy * cfg.inertia - gy * (1.0 - cfg.inertia);

            let len = (dx * dx + dy * dy).sqrt();
            if len <= 1e-9 {
                let ang = rng.next_range(0.0, 2.0 * PI);
                let sc = DVec2::from_angle(ang);
                dx = sc.x;
                dy = sc.y;
            } else {
                dx /= len;
                dy /= len;
            }

            px += dx;
            py += dy;
            if px < 1.0 || py < 1.0 || px >= max_x || py >= max_y {
                break;
            }

            let nx = px.floor() as usize;
            let ny = py.floor() as usize;
            let nu = px - (nx as f64);
            let nv = py - (ny as f64);
            let (height_new, _, _) = sample_height_and_grad(hf, nx, ny, nu, nv);

            let delta_h = (height_new - height_old) / cell_scale;
            let capacity = ((-delta_h).max(cfg.min_slope))
                * speed
                * water
                * cfg.sediment_capacity
                * cell_scale;

            if sediment > capacity || delta_h > 0.0 {
                let deposit = if delta_h > 0.0 {
                    (delta_h * cell_scale).min(sediment)
                } else {
                    (sediment - capacity) * cfg.deposit_speed
                };
                sediment -= deposit;
                add_bilinear(hf, ix, iy, u, v, deposit);
            } else {
                let erode = ((capacity - sediment) * cfg.erode_speed).min(-delta_h * cell_scale);
                sediment += erode;
                add_bilinear(hf, ix, iy, u, v, -erode);
            }

            let next_speed_sq = (speed * speed - delta_h * cfg.gravity).max(0.01);
            speed = next_speed_sq.sqrt().min(16.0);
            water *= (1.0 - cfg.evaporate_speed).clamp(0.1, 1.0);
            if water < 0.01 {
                break;
            }
        }
    }
}

/// Deterministic thermal talus relaxation limiting cliff overhangs beyond `talus_angle_deg`.
pub fn apply_thermal_erosion(hf: &mut HeightField, iterations: usize, talus_angle_deg: f64) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 {
        return;
    }

    let rad = talus_angle_deg.clamp(10.0, 80.0) * DEG_TO_RAD;
    let sc = DVec2::from_angle(rad);
    let tan_talus = sc.y / sc.x;
    let cell = hf.cell_size();
    let max_diff_x = tan_talus * cell.x;
    let max_diff_y = tan_talus * cell.y;
    let max_diff_d = tan_talus * cell.length();

    let mut delta = vec![0.0f64; w * h];
    let neighbors: [(isize, isize, f64); 8] = [
        (-1, 0, max_diff_x),
        (1, 0, max_diff_x),
        (0, -1, max_diff_y),
        (0, 1, max_diff_y),
        (-1, -1, max_diff_d),
        (1, -1, max_diff_d),
        (-1, 1, max_diff_d),
        (1, 1, max_diff_d),
    ];

    for _ in 0..iterations {
        delta.fill(0.0);
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let cur = hf.get(x, y);
                let mut total_excess = 0.0;
                let mut max_excess = 0.0;
                let mut excess = [0.0f64; 8];

                for (k, &(ox, oy, talus)) in neighbors.iter().enumerate() {
                    let nx = (x as isize + ox) as usize;
                    let ny = (y as isize + oy) as usize;
                    let diff = cur - hf.get(nx, ny);
                    if diff > talus {
                        let ex = diff - talus;
                        excess[k] = ex;
                        total_excess += ex;
                        if ex > max_excess {
                            max_excess = ex;
                        }
                    }
                }

                if total_excess > 1e-9 {
                    let transfer = max_excess * 0.45;
                    delta[y * w + x] -= transfer;
                    for (k, &(ox, oy, _)) in neighbors.iter().enumerate() {
                        if excess[k] > 0.0 {
                            let nx = (x as isize + ox) as usize;
                            let ny = (y as isize + oy) as usize;
                            delta[ny * w + nx] += transfer * (excess[k] / total_excess);
                        }
                    }
                }
            }
        }
        for (dst, &d) in hf.heights.iter_mut().zip(delta.iter()) {
            *dst += d;
        }
    }
}

/// Steepest wall that the light compiler shades cleanly. Above it, black patches appear on the rock
/// (measured on a built canyon: clean at 69°, thin lines at 72°, every tenth sample from 76°).
pub const MAX_CLEANLY_LIT_SLOPE_DEG: f64 = 69.0;

/// Flattens only what is steeper than `max_deg` between neighboring points, half on each side, so
/// that the height in the middle of a wall and everything flatter stays where it is.
pub fn limit_slope(hf: &mut HeightField, max_deg: f64) {
    const DONE_HU: f64 = 0.25;
    let slope = DVec2::from_angle(max_deg.clamp(1.0, 89.0) * DEG_TO_RAD);
    let cell = hf.cell_size() * (slope.y / slope.x);
    let (w, h) = (hf.width, hf.height);
    for _ in 0..400 {
        let mut worst = 0.0f64;
        // Every other edge at a time, so that neighboring edges do not disturb each other.
        for (step_x, step_y, limit) in [(1, 0, cell.x), (0, 1, cell.y)] {
            for start in 0..2 {
                for y in 0..h - step_y {
                    for x in 0..w - step_x {
                        if (x * step_x + y * step_y) % 2 != start {
                            continue;
                        }
                        let (low, high) = (hf.get(x, y), hf.get(x + step_x, y + step_y));
                        let excess = ((high - low).abs() - limit).max(0.0) * 0.5;
                        if excess > 0.0 {
                            let shift = excess * (high - low).signum();
                            hf.set(x, y, low + shift);
                            hf.set(x + step_x, y + step_y, high - shift);
                            worst = worst.max(excess);
                        }
                    }
                }
            }
        }
        if worst < DONE_HU {
            break;
        }
    }
}

/// Subtle alpine ridge-sharpening unsharp mask emphasizing convex crests and valley floors.
pub fn apply_alpine_sharpen(hf: &mut HeightField, strength: f64) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 {
        return;
    }
    let s = strength.clamp(0.0, 0.5);
    let orig = hf.heights.clone();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let avg = 0.25 * (orig[idx - 1] + orig[idx + 1] + orig[idx - w] + orig[idx + w]);
            let detail = orig[idx] - avg;
            hf.heights[idx] = orig[idx] + detail * s;
        }
    }
}

fn sample_height_and_grad(
    hf: &HeightField,
    ix: usize,
    iy: usize,
    u: f64,
    v: f64,
) -> (f64, f64, f64) {
    let h00 = hf.get(ix, iy);
    let h10 = hf.get(ix + 1, iy);
    let h01 = hf.get(ix, iy + 1);
    let h11 = hf.get(ix + 1, iy + 1);
    let gx = (h10 - h00) * (1.0 - v) + (h11 - h01) * v;
    let gy = (h01 - h00) * (1.0 - u) + (h11 - h10) * u;
    let height =
        h00 * (1.0 - u) * (1.0 - v) + h10 * u * (1.0 - v) + h01 * (1.0 - u) * v + h11 * u * v;
    (height, gx, gy)
}

fn add_bilinear(hf: &mut HeightField, ix: usize, iy: usize, u: f64, v: f64, amount: f64) {
    let w00 = (1.0 - u) * (1.0 - v);
    let w10 = u * (1.0 - v);
    let w01 = (1.0 - u) * v;
    let w11 = u * v;
    let width = hf.width;
    hf.heights[iy * width + ix] += amount * w00;
    hf.heights[iy * width + (ix + 1)] += amount * w10;
    hf.heights[(iy + 1) * width + ix] += amount * w01;
    hf.heights[(iy + 1) * width + (ix + 1)] += amount * w11;
}
