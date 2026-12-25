//! Procedural soft RGBA8 particle sprite synthesis and deterministic `exp(x)` helper.
//!
//! Uses only `glam::DVec2` (`libm`-backed trig) and a pure-Rust range-reduced Taylor `exp`
//! so procedural sprites and damped kinematics stay bit-identical across Linux, Windows, and Wine.

use std::f64::consts::{LN_2, LOG2_E};

use glam::DVec2;

/// Generates a soft procedural RGBA8 particle sprite (`size x size`) when a VTF is absent.
pub fn synthesize_particle_sprite_rgba(material: &str, additive: bool, size: u32) -> Vec<u8> {
    let sz = size.clamp(4, 256) as usize;
    let key = material.to_ascii_lowercase();
    let has = |terms: &[&str]| terms.iter().any(|t| key.contains(t));
    let is_smoke = has(&["smoke", "cloud", "dust", "steam", "fog", "ash", "puff"]);
    let is_streak = !is_smoke
        && has(&[
            "rain", "drop", "spark", "tracer", "trail", "beam", "laser", "streak",
        ]);
    let is_snow = has(&["snow", "flake", "crystal"]);
    let glow = !is_smoke
        && (additive || has(&["fire", "flame", "glow", "flash", "bloom", "flare", "corona"]));
    let lobes = [
        (0.0, 0.0, 0.56, 0.72),
        (-0.26, -0.14, 0.42, 0.56),
        (0.27, -0.10, 0.40, 0.52),
        (-0.18, 0.24, 0.39, 0.48),
        (0.22, 0.22, 0.36, 0.44),
    ];
    let mut rgba = vec![0u8; sz * sz * 4];
    let inv = 1.0 / (sz as f64);
    for y in 0..sz {
        let ny = ((y as f64 + 0.5) * inv) * 2.0 - 1.0;
        for x in 0..sz {
            let nx = ((x as f64 + 0.5) * inv) * 2.0 - 1.0;
            let r2 = nx * nx + ny * ny;
            let r = r2.sqrt();
            let (lum, alpha) = if is_streak {
                let dx = (nx / 0.24).abs();
                let y_fade = (1.0 - ny * ny).max(0.0);
                let body = det_exp(-dx * dx * 2.4) * (0.55 * y_fade + 0.45 * y_fade.sqrt());
                let head = det_exp(-(nx * nx * 10.0 + (ny + 0.15) * (ny + 0.15) * 3.5));
                (
                    (0.88 + 0.12 * head).min(1.0),
                    (body * 0.92 + head * 0.35).clamp(0.0, 1.0),
                )
            } else if is_snow {
                let sp = DVec2::from_angle(DVec2::new(nx, ny).to_angle() * 6.0)
                    .x
                    .max(0.0);
                let sp2 = sp * sp;
                let spokes = sp2 * sp2;
                let star = (1.0 - r / (0.42 + 0.44 * spokes)).clamp(0.0, 1.0);
                (
                    1.0,
                    (star * 0.72 + det_exp(-r2 * 12.0) * 0.75).clamp(0.0, 1.0) * smooth_edge(r),
                )
            } else if glow {
                let core = det_exp(-r2 * 10.5);
                (
                    0.85 + 0.15 * core,
                    (core * 0.75 + det_exp(-r2 * 3.4) * 0.75).clamp(0.0, 1.0) * smooth_edge(r),
                )
            } else {
                let mut d = 0.0f64;
                for (lx, ly, lr, lw) in lobes {
                    let (dx, dy) = ((nx - lx) / lr, (ny - ly) / lr);
                    let d2 = dx * dx + dy * dy;
                    if d2 < 1.0 {
                        let w = 1.0 - d2;
                        d += w * w * lw;
                    }
                }
                let grain = 0.90 + 0.10 * DVec2::from_angle(nx * 7.0 + ny * 5.0).x;
                (
                    (0.78 - ny * 0.16).clamp(0.55, 1.0) * grain,
                    (d * 0.85).clamp(0.0, 1.0) * smooth_edge(r),
                )
            };
            let i = (y * sz + x) * 4;
            let c = (lum * 255.0).round().clamp(0.0, 255.0) as u8;
            rgba[i..i + 3].copy_from_slice(&[c, c, c]);
            rgba[i + 3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    rgba
}

#[inline]
fn smooth_edge(r: f64) -> f64 {
    let t = ((1.0 - r) / 0.24).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Pure-Rust deterministic `exp(x)` (range reduction + degree-13 Taylor, exact to `< 1e-14`).
#[inline]
pub(crate) fn det_exp(x: f64) -> f64 {
    let xc = x.clamp(-700.0, 80.0);
    let k = (xc * LOG2_E).round();
    let r = xc - k * LN_2;
    let mut acc = 1.0;
    for n in (1..=13).rev() {
        acc = 1.0 + acc * r / (n as f64);
    }
    acc * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

/// Converts Source Engine's per-30Hz-tick `Movement Basic` drag into continuous damping rate `k`
/// (`/s`), matching `pow(1 - drag, 30 * dt) = exp(-k * dt)` (`k = -30 * ln(1 - drag)`).
#[inline]
pub(crate) fn source_drag_rate(drag: f32) -> f64 {
    if !drag.is_finite() || drag <= 0.0 {
        return 0.0;
    }
    let d = f64::from(drag);
    if d < 0.95 {
        let mut pow = d;
        let mut sum = 0.0;
        for n in 1..=24 {
            sum += pow / (n as f64);
            pow *= d;
        }
        30.0 * sum
    } else {
        90.0
    }
}
