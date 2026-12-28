//! Makes ground that comes from a picture look natural: removes the steps of 8-bit pictures,
//! breaks up smooth slopes and paints rock where nothing would stay lying.

use omni_map::HeightImage;

use crate::erosion::{ErosionConfig, MAX_CLEANLY_LIT_SLOPE_DEG, erode_heightfield, limit_slope};
use crate::heightfield::HeightField;
use crate::noise::fbm_2d;

/// Water drops per terrain point at full strength. More only wash out the shape of the picture.
const DROPS_PER_POINT: f64 = 0.35;
/// Ground flatter than the first angle is left alone, so routes and building land stay as drawn;
/// from the second on it is the side of a hill.
const SIDE_DEG: (f64, f64) = (19.0, 31.0);

/// Smooths the terraces out of a picture with only 256 gray levels. No point moves further than
/// one level, so the shape stays.
pub(crate) fn without_steps(image: HeightImage, level: f64) -> HeightImage {
    let (w, h) = (image.width, image.height);
    if w < 8 || h < 8 {
        return image;
    }
    let source = image.values.clone();
    let mut now = image.values;
    for _ in 0..24 {
        let before = now.clone();
        let at = |x: usize, y: usize| before[y * w + x];
        for y in 0..h {
            for x in 0..w {
                let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
                let around = (at(x0, y) + at(x1, y) + at(x, y0) + at(x, y1)) * 0.25;
                let i = y * w + x;
                let mixed = before[i] + (around - before[i]) * 0.6;
                now[i] = mixed.clamp(source[i] - level * 0.5, source[i] + level * 0.5);
            }
        }
    }
    HeightImage {
        width: w,
        height: h,
        values: now,
    }
}

/// Lets water and falling rock work on the ground. `strength` 0 leaves it as it is, 1 is old,
/// deeply furrowed land. Level ground and gentle ramps stay as they are.
pub fn weather(hf: &mut HeightField, strength: f64, seed: u64) {
    let strength = strength.clamp(0.0, 1.0);
    if strength > 0.0 {
        let points = (hf.width * hf.height) as f64;
        bend_slopes(hf, strength, seed);
        raise_walls(hf, strength, seed);
        roughen_slopes(hf, strength, seed);
        erode_heightfield(
            hf,
            &ErosionConfig {
                seed,
                droplets: (points * DROPS_PER_POINT * strength) as usize,
                thermal_iterations: 2,
                talus_angle_deg: 56.0,
                alpine_sharpen: 0.0,
                ..ErosionConfig::default()
            },
        );
        soften_slopes(hf);
    }
    limit_slope(hf, MAX_CLEANLY_LIT_SLOPE_DEG);
}

/// How much every point belongs to the side of a hill, 0..=1, with soft borders.
fn sides(hf: &HeightField) -> Vec<f64> {
    let (w, h) = (hf.width, hf.height);
    let raw = (0..w * h)
        .map(|i| {
            let p = hf.grid_to_world(i % w, i / w);
            smooth(SIDE_DEG.0, SIDE_DEG.1, hf.sample_slope_deg(p.x, p.y))
        })
        .collect();
    blurred(raw, w, 1)
}

fn blurred(mut v: Vec<f64>, w: usize, rounds: usize) -> Vec<f64> {
    let h = v.len() / w;
    for _ in 0..rounds {
        let old = v.clone();
        for (i, slot) in v.iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            let around = old[y * w + x.saturating_sub(1)]
                + old[y * w + (x + 1).min(w - 1)]
                + old[y.saturating_sub(1) * w + x]
                + old[(y + 1).min(h - 1) * w + x];
            *slot = old[i] * 0.5 + around * 0.125;
        }
    }
    v
}

/// Bends the sides of hills into bays and spurs; drawn hills have ruler-straight sides.
fn bend_slopes(hf: &mut HeightField, strength: f64, seed: u64) {
    let cell = hf.cell_size().max_element().max(1.0);
    let side = sides(hf);
    let from = hf.clone();
    let w = hf.width;
    for (i, z) in hf.heights.iter_mut().enumerate() {
        if side[i] > 0.0 {
            let p = from.grid_to_world(i % w, i / w);
            let q = p / (cell * 13.0);
            let push = 3.4 * cell * strength * side[i];
            let x = p.x + push * fbm_2d(q.x, q.y, seed ^ 0x61, 3, 2.0, 0.5);
            let y = p.y + push * fbm_2d(q.x + 31.7, q.y - 8.3, seed ^ 0x62, 3, 2.0, 0.5);
            *z = from.sample_height(x, y);
        }
    }
}

/// Gives high sides the profile of real ones: a wall on top and fallen rock at its foot.
fn raise_walls(hf: &mut HeightField, strength: f64, seed: u64) {
    const REACH: usize = 4;
    let (w, h) = (hf.width, hf.height);
    let cell = hf.cell_size().max_element().max(1.0);
    let side = sides(hf);
    let spread = |pick: fn(f64, f64) -> f64| {
        let mut v = hf.heights.clone();
        for _ in 0..REACH {
            let old = v.clone();
            for (i, slot) in v.iter_mut().enumerate() {
                let (x, y) = (i % w, i / w);
                *slot = [
                    old[y * w + x.saturating_sub(1)],
                    old[y * w + (x + 1).min(w - 1)],
                    old[y.saturating_sub(1) * w + x],
                    old[(y + 1).min(h - 1) * w + x],
                ]
                .into_iter()
                .fold(old[i], pick);
            }
        }
        blurred(v, w, 3)
    };
    let (low, high) = (spread(f64::min), spread(f64::max));
    for i in 0..w * h {
        let rise = high[i] - low[i];
        if side[i] <= 0.0 || rise < 1.0 {
            continue;
        }
        let p = hf.grid_to_world(i % w, i / w) / (cell * 17.0);
        // Some stretches are walls, others stay grassy slopes.
        let wall = smooth(-0.35, 0.3, fbm_2d(p.x, p.y, seed ^ 0x63, 2, 2.0, 0.5));
        let t = ((hf.heights[i] - low[i]) / rise).clamp(0.0, 1.0);
        let steep = smooth(0.36, 0.80, t) * 0.74 + t * 0.26;
        let share = side[i] * wall * strength * smooth(140.0, 420.0, rise);
        hf.heights[i] += (steep - t) * rise * share;
    }
}

/// Ledges and gullies on slopes. Without them a hill from a picture looks like a wet cloth.
fn roughen_slopes(hf: &mut HeightField, strength: f64, seed: u64) {
    let cell = hf.cell_size().max_element().max(1.0);
    let w = hf.width;
    let side = sides(hf);
    for (i, side) in side.into_iter().enumerate() {
        if side > 0.0 {
            let p = hf.grid_to_world(i % w, i / w);
            let q = p / (cell * 8.0);
            let coarse = fbm_2d(q.x, q.y, seed ^ 0x51, 2, 2.1, 0.45);
            // Folded noise has sharp ridges and round hollows, like rock.
            let ledge = 0.55 - 2.2 * coarse.abs();
            hf.heights[i] += side * strength * ledge * cell * 0.42;
        }
    }
}

/// Takes away furrows as narrow as one terrain point; they would look like crumpled paper.
fn soften_slopes(hf: &mut HeightField) {
    let w = hf.width;
    let side = sides(hf);
    let soft = blurred(hf.heights.clone(), w, 2);
    for (i, z) in hf.heights.iter_mut().enumerate() {
        *z += (soft[i] - *z) * side[i] * 0.7;
    }
}

/// Share of rock (0..=1) for every point: steep parts and sharp edges are bare, hollows collect
/// earth, and no border follows a contour line exactly.
pub fn rock_share(hf: &HeightField, seed: u64) -> Vec<f64> {
    let (w, h) = (hf.width, hf.height);
    let cell = hf.cell_size().max_element().max(1.0);
    let slope = (0..w * h)
        .map(|i| {
            let p = hf.grid_to_world(i % w, i / w);
            hf.sample_slope_deg(p.x, p.y)
        })
        .collect();
    let slope = blurred(slope, w, 1);
    let around = blurred(hf.heights.clone(), w, 2);
    (0..w * h)
        .map(|i| {
            let p = hf.grid_to_world(i % w, i / w);
            // Positive on ridges and edges, negative in hollows; in cell sizes.
            let sharp = ((hf.heights[i] - around[i]) / cell).clamp(-0.3, 0.3);
            let rough = fbm_2d(p.x / 520.0, p.y / 520.0, seed ^ 0x53, 3, 2.0, 0.5);
            smooth(26.0, 39.0, slope[i] + rough * 8.0 + sharp * 18.0)
        })
        .collect()
}

fn smooth(from: f64, to: f64, v: f64) -> f64 {
    let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec2;

    fn hill(n: usize) -> HeightField {
        let half = DVec2::splat(4096.0);
        let mut hf = HeightField::flat(n, n, -half, half, 0.0);
        for y in 0..n {
            for x in 0..n {
                let r = hf.grid_to_world(x, y).length();
                hf.set(x, y, 1200.0 * smooth(3000.0, 900.0, r));
            }
        }
        hf
    }

    #[test]
    fn steps_disappear_but_the_shape_stays() {
        let slope: Vec<f64> = (0..64 * 64).map(|i| f64::from(i % 64) / 300.0).collect();
        let level = 1.0 / 255.0;
        let steps = slope.iter().map(|v| (v / level).round() * level).collect();
        let smooth = without_steps(HeightImage::new(64, 64, steps).unwrap(), level);
        let jump = |v: &[f64]| (20..40).map(|x| v[x + 1] - v[x]).fold(0.0, f64::max);
        assert!(
            jump(&smooth.values) < level * 0.95,
            "{}",
            jump(&smooth.values)
        );
        for (a, b) in smooth.values.iter().zip(&slope) {
            assert!((a - b).abs() <= level * 1.01);
        }
    }

    #[test]
    fn weather_keeps_level_ground_level_and_is_repeatable() {
        let mut a = hill(97);
        let before = a.clone();
        let mut b = a.clone();
        weather(&mut a, 0.6, 9);
        weather(&mut b, 0.6, 9);
        assert_eq!(a, b);
        let mut changed = 0;
        for (i, (now, old)) in a.heights.iter().zip(&before.heights).enumerate() {
            let r = a.grid_to_world(i % 97, i / 97).length();
            if r < 500.0 {
                assert!((now - old).abs() < 24.0, "plateau moved by {}", now - old);
            }
            changed += usize::from((now - old).abs() > 4.0);
        }
        assert!(changed > 500, "slopes got no shape: {changed}");
        weather(&mut b, 0.0, 9);
        assert_eq!(a, b, "strength 0 changes nothing");
    }

    #[test]
    fn rock_lies_on_slopes_only() {
        let hf = hill(97);
        let rock = rock_share(&hf, 3);
        assert!(rock[48 * 97 + 48] < 0.05);
        assert!(rock.iter().any(|r| *r > 0.8));
    }
}
