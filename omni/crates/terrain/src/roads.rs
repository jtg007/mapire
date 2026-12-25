use std::f64::consts::PI;

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::heightfield::HeightField;

const DEG_TO_RAD: f64 = PI / 180.0;

/// Minimum Empires vehicle-safe road width (`>= 384 HU` accommodates NF Heavy Tank `216 HU` + margin).
pub const MIN_EMPIRES_TANK_ROAD_WIDTH_HU: f64 = 384.0;

/// Maximum longitudinal road grade strictly below Empires Heavy Tank `33 deg` stall slope.
pub const MAX_EMPIRES_VEHICLE_GRADE_DEG: f64 = 28.0;

/// Control spline defining a graded vehicle-safe Empires road corridor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoadSpline {
    pub points: Vec<DVec2>,
    pub width_hu: f64,
    pub shoulder_hu: f64,
    pub max_grade_deg: f64,
}

impl RoadSpline {
    /// Creates a vehicle-safe Empires road spline (`width_hu = 384`, `shoulder = 192`, `max_grade = 24 deg`).
    pub fn new(points: Vec<DVec2>) -> Self {
        Self {
            points,
            width_hu: MIN_EMPIRES_TANK_ROAD_WIDTH_HU,
            shoulder_hu: 192.0,
            max_grade_deg: 24.0,
        }
    }

    /// Returns effective road width clamped to at least `MIN_EMPIRES_TANK_ROAD_WIDTH_HU`.
    #[inline]
    pub fn effective_width(&self) -> f64 {
        self.width_hu.max(MIN_EMPIRES_TANK_ROAD_WIDTH_HU)
    }

    /// Returns effective grade cap clamped safely below Empires tank stall slope.
    #[inline]
    pub fn effective_max_grade_deg(&self) -> f64 {
        self.max_grade_deg.clamp(1.0, MAX_EMPIRES_VEHICLE_GRADE_DEG)
    }
}

/// Sampled centerline point along a graded road spline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoadSample {
    pub pos: DVec2,
    pub z: f64,
    pub dist_along: f64,
}

/// Evaluates a smooth centripetal-like Catmull-Rom spline across `points`.
pub fn sample_catmull_rom(points: &[DVec2], samples_per_segment: usize) -> Vec<DVec2> {
    if points.len() < 2 {
        return points.to_vec();
    }
    let steps = samples_per_segment.max(2);
    let n = points.len();
    let mut out = Vec::with_capacity((n - 1) * steps + 1);

    for i in 0..(n - 1) {
        let p0 = if i == 0 {
            points[0] + (points[0] - points[1])
        } else {
            points[i - 1]
        };
        let p1 = points[i];
        let p2 = points[i + 1];
        let p3 = if i + 2 >= n {
            points[n - 1] + (points[n - 1] - points[n - 2])
        } else {
            points[i + 2]
        };

        for s in 0..steps {
            let t = (s as f64) / (steps as f64);
            out.push(catmull_rom_point(p0, p1, p2, p3, t));
        }
    }
    out.push(points[n - 1]);
    out
}

fn catmull_rom_point(p0: DVec2, p1: DVec2, p2: DVec2, p3: DVec2, t: f64) -> DVec2 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Grades all `roads` smoothly into `hf`, flattening each drivable roadbed, easing shoulders,
/// and capping longitudinal slope strictly within `max_grade_deg` (`<= 28 deg`).
pub fn grade_roads_into_heightfield(
    hf: &mut HeightField,
    roads: &[RoadSpline],
) -> Vec<Vec<RoadSample>> {
    let mut graded_all = Vec::with_capacity(roads.len());

    for road in roads {
        let centerline = sample_catmull_rom(&road.points, 12);
        if centerline.len() < 2 {
            graded_all.push(Vec::new());
            continue;
        }

        let mut samples = Vec::with_capacity(centerline.len());
        let mut dist_along = 0.0;
        for (i, &pos) in centerline.iter().enumerate() {
            if i > 0 {
                dist_along += pos.distance(centerline[i - 1]);
            }
            samples.push(RoadSample {
                pos,
                z: hf.sample_height(pos.x, pos.y),
                dist_along,
            });
        }

        // Smooth centerline elevations and enforce strict longitudinal grade cap (<= 28 deg).
        let max_grade_rad = road.effective_max_grade_deg() * DEG_TO_RAD;
        let sc = DVec2::from_angle(max_grade_rad);
        let max_tan = sc.y / sc.x;
        relax_road_profile(&mut samples, max_tan);

        let half_w = road.effective_width() * 0.5;
        let shoulder = road.shoulder_hu.max(32.0);
        let outer = half_w + shoulder;

        for gy in 0..hf.height {
            for gx in 0..hf.width {
                let wp = hf.grid_to_world(gx, gy);
                if let Some((dist, road_z)) = nearest_point_on_profile(wp, &samples)
                    && dist <= outer
                {
                    let cur_z = hf.get(gx, gy);
                    let target_z = if dist <= half_w {
                        road_z
                    } else {
                        let t = ((dist - half_w) / shoulder).clamp(0.0, 1.0);
                        let smooth = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
                        road_z + (cur_z - road_z) * smooth
                    };
                    hf.set(gx, gy, target_z);
                }
            }
        }

        graded_all.push(samples);
    }

    graded_all
}

/// Returns `(distance_to_centerline, effective_half_width)` for the closest road to `point`.
pub fn nearest_road_clearance(point: DVec2, roads: &[RoadSpline]) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for road in roads {
        let centerline = sample_catmull_rom(&road.points, 12);
        if centerline.len() < 2 {
            continue;
        }
        let half_w = road.effective_width() * 0.5;
        let mut min_dist = f64::INFINITY;
        for seg in centerline.windows(2) {
            let d = point_to_segment_distance(point, seg[0], seg[1]).0;
            if d < min_dist {
                min_dist = d;
            }
        }
        let margin = min_dist - half_w;
        if best.is_none_or(|(bd, bw)| margin < bd - bw) {
            best = Some((min_dist, half_w));
        }
    }
    best
}

/// Computes the steepest longitudinal grade in degrees across a graded `RoadSample` profile.
pub fn max_profile_grade_deg(samples: &[RoadSample]) -> f64 {
    let mut max_deg = 0.0f64;
    for pair in samples.windows(2) {
        let ds = (pair[1].dist_along - pair[0].dist_along).abs();
        if ds > 1e-6 {
            let dz = (pair[1].z - pair[0].z).abs();
            let deg = DVec2::new(ds, dz).to_angle() * (180.0 / PI);
            if deg > max_deg {
                max_deg = deg;
            }
        }
    }
    max_deg
}

fn relax_road_profile(samples: &mut [RoadSample], max_tan: f64) {
    let n = samples.len();
    if n < 2 {
        return;
    }
    // Gentle Laplacian smoothing followed by symmetric forward/backward grade clamping.
    for _ in 0..4 {
        let prev: Vec<f64> = samples.iter().map(|s| s.z).collect();
        for i in 1..(n - 1) {
            samples[i].z = 0.25 * prev[i - 1] + 0.5 * prev[i] + 0.25 * prev[i + 1];
        }
    }
    for _ in 0..16 {
        let mut changed = false;
        for i in 1..n {
            let ds = (samples[i].dist_along - samples[i - 1].dist_along).max(1e-6);
            let limit = ds * max_tan;
            let diff = samples[i].z - samples[i - 1].z;
            if diff.abs() > limit {
                let excess = (diff.abs() - limit) * 0.5 * diff.signum();
                samples[i - 1].z += excess;
                samples[i].z -= excess;
                changed = true;
            }
        }
        for i in (1..n).rev() {
            let ds = (samples[i].dist_along - samples[i - 1].dist_along).max(1e-6);
            let limit = ds * max_tan;
            let diff = samples[i].z - samples[i - 1].z;
            if diff.abs() > limit {
                let excess = (diff.abs() - limit) * 0.5 * diff.signum();
                samples[i - 1].z += excess;
                samples[i].z -= excess;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn nearest_point_on_profile(pt: DVec2, samples: &[RoadSample]) -> Option<(f64, f64)> {
    let mut best_d = f64::INFINITY;
    let mut best_z = 0.0;
    for seg in samples.windows(2) {
        let (d, t) = point_to_segment_distance(pt, seg[0].pos, seg[1].pos);
        if d < best_d {
            best_d = d;
            best_z = seg[0].z + (seg[1].z - seg[0].z) * t;
        }
    }
    best_d.is_finite().then_some((best_d, best_z))
}

#[inline]
fn point_to_segment_distance(p: DVec2, a: DVec2, b: DVec2) -> (f64, f64) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-9 {
        return (p.distance(a), 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p.distance(proj), t)
}
