//! Levels build pads and grades straight ramps into an existing terrain.

use glam::DVec2;

use crate::heightfield::HeightField;
use crate::landscape::{
    PrefabPocketSpec, RampCorridorSpec, ResolvedPocket, lerp, point_to_segment, quintic,
};

/// Flattens each circular prefab pocket to `target_z` (or sampled center average) with a smooth
/// quintic apron blend across `[radius_hu, radius_hu + blend_hu]`.
pub fn apply_prefab_pockets(
    hf: &mut HeightField,
    pockets: &[PrefabPocketSpec],
) -> Vec<ResolvedPocket> {
    let mut resolved = Vec::with_capacity(pockets.len());
    for pocket in pockets {
        let center = DVec2::new(pocket.center[0], pocket.center[1]);
        let radius = pocket.radius_hu.max(0.0);
        let blend = pocket.blend_hu.max(0.0);
        let outer = radius + blend;
        let target_z = pocket
            .target_z
            .filter(|z| z.is_finite())
            .unwrap_or_else(|| sample_pocket_average_z(hf, center, radius));

        for gy in 0..hf.height {
            for gx in 0..hf.width {
                let dist_sq = hf.grid_to_world(gx, gy).distance_squared(center);
                if dist_sq > outer * outer {
                    continue;
                }
                let dist = dist_sq.sqrt();
                if dist <= radius {
                    hf.set(gx, gy, target_z);
                } else if dist <= outer && blend > 1e-6 {
                    let cur = hf.get(gx, gy);
                    hf.set(
                        gx,
                        gy,
                        lerp(target_z, cur, quintic((dist - radius) / blend)),
                    );
                }
            }
        }
        resolved.push(ResolvedPocket {
            id: pocket.id.clone(),
            origin_hu: [center.x, center.y, target_z],
            radius_hu: radius,
            yaw_deg: pocket.yaw_deg,
        });
    }
    resolved
}

/// Grades linear ramps/corridors between `start` and `end`, flattening across `width_hu * 0.5`
/// with smooth quintic side banks of width `bank_blend_hu`.
pub fn carve_ramps_and_corridors(hf: &mut HeightField, corridors: &[RampCorridorSpec]) {
    for c in corridors {
        let a = DVec2::new(c.start[0], c.start[1]);
        let b = DVec2::new(c.end[0], c.end[1]);
        let start_z = c
            .start_z
            .filter(|z| z.is_finite())
            .unwrap_or_else(|| hf.sample_height(a.x, a.y));
        let end_z = c
            .end_z
            .filter(|z| z.is_finite())
            .unwrap_or_else(|| hf.sample_height(b.x, b.y));
        let half_w = (c.width_hu * 0.5).max(16.0);
        let bank = c.bank_blend_hu.max(0.0);
        let outer = half_w + bank;

        for gy in 0..hf.height {
            for gx in 0..hf.width {
                let (dist, t) = point_to_segment(hf.grid_to_world(gx, gy), a, b);
                if dist > outer {
                    continue;
                }
                let ramp_z = lerp(start_z, end_z, t);
                if dist <= half_w {
                    hf.set(gx, gy, ramp_z);
                } else if bank > 1e-6 {
                    let cur = hf.get(gx, gy);
                    hf.set(gx, gy, lerp(ramp_z, cur, quintic((dist - half_w) / bank)));
                }
            }
        }
    }
}

fn sample_pocket_average_z(hf: &HeightField, center: DVec2, radius: f64) -> f64 {
    let r = radius * 0.5;
    if r <= 1e-3 {
        return hf.sample_height(center.x, center.y);
    }
    let samples = [
        hf.sample_height(center.x, center.y),
        hf.sample_height(center.x + r, center.y),
        hf.sample_height(center.x - r, center.y),
        hf.sample_height(center.x, center.y + r),
        hf.sample_height(center.x, center.y - r),
    ];
    samples.iter().sum::<f64>() * 0.2
}
