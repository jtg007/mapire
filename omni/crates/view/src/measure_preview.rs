//! Pure `f64` measurement readout, scale-gauge 3D wireframe, work-plane ray projection, and
//! polygon-draw preview helpers shared across `Perspective3D` and orthographic viewports
//! (`Paket 4.1b`).
//!
//! All trigonometry uses `glam::DVec2` backed by `libm` (`from_angle` / `to_angle`) for identical
//! deterministic behavior across Linux and Windows.

use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use omni_map::{GaugeClearanceStatus, ScaleGaugeKind, evaluate_measure_clearance};

use crate::camera::Camera;
use crate::viewport::{ViewKind, snap_to_grid};

const DEG_TO_RAD: f64 = PI / 180.0;
const RAD_TO_DEG: f64 = 180.0 / PI;
/// Source Hammer Units per meter (1 HU = 1 inch, 1 m = 39.3701 in).
const HU_PER_METER: f64 = 39.3701;
const VERTICAL_XY_EPS_HU: f64 = 1.0;
const WORK_PLANE_LIMIT_HU: f64 = 16_384.0;
const CHEVRON_Z_OFFSET_HU: f64 = 2.0;
const DEDUP_XY_EPS_HU: f64 = 1e-6;
const HEIGHT_EPS_HU: f64 = 1e-9;

/// Exact `f64` readout and clearance classification for a two-point Measure (`C`) span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeasureReadout {
    pub start: DVec3,
    pub end: DVec3,
    pub dist_3d_hu: f64,
    pub dist_xy_hu: f64,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    /// Angle above horizontal in degrees (`0.0..=90.0`).
    pub slope_deg: f64,
    /// Euclidean 3D distance converted to meters (`dist_3d_hu / 39.3701`).
    pub dist_meters: f64,
    pub gauge: ScaleGaugeKind,
    pub status: GaugeClearanceStatus,
}

/// Computes distances, slope angle, meter conversion, and [`GaugeClearanceStatus`] for `start..end`.
///
/// Horizontal and sloped spans evaluate `dist_xy_hu` against the gauge's width thresholds.
/// Purely vertical spans (`dist_xy_hu < 1.0` and `|dz| >= 1.0`) evaluate `|dz|` strictly against
/// `gauge.spec().height_hu` (`Blocked` if shorter, `Pass` otherwise).
pub fn compute_measure_readout(start: DVec3, end: DVec3, gauge: ScaleGaugeKind) -> MeasureReadout {
    let delta = end - start;
    let dx = delta.x;
    let dy = delta.y;
    let dz = delta.z;
    let dist_xy_hu = DVec2::new(dx, dy).length();
    let dist_3d_hu = delta.length();
    let slope_deg = if !dist_3d_hu.is_finite() || dist_3d_hu == 0.0 {
        0.0
    } else {
        (DVec2::new(dist_xy_hu, dz.abs()).to_angle() * RAD_TO_DEG).clamp(0.0, 90.0)
    };
    let dist_meters = dist_3d_hu / HU_PER_METER;

    let is_pure_vertical = dist_xy_hu.is_finite()
        && dz.is_finite()
        && dist_xy_hu < VERTICAL_XY_EPS_HU
        && dz.abs() >= VERTICAL_XY_EPS_HU;
    let status = if is_pure_vertical {
        evaluate_measure_clearance(gauge, gauge.spec().comfortable_width_hu, Some(dz.abs()))
    } else {
        evaluate_measure_clearance(gauge, dist_xy_hu, None)
    };

    MeasureReadout {
        start,
        end,
        dist_3d_hu,
        dist_xy_hu,
        dx,
        dy,
        dz,
        slope_deg,
        dist_meters,
        gauge,
        status,
    }
}

/// Builds the 14 wireframe edges (`12` box edges + `2` ground-level front chevron edges) for
/// `gauge` resting cleanly on `z = anchor.z`, centered in XY around `(anchor.x, anchor.y)` and
/// rotated by `yaw_deg` (Source convention: `yaw = 0°` faces `+X`, `+90°` faces `+Y`).
pub fn scale_gauge_wireframe_edges(
    gauge: ScaleGaugeKind,
    anchor: DVec3,
    yaw_deg: f64,
) -> Vec<(DVec3, DVec3)> {
    if !anchor.is_finite() || !yaw_deg.is_finite() {
        return Vec::new();
    }
    let spec = gauge.spec();
    let hl = spec.length_hu * 0.5;
    let hw = spec.width_hu * 0.5;
    let z_min = anchor.z;
    let z_max = anchor.z + spec.height_hu;

    let fwd = DVec2::from_angle(yaw_deg * DEG_TO_RAD);
    let side = DVec2::new(-fwd.y, fwd.x);
    let center_xy = DVec2::new(anchor.x, anchor.y);

    let xy = [
        center_xy - fwd * hl - side * hw,
        center_xy + fwd * hl - side * hw,
        center_xy + fwd * hl + side * hw,
        center_xy - fwd * hl + side * hw,
    ];
    let bot = xy.map(|p| DVec3::new(p.x, p.y, z_min));
    let top = xy.map(|p| DVec3::new(p.x, p.y, z_max));

    let mut edges = Vec::with_capacity(14);
    for i in 0..4 {
        let next = (i + 1) % 4;
        edges.push((bot[i], bot[next]));
        edges.push((top[i], top[next]));
        edges.push((bot[i], top[i]));
    }

    // Ground-level front-direction chevron staying strictly inside the footprint bounds.
    let chev_z = z_min + CHEVRON_Z_OFFSET_HU;
    let chev_back = hl.min(hw * 0.75).max(8.0).min(hl * 0.8);
    let chev_wing = (chev_back * 0.65).min(hw * 0.85);
    let tip_xy = center_xy + fwd * hl;
    let base_xy = center_xy + fwd * (hl - chev_back);
    let wing_l_xy = base_xy + side * chev_wing;
    let wing_r_xy = base_xy - side * chev_wing;
    let tip = DVec3::new(tip_xy.x, tip_xy.y, chev_z);
    edges.push((DVec3::new(wing_l_xy.x, wing_l_xy.y, chev_z), tip));
    edges.push((DVec3::new(wing_r_xy.x, wing_r_xy.y, chev_z), tip));

    edges
}

/// Projects normalized viewport coordinates `norm` onto `cam`'s natural editing work plane
/// (`z = plane_z` for `Perspective3D`/`TopXY`, `y = 0` for `FrontXZ`, `x = 0` for `SideYZ`),
/// clamping the resulting finite world coordinates to `[-16384.0, 16384.0]`.
pub fn ray_to_work_plane(cam: &Camera, norm: [f32; 2], aspect: f64, plane_z: f64) -> Option<DVec3> {
    if !norm[0].is_finite() || !norm[1].is_finite() || !aspect.is_finite() || !plane_z.is_finite() {
        return None;
    }
    let ray = cam.screen_ray(f64::from(norm[0]), f64::from(norm[1]), aspect);
    let plane_origin = match cam.kind {
        ViewKind::Perspective3D | ViewKind::TopXY => DVec3::new(0.0, 0.0, plane_z),
        ViewKind::FrontXZ | ViewKind::SideYZ => DVec3::ZERO,
    };
    let (_, _, plane_normal) = cam.work_plane_axes();
    let hit = Camera::project_ray_to_plane(ray, plane_origin, plane_normal)?;
    if !hit.is_finite() {
        return None;
    }
    Some(hit.clamp(
        DVec3::splat(-WORK_PLANE_LIMIT_HU),
        DVec3::splat(WORK_PLANE_LIMIT_HU),
    ))
}

/// Snaps `(x, y, z)` to multiples of `grid_hu` when `grid_hu > 0.0`; returns `pt` unchanged
/// otherwise.
#[inline]
pub fn snap_world_point(pt: DVec3, grid_hu: f64) -> DVec3 {
    snap_to_grid(pt, grid_hu)
}

/// Builds 3D wireframe preview edges for an active polygon extrusion (`bottom loop`, extruded
/// `top loop` at `z_base + height_hu`, and vertical corner posts).
pub fn polygon_preview_edges(
    points_xy: &[[f64; 2]],
    cursor_xy: Option<[f64; 2]>,
    z_base: f64,
    height_hu: f64,
) -> Vec<(DVec3, DVec3)> {
    if !z_base.is_finite() || !height_hu.is_finite() {
        return Vec::new();
    }

    let mut ring: Vec<[f64; 2]> =
        Vec::with_capacity(points_xy.len() + usize::from(cursor_xy.is_some()));
    for &p in points_xy {
        if p[0].is_finite() && p[1].is_finite() {
            ring.push(p);
        }
    }
    if let Some(cur) = cursor_xy
        && cur[0].is_finite()
        && cur[1].is_finite()
    {
        let distinct = ring.last().is_none_or(|prev| {
            (cur[0] - prev[0]).abs() > DEDUP_XY_EPS_HU || (cur[1] - prev[1]).abs() > DEDUP_XY_EPS_HU
        });
        if distinct {
            ring.push(cur);
        }
    }
    if ring.is_empty() {
        return Vec::new();
    }

    let z_top = z_base + height_hu;
    let has_height = height_hu.abs() > HEIGHT_EPS_HU;
    let edge_count = match ring.len() {
        1 => 0,
        2 => 1,
        n => n,
    };
    let mut edges = Vec::with_capacity(if has_height {
        edge_count * 2 + ring.len()
    } else {
        edge_count
    });

    for i in 0..edge_count {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        edges.push((
            DVec3::new(a[0], a[1], z_base),
            DVec3::new(b[0], b[1], z_base),
        ));
        if has_height {
            edges.push((DVec3::new(a[0], a[1], z_top), DVec3::new(b[0], b[1], z_top)));
        }
    }
    if has_height {
        for &p in &ring {
            edges.push((
                DVec3::new(p[0], p[1], z_base),
                DVec3::new(p[0], p[1], z_top),
            ));
        }
    }

    edges
}
