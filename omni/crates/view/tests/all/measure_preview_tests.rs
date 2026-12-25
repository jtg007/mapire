//! Integration tests for `measure_preview` (`Paket 4.1b`).

use glam::{DVec2, DVec3};
use omni_map::{GaugeClearanceStatus, ScaleGaugeKind};
use omni_view::{
    Camera, ViewKind, compute_measure_readout, polygon_preview_edges, ray_to_work_plane,
    scale_gauge_wireframe_edges, snap_world_point,
};

const EPS: f64 = 1e-6;

#[test]
fn heavy_tank_horizontal_and_vertical_clearance_thresholds() {
    for (width_hu, expected) in [
        (192.0, GaugeClearanceStatus::Blocked),
        (215.9, GaugeClearanceStatus::Blocked),
        (224.0, GaugeClearanceStatus::Tight),
        (240.0, GaugeClearanceStatus::Pass),
        (288.0, GaugeClearanceStatus::Pass),
    ] {
        let r = compute_measure_readout(
            DVec3::ZERO,
            DVec3::new(width_hu, 0.0, 0.0),
            ScaleGaugeKind::HeavyTank,
        );
        assert_eq!(r.status, expected, "width_hu={width_hu}");
        assert!((r.dist_xy_hu - width_hu).abs() < EPS && (r.dist_3d_hu - width_hu).abs() < EPS);
        assert!((r.dist_meters - width_hu / 39.3701).abs() < EPS && r.slope_deg.abs() < EPS);
    }

    // Purely vertical checks compare against `height_hu` (144 HU), not width (216 HU).
    let low = compute_measure_readout(
        DVec3::ZERO,
        DVec3::new(0.0, 0.0, 128.0),
        ScaleGaugeKind::HeavyTank,
    );
    assert_eq!(low.status, GaugeClearanceStatus::Blocked);
    let exact = compute_measure_readout(
        DVec3::ZERO,
        DVec3::new(0.0, 0.0, 144.0),
        ScaleGaugeKind::HeavyTank,
    );
    assert_eq!(exact.status, GaugeClearanceStatus::Pass);
    assert!((exact.slope_deg - 90.0).abs() < EPS);
}

#[test]
fn infantry_vertical_and_horizontal_clearance_thresholds() {
    let v_blocked = compute_measure_readout(
        DVec3::new(10.0, 20.0, 0.0),
        DVec3::new(10.0, 20.0, 64.0),
        ScaleGaugeKind::Infantry,
    );
    assert_eq!(v_blocked.status, GaugeClearanceStatus::Blocked);
    assert!((v_blocked.slope_deg - 90.0).abs() < EPS);
    let v_pass = compute_measure_readout(
        DVec3::new(10.0, 20.0, 72.0),
        DVec3::new(10.0, 20.0, 0.0),
        ScaleGaugeKind::Infantry,
    );
    assert_eq!(v_pass.status, GaugeClearanceStatus::Pass);
    assert!((v_pass.dz + 72.0).abs() < EPS);
    assert!((v_pass.slope_deg - 90.0).abs() < EPS);
    for (width_hu, expected) in [
        (32.0, GaugeClearanceStatus::Blocked),
        (40.0, GaugeClearanceStatus::Tight),
        (48.0, GaugeClearanceStatus::Pass),
    ] {
        let r = compute_measure_readout(
            DVec3::ZERO,
            DVec3::new(width_hu, 0.0, 0.0),
            ScaleGaugeKind::Infantry,
        );
        assert_eq!(r.status, expected, "width_hu={width_hu}");
    }
}

#[test]
fn slope_angle_and_non_finite_handling() {
    let ramp45 = compute_measure_readout(
        DVec3::ZERO,
        DVec3::new(300.0, 400.0, 500.0),
        ScaleGaugeKind::HeavyTank,
    );
    assert!((ramp45.dist_xy_hu - 500.0).abs() < EPS);
    assert!((ramp45.dist_3d_hu - 500.0 * 2.0_f64.sqrt()).abs() < EPS);
    assert!((ramp45.slope_deg - 45.0).abs() < EPS);
    assert_eq!(ramp45.status, GaugeClearanceStatus::Pass);

    let zero = compute_measure_readout(
        DVec3::splat(16.0),
        DVec3::splat(16.0),
        ScaleGaugeKind::Infantry,
    );
    assert!((zero.dist_3d_hu).abs() < EPS);
    assert!((zero.slope_deg).abs() < EPS);
    assert_eq!(zero.status, GaugeClearanceStatus::Blocked);

    let nan = compute_measure_readout(
        DVec3::new(f64::NAN, 0.0, 0.0),
        DVec3::new(300.0, 0.0, 0.0),
        ScaleGaugeKind::HeavyTank,
    );
    assert_eq!(nan.status, GaugeClearanceStatus::Blocked);
    assert!((nan.slope_deg).abs() < EPS);
}

#[test]
fn scale_gauge_wireframe_edges_all_kinds_exact_dimensions_and_rotation() {
    let anchor = DVec3::new(128.0, -256.0, 64.0);
    let yaw_deg = 37.0;
    let fwd = DVec2::from_angle(yaw_deg * (std::f64::consts::PI / 180.0));
    let side = DVec2::new(-fwd.y, fwd.x);

    for gauge in ScaleGaugeKind::ALL {
        let spec = gauge.spec();
        let edges = scale_gauge_wireframe_edges(gauge, anchor, yaw_deg);
        assert_eq!(edges.len(), 14, "gauge={gauge:?}");
        for &(a, b) in &edges {
            assert!(a.is_finite() && b.is_finite(), "gauge={gauge:?}");
        }

        // First 12 edges form the rotated bounding box resting on `anchor.z`.
        let mut min_l = f64::INFINITY;
        let mut max_l = f64::NEG_INFINITY;
        let mut min_w = f64::INFINITY;
        let mut max_w = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for &(a, b) in &edges[..12] {
            for p in [a, b] {
                let rel_xy = DVec2::new(p.x - anchor.x, p.y - anchor.y);
                let l = rel_xy.dot(fwd);
                let w = rel_xy.dot(side);
                min_l = min_l.min(l);
                max_l = max_l.max(l);
                min_w = min_w.min(w);
                max_w = max_w.max(w);
                min_z = min_z.min(p.z);
                max_z = max_z.max(p.z);
            }
        }
        assert!(
            ((max_l - min_l) - spec.length_hu).abs() < EPS
                && ((max_w - min_w) - spec.width_hu).abs() < EPS,
            "gauge={gauge:?}"
        );
        assert!(
            (min_z - anchor.z).abs() < EPS && ((max_z - min_z) - spec.height_hu).abs() < EPS,
            "gauge={gauge:?}"
        );

        // Last 2 edges form the front-direction chevron at `z = anchor.z + 2.0`.
        let (l0, tip0) = edges[12];
        let (r0, tip1) = edges[13];
        assert!((tip0 - tip1).length() < EPS);
        assert!((l0.z - (anchor.z + 2.0)).abs() < EPS);
        assert!((r0.z - (anchor.z + 2.0)).abs() < EPS);
        assert!((tip0.z - (anchor.z + 2.0)).abs() < EPS);
        assert!(
            DVec2::new(tip0.x - anchor.x, tip0.y - anchor.y).dot(fwd)
                > DVec2::new(l0.x - anchor.x, l0.y - anchor.y).dot(fwd)
        );
    }

    assert!(scale_gauge_wireframe_edges(ScaleGaugeKind::HeavyTank, DVec3::NAN, 0.0).is_empty());
}

#[test]
fn ray_to_work_plane_all_views_and_clamping() {
    let mut persp = Camera::new_perspective(DVec3::new(0.0, 0.0, 512.0), 0.0, -45.0);
    persp.look_at(DVec3::new(0.0, 0.0, 512.0), DVec3::new(512.0, 0.0, 0.0));
    let hit_p = ray_to_work_plane(&persp, [0.5, 0.5], 16.0 / 9.0, 64.0).expect("persp hit");
    assert!((hit_p.z - 64.0).abs() < EPS);
    assert!((hit_p.x - 448.0).abs() < 1e-3);
    assert!(hit_p.y.abs() < 1e-3);

    // Looking above horizontal while above the plane misses `z = 64.0`.
    let up = Camera::new_perspective(DVec3::new(0.0, 0.0, 128.0), 0.0, 30.0);
    assert!(ray_to_work_plane(&up, [0.5, 0.5], 1.0, 64.0).is_none());

    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(100.0, 200.0, 300.0), 256.0);
    let hit_top = ray_to_work_plane(&top, [0.5, 0.5], 1.0, 128.0).expect("top hit");
    assert!((hit_top - DVec3::new(100.0, 200.0, 128.0)).length() < EPS);

    let front = Camera::new_ortho(ViewKind::FrontXZ, DVec3::new(100.0, 200.0, 300.0), 256.0);
    let hit_front = ray_to_work_plane(&front, [0.5, 0.5], 1.0, 128.0).expect("front hit");
    assert!((hit_front - DVec3::new(100.0, 0.0, 300.0)).length() < EPS);

    let side = Camera::new_ortho(ViewKind::SideYZ, DVec3::new(100.0, 200.0, 300.0), 256.0);
    let hit_side = ray_to_work_plane(&side, [0.5, 0.5], 1.0, 128.0).expect("side hit");
    assert!((hit_side - DVec3::new(0.0, 200.0, 300.0)).length() < EPS);

    let far_top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(50_000.0, -50_000.0, 0.0), 256.0);
    let clamped = ray_to_work_plane(&far_top, [0.5, 0.5], 1.0, 25_000.0).expect("clamped");
    assert_eq!(clamped, DVec3::new(16_384.0, -16_384.0, 16_384.0));
}

#[test]
fn snap_world_point_and_polygon_preview_edges() {
    assert_eq!(
        snap_world_point(DVec3::new(17.0, -33.0, 63.0), 16.0),
        DVec3::new(16.0, -32.0, 64.0)
    );
    assert_eq!(
        snap_world_point(DVec3::new(17.0, -33.0, 63.0), 0.0),
        DVec3::new(17.0, -33.0, 63.0)
    );

    assert!(polygon_preview_edges(&[], None, 0.0, 128.0).is_empty());
    assert_eq!(
        polygon_preview_edges(&[[0.0, 0.0]], None, 0.0, 128.0).len(),
        1
    );
    assert_eq!(
        polygon_preview_edges(&[[0.0, 0.0], [128.0, 0.0]], None, 0.0, 128.0).len(),
        4
    );
    let tri = polygon_preview_edges(&[[0.0, 0.0], [128.0, 0.0]], Some([64.0, 128.0]), 16.0, 96.0);
    assert_eq!(tri.len(), 9);
    for &(a, b) in &tri {
        assert!(a.z >= 16.0 - EPS && a.z <= 112.0 + EPS);
        assert!(b.z >= 16.0 - EPS && b.z <= 112.0 + EPS);
    }

    // Hovering on the last clicked corner does not add duplicate zero-length edges.
    let dedup = polygon_preview_edges(
        &[[0.0, 0.0], [128.0, 0.0], [64.0, 128.0]],
        Some([64.0, 128.0]),
        0.0,
        64.0,
    );
    assert_eq!(dedup.len(), 9);

    // Zero-height preview emits only the bottom loop edges.
    let flat = polygon_preview_edges(&[[0.0, 0.0], [64.0, 0.0], [64.0, 64.0]], None, 8.0, 0.0);
    assert_eq!(flat.len(), 3);
}
