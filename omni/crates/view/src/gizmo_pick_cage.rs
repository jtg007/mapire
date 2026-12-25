//! Pure-`f64` hit-testing for 3D Rotate Rings, Smart Block-Cage Face-Resize handles,
//! Vertex handles, and Edge handles (`Paket 3.1b`).
//!
//! Uses `glam::DVec2::angle_to` (`libm`, zero `std::f64` trig) for deterministic Linux/Windows
//! rotation angles.

use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use omni_map::Block;

use crate::camera::{Camera, Ray};
use crate::gizmo_cage::face_resize_handle_pos;
use crate::gizmo_pick::{GRAZING_PLANE_SIN, GizmoHandle, ray_point_closest};
use crate::gizmo_pick_screen::FACE_COLLINEAR_COS;

const RAD_TO_DEG: f64 = 180.0 / PI;
const RING_BAND_HALF_FRAC: f64 = 0.16;

/// Hit-tests `ray` against the 3 circular Rotate Rings (`RotateX`, `RotateY`, `RotateZ`).
pub fn pick_rotate_gizmo(ray: Ray, origin: DVec3, radius: f64) -> Option<GizmoHandle> {
    let r = radius.clamp(16.0, 2200.0);
    let dlen = ray.dir.length();
    if !dlen.is_finite() || dlen <= 1e-9 {
        return None;
    }
    let unit_ray = Ray {
        origin: ray.origin,
        dir: ray.dir / dlen,
    };

    let min_r = r * (1.0 - RING_BAND_HALF_FRAC);
    let max_r = r * (1.0 + RING_BAND_HALF_FRAC);
    let mut best: Option<(GizmoHandle, f64, f64)> = None;

    for (handle, axis) in [
        (GizmoHandle::RotateX, DVec3::X),
        (GizmoHandle::RotateY, DVec3::Y),
        (GizmoHandle::RotateZ, DVec3::Z),
    ] {
        let denom = unit_ray.dir.dot(axis);
        if denom.abs() < GRAZING_PLANE_SIN {
            continue;
        }
        let t = (origin - unit_ray.origin).dot(axis) / denom;
        if !t.is_finite() || t < 0.0 {
            continue;
        }
        let dist_r = (unit_ray.at(t) - origin).length();
        if dist_r >= min_r && dist_r <= max_r {
            let radial_err = (dist_r - r).abs();
            if best.is_none_or(|(_, bt, berr)| {
                t + r * 0.05 < bt || ((t - bt).abs() <= r * 0.05 && radial_err < berr)
            }) {
                best = Some((handle, t, radial_err));
            }
        }
    }
    best.map(|(h, _, _)| h)
}

/// Computes the signed angle in degrees `(-180..=180]` of `ray`'s intersection with the rotation
/// plane perpendicular to `axis` passing through `origin`. Uses `glam::DVec2::angle_to` (`libm`).
pub fn ray_ring_angle_deg(ray: Ray, origin: DVec3, axis: DVec3) -> Option<f64> {
    let n = axis.normalize_or_zero();
    if n.length_squared() < 0.5 {
        return None;
    }
    let hit = Camera::project_ray_to_plane(ray, origin, n)?;
    let rel = hit - origin;
    if rel.length_squared() < 1e-6 {
        return None;
    }
    let ref_axis = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_axis.cross(n).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();
    let p2 = DVec2::new(rel.dot(u), rel.dot(v));
    if p2.length_squared() < 1e-8 {
        return None;
    }
    Some(DVec2::X.angle_to(p2) * RAD_TO_DEG)
}

/// Computes shortest signed delta angle `next - start` wrapped into `[-180..=180]` degrees.
pub fn wrapped_angle_delta_deg(start_deg: f64, next_deg: f64) -> f64 {
    let mut d = (next_deg - start_deg) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

/// Hit-tests `ray` against all non-collinear Smart Block-Cage face-center push/pull handles on
/// `block` — including occluded rear faces visible through the box ("X-ray through-box picking").
/// Returns `(face_index, face_center, outward_normal)` for the best-aligned handle.
pub fn pick_block_face_handle(
    ray: Ray,
    block: &Block,
    gizmo_radius: f64,
) -> Option<(usize, DVec3, DVec3)> {
    let dlen = ray.dir.length();
    if !dlen.is_finite() || dlen <= 1e-9 {
        return None;
    }
    let unit_ray = Ray {
        origin: ray.origin,
        dir: ray.dir / dlen,
    };
    let rec = block.reconstruct().ok()?;
    let block_center = block.bounds().ok()?.center();
    let tol = (gizmo_radius * 0.15).clamp(5.5, 108.0);
    let mut best: Option<(usize, DVec3, DVec3, f64, f64)> = None;

    for rf in &rec.faces {
        if rf.vertices.len() < 3 {
            continue;
        }
        let n = rf.normal_out.normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        // Allow BOTH front and rear faces to be picked through the box; skip only end-on
        // collinear faces (e.g. +Z/-Z in TopXY) that cannot be pulled along their normal in that view.
        let cos_ang = unit_ray.dir.dot(n);
        if cos_ang.abs() > FACE_COLLINEAR_COS {
            continue;
        }
        let inv = 1.0 / (rf.vertices.len() as f64);
        let center = rf.vertices.iter().copied().sum::<DVec3>() * inv;
        let handle_pos = face_resize_handle_pos(block_center, center, n, gizmo_radius);
        if let Some((t, dist)) = ray_point_closest(unit_ray, handle_pos)
            && dist <= tol
            && best.is_none_or(|(_, _, _, bt, bdist)| {
                dist + tol * 0.25 < bdist || ((dist - bdist).abs() <= tol * 0.25 && t < bt)
            })
        {
            best = Some((rf.face_index, center, n, t, dist));
        }
    }
    best.map(|(idx, center, n, _, _)| (idx, center, n))
}

/// Hit-tests `ray` against the unique reconstructed corner vertices of `block` (`GizmoMode::Vertex`),
/// allowing through-box picking of rear vertices with precision-first tie-breaking.
pub fn pick_block_vertex_handle(
    ray: Ray,
    block: &Block,
    gizmo_radius: f64,
) -> Option<(usize, DVec3)> {
    let dlen = ray.dir.length();
    if !dlen.is_finite() || dlen <= 1e-9 {
        return None;
    }
    let unit_ray = Ray {
        origin: ray.origin,
        dir: ray.dir / dlen,
    };
    let (verts, _) = block.unique_vertices_and_edges().ok()?;
    let tol = (gizmo_radius * 0.15).clamp(5.5, 96.0);
    let mut best: Option<(usize, DVec3, f64, f64)> = None;

    for (idx, &pt) in verts.iter().enumerate() {
        if let Some((t, dist)) = ray_point_closest(unit_ray, pt)
            && dist <= tol
            && best.is_none_or(|(_, _, bt, bdist)| {
                dist + tol * 0.25 < bdist || ((dist - bdist).abs() <= tol * 0.25 && t < bt)
            })
        {
            best = Some((idx, pt, t, dist));
        }
    }
    best.map(|(idx, pt, _, _)| (idx, pt))
}

/// Hit-tests `ray` against the unique edge midpoints of `block` (`GizmoMode::Edge`),
/// allowing through-box picking of rear edges with precision-first tie-breaking.
/// Returns `(edge_index, endpoint_a, endpoint_b)`.
pub fn pick_block_edge_handle(
    ray: Ray,
    block: &Block,
    gizmo_radius: f64,
) -> Option<(usize, DVec3, DVec3)> {
    let dlen = ray.dir.length();
    if !dlen.is_finite() || dlen <= 1e-9 {
        return None;
    }
    let unit_ray = Ray {
        origin: ray.origin,
        dir: ray.dir / dlen,
    };
    let (verts, edges) = block.unique_vertices_and_edges().ok()?;
    let tol = (gizmo_radius * 0.15).clamp(5.5, 96.0);
    let mut best: Option<(usize, DVec3, DVec3, f64, f64)> = None;

    for (edge_idx, &(a, b)) in edges.iter().enumerate() {
        let pa = verts[a];
        let pb = verts[b];
        let mid = (pa + pb) * 0.5;
        if let Some((t, dist)) = ray_point_closest(unit_ray, mid)
            && dist <= tol
            && best.is_none_or(|(_, _, _, bt, bdist)| {
                dist + tol * 0.25 < bdist || ((dist - bdist).abs() <= tol * 0.25 && t < bt)
            })
        {
            best = Some((edge_idx, pa, pb, t, dist));
        }
    }
    best.map(|(idx, pa, pb, _, _)| (idx, pa, pb))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gizmo_pick::project_world_to_norm;
    use crate::gizmo_pick_screen::{FaceHandleFilter, pick_block_face_handle_in_view};
    use crate::viewport::ViewKind;

    #[test]
    fn picks_rotate_rings_face_handles_vertices_and_edges() {
        let origin = DVec3::new(0.0, 0.0, 32.0);
        let r = 80.0;
        let top = Camera::new_ortho(ViewKind::TopXY, origin, 200.0);
        let n_zring = project_world_to_norm(&top, origin + DVec3::new(r, 0.0, 0.0), 1.0).unwrap();
        let ray_zring = top.screen_ray(n_zring[0], n_zring[1], 1.0);
        assert_eq!(
            pick_rotate_gizmo(ray_zring, origin, r),
            Some(GizmoHandle::RotateZ)
        );

        let ang0 = ray_ring_angle_deg(ray_zring, origin, DVec3::Z).unwrap();
        let n_90 = project_world_to_norm(&top, origin + DVec3::new(0.0, r, 0.0), 1.0).unwrap();
        let ang1 =
            ray_ring_angle_deg(top.screen_ray(n_90[0], n_90[1], 1.0), origin, DVec3::Z).unwrap();
        assert!((wrapped_angle_delta_deg(ang0, ang1) - 90.0).abs() < 1e-4);

        let block = Block::from_aabb(
            "b1",
            DVec3::new(-64.0, -64.0, 0.0),
            DVec3::new(64.0, 64.0, 64.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap();
        let mut persp = Camera::default_for(ViewKind::Perspective3D);
        persp.look_at(
            DVec3::new(-220.0, -220.0, 220.0),
            DVec3::new(0.0, 0.0, 32.0),
        );
        let top_h = face_resize_handle_pos(
            DVec3::new(0.0, 0.0, 32.0),
            DVec3::new(0.0, 0.0, 64.0),
            DVec3::Z,
            80.0,
        );
        let n_top_center = project_world_to_norm(&persp, top_h, 1.0).unwrap();
        let (_, _, fn_out) = pick_block_face_handle(
            persp.screen_ray(n_top_center[0], n_top_center[1], 1.0),
            &block,
            80.0,
        )
        .expect("top face handle hit in Perspective3D");
        assert!(fn_out.z > 0.9);
        // Rear occluded (+X and +Y) face handles MUST be pickable straight through the box!
        let rear_east_h = face_resize_handle_pos(
            DVec3::new(0.0, 0.0, 32.0),
            DVec3::new(64.0, 0.0, 32.0),
            DVec3::X,
            80.0,
        );
        let n_rear_east = project_world_to_norm(&persp, rear_east_h, 1.0).unwrap();
        let (_, _, fn_rear) = pick_block_face_handle(
            persp.screen_ray(n_rear_east[0], n_rear_east[1], 1.0),
            &block,
            80.0,
        )
        .expect("rear +X face handle must be pickable through the box");
        assert!(fn_rear.x > 0.9);
        // Thin-slab -Z bottom face clears the center hub cleanly and is pickable through the box!
        let slab = Block::from_aabb(
            "slab",
            DVec3::new(-328.0, -192.0, 0.0),
            DVec3::new(328.0, 192.0, 32.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap();
        let bottom_h = face_resize_handle_pos(
            DVec3::new(0.0, 0.0, 16.0),
            DVec3::new(0.0, 0.0, 0.0),
            -DVec3::Z,
            80.0,
        );
        assert!(bottom_h.z <= -18.0, "bottom handle clears hub: {bottom_h}");
        let n_bottom = project_world_to_norm(&persp, bottom_h, 1.0).unwrap();
        let (_, _, fn_bot) =
            pick_block_face_handle(persp.screen_ray(n_bottom[0], n_bottom[1], 1.0), &slab, 80.0)
                .expect("rear -Z bottom face handle pickable through thin slab");
        assert!(fn_bot.z < -0.9);
        // Pixel-exact screen-space through-box picking on a HUGE 4096×4096×32 slab from close to
        // one side MUST still pick the far rear +X face cleanly within ~13 px!
        let huge = Block::from_aabb(
            "huge_slab",
            DVec3::new(-2048.0, -2048.0, 0.0),
            DVec3::new(2048.0, 2048.0, 32.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap();
        let mut cam_edge = Camera::default_for(ViewKind::Perspective3D);
        cam_edge.look_at(
            DVec3::new(-2400.0, -400.0, 360.0),
            DVec3::new(0.0, 0.0, 16.0),
        );
        let far_east_h = face_resize_handle_pos(
            DVec3::new(0.0, 0.0, 16.0),
            DVec3::new(2048.0, 0.0, 16.0),
            DVec3::X,
            180.0,
        );
        let n_far_east = project_world_to_norm(&cam_edge, far_east_h, 1.5).unwrap();
        let (_, _, fn_far) = pick_block_face_handle_in_view(
            &cam_edge,
            [n_far_east[0] + 6.0 / (720.0 * 1.5), n_far_east[1]],
            1.5,
            720.0,
            &huge,
            180.0,
            FaceHandleFilter::RearOnly,
        )
        .expect("far rear +X handle on 4096 HU slab pickable within 6 px");
        assert!(fn_far.x > 0.9);
        // Side (+X) face dot is pickable in TopXY, while end-on (+Z) top dot is skipped in TopXY.
        let east_h = face_resize_handle_pos(
            DVec3::new(0.0, 0.0, 32.0),
            DVec3::new(64.0, 0.0, 32.0),
            DVec3::X,
            80.0,
        );
        let n_east = project_world_to_norm(&top, east_h, 1.0).unwrap();
        let (_, _, fn_east) =
            pick_block_face_handle(top.screen_ray(n_east[0], n_east[1], 1.0), &block, 80.0)
                .expect("east face handle hit in TopXY");
        assert!(fn_east.x > 0.9);

        let n_corner = project_world_to_norm(&top, DVec3::new(64.0, 64.0, 64.0), 1.0).unwrap();
        let (_, vpt) =
            pick_block_vertex_handle(top.screen_ray(n_corner[0], n_corner[1], 1.0), &block, 80.0)
                .expect("vertex hit");
        assert!((vpt - DVec3::new(64.0, 64.0, 64.0)).length() < 1e-3);

        let n_edge = project_world_to_norm(&top, DVec3::new(64.0, 0.0, 64.0), 1.0).unwrap();
        let (_, ea, eb) =
            pick_block_edge_handle(top.screen_ray(n_edge[0], n_edge[1], 1.0), &block, 80.0)
                .expect("edge hit");
        assert!(((ea + eb) * 0.5 - DVec3::new(64.0, 0.0, 64.0)).length() < 1e-3);
    }
}
