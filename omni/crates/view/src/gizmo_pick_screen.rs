//! Pixel-exact screen-space gizmo & Smart Block-Cage hit-testing (`omni-view`).
//!
//! Matches the anti-aliased 2D vector Studio Gizmo pixel-for-pixel across `Perspective3D`,
//! `TopXY`, `FrontXZ`, `SideYZ`, Single View, 4-View Quad, extreme zoom levels, and huge
//! `4096+ HU` slabs — using pure `f64` math and `glam`/`libm` trig (zero `std::f64` trig).

use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use omni_map::Block;

use crate::camera::Camera;
use crate::gizmo_cage::face_resize_handle_pos;
use crate::gizmo_pick::{
    COLLINEAR_AXIS_COS, GRAZING_PLANE_SIN, GizmoHandle, project_world_to_norm,
};

/// Rejects end-on faces within ~3.1° of the view ray (skips dead-on Ortho faces like `+Z`/`-Z` in
/// `TopXY`, while allowing oblique 5°–10° Perspective3D views across huge `4096+ HU` slabs).
pub const FACE_COLLINEAR_COS: f64 = 0.9985;

const PLANE_START_FRAC: f64 = 0.25;
const PLANE_END_FRAC: f64 = 0.45;
const RING_PICK_SEGMENTS: usize = 48;

/// Filter for front-facing vs occluded rear (through-box) Smart Block-Cage face-resize handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceHandleFilter {
    Any,
    FrontOnly,
    RearOnly,
}

#[inline]
pub(crate) fn world_to_px(
    camera: &Camera,
    world: DVec3,
    aspect: f64,
    pane_h_px: f64,
) -> Option<(DVec2, f64)> {
    let hnorm = project_world_to_norm(camera, world, aspect)?;
    let ph = pane_h_px.max(64.0);
    let pw = ph * aspect.max(0.01);
    let px = DVec2::new(hnorm[0] * pw, hnorm[1] * ph);
    let depth = (world - camera.position).dot(camera.basis().0);
    Some((px, depth))
}

#[inline]
pub(crate) fn cursor_px(norm: [f64; 2], aspect: f64, pane_h_px: f64) -> DVec2 {
    let ph = pane_h_px.max(64.0);
    let pw = ph * aspect.max(0.01);
    DVec2::new(norm[0] * pw, norm[1] * ph)
}

#[inline]
pub(crate) fn view_ray_dir_to(camera: &Camera, world: DVec3) -> DVec3 {
    if camera.kind.is_ortho() {
        camera.basis().0.normalize_or_zero()
    } else {
        (world - camera.position).normalize_or_zero()
    }
}

#[inline]
pub(crate) fn point_segment_dist_2d(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-9 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn point_in_quad_2d(p: DVec2, q: [DVec2; 4]) -> bool {
    let mut pos = 0u8;
    let mut neg = 0u8;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        if cross > 1e-6 {
            pos += 1;
        } else if cross < -1e-6 {
            neg += 1;
        }
    }
    pos == 0 || neg == 0
}

/// Pixel-exact screen-space Move Gizmo hit-test matching `paint_move_gizmo_2d`'s visual layer
/// order (`CenterFree` ring -> `AxisX/Y/Z` shafts & arrowheads -> `PlaneXY/XZ/YZ` corner quads)
/// without world-HU zoom-clamp distortion.
pub fn pick_move_gizmo_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    origin: DVec3,
    radius: f64,
) -> Option<GizmoHandle> {
    let r = radius.clamp(14.0, 2400.0);
    let cur = cursor_px(norm, aspect, pane_h_px);
    let (center_px, _) = world_to_px(camera, origin, aspect, pane_h_px)?;
    let ray_dir = view_ray_dir_to(camera, origin);

    // 1. Center ceramic-white ring (`r = 9..11 px` visually, `11.5 px` hit target).
    if cur.distance(center_px) <= 11.5 {
        return Some(GizmoHandle::CenterFree);
    }

    // 2. Axis arrows (`0.16r..1.04r`, drawn ON TOP of corner plane quads).
    let mut best_axis: Option<(GizmoHandle, f64, f64)> = None;
    for (handle, dir) in [
        (GizmoHandle::AxisX, DVec3::X),
        (GizmoHandle::AxisY, DVec3::Y),
        (GizmoHandle::AxisZ, DVec3::Z),
    ] {
        if ray_dir.dot(dir).abs() > COLLINEAR_AXIS_COS {
            continue;
        }
        let Some((p0, _)) = world_to_px(camera, origin + dir * (r * 0.16), aspect, pane_h_px)
        else {
            continue;
        };
        let Some((p1, depth)) = world_to_px(camera, origin + dir * (r * 1.04), aspect, pane_h_px)
        else {
            continue;
        };
        let dist = point_segment_dist_2d(cur, p0, p1);
        if dist <= 10.5
            && best_axis.is_none_or(|(_, bd, bdepth)| {
                dist + 2.5 < bd || ((dist - bd).abs() <= 2.5 && depth < bdepth)
            })
        {
            best_axis = Some((handle, dist, depth));
        }
    }
    if let Some((h, _, _)) = best_axis {
        return Some(h);
    }

    // 3. Translucent corner plane-drag quads (`0.25r..0.45r`), skipping edge-on planes.
    let p0 = r * PLANE_START_FRAC;
    let p1 = r * PLANE_END_FRAC;
    let mut best_plane: Option<(GizmoHandle, f64)> = None;
    for (handle, u, v, normal) in [
        (GizmoHandle::PlaneXY, DVec3::X, DVec3::Y, DVec3::Z),
        (GizmoHandle::PlaneXZ, DVec3::X, DVec3::Z, DVec3::Y),
        (GizmoHandle::PlaneYZ, DVec3::Y, DVec3::Z, DVec3::X),
    ] {
        if ray_dir.dot(normal).abs() < GRAZING_PLANE_SIN {
            continue;
        }
        let (Some((c0, d0)), Some((c1, d1)), Some((c2, d2)), Some((c3, d3))) = (
            world_to_px(camera, origin + u * p0 + v * p0, aspect, pane_h_px),
            world_to_px(camera, origin + u * p1 + v * p0, aspect, pane_h_px),
            world_to_px(camera, origin + u * p1 + v * p1, aspect, pane_h_px),
            world_to_px(camera, origin + u * p0 + v * p1, aspect, pane_h_px),
        ) else {
            continue;
        };
        let avg_depth = (d0 + d1 + d2 + d3) * 0.25;
        if point_in_quad_2d(cur, [c0, c1, c2, c3])
            && best_plane.is_none_or(|(_, bdepth)| avg_depth < bdepth)
        {
            best_plane = Some((handle, avg_depth));
        }
    }
    best_plane.map(|(h, _)| h)
}

/// Pixel-exact screen-space hit-test for the Face-Mode (`3`) perpendicular Push/Pull arrow.
pub fn pick_face_pull_gizmo_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    origin: DVec3,
    normal: DVec3,
    radius: f64,
) -> bool {
    let n = normal.normalize_or_zero();
    if n.length_squared() < 0.5 || view_ray_dir_to(camera, origin).dot(n).abs() > COLLINEAR_AXIS_COS
    {
        return false;
    }
    let r = radius.clamp(16.0, 1800.0);
    let cur = cursor_px(norm, aspect, pane_h_px);
    let Some((p0, _)) = world_to_px(camera, origin, aspect, pane_h_px) else {
        return false;
    };
    let Some((p1, _)) = world_to_px(camera, origin + n * (r * 1.06), aspect, pane_h_px) else {
        return false;
    };
    point_segment_dist_2d(cur, p0, p1) <= 12.0
}

/// Pixel-exact screen-space Rotate Ring hit-test against the 48-segment projected ellipses,
/// supporting eye-level grazing Perspective3D rings and skipping unpickable edge-on Ortho rings.
pub fn pick_rotate_gizmo_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    origin: DVec3,
    radius: f64,
) -> Option<GizmoHandle> {
    let r = radius.clamp(16.0, 2200.0);
    let cur = cursor_px(norm, aspect, pane_h_px);
    let view_to_cam = -view_ray_dir_to(camera, origin);
    let fwd = camera.basis().0.normalize_or_zero();
    let step = (2.0 * PI) / (RING_PICK_SEGMENTS as f64);
    let mut best: Option<(GizmoHandle, f64, bool, f64)> = None;

    for (handle, axis, u, v) in [
        (GizmoHandle::RotateX, DVec3::X, DVec3::Y, DVec3::Z),
        (GizmoHandle::RotateY, DVec3::Y, DVec3::Z, DVec3::X),
        (GizmoHandle::RotateZ, DVec3::Z, DVec3::X, DVec3::Y),
    ] {
        // In Ortho views, edge-on rings cannot be dragged meaningfully and are not drawn.
        if camera.kind.is_ortho() && fwd.dot(axis).abs() < GRAZING_PLANE_SIN {
            continue;
        }
        for i in 0..RING_PICK_SEGMENTS {
            let s0 = DVec2::from_angle((i as f64) * step);
            let s1 = DVec2::from_angle(((i + 1) as f64) * step);
            let d0 = u * s0.x + v * s0.y;
            let d1 = u * s1.x + v * s1.y;
            let mid_dir = (d0 + d1) * 0.5;
            let front = camera.kind.is_ortho() || mid_dir.dot(view_to_cam) >= -0.06;
            let (Some((p0, dep0)), Some((p1, dep1))) = (
                world_to_px(camera, origin + d0 * r, aspect, pane_h_px),
                world_to_px(camera, origin + d1 * r, aspect, pane_h_px),
            ) else {
                continue;
            };
            let dist = point_segment_dist_2d(cur, p0, p1);
            let depth = (dep0 + dep1) * 0.5;
            if dist <= 10.5
                && best.is_none_or(|(_, bd, bfront, bdepth)| {
                    if front != bfront && (dist - bd).abs() <= 4.0 {
                        front
                    } else {
                        dist + 2.5 < bd || ((dist - bd).abs() <= 2.5 && depth < bdepth)
                    }
                })
            {
                best = Some((handle, dist, front, depth));
            }
        }
    }
    best.map(|(h, _, _, _)| h)
}

/// Pixel-exact screen-space hit-test against Smart Block-Cage face-resize pucks (front AND rear
/// through-box), optionally filtered to `FrontOnly` / `RearOnly` to match visual draw layering.
pub fn pick_block_face_handle_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    block: &Block,
    gizmo_radius: f64,
    filter: FaceHandleFilter,
) -> Option<(usize, DVec3, DVec3)> {
    let rec = block.reconstruct().ok()?;
    let block_center = block.bounds().ok()?.center();
    let cur = cursor_px(norm, aspect, pane_h_px);
    let hit_px = match filter {
        FaceHandleFilter::FrontOnly => 12.0,
        FaceHandleFilter::Any | FaceHandleFilter::RearOnly => 13.5,
    };
    let mut best: Option<(usize, DVec3, DVec3, f64, f64)> = None;

    for rf in &rec.faces {
        if rf.vertices.len() < 3 {
            continue;
        }
        let n = rf.normal_out.normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        let inv = 1.0 / (rf.vertices.len() as f64);
        let center = rf.vertices.iter().copied().sum::<DVec3>() * inv;
        let handle_pos = face_resize_handle_pos(block_center, center, n, gizmo_radius);
        let view_dir = view_ray_dir_to(camera, handle_pos);
        let cos_ang = view_dir.dot(n);
        if cos_ang.abs() > FACE_COLLINEAR_COS {
            continue;
        }
        let is_rear = !camera.kind.is_ortho() && cos_ang > 0.08;
        match filter {
            FaceHandleFilter::FrontOnly if is_rear => continue,
            FaceHandleFilter::RearOnly if !is_rear => continue,
            _ => {}
        }
        if let Some((px, depth)) = world_to_px(camera, handle_pos, aspect, pane_h_px) {
            let px_dist = cur.distance(px);
            if px_dist <= hit_px
                && best.is_none_or(|(_, _, _, bd, bdepth)| {
                    px_dist + 3.0 < bd || ((px_dist - bd).abs() <= 3.0 && depth < bdepth)
                })
            {
                best = Some((rf.face_index, center, n, px_dist, depth));
            }
        }
    }
    best.map(|(idx, center, n, _, _)| (idx, center, n))
}

/// Pixel-exact screen-space hit-test (`<= 12.5 px`) against all corner vertices of `block`
/// (including rear vertices through the box).
pub fn pick_block_vertex_handle_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    block: &Block,
) -> Option<(usize, DVec3)> {
    let (verts, _) = block.unique_vertices_and_edges().ok()?;
    let cur = cursor_px(norm, aspect, pane_h_px);
    let mut best: Option<(usize, DVec3, f64, f64)> = None;

    for (idx, &pt) in verts.iter().enumerate() {
        if let Some((px, depth)) = world_to_px(camera, pt, aspect, pane_h_px) {
            let px_dist = cur.distance(px);
            if px_dist <= 12.5
                && best.is_none_or(|(_, _, bd, bdepth)| {
                    px_dist + 3.0 < bd || ((px_dist - bd).abs() <= 3.0 && depth < bdepth)
                })
            {
                best = Some((idx, pt, px_dist, depth));
            }
        }
    }
    best.map(|(idx, pt, _, _)| (idx, pt))
}

/// Pixel-exact screen-space hit-test (`<= 12.5 px`) against all edge midpoints of `block`
/// (including rear edges through the box).
pub fn pick_block_edge_handle_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    block: &Block,
) -> Option<(usize, DVec3, DVec3)> {
    let (verts, edges) = block.unique_vertices_and_edges().ok()?;
    let cur = cursor_px(norm, aspect, pane_h_px);
    let mut best: Option<(usize, DVec3, DVec3, f64, f64)> = None;

    for (edge_idx, &(a, b)) in edges.iter().enumerate() {
        let pa = verts[a];
        let pb = verts[b];
        let mid = (pa + pb) * 0.5;
        if let Some((px, depth)) = world_to_px(camera, mid, aspect, pane_h_px) {
            let px_dist = cur.distance(px);
            if px_dist <= 12.5
                && best.is_none_or(|(_, _, _, bd, bdepth)| {
                    px_dist + 3.0 < bd || ((px_dist - bd).abs() <= 3.0 && depth < bdepth)
                })
            {
                best = Some((edge_idx, pa, pb, px_dist, depth));
            }
        }
    }
    best.map(|(idx, pa, pb, _, _)| (idx, pa, pb))
}
