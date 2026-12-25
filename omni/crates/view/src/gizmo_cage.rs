//! Hybrid Smart Block-Cage handles (6 direct Face-Resize dots, Vertex & Edge handles),
//! 3D Rotate Rings, screen-space gizmo scaling, and live Rotate/Deform wireframe previews.
//!
//! All circular/angular math uses `glam::DVec2::from_angle` / `DQuat::from_axis_angle` (`libm`,
//! zero `std::f64` trig) for deterministic Linux/Windows rendering and picking.

use std::f64::consts::PI;

use glam::{DQuat, DVec2, DVec3};
use omni_map::{Aabb, Block};
use serde::{Deserialize, Serialize};

use crate::camera::Camera;
use crate::gizmo::{
    COL_ACTIVE, COL_CAGE_DOT, COL_CENTER, COL_X, COL_Y, COL_Z, append_center_dot,
    append_circle_lines, push_quad_ds,
};
use crate::gizmo_pick::GizmoHandle;
use crate::overlays::{append_face_glow, push_line};
use crate::vertex::{LineVertex, SolidVertex};
use crate::viewport::ViewKind;

const ROTATE_RING_SEGMENTS: usize = 40;
const DEG_TO_RAD: f64 = PI / 180.0;

/// Active 3D manipulation gizmo presentation for the Hybrid Studio Gizmo + Smart Block-Cage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GizmoMode {
    /// Default Hybrid mode: screen-space Studio Move Gizmo + 6 Smart Block-Cage face-resize dots.
    #[default]
    Universal,
    /// 3D circular Rotate Rings (`X` / `Y` / `Z`) around the selection pivot.
    Rotate,
    /// Direct corner-vertex diamond handles on a selected block for ramps/roofs/bevels.
    Vertex,
    /// Direct edge-midpoint handles on a selected block for wedges/ramps/slanted walls.
    Edge,
}

/// Computes the world-space gizmo radius (HU) yielding a constant `desired_px` on-screen size
/// regardless of camera zoom or perspective distance (pure `f64` + `glam`/`libm`).
pub fn screen_space_gizmo_radius(
    camera: &Camera,
    origin: DVec3,
    viewport_h_px: f64,
    desired_px: f64,
) -> f64 {
    let vh = viewport_h_px.max(64.0);
    let px = desired_px.clamp(24.0, 220.0);
    let world_per_px = match camera.kind {
        ViewKind::Perspective3D => {
            let (fwd, _, _) = camera.basis();
            let dist = (origin - camera.position).dot(fwd).abs().max(24.0);
            let half_fov = (camera.fov_y_deg.clamp(20.0, 120.0) * 0.5) * DEG_TO_RAD;
            let sc = DVec2::from_angle(half_fov);
            let tan_half = sc.y / sc.x.max(1e-6);
            (2.0 * dist * tan_half) / vh
        }
        ViewKind::TopXY | ViewKind::FrontXZ | ViewKind::SideYZ => {
            (2.0 * camera.ortho_half_height.max(16.0)) / vh
        }
    };
    (world_per_px * px).clamp(16.0, 2200.0)
}

/// Appends 3 bold colored 3D circular Rotate Rings (`X` coral, `Y` emerald, `Z` blue) with thick
/// 3D ribbon geometry and bright studio-gold hover/drag feedback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_rotate_gizmo(
    origin: DVec3,
    radius: f64,
    active: Option<GizmoHandle>,
    verts: &mut Vec<SolidVertex>,
    opaque_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let r = radius.clamp(16.0, 2200.0);
    append_center_dot(
        origin,
        (r * 0.055).max(2.0),
        COL_CENTER,
        verts,
        opaque_indices,
    );

    for (handle, u, v, base_col) in [
        (GizmoHandle::RotateX, DVec3::Y, DVec3::Z, COL_X),
        (GizmoHandle::RotateY, DVec3::Z, DVec3::X, COL_Y),
        (GizmoHandle::RotateZ, DVec3::X, DVec3::Y, COL_Z),
    ] {
        let is_active = active == Some(handle);
        let col = if is_active { COL_ACTIVE } else { base_col };
        let half_w = r * if is_active { 0.042 } else { 0.028 };
        let r_in = r - half_w;
        let r_out = r + half_w;

        let step = (2.0 * PI) / (ROTATE_RING_SEGMENTS as f64);
        for i in 0..ROTATE_RING_SEGMENTS {
            let s0 = DVec2::from_angle((i as f64) * step);
            let s1 = DVec2::from_angle(((i + 1) as f64) * step);
            let d0 = u * s0.x + v * s0.y;
            let d1 = u * s1.x + v * s1.y;
            let p0 = origin + d0 * r_in;
            let p1 = origin + d0 * r_out;
            let p2 = origin + d1 * r_out;
            let p3 = origin + d1 * r_in;
            push_quad_ds(p0, p1, p2, p3, col, 1.0, verts, opaque_indices);
        }
        let edge_col = [
            (col[0] * 1.12).min(1.0),
            (col[1] * 1.12).min(1.0),
            (col[2] * 1.12).min(1.0),
            0.96,
        ];
        append_circle_lines(origin, u, v, r, ROTATE_RING_SEGMENTS, edge_col, lines);
    }
}

/// Canonical 3D position of a Smart Block-Cage `FaceResize` handle shared by rendering
/// (`gizmo_cage.rs`, 2D Studio Overlay) and hit-testing (`gizmo_pick_cage.rs`).
///
/// Normally sits flush on `face_center + face_normal * 1.2`.
/// - When a positive-axis face (`+X`, `+Y`, `+Z`) lies inside the Move Gizmo arrow span (`< 1.22r`),
///   it clears the arrowhead cleanly at `block_center + n * (1.28 * r)`.
/// - When a negative-axis face (`-X`, `-Y`, `-Z`) sits right against the center hub on a thin slab
///   or wall (`< 0.48r`), it clears the center ring cleanly at `block_center + n * (0.48 * r)`.
pub fn face_resize_handle_pos(
    block_center: DVec3,
    face_center: DVec3,
    face_normal: DVec3,
    gizmo_radius: f64,
) -> DVec3 {
    let n = face_normal.normalize_or_zero();
    let r = gizmo_radius.clamp(14.0, 2400.0);
    let rel = face_center - block_center;
    let along = rel.dot(n);
    let perp = (rel - n * along).length();
    let aligned_pos_axis =
        (n.dot(DVec3::X) > 0.92) || (n.dot(DVec3::Y) > 0.92) || (n.dot(DVec3::Z) > 0.92);
    if aligned_pos_axis && along > 0.0 && along < r * 1.28 && perp < r * 0.28 {
        return block_center + n * (r * 1.42);
    }
    let aligned_neg_axis =
        (n.dot(-DVec3::X) > 0.92) || (n.dot(-DVec3::Y) > 0.92) || (n.dot(-DVec3::Z) > 0.92);
    if aligned_neg_axis && along > 0.0 && along < r * 0.48 && perp < r * 0.28 {
        return block_center + n * (r * 0.48);
    }
    face_center + n * 1.2
}

/// Appends the 6 (or N) Smart Block-Cage face-center push/pull handle discs directly on a
/// single selected brush block, lighting up both the handle (gold) and full face glow on hover.
/// When `draw_3d_handles` is `false` (live GUI renders crisp anti-aliased 2D vector handles),
/// only the 3D translucent face glow & golden drag struts are emitted here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_block_cage_face_handles(
    block: &Block,
    active: Option<GizmoHandle>,
    face_resize_preview: Option<(usize, f64)>,
    gizmo_radius: f64,
    draw_3d_handles: bool,
    verts: &mut Vec<SolidVertex>,
    opaque_indices: &mut Vec<u32>,
    blend_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let Ok(rec) = block.reconstruct() else {
        return;
    };
    let Ok(bb) = block.bounds() else {
        return;
    };
    let block_center = bb.center();
    let handle_r = (gizmo_radius * 0.088).clamp(3.2, 64.0);

    for rf in &rec.faces {
        if rf.vertices.len() < 3 {
            continue;
        }
        let inv = 1.0 / (rf.vertices.len() as f64);
        let base_center = rf.vertices.iter().copied().sum::<DVec3>() * inv;
        let n = rf.normal_out.normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        let is_active = active == Some(GizmoHandle::FaceResize(rf.face_index));
        let shift = face_resize_preview
            .filter(|(idx, _)| *idx == rf.face_index)
            .map_or(0.0, |(_, d)| d);

        if draw_3d_handles {
            let face_anchor = base_center + n * shift;
            let center =
                face_resize_handle_pos(block_center, base_center, n, gizmo_radius) + n * shift;

            let col = if is_active { COL_ACTIVE } else { COL_CAGE_DOT };
            let r = handle_r * if is_active { 1.30 } else { 1.0 };
            append_center_dot(center, r, col, verts, opaque_indices);

            if center.distance(face_anchor) > 4.0 {
                push_line(
                    lines,
                    face_anchor.as_vec3().to_array(),
                    center.as_vec3().to_array(),
                    [col[0], col[1], col[2], 0.72],
                );
            }

            let ref_axis = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
            let u = ref_axis.cross(n).normalize_or_zero();
            let v = n.cross(u).normalize_or_zero();
            let ring_col = if is_active {
                [1.0, 0.88, 0.36, 1.0]
            } else {
                [0.95, 0.97, 1.0, 0.92]
            };
            append_circle_lines(center, u, v, r * 1.45, 16, ring_col, lines);
        }

        if is_active {
            if shift.abs() > 1e-4 {
                let shifted_verts: Vec<DVec3> =
                    rf.vertices.iter().map(|&p| p + n * shift).collect();
                append_face_glow(&shifted_verts, n, verts, blend_indices, lines);
                for (&orig_v, &new_v) in rf.vertices.iter().zip(shifted_verts.iter()) {
                    push_line(
                        lines,
                        orig_v.as_vec3().to_array(),
                        new_v.as_vec3().to_array(),
                        [1.0, 0.85, 0.28, 0.92],
                    );
                }
            } else {
                append_face_glow(&rf.vertices, n, verts, blend_indices, lines);
            }
        }
    }
}

/// Appends crisp 3D diamond handles at every unique vertex of `block` (`GizmoMode::Vertex`).
pub(crate) fn append_vertex_handles(
    block: &Block,
    active: Option<GizmoHandle>,
    gizmo_radius: f64,
    verts: &mut Vec<SolidVertex>,
    opaque_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let Ok((uniq_verts, edges)) = block.unique_vertices_and_edges() else {
        return;
    };
    let edge_col = [0.45, 0.78, 1.0, 0.72];
    for &(a, b) in &edges {
        push_line(
            lines,
            uniq_verts[a].as_vec3().to_array(),
            uniq_verts[b].as_vec3().to_array(),
            edge_col,
        );
    }
    let base_r = (gizmo_radius * 0.085).clamp(3.2, 56.0);
    for (idx, &pt) in uniq_verts.iter().enumerate() {
        let is_active = active == Some(GizmoHandle::Vertex(idx));
        let col = if is_active { COL_ACTIVE } else { COL_CENTER };
        let r = base_r * if is_active { 1.38 } else { 1.0 };
        append_center_dot(pt, r, col, verts, opaque_indices);
    }
}

/// Appends crisp 3D handles at every unique edge midpoint of `block` (`GizmoMode::Edge`).
pub(crate) fn append_edge_handles(
    block: &Block,
    active: Option<GizmoHandle>,
    gizmo_radius: f64,
    verts: &mut Vec<SolidVertex>,
    opaque_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let Ok((uniq_verts, edges)) = block.unique_vertices_and_edges() else {
        return;
    };
    let base_r = (gizmo_radius * 0.080).clamp(3.0, 52.0);
    for (edge_idx, &(a, b)) in edges.iter().enumerate() {
        let pa = uniq_verts[a];
        let pb = uniq_verts[b];
        let is_active = active == Some(GizmoHandle::Edge(edge_idx));
        let line_col = if is_active {
            [1.0, 0.86, 0.30, 1.0]
        } else {
            [0.45, 0.78, 1.0, 0.75]
        };
        push_line(
            lines,
            pa.as_vec3().to_array(),
            pb.as_vec3().to_array(),
            line_col,
        );

        let mid = (pa + pb) * 0.5;
        let col = if is_active { COL_ACTIVE } else { COL_CAGE_DOT };
        let r = base_r * if is_active { 1.35 } else { 1.0 };
        append_center_dot(mid, r, col, verts, opaque_indices);
    }
}

/// Draws a live golden rotated wireframe AABB preview while dragging a Rotate Ring.
pub(crate) fn append_rotated_preview_wireframe(
    aabb: Aabb,
    pivot: DVec3,
    axis: DVec3,
    angle_deg: f64,
    lines: &mut Vec<LineVertex>,
) {
    let u_axis = axis.normalize_or_zero();
    if u_axis.length_squared() < 0.5 || !angle_deg.is_finite() {
        return;
    }
    let quat = DQuat::from_axis_angle(u_axis, angle_deg * DEG_TO_RAD);
    let mn = aabb.min;
    let mx = aabb.max;
    let corners = [
        DVec3::new(mn.x, mn.y, mn.z),
        DVec3::new(mx.x, mn.y, mn.z),
        DVec3::new(mx.x, mx.y, mn.z),
        DVec3::new(mn.x, mx.y, mn.z),
        DVec3::new(mn.x, mn.y, mx.z),
        DVec3::new(mx.x, mn.y, mx.z),
        DVec3::new(mx.x, mx.y, mx.z),
        DVec3::new(mn.x, mx.y, mx.z),
    ];
    let rot: [[f32; 3]; 8] =
        std::array::from_fn(|i| (pivot + quat * (corners[i] - pivot)).as_vec3().to_array());
    let gold = [1.0, 0.85, 0.30, 0.96];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in edges {
        push_line(lines, rot[a], rot[b], gold);
    }
}

/// Draws a live golden wireframe preview of `block` after applying vertex/edge `moves`.
pub(crate) fn append_deformed_block_preview(
    block: &Block,
    moves: &[([f64; 3], [f64; 3])],
    lines: &mut Vec<LineVertex>,
) {
    if moves.is_empty() {
        return;
    }
    let mut preview = block.clone();
    let dmoves: Vec<(DVec3, DVec3)> = moves
        .iter()
        .map(|&(a, b)| (DVec3::from_array(a), DVec3::from_array(b)))
        .collect();
    if preview.deform_vertices(&dmoves).is_err() {
        return;
    }
    let Ok((verts, edges)) = preview.unique_vertices_and_edges() else {
        return;
    };
    let gold = [1.0, 0.85, 0.30, 0.98];
    for &(a, b) in &edges {
        push_line(
            lines,
            verts[a].as_vec3().to_array(),
            verts[b].as_vec3().to_array(),
            gold,
        );
    }
}
