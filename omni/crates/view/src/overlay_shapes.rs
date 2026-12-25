//! Low-level geometric and wireframe overlay emitter helpers extracted from `overlays.rs`.

use glam::DVec3;
use omni_map::Aabb;

use crate::overlays::ClipPlanePreview;
use crate::vertex::{LineVertex, SolidVertex};

/// Sentinel alpha (`> 1.5`) telling `fs_solid` to render vivid unlit overlay color.
pub(crate) const UNLIT_ALPHA_SENTINEL: f32 = 2.0;

#[inline]
pub(crate) fn push_line(lines: &mut Vec<LineVertex>, a: [f32; 3], b: [f32; 3], color: [f32; 4]) {
    lines.push(LineVertex { position: a, color });
    lines.push(LineVertex { position: b, color });
}

/// Emits a wireframe AABB box in `lines`.
pub(crate) fn append_wire_aabb(aabb: Aabb, color: [f32; 4], lines: &mut Vec<LineVertex>) {
    let mn = aabb.min.as_vec3();
    let mx = aabb.max.as_vec3();
    let c = [
        [mn.x, mn.y, mn.z],
        [mx.x, mn.y, mn.z],
        [mx.x, mx.y, mn.z],
        [mn.x, mx.y, mn.z],
        [mn.x, mn.y, mx.z],
        [mx.x, mn.y, mx.z],
        [mx.x, mx.y, mx.z],
        [mn.x, mx.y, mx.z],
    ];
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
        push_line(lines, c[a], c[b], color);
    }
}

/// Emits a sleek Brenodi steel-blue (`#5c9ce6`) minimalist selection cage with crisp 3D corner
/// ticks around `aabb` (Plasticity / Source-2 Hammer style, zero heavy texture clutter).
pub(crate) fn append_selection_cage(aabb: Aabb, include_box: bool, lines: &mut Vec<LineVertex>) {
    let pad = DVec3::splat(1.5);
    let padded = Aabb {
        min: aabb.min - pad,
        max: aabb.max + pad,
    };
    if include_box {
        append_wire_aabb(padded, [0.361, 0.612, 0.902, 0.90], lines);
    }

    let mn = padded.min.as_vec3();
    let mx = padded.max.as_vec3();
    let span = mx - mn;
    let tx = (span.x * 0.22).clamp(6.0, 20.0).min(span.x * 0.42);
    let ty = (span.y * 0.22).clamp(6.0, 20.0).min(span.y * 0.42);
    let tz = (span.z * 0.22).clamp(6.0, 20.0).min(span.z * 0.42);
    let tick_col = [0.54, 0.78, 1.0, 1.0];

    for sx in [0u8, 1] {
        for sy in [0u8, 1] {
            for sz in [0u8, 1] {
                let x = if sx == 0 { mn.x } else { mx.x };
                let y = if sy == 0 { mn.y } else { mx.y };
                let z = if sz == 0 { mn.z } else { mx.z };
                let dx = if sx == 0 { tx } else { -tx };
                let dy = if sy == 0 { ty } else { -ty };
                let dz = if sz == 0 { tz } else { -tz };
                let c = [x, y, z];
                push_line(lines, c, [x + dx, y, z], tick_col);
                push_line(lines, c, [x, y + dy, z], tick_col);
                push_line(lines, c, [x, y, z + dz], tick_col);
            }
        }
    }
}

/// Emits a faint vertical elevation drop-line + crisp ground target cross when `sel_bounds` floats
/// above `ground_z` (`Z = 0` by default) for instant spatial depth without 90s clutter.
pub(crate) fn append_elevation_drop_line(
    sel_bounds: Aabb,
    ground_z: f64,
    lines: &mut Vec<LineVertex>,
) {
    if sel_bounds.min.z <= ground_z + 1.0 {
        return;
    }
    let center = sel_bounds.center();
    let cx = center.x as f32;
    let cy = center.y as f32;
    let floor_z = (ground_z + 0.35) as f32;
    let top_z = sel_bounds.min.z as f32;

    // Subtle dashed vertical guide stem from selection base down to the floor plane.
    let guide_col = [0.46, 0.72, 0.96, 0.79];
    let dash = 10.0f32;
    let gap = 7.0f32;
    let mut z = floor_z;
    while z < top_z {
        let z_end = (z + dash).min(top_z);
        push_line(lines, [cx, cy, z], [cx, cy, z_end], guide_col);
        z += dash + gap;
    }

    // Crisp ground target cross + delicate center diamond on the floor plane.
    let cross_r = (sel_bounds.size().truncate().length() * 0.14).clamp(10.0, 22.0) as f32;
    let inner = (cross_r * 0.25).max(2.5);
    let diamond = cross_r * 0.42;
    let target_col = [0.50, 0.76, 1.0, 0.90];
    push_line(
        lines,
        [cx - cross_r, cy, floor_z],
        [cx - inner, cy, floor_z],
        target_col,
    );
    push_line(
        lines,
        [cx + inner, cy, floor_z],
        [cx + cross_r, cy, floor_z],
        target_col,
    );
    push_line(
        lines,
        [cx, cy - cross_r, floor_z],
        [cx, cy - inner, floor_z],
        target_col,
    );
    push_line(
        lines,
        [cx, cy + inner, floor_z],
        [cx, cy + cross_r, floor_z],
        target_col,
    );
    let d0 = [cx + diamond, cy, floor_z];
    let d1 = [cx, cy + diamond, floor_z];
    let d2 = [cx - diamond, cy, floor_z];
    let d3 = [cx, cy - diamond, floor_z];
    push_line(lines, d0, d1, target_col);
    push_line(lines, d1, d2, target_col);
    push_line(lines, d2, d3, target_col);
    push_line(lines, d3, d0, target_col);
}

/// Emits a subtle translucent Brenodi steel-blue glow polygon + crisp perimeter outline on a
/// selected Face-Mode (`3`) face.
pub(crate) fn append_face_glow(
    verts: &[DVec3],
    normal_out: DVec3,
    overlay_verts: &mut Vec<SolidVertex>,
    overlay_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    if verts.len() < 3 {
        return;
    }
    let n = normal_out.normalize_or_zero();
    let lift_poly = n * 0.45;
    let lift_edge = n * 0.55;
    let glow_col = [0.361, 0.612, 0.902, 0.28];
    let edge_col = [0.48, 0.76, 1.0, 0.96];

    let base = overlay_verts.len() as u32;
    let nf = n.as_vec3().to_array();
    for &v in verts {
        overlay_verts.push(SolidVertex {
            position: (v + lift_poly).as_vec3().to_array(),
            normal: nf,
            uv: [0.0, 0.0],
            color: glow_col,
            tex_index: 2,
        });
    }
    for k in 1..(verts.len() - 1) {
        overlay_indices.push(base);
        overlay_indices.push(base + k as u32);
        overlay_indices.push(base + (k + 1) as u32);
    }

    for i in 0..verts.len() {
        let a = (verts[i] + lift_edge).as_vec3().to_array();
        let b = (verts[(i + 1) % verts.len()] + lift_edge)
            .as_vec3()
            .to_array();
        push_line(lines, a, b, edge_col);
    }
}

/// Emits box-draw preview wireframe (cyan-blue dashed-look double frame).
pub(crate) fn append_box_preview(aabb: Aabb, lines: &mut Vec<LineVertex>) {
    append_wire_aabb(aabb, [0.361, 0.612, 0.902, 1.0], lines);
}

/// Emits clip-plane preview line segments and framed plane quad.
pub(crate) fn append_clip_preview(
    preview: &ClipPlanePreview,
    lines: &mut Vec<LineVertex>,
    unlit_verts: &mut Vec<SolidVertex>,
    unlit_indices: &mut Vec<u32>,
) {
    let amber = [0.95, 0.70, 0.25, 1.0];
    for pair in preview.points.windows(2) {
        push_line(
            lines,
            pair[0].as_vec3().to_array(),
            pair[1].as_vec3().to_array(),
            amber,
        );
    }
    for &pt in &preview.points {
        let p = pt.as_vec3();
        let r = 8.0;
        push_line(lines, [p.x - r, p.y, p.z], [p.x + r, p.y, p.z], amber);
        push_line(lines, [p.x, p.y - r, p.z], [p.x, p.y + r, p.z], amber);
        push_line(lines, [p.x, p.y, p.z - r], [p.x, p.y, p.z + r], amber);
    }

    if let Some(plane) = preview.plane {
        let n = plane.normal.normalize_or_zero();
        if n.length_squared() < 0.5 {
            return;
        }
        let ref_axis = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
        let u = ref_axis.cross(n).normalize_or_zero();
        let v = n.cross(u).normalize_or_zero();
        let center = if preview.points.is_empty() {
            n * plane.distance
        } else {
            let sum = preview
                .points
                .iter()
                .copied()
                .fold(DVec3::ZERO, |a, b| a + b);
            let avg = sum / (preview.points.len() as f64);
            avg - n * (n.dot(avg) - plane.distance)
        };
        let ext = preview.half_extent.clamp(16.0, 4096.0);
        let corners = [
            (center - u * ext - v * ext).as_vec3().to_array(),
            (center + u * ext - v * ext).as_vec3().to_array(),
            (center + u * ext + v * ext).as_vec3().to_array(),
            (center - u * ext + v * ext).as_vec3().to_array(),
        ];
        for i in 0..4 {
            push_line(lines, corners[i], corners[(i + 1) % 4], amber);
        }
        // Thin border cross-diagonals and tiny solid corner beacons.
        push_line(lines, corners[0], corners[2], [0.95, 0.70, 0.25, 0.45]);
        push_line(lines, corners[1], corners[3], [0.95, 0.70, 0.25, 0.45]);
        let c = center.as_vec3();
        append_unlit_box(
            [c.x - 4.0, c.y - 4.0, c.z - 4.0],
            [c.x + 4.0, c.y + 4.0, c.z + 4.0],
            amber,
            unlit_verts,
            unlit_indices,
        );
    }
}

fn append_unlit_box(
    mn: [f32; 3],
    mx: [f32; 3],
    color: [f32; 4],
    verts: &mut Vec<SolidVertex>,
    indices: &mut Vec<u32>,
) {
    let c = [
        [mn[0], mn[1], mn[2]],
        [mx[0], mn[1], mn[2]],
        [mx[0], mx[1], mn[2]],
        [mn[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]],
        [mx[0], mn[1], mx[2]],
        [mx[0], mx[1], mx[2]],
        [mn[0], mx[1], mx[2]],
    ];
    let faces = [
        ([0, 3, 2, 1], [0.0, 0.0, -1.0]),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0]),
        ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0]),
        ([1, 2, 6, 5], [1.0, 0.0, 0.0]),
        ([3, 0, 4, 7], [-1.0, 0.0, 0.0]),
    ];
    let unlit_col = [color[0], color[1], color[2], UNLIT_ALPHA_SENTINEL];
    for (quad, normal) in faces {
        let base = verts.len() as u32;
        for idx in quad {
            verts.push(SolidVertex {
                position: c[idx],
                normal,
                uv: [0.0, 0.0],
                color: unlit_col,
                tex_index: 0,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}
