//! Modern Source-2 Hammer / Plasticity / Blender-4 minimalist 3D manipulation handles.
//!
//! - **Move Gizmo** (Block/Entity selection): 3 slender muted-modern axis stems (`X` coral
//!   `#e06c75`, `Y` sage-emerald `#6bc28c`, `Z` steel-blue `#63a4ee`) with sculpted minimal cone
//!   tips, a tiny crisp white center dot, and 3 small translucent corner plane-drag squares (`XY`,
//!   `XZ`, `YZ`). Zero cluttered 90s rotation rings.
//! - **Face-Mode (`3`) Direct Pull Handle**: ONE clean perpendicular steel-blue arrow normal
//!   rooted with a crisp white base dot and subtle face anchor ring.
//!
//! All circular geometry uses `glam::DVec2::from_angle` (`libm`, zero `std::f64` trig).

use std::f64::consts::PI;

use glam::{DVec2, DVec3};

use crate::gizmo_pick::GizmoHandle;
use crate::overlays::push_line;
use crate::vertex::{LineVertex, SolidVertex};

const CONE_SIDES: usize = 12;
const ANCHOR_RING_SEGMENTS: usize = 24;

// Crisp modern studio palette (Blender 4 / Unreal 5 / Source 2).
pub(crate) const COL_X: [f32; 3] = [0.955, 0.310, 0.370]; // Vibrant studio coral-red
pub(crate) const COL_Y: [f32; 3] = [0.305, 0.845, 0.495]; // Crisp studio emerald
pub(crate) const COL_Z: [f32; 3] = [0.285, 0.635, 1.000]; // Luminous sky-blue
pub(crate) const COL_ACTIVE: [f32; 3] = [1.0, 0.85, 0.28]; // Bright studio gold highlight
pub(crate) const COL_CENTER: [f32; 3] = [0.975, 0.980, 0.995]; // Crisp studio white
pub(crate) const COL_CAGE_DOT: [f32; 3] = [0.40, 0.82, 1.00]; // Smart Block-Cage handle cyan
const PLANE_FILL_ALPHA: f32 = 0.28;
const PLANE_BORDER_ALPHA: f32 = 0.95;

/// Appends the modern screen-space-scalable 3-axis Studio Move Gizmo + center free-move ring
/// + 3 translucent corner plane-drag brackets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_move_gizmo(
    origin: DVec3,
    radius: f64,
    active: Option<GizmoHandle>,
    verts: &mut Vec<SolidVertex>,
    opaque_indices: &mut Vec<u32>,
    blend_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let r = radius.clamp(14.0, 2400.0);
    let center_r = (r * 0.068).max(2.2);
    let stem_start = (r * 0.14).max(center_r * 1.45);
    let stem_end = r * 0.76;
    let stem_r = (r * 0.024).max(1.1);
    let cone_len = r * 0.24;
    let cone_r = (r * 0.068).max(3.0);

    // 1. Three sculpted axis stems + crisp 12-sided cone tips.
    for (handle, axis, u, v, base_col) in [
        (GizmoHandle::AxisX, DVec3::X, DVec3::Y, DVec3::Z, COL_X),
        (GizmoHandle::AxisY, DVec3::Y, DVec3::Z, DVec3::X, COL_Y),
        (GizmoHandle::AxisZ, DVec3::Z, DVec3::X, DVec3::Y, COL_Z),
    ] {
        let is_active = active == Some(handle);
        let col = if is_active { COL_ACTIVE } else { base_col };
        let scale_r = if is_active { 1.32 } else { 1.0 };
        append_slender_arrow(
            origin,
            axis,
            u,
            v,
            stem_start,
            stem_end,
            stem_r * scale_r,
            cone_len,
            cone_r * scale_r,
            col,
            verts,
            opaque_indices,
            lines,
        );
    }

    // 2. Crisp white center hub + clean free-move indicator ring (turns gold on hover).
    let center_active = active == Some(GizmoHandle::CenterFree);
    let hub_col = if center_active {
        COL_ACTIVE
    } else {
        COL_CENTER
    };
    append_center_dot(
        origin,
        center_r * if center_active { 1.25 } else { 1.0 },
        hub_col,
        verts,
        opaque_indices,
    );
    let hub_ring_r = r * 0.125;
    let ring_rgba = [hub_col[0], hub_col[1], hub_col[2], 0.92];
    for (u, v) in [
        (DVec3::X, DVec3::Y),
        (DVec3::X, DVec3::Z),
        (DVec3::Y, DVec3::Z),
    ] {
        append_circle_lines(origin, u, v, hub_ring_r, 16, ring_rgba, lines);
    }

    // 3. Three translucent corner plane-drag handles (XY=Z blue, XZ=Y green, YZ=X coral).
    let p0 = r * 0.25;
    let p1 = r * 0.45;
    for (handle, u, v, base_col) in [
        (GizmoHandle::PlaneXY, DVec3::X, DVec3::Y, COL_Z),
        (GizmoHandle::PlaneXZ, DVec3::X, DVec3::Z, COL_Y),
        (GizmoHandle::PlaneYZ, DVec3::Y, DVec3::Z, COL_X),
    ] {
        let col = if active == Some(handle) {
            COL_ACTIVE
        } else {
            base_col
        };
        append_plane_drag_square(origin, u, v, p0, p1, col, verts, blend_indices, lines);
    }
}

/// Appends ONE clean perpendicular Face-Mode (`3`) direct push/pull arrow handle along `normal`.
pub(crate) fn append_face_pull_gizmo(
    origin: DVec3,
    normal: DVec3,
    radius: f64,
    active: bool,
    verts: &mut Vec<SolidVertex>,
    opaque_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let n = normal.normalize_or_zero();
    if n.length_squared() < 0.5 {
        return;
    }
    let ref_axis = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_axis.cross(n).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();

    let r = radius.clamp(16.0, 1800.0);
    let base_r = (r * 0.065).max(2.2);
    let stem_start = base_r * 1.1;
    let stem_end = r * 0.74;
    let stem_r = (r * 0.024).max(1.1);
    let cone_len = r * 0.26;
    let cone_r = (r * 0.072).max(3.0);
    let col = if active { COL_ACTIVE } else { COL_Z };
    let scale_r = if active { 1.3 } else { 1.0 };

    append_slender_arrow(
        origin,
        n,
        u,
        v,
        stem_start,
        stem_end,
        stem_r * scale_r,
        cone_len,
        cone_r * scale_r,
        col,
        verts,
        opaque_indices,
        lines,
    );
    append_center_dot(origin, base_r, COL_CENTER, verts, opaque_indices);

    // Subtle crisp face-plane anchor ring around the base dot so the pull origin reads clearly.
    let ring_r = (r * 0.14).max(5.5);
    let ring_col = [0.34, 0.62, 0.96, 0.95];
    let lift = origin + n * 0.6;
    for i in 0..ANCHOR_RING_SEGMENTS {
        let a0 = (i as f64) * (2.0 * PI / (ANCHOR_RING_SEGMENTS as f64));
        let a1 = ((i + 1) as f64) * (2.0 * PI / (ANCHOR_RING_SEGMENTS as f64));
        let s0 = DVec2::from_angle(a0);
        let s1 = DVec2::from_angle(a1);
        let p0 = (lift + (u * s0.x + v * s0.y) * ring_r).as_vec3().to_array();
        let p1 = (lift + (u * s1.x + v * s1.y) * ring_r).as_vec3().to_array();
        push_line(lines, p0, p1, ring_col);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_slender_arrow(
    origin: DVec3,
    axis: DVec3,
    u: DVec3,
    v: DVec3,
    stem_start: f64,
    stem_end: f64,
    stem_r: f64,
    cone_len: f64,
    cone_r: f64,
    color: [f32; 3],
    verts: &mut Vec<SolidVertex>,
    indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let p_start = origin + axis * stem_start;
    let tip_base = origin + axis * stem_end;
    let tip_end = origin + axis * (stem_end + cone_len);

    // Crisp 1px core line guarantees the slender stem never breaks up at long camera distances.
    push_line(
        lines,
        p_start.as_vec3().to_array(),
        (origin + axis * (stem_end + cone_len * 0.85))
            .as_vec3()
            .to_array(),
        [color[0], color[1], color[2], 0.96],
    );

    let tip_col = [
        (color[0] * 1.08).min(1.0),
        (color[1] * 1.08).min(1.0),
        (color[2] * 1.08).min(1.0),
    ];

    let mut ring0 = [DVec3::ZERO; CONE_SIDES];
    let mut ring1 = [DVec3::ZERO; CONE_SIDES];
    let mut cone_ring = [DVec3::ZERO; CONE_SIDES];
    let mut shades = [1.0f32; CONE_SIDES];
    for i in 0..CONE_SIDES {
        let ang = (i as f64) * (2.0 * PI / (CONE_SIDES as f64));
        let sc = DVec2::from_angle(ang);
        let dir = u * sc.x + v * sc.y;
        ring0[i] = p_start + dir * stem_r;
        ring1[i] = tip_base + dir * stem_r;
        cone_ring[i] = tip_base + dir * cone_r;
        // Smooth sculpted shading around the cone/stem perimeter without harsh flat stripes.
        shades[i] = 0.88 + 0.12 * (sc.x as f32 * 0.65 + sc.y as f32 * 0.76);
    }

    for i in 0..CONE_SIDES {
        let j = (i + 1) % CONE_SIDES;
        let shade = 0.5 * (shades[i] + shades[j]);
        let c_stem = [color[0] * shade, color[1] * shade, color[2] * shade];
        let c_cone = [tip_col[0] * shade, tip_col[1] * shade, tip_col[2] * shade];
        let c_cap = [color[0] * 0.72, color[1] * 0.72, color[2] * 0.72];

        push_quad_ds(
            ring0[i], ring0[j], ring1[j], ring1[i], c_stem, 1.0, verts, indices,
        );
        push_tri_ds(
            cone_ring[i],
            cone_ring[j],
            tip_end,
            c_cone,
            1.0,
            verts,
            indices,
        );
        push_tri_ds(
            tip_base,
            cone_ring[j],
            cone_ring[i],
            c_cap,
            1.0,
            verts,
            indices,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn append_plane_drag_square(
    origin: DVec3,
    u: DVec3,
    v: DVec3,
    p0: f64,
    p1: f64,
    color: [f32; 3],
    verts: &mut Vec<SolidVertex>,
    blend_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let c0 = origin + u * p0 + v * p0;
    let c1 = origin + u * p1 + v * p0;
    let c2 = origin + u * p1 + v * p1;
    let c3 = origin + u * p0 + v * p1;

    // Translucent fill quad rendered with `overlay_blend_pipeline` (`cull_mode: None`).
    let base = verts.len() as u32;
    let fill = [color[0], color[1], color[2], PLANE_FILL_ALPHA];
    for p in [c0, c1, c2, c3] {
        verts.push(SolidVertex {
            position: p.as_vec3().to_array(),
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: fill,
            tex_index: 2,
        });
    }
    blend_indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

    // Crisp hairline border so the corner drag square is immediately legible against any texture.
    let border = [
        (color[0] * 1.08).min(1.0),
        (color[1] * 1.08).min(1.0),
        (color[2] * 1.08).min(1.0),
        PLANE_BORDER_ALPHA,
    ];
    let corners = [
        c0.as_vec3().to_array(),
        c1.as_vec3().to_array(),
        c2.as_vec3().to_array(),
        c3.as_vec3().to_array(),
    ];
    for i in 0..4 {
        push_line(lines, corners[i], corners[(i + 1) % 4], border);
    }
}

pub(crate) fn append_circle_lines(
    center: DVec3,
    u: DVec3,
    v: DVec3,
    radius: f64,
    segments: usize,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    let segs = segments.max(8);
    let step = (2.0 * PI) / (segs as f64);
    for i in 0..segs {
        let s0 = DVec2::from_angle((i as f64) * step);
        let s1 = DVec2::from_angle(((i + 1) as f64) * step);
        let p0 = (center + (u * s0.x + v * s0.y) * radius)
            .as_vec3()
            .to_array();
        let p1 = (center + (u * s1.x + v * s1.y) * radius)
            .as_vec3()
            .to_array();
        push_line(lines, p0, p1, color);
    }
}

pub(crate) fn append_center_dot(
    center: DVec3,
    r: f64,
    color: [f32; 3],
    verts: &mut Vec<SolidVertex>,
    indices: &mut Vec<u32>,
) {
    let px = center + DVec3::X * r;
    let nx = center - DVec3::X * r;
    let py = center + DVec3::Y * r;
    let ny = center - DVec3::Y * r;
    let pz = center + DVec3::Z * r;
    let nz = center - DVec3::Z * r;
    let hi = color;
    let lo = [color[0] * 0.80, color[1] * 0.82, color[2] * 0.86];

    for (a, b, c, col) in [
        (px, py, pz, hi),
        (py, nx, pz, hi),
        (nx, ny, pz, hi),
        (ny, px, pz, hi),
        (py, px, nz, lo),
        (nx, py, nz, lo),
        (ny, nx, nz, lo),
        (px, ny, nz, lo),
    ] {
        push_tri_ds(a, b, c, col, 1.0, verts, indices);
    }
}

pub(crate) fn push_tri_ds(
    p0: DVec3,
    p1: DVec3,
    p2: DVec3,
    rgb: [f32; 3],
    alpha: f32,
    verts: &mut Vec<SolidVertex>,
    indices: &mut Vec<u32>,
) {
    let base = verts.len() as u32;
    let col = [rgb[0], rgb[1], rgb[2], alpha];
    for p in [p0, p1, p2] {
        verts.push(SolidVertex {
            position: p.as_vec3().to_array(),
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: col,
            tex_index: 2,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 1]);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_quad_ds(
    p0: DVec3,
    p1: DVec3,
    p2: DVec3,
    p3: DVec3,
    rgb: [f32; 3],
    alpha: f32,
    verts: &mut Vec<SolidVertex>,
    indices: &mut Vec<u32>,
) {
    let base = verts.len() as u32;
    let col = [rgb[0], rgb[1], rgb[2], alpha];
    for p in [p0, p1, p2, p3] {
        verts.push(SolidVertex {
            position: p.as_vec3().to_array(),
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: col,
            tex_index: 2,
        });
    }
    indices.extend_from_slice(&[
        base,
        base + 1,
        base + 2,
        base,
        base + 2,
        base + 3,
        base,
        base + 2,
        base + 1,
        base,
        base + 3,
        base + 2,
    ]);
}
