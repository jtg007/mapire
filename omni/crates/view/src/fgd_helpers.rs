//! Pure `f64`/`glam`/`libm` 3D FGD helper geometry builders (zero stdlib trig).

use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::model_mesh::source_angle_matrix;
use crate::overlays::push_line;
use crate::vertex::LineVertex;

const DEG_TO_RAD: f64 = PI / 180.0;
const SPHERE_SEGMENTS: usize = 32;
const CONE_SEGMENTS: usize = 24;
const INNER_CONE_COLOR: [f32; 4] = [1.0, 0.90, 0.35, 0.95];
const OUTER_CONE_COLOR: [f32; 4] = [0.98, 0.62, 0.16, 0.85];
const CUBEMAP_LINK_COLOR: [f32; 4] = [0.18, 0.88, 0.98, 0.95];
const CUBEMAP_FACE_COLOR: [f32; 4] = [0.32, 0.94, 1.0, 0.90];
const ORIGIN_X_COLOR: [f32; 4] = [0.95, 0.35, 0.35, 0.95];
const ORIGIN_Y_COLOR: [f32; 4] = [0.35, 0.90, 0.45, 0.95];
const ORIGIN_Z_COLOR: [f32; 4] = [0.38, 0.65, 0.98, 0.95];
const ORIGIN_AXIS_COLOR: [f32; 4] = [1.0, 0.82, 0.28, 1.0];

/// Colored 3D wireframe edge emitted by FGD entity helpers (`sphere`, `light_spot`, `sides`, `axis`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FgdHelperEdge {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub color: [f32; 4],
}

/// Interactive handle metadata for FGD `sphere(...)` radius helpers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FgdSphereHandle {
    pub entity_id: String,
    pub property: String,
    pub origin: [f64; 3],
    pub radius: f64,
    pub handle_pos: [f64; 3],
    pub color: [f32; 4],
}

/// Appends 3 orthogonal 32-segment great circles (XY, XZ, YZ) centered at `origin`.
pub fn append_sphere_helper_edges(
    origin: DVec3,
    radius: f64,
    color: [f32; 4],
    out: &mut Vec<FgdHelperEdge>,
) {
    if !origin.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return;
    }
    append_circle_edges(
        origin,
        DVec3::X,
        DVec3::Y,
        radius,
        SPHERE_SEGMENTS,
        color,
        out,
    );
    append_circle_edges(
        origin,
        DVec3::X,
        DVec3::Z,
        radius,
        SPHERE_SEGMENTS,
        color,
        out,
    );
    append_circle_edges(
        origin,
        DVec3::Y,
        DVec3::Z,
        radius,
        SPHERE_SEGMENTS,
        color,
        out,
    );
}

/// Appends inner (bright-gold) and outer (warm-amber) `light_spot` cones along Source
/// `source_angle_matrix` forward. Explicit `pitch_override` uses Source negative-down convention.
pub fn append_light_spot_cone_edges(
    origin: DVec3,
    angles_deg: [f64; 3],
    pitch_override: Option<f64>,
    inner_cone_deg: f64,
    outer_cone_deg: f64,
    distance: f64,
    out: &mut Vec<FgdHelperEdge>,
) {
    if !origin.is_finite()
        || !angles_deg.iter().all(|v| v.is_finite())
        || !distance.is_finite()
        || distance <= 0.0
    {
        return;
    }
    let qangle_pitch = pitch_override
        .filter(|v| v.is_finite())
        .map(|p| -p)
        .unwrap_or(angles_deg[0]);
    let rot = source_angle_matrix(qangle_pitch, angles_deg[1], angles_deg[2]);
    let forward = rot * DVec3::X;
    let right = rot * DVec3::Y;
    let up = rot * DVec3::Z;

    let outer_clamped = if outer_cone_deg.is_finite() {
        outer_cone_deg.clamp(0.5, 89.0)
    } else {
        45.0
    };
    let inner_clamped = if inner_cone_deg.is_finite() {
        inner_cone_deg.clamp(0.5, outer_clamped)
    } else {
        outer_clamped.min(30.0)
    };

    append_cone_edges(
        origin,
        forward,
        right,
        up,
        inner_clamped,
        distance,
        INNER_CONE_COLOR,
        out,
    );
    append_cone_edges(
        origin,
        forward,
        right,
        up,
        outer_clamped,
        distance,
        OUTER_CONE_COLOR,
        out,
    );
}

/// Appends cyan link lines from `origin` to each face center and outlines each target face polygon.
pub fn append_cubemap_sidelist_edges(
    origin: DVec3,
    target_faces: &[(DVec3, Vec<DVec3>)],
    out: &mut Vec<FgdHelperEdge>,
) {
    if !origin.is_finite() {
        return;
    }
    let origin_arr = origin.to_array();
    for (face_center, verts) in target_faces {
        if face_center.is_finite() {
            out.push(FgdHelperEdge {
                a: origin_arr,
                b: face_center.to_array(),
                color: CUBEMAP_LINK_COLOR,
            });
        }
        if verts.len() >= 2 {
            for i in 0..verts.len() {
                let va = verts[i];
                let vb = verts[(i + 1) % verts.len()];
                if va.is_finite() && vb.is_finite() {
                    out.push(FgdHelperEdge {
                        a: va.to_array(),
                        b: vb.to_array(),
                        color: CUBEMAP_FACE_COLOR,
                    });
                }
            }
        }
    }
}

/// Appends a crisp RGB 3D origin crosshair (`±16 HU`) plus an optional gold axis vector line.
pub fn append_origin_axis_edges(
    origin: DVec3,
    axis_end: Option<DVec3>,
    out: &mut Vec<FgdHelperEdge>,
) {
    if !origin.is_finite() {
        return;
    }
    let r = 16.0;
    for (axis, color) in [
        (DVec3::X, ORIGIN_X_COLOR),
        (DVec3::Y, ORIGIN_Y_COLOR),
        (DVec3::Z, ORIGIN_Z_COLOR),
    ] {
        out.push(FgdHelperEdge {
            a: (origin - axis * r).to_array(),
            b: (origin + axis * r).to_array(),
            color,
        });
    }
    if let Some(end) = axis_end
        && end.is_finite()
    {
        out.push(FgdHelperEdge {
            a: origin.to_array(),
            b: end.to_array(),
            color: ORIGIN_AXIS_COLOR,
        });
    }
}

/// Emits finite `FgdHelperEdge` entries directly into the scene `line_vertices` buffer.
pub(crate) fn append_fgd_helper_edges(edges: &[FgdHelperEdge], lines: &mut Vec<LineVertex>) {
    lines.reserve(edges.len().saturating_mul(2));
    for edge in edges {
        let a = DVec3::from_array(edge.a);
        let b = DVec3::from_array(edge.b);
        if !a.is_finite() || !b.is_finite() || !edge.color.iter().all(|c| c.is_finite()) {
            continue;
        }
        push_line(
            lines,
            a.as_vec3().to_array(),
            b.as_vec3().to_array(),
            edge.color,
        );
    }
}

fn append_circle_edges(
    center: DVec3,
    axis_u: DVec3,
    axis_v: DVec3,
    radius: f64,
    segments: usize,
    color: [f32; 4],
    out: &mut Vec<FgdHelperEdge>,
) {
    let step = (2.0 * PI) / (segments as f64);
    let mut prev = center + axis_u * radius;
    for i in 1..=segments {
        let sc = DVec2::from_angle(step * (i as f64));
        let next = center + (axis_u * sc.x + axis_v * sc.y) * radius;
        out.push(FgdHelperEdge {
            a: prev.to_array(),
            b: next.to_array(),
            color,
        });
        prev = next;
    }
}

#[allow(clippy::too_many_arguments)]
fn append_cone_edges(
    origin: DVec3,
    forward: DVec3,
    right: DVec3,
    up: DVec3,
    half_angle_deg: f64,
    distance: f64,
    color: [f32; 4],
    out: &mut Vec<FgdHelperEdge>,
) {
    let cs = DVec2::from_angle(half_angle_deg * DEG_TO_RAD);
    let center = origin + forward * (distance * cs.x);
    let ring_radius = distance * cs.y;
    append_circle_edges(center, right, up, ring_radius, CONE_SEGMENTS, color, out);
    let origin_arr = origin.to_array();
    for k in 0..4 {
        let angle = (k as f64) * (PI * 0.5);
        let sc = DVec2::from_angle(angle);
        let rim = center + (right * sc.x + up * sc.y) * ring_radius;
        out.push(FgdHelperEdge {
            a: origin_arr,
            b: rim.to_array(),
            color,
        });
    }
}
