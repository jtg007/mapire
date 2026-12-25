//! Paket 8.1 3D-Chalk (`M`) high-visibility annotation overlays (Pin, Box, Arrow).
//!
//! Pure algebraic math (zero CPU float trig) with finite guards. Translucent solid accents emit
//! into `SceneMesh::translucent_brush_batches` under `UNLIT_MATERIAL_KEY` (`mat_kind == 2u`).

use glam::DVec3;
use omni_map::Aabb;
use serde::{Deserialize, Serialize};

use crate::overlays::{append_wire_aabb, push_line};
use crate::textures::UNLIT_MATERIAL_KEY;
use crate::vertex::{LineVertex, SolidVertex};

const PIN_STEM_HU: f64 = 64.0;
const PIN_RING_HU: f64 = 16.0;
const PIN_BEACON_XY: f64 = 10.0;
const PIN_BEACON_Z: f64 = 14.0;
const PIN_FILL_ALPHA: f32 = 0.36;
const BOX_FILL_ALPHA: f32 = 0.14;
const ARROW_SHAFT_HALF: f64 = 2.5;
const ARROW_RING_HU: f64 = 10.0;
const ARROW_FILL_ALPHA: f32 = 0.42;

/// Exact algebraic unit 12-gon (`cos`, `sin` at 30° steps; `S3 = sqrt(3)/2`).
const S3: f64 = 0.866_025_403_784_438_6;
#[rustfmt::skip]
const UNIT_12: [(f64, f64); 12] = [
    (1.0, 0.0), (S3, 0.5), (0.5, S3), (0.0, 1.0), (-0.5, S3), (-S3, 0.5),
    (-1.0, 0.0), (-S3, -0.5), (-0.5, -S3), (0.0, -1.0), (0.5, -S3), (S3, -0.5),
];

/// Geometric primitive kind for a persistent or live 3D-Chalk marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChalkOverlayKind {
    Pin,
    Box,
    Arrow,
}

/// One 3D-Chalk (`M`) spatial annotation placed by a human designer or AI agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChalkOverlay {
    pub id: String,
    pub kind: ChalkOverlayKind,
    pub pos: [f64; 3],
    pub end_pos: Option<[f64; 3]>,
    pub label: String,
    pub color: [f32; 4],
    pub is_agent: bool,
}

#[inline]
fn f3(p: DVec3) -> [f32; 3] {
    p.as_vec3().to_array()
}

/// Emits crisp 3D wireframes and translucent unlit accents for all active chalk overlays.
pub(crate) fn append_chalk_overlays(
    markers: &[ChalkOverlay],
    lines: &mut Vec<LineVertex>,
    sv: &mut Vec<SolidVertex>,
    tf: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    for m in markers {
        let pos = DVec3::from_array(m.pos);
        if !m.color.iter().all(|v| v.is_finite()) || !pos.is_finite() {
            continue;
        }
        let col = [
            m.color[0].clamp(0.0, 1.0),
            m.color[1].clamp(0.0, 1.0),
            m.color[2].clamp(0.0, 1.0),
            m.color[3].clamp(0.45, 1.0),
        ];
        match m.kind {
            ChalkOverlayKind::Pin => emit_pin(pos, col, m.is_agent, lines, sv, tf),
            ChalkOverlayKind::Box => {
                if let Some(end) = m.end_pos.map(DVec3::from_array).filter(|p| p.is_finite()) {
                    emit_box(pos, end, col, lines, sv, tf);
                }
            }
            ChalkOverlayKind::Arrow => {
                if let Some(end) = m.end_pos.map(DVec3::from_array).filter(|p| p.is_finite()) {
                    emit_arrow(pos, end, col, lines, sv, tf);
                }
            }
        }
    }
}

fn emit_pin(
    pos: DVec3,
    col: [f32; 4],
    is_agent: bool,
    lines: &mut Vec<LineVertex>,
    sv: &mut Vec<SolidVertex>,
    tf: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    let ground = DVec3::new(pos.x, pos.y, pos.z + 1.0);
    let top = DVec3::new(pos.x, pos.y, pos.z + PIN_STEM_HU);
    emit_ring_12(ground, DVec3::X, DVec3::Y, PIN_RING_HU, col, lines);
    if is_agent {
        let mid = DVec3::new(pos.x, pos.y, pos.z + PIN_STEM_HU * 0.5);
        emit_ring_12(mid, DVec3::X, DVec3::Y, PIN_RING_HU * 0.55, col, lines);
    }
    let ch = PIN_RING_HU * 0.45;
    let mut seg = |a: DVec3, b: DVec3| push_line(lines, f3(a), f3(b), col);
    seg(ground, top);
    seg(ground - DVec3::X * ch, ground + DVec3::X * ch);
    seg(ground - DVec3::Y * ch, ground + DVec3::Y * ch);

    let (apex, nadir) = (top + DVec3::Z * PIN_BEACON_Z, top - DVec3::Z * PIN_BEACON_Z);
    let ring = [DVec3::X, DVec3::Y, -DVec3::X, -DVec3::Y].map(|d| top + d * PIN_BEACON_XY);
    let fill = [col[0], col[1], col[2], PIN_FILL_ALPHA];
    let mut idx = Vec::with_capacity(24);
    for i in 0..4 {
        let (p0, p1) = (ring[i], ring[(i + 1) % 4]);
        seg(p0, p1);
        seg(apex, p0);
        seg(nadir, p0);
        push_unlit_tri(sv, &mut idx, apex, p0, p1, fill, false);
        push_unlit_tri(sv, &mut idx, nadir, p1, p0, fill, false);
    }
    tf.push((UNLIT_MATERIAL_KEY.to_owned(), f3(top), idx));
}

fn emit_box(
    a: DVec3,
    b: DVec3,
    col: [f32; 4],
    lines: &mut Vec<LineVertex>,
    sv: &mut Vec<SolidVertex>,
    tf: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    let (mn, mx) = (a.min(b), a.max(b));
    if (mx - mn).max_element() < 1e-4 {
        return;
    }
    if let Ok(aabb) = Aabb::new(mn, mx) {
        append_wire_aabb(aabb, col, lines);
    }
    let fill = [col[0], col[1], col[2], BOX_FILL_ALPHA];
    let mut idx = Vec::with_capacity(72);
    append_unlit_box_faces(&aabb_corners(mn, mx), fill, true, sv, &mut idx);
    tf.push((UNLIT_MATERIAL_KEY.to_owned(), f3((mn + mx) * 0.5), idx));
}

fn emit_arrow(
    start: DVec3,
    end: DVec3,
    col: [f32; 4],
    lines: &mut Vec<LineVertex>,
    sv: &mut Vec<SolidVertex>,
    tf: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    let delta = end - start;
    let len = delta.length();
    if !len.is_finite() || len < 1e-4 {
        return;
    }
    let unit = delta / len;
    let ref_axis = if unit.z.abs() < 0.9 {
        DVec3::Z
    } else {
        DVec3::X
    };
    let u = unit.cross(ref_axis).normalize_or_zero();
    let v = unit.cross(u).normalize_or_zero();
    emit_ring_12(start, u, v, ARROW_RING_HU, col, lines);

    let cone_len = (len * 0.22).clamp(18.0, 64.0).min(len * 0.6);
    let base_c = end - unit * cone_len;
    let mut seg = |a: DVec3, b: DVec3| push_line(lines, f3(a), f3(b), col);
    seg(start, end);
    for d in [u, -u, v, -v] {
        let off = d * ARROW_SHAFT_HALF;
        seg(start + off, base_c + off);
    }

    let wings = [u, v, -u, -v].map(|d| base_c + d * (cone_len * 0.34));
    let fill = [col[0], col[1], col[2], ARROW_FILL_ALPHA];
    let mut idx = Vec::with_capacity(24);
    for i in 0..4 {
        let (p0, p1) = (wings[i], wings[(i + 1) % 4]);
        seg(end, p0);
        seg(p0, p1);
        push_unlit_tri(sv, &mut idx, end, p0, p1, fill, true);
    }
    tf.push((UNLIT_MATERIAL_KEY.to_owned(), f3(base_c), idx));
}

pub(crate) fn emit_ring_12(
    center: DVec3,
    u: DVec3,
    v: DVec3,
    r: f64,
    col: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    for i in 0..12 {
        let ((c0, s0), (c1, s1)) = (UNIT_12[i], UNIT_12[(i + 1) % 12]);
        let a = center + u * (c0 * r) + v * (s0 * r);
        let b = center + u * (c1 * r) + v * (s1 * r);
        push_line(lines, f3(a), f3(b), col);
    }
}

pub(crate) fn aabb_corners(mn: DVec3, mx: DVec3) -> [DVec3; 8] {
    [
        DVec3::new(mn.x, mn.y, mn.z),
        DVec3::new(mx.x, mn.y, mn.z),
        DVec3::new(mx.x, mx.y, mn.z),
        DVec3::new(mn.x, mx.y, mn.z),
        DVec3::new(mn.x, mn.y, mx.z),
        DVec3::new(mx.x, mn.y, mx.z),
        DVec3::new(mx.x, mx.y, mx.z),
        DVec3::new(mn.x, mx.y, mx.z),
    ]
}

/// Appends the 6 CCW outward-wound faces of an 8-corner hexahedron into unlit translucent buffers.
pub(crate) fn append_unlit_box_faces(
    c: &[DVec3; 8],
    col: [f32; 4],
    two_sided: bool,
    sv: &mut Vec<SolidVertex>,
    idx: &mut Vec<u32>,
) {
    const FACES: [[usize; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [3, 0, 4, 7],
    ];
    for [a, b, e, d] in FACES {
        push_unlit_tri(sv, idx, c[a], c[b], c[e], col, two_sided);
        push_unlit_tri(sv, idx, c[a], c[e], c[d], col, two_sided);
    }
}

pub(crate) fn push_unlit_tri(
    sv: &mut Vec<SolidVertex>,
    idx: &mut Vec<u32>,
    p0: DVec3,
    p1: DVec3,
    p2: DVec3,
    color: [f32; 4],
    two_sided: bool,
) {
    let normal = f3((p1 - p0).cross(p2 - p0).normalize_or_zero());
    let base = sv.len() as u32;
    for p in [p0, p1, p2] {
        sv.push(SolidVertex {
            position: f3(p),
            normal,
            uv: [0.0, 0.0],
            color,
            tex_index: 2,
        });
    }
    idx.extend_from_slice(&[base, base + 1, base + 2]);
    if two_sided {
        idx.extend_from_slice(&[base, base + 2, base + 1]);
    }
}
