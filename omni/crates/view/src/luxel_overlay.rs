//! Pure `f64` 3D luxel-grid overlay generator for Source lightmap inspection (`Paket 4.1c`).
//!
//! Emits in-plane clipped grid segments offset `+0.5 HU` along each face's outward normal while
//! preserving exact `(luxels_u, luxels_v)` and [`LuxelHeatLevel`] from `omni-map`.

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use omni_map::{Block, Face, MAX_SOURCE_LUXELS_PER_FACE, Map, UvAxis, face_luxel_dimensions};

const NORMAL_OFFSET_HU: f64 = 0.5;
const AXIS_EPS_SQ: f64 = 1e-12;
const EDGE_PARAM_EPS: f64 = 1e-9;
const MIN_SEGMENT_LEN_HU: f64 = 1e-4;
const MIN_CAP: usize = 8;
const MAX_FACE_CAP: usize = 256;
const TOOL_SKIP: &[&str] = &[
    "toolsnodraw",
    "toolsskybox",
    "toolsclip",
    "toolsplayerclip",
    "toolstrigger",
];

/// Lightmap luxel density / budget band for Source Engine face inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LuxelHeatLevel {
    Fine8,
    Standard16,
    Coarse32,
    Ultra64,
    OverLimit126,
}

/// Classifies a face's lightmap scale and `(luxels_u, luxels_v)` into a [`LuxelHeatLevel`].
pub fn classify_luxel_heat(lightmap_scale: u32, luxels_u: f64, luxels_v: f64) -> LuxelHeatLevel {
    if !luxels_u.is_finite()
        || !luxels_v.is_finite()
        || luxels_u.max(luxels_v) > MAX_SOURCE_LUXELS_PER_FACE
    {
        return LuxelHeatLevel::OverLimit126;
    }
    match lightmap_scale {
        0..=8 => LuxelHeatLevel::Fine8,
        9..=16 => LuxelHeatLevel::Standard16,
        17..=32 => LuxelHeatLevel::Coarse32,
        _ => LuxelHeatLevel::Ultra64,
    }
}

/// World-space 3D luxel-grid overlay segments and lightmap metadata for one reconstructed face.
#[derive(Debug, Clone, PartialEq)]
pub struct LuxelFaceOverlay {
    pub block_id: String,
    pub face_index: usize,
    pub lines: Vec<(DVec3, DVec3)>,
    pub luxels_u: f64,
    pub luxels_v: f64,
    pub lightmap_scale: u32,
    pub heat: LuxelHeatLevel,
    pub center: DVec3,
}

/// Computes clipped 3D luxel-grid overlays for a [`Block`] (optionally only `only_face`).
///
/// Line endpoints lie inside the convex polygon offset `+0.5 HU` along the outward normal. When
/// the grid would exceed `max_lines_per_face.max(8)`, the visual step scales by an integer
/// multiplier `k` while preserving exact `luxels_u`, `luxels_v`, and `heat`.
pub fn compute_block_luxel_overlays(
    block: &Block,
    only_face: Option<usize>,
    max_lines_per_face: usize,
) -> Vec<LuxelFaceOverlay> {
    compute_block_overlays(block, only_face, max_lines_per_face, false)
}

/// Computes clipped 3D luxel-grid overlays across visible `map` blocks up to `max_total_lines`.
///
/// Non-empty `selected_ids` targets matching visible worldspawn blocks and brush-entity blocks
/// (entity ID or child block ID). Empty `selected_ids` targets visible non-tool worldspawn faces
/// (skipping `toolsnodraw`, `toolsskybox`, `toolsclip`, `toolsplayerclip`, and `toolstrigger`).
pub fn compute_scene_luxel_overlays(
    map: &Map,
    selected_ids: &BTreeSet<String>,
    hidden_ids: &BTreeSet<String>,
    max_total_lines: usize,
) -> Vec<LuxelFaceOverlay> {
    if max_total_lines == 0 {
        return Vec::new();
    }
    let (mut out, mut remaining) = (Vec::new(), max_total_lines);
    if !selected_ids.is_empty() {
        for block in map
            .blocks
            .iter()
            .filter(|b| !hidden_ids.contains(&b.id) && selected_ids.contains(&b.id))
        {
            append_block_with_budget(block, false, &mut remaining, &mut out);
        }
        for ent in map
            .entities
            .iter()
            .filter(|e| !e.blocks.is_empty() && !hidden_ids.contains(&e.id))
        {
            let ent_sel = selected_ids.contains(&ent.id);
            for block in ent.blocks.iter().filter(|b| {
                !hidden_ids.contains(&b.id) && (ent_sel || selected_ids.contains(&b.id))
            }) {
                append_block_with_budget(block, false, &mut remaining, &mut out);
            }
        }
    } else {
        for block in map.blocks.iter().filter(|b| !hidden_ids.contains(&b.id)) {
            append_block_with_budget(block, true, &mut remaining, &mut out);
        }
    }
    out
}

fn append_block_with_budget(
    block: &Block,
    skip_tools: bool,
    remaining: &mut usize,
    out: &mut Vec<LuxelFaceOverlay>,
) {
    if *remaining == 0 {
        return;
    }
    let cap = (*remaining).min(MAX_FACE_CAP);
    for mut ov in compute_block_overlays(block, None, cap, skip_tools) {
        if *remaining == 0 {
            break;
        }
        ov.lines.truncate(*remaining);
        *remaining -= ov.lines.len();
        out.push(ov);
    }
}

fn compute_block_overlays(
    block: &Block,
    only_face: Option<usize>,
    max_lines_per_face: usize,
    skip_tools: bool,
) -> Vec<LuxelFaceOverlay> {
    let Ok(reconstructed) = block.reconstruct() else {
        return Vec::new();
    };
    let cap = max_lines_per_face.max(MIN_CAP);
    let mut out = Vec::new();

    for rface in &reconstructed.faces {
        if only_face.is_some_and(|idx| rface.face_index != idx) || rface.vertices.len() < 3 {
            continue;
        }
        let Some(face) = block.faces.get(rface.face_index) else {
            continue;
        };
        if skip_tools && is_skipped_tool_material(&face.material) {
            continue;
        }
        let (luxels_u, luxels_v) = face_luxel_dimensions(face, &rface.vertices);
        let heat = classify_luxel_heat(face.lightmap_scale, luxels_u, luxels_v);
        let center = rface.centroid();
        let (normal, origin) = resolve_face_plane(face, rface.normal_out, center);
        let (u_hat, v_hat) = face_orthonormal_basis(face, normal);
        let lines = build_clipped_grid_lines(
            &rface.vertices,
            origin,
            normal,
            u_hat,
            v_hat,
            face.lightmap_scale,
            cap,
        );
        out.push(LuxelFaceOverlay {
            block_id: block.id.clone(),
            face_index: rface.face_index,
            lines,
            luxels_u,
            luxels_v,
            lightmap_scale: face.lightmap_scale,
            heat,
            center,
        });
    }
    out
}

fn resolve_face_plane(face: &Face, fallback_normal: DVec3, center: DVec3) -> (DVec3, DVec3) {
    let raw_len = face.plane.normal.length();
    if face.plane.normal.is_finite() && raw_len > 1e-7 && face.plane.distance.is_finite() {
        let n = face.plane.normal / raw_len;
        return (n, center - n * (n.dot(center) - face.plane.distance));
    }
    (fallback_normal.normalize_or_zero(), center)
}

fn face_orthonormal_basis(face: &Face, normal: DVec3) -> (DVec3, DVec3) {
    let (fb_u, fb_v) = UvAxis::world_aligned(normal);
    let ref_a = if normal.z.abs() < 0.9 {
        DVec3::Z
    } else {
        DVec3::X
    };
    let proj = |a: DVec3| a - normal * a.dot(normal);
    let u = first_unit([proj(face.u_axis.axis), proj(fb_u.axis), ref_a.cross(normal)]);
    let orth = |a: DVec3| {
        let p = proj(a);
        p - u * p.dot(u)
    };
    (
        u,
        first_unit([orth(face.v_axis.axis), orth(fb_v.axis), normal.cross(u)]),
    )
}

fn first_unit(candidates: [DVec3; 3]) -> DVec3 {
    candidates
        .into_iter()
        .find(|v| v.is_finite() && v.length_squared() > AXIS_EPS_SQ)
        .map(DVec3::normalize)
        .unwrap_or(DVec3::X)
}

fn build_clipped_grid_lines(
    verts: &[DVec3],
    origin: DVec3,
    normal: DVec3,
    u_hat: DVec3,
    v_hat: DVec3,
    lightmap_scale: u32,
    cap: usize,
) -> Vec<(DVec3, DVec3)> {
    let mut poly = Vec::with_capacity(verts.len());
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in verts {
        let d = p - origin;
        let uv = DVec2::new(d.dot(u_hat), d.dot(v_hat));
        if !uv.is_finite() {
            return Vec::new();
        }
        u_min = u_min.min(uv.x);
        u_max = u_max.max(uv.x);
        v_min = v_min.min(uv.y);
        v_max = v_max.max(uv.y);
        poly.push(uv);
    }

    let (u_span, v_span) = ((u_max - u_min).max(0.0), (v_max - v_min).max(0.0));
    let step = select_grid_step(u_span, v_span, f64::from(lightmap_scale.max(1)), cap);
    let u_cnt = interior_line_count(u_span, step);
    let v_cnt = interior_line_count(v_span, step);
    let base = origin + normal * NORMAL_OFFSET_HU;
    let mut lines = Vec::with_capacity(u_cnt + v_cnt);

    for (is_u, lo, hi, cnt) in [(true, u_min, u_max, u_cnt), (false, v_min, v_max, v_cnt)] {
        let (c_axis, t_axis) = if is_u { (u_hat, v_hat) } else { (v_hat, u_hat) };
        for idx in 1..=cnt {
            let val = lo + (idx as f64) * step;
            if val >= hi - EDGE_PARAM_EPS {
                break;
            }
            if let Some((t_min, t_max)) = clip_axis_line(&poly, is_u, val) {
                lines.push((
                    base + c_axis * val + t_axis * t_min,
                    base + c_axis * val + t_axis * t_max,
                ));
            }
        }
    }
    lines
}

fn select_grid_step(u_span: f64, v_span: f64, base_step: f64, cap: usize) -> f64 {
    let est = (u_span / base_step) + (v_span / base_step);
    let mut k = if est.is_finite() && est > cap as f64 {
        (est / cap as f64).ceil().max(1.0) as u64
    } else {
        1u64
    };
    while k < (1 << 30) {
        let step = base_step * (k as f64);
        if interior_line_count(u_span, step).saturating_add(interior_line_count(v_span, step))
            <= cap
        {
            return step;
        }
        k = k.saturating_add(1);
    }
    base_step * (k as f64)
}

fn interior_line_count(span: f64, step: f64) -> usize {
    if !span.is_finite() || !step.is_finite() || step <= 0.0 || span <= step * (1.0 + 1e-6) {
        return 0;
    }
    ((span / step) - 1e-6).floor().max(0.0) as usize
}

fn clip_axis_line(poly: &[DVec2], is_const_u: bool, val: f64) -> Option<(f64, f64)> {
    let (mut t_min, mut t_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let ((ac, at), (bc, bt)) = if is_const_u {
            ((a.x, a.y), (b.x, b.y))
        } else {
            ((a.y, a.x), (b.y, b.x))
        };
        let dc = bc - ac;
        if dc.abs() <= EDGE_PARAM_EPS {
            if (ac - val).abs() <= EDGE_PARAM_EPS {
                t_min = t_min.min(at.min(bt));
                t_max = t_max.max(at.max(bt));
            }
        } else {
            let frac = (val - ac) / dc;
            if (-EDGE_PARAM_EPS..=1.0 + EDGE_PARAM_EPS).contains(&frac) {
                let hit = at + (bt - at) * frac.clamp(0.0, 1.0);
                t_min = t_min.min(hit);
                t_max = t_max.max(hit);
            }
        }
    }
    (t_min.is_finite() && t_max.is_finite() && (t_max - t_min) > MIN_SEGMENT_LEN_HU)
        .then_some((t_min, t_max))
}

fn is_skipped_tool_material(material: &str) -> bool {
    let norm = material.trim().replace('\\', "/").to_ascii_lowercase();
    TOOL_SKIP.iter().any(|tok| norm.contains(tok))
}
