//! Cross-tile displacement seam-normal smoothing and smooth relief Face-Mode selection glow.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::Face;

use crate::displacement::{ParsedDispGrid, append_displacement_face};
use crate::overlays::push_line;
use crate::vertex::{LineVertex, SolidVertex};

/// Quantized `0.25 HU` world-space key used to weld coincident displacement seam vertices.
pub(crate) type SeamKey = (i64, i64, i64);

/// Relief glow vertex lift along the smoothed displacement normal (`HU`).
pub(crate) const RELIEF_GLOW_OFFSET_HU: f64 = 0.5;
/// Relief boundary outline lift along the smoothed displacement normal (`HU`).
pub(crate) const RELIEF_EDGE_OFFSET_HU: f64 = 0.6;

/// Deferred displacement patch collected during `SceneMeshBuilder` traversal so cross-tile seam
/// normals can be smoothed before emitting final GPU vertices and face-selection relief glows.
#[derive(Debug)]
pub struct PendingDispPatch<'a> {
    pub block_id: &'a str,
    pub face_index: usize,
    pub grid: ParsedDispGrid,
    pub mat_key: String,
    pub tex_dims: [u32; 2],
    pub tint: [f32; 4],
    pub outline_col: Option<[f32; 4]>,
    pub face_selected: bool,
    pub src_face_ref: &'a Face,
}

/// Quantizes a world-space position to `0.25 HU` integer grid coordinates for seam matching.
#[inline]
pub(crate) fn quantize_seam_key(pos: DVec3) -> SeamKey {
    (
        (pos.x * 4.0).round() as i64,
        (pos.y * 4.0).round() as i64,
        (pos.z * 4.0).round() as i64,
    )
}

/// Visits every border vertex `(r == 0 || r == side - 1 || c == 0 || c == side - 1)` of a
/// `side × side` displacement grid exactly once so corner normals are never double-counted.
pub(crate) fn for_each_border_vertex(side: usize, mut f: impl FnMut(usize)) {
    if side == 0 {
        return;
    }
    if side == 1 {
        f(0);
        return;
    }
    let last = side - 1;
    for c in 0..side {
        f(c);
        f(last * side + c);
    }
    for r in 1..last {
        f(r * side);
        f(r * side + last);
    }
}

/// Smooths lighting normals across coincident border vertices of all visible displacement patches
/// by summing unnormalized `raw_area_normals` per `0.25 HU` seam key and re-normalizing.
pub(crate) fn smooth_displacement_seam_normals(patches: &mut [PendingDispPatch<'_>]) {
    if patches.is_empty() {
        return;
    }
    patches.sort_by(|a, b| {
        a.block_id
            .cmp(b.block_id)
            .then(a.face_index.cmp(&b.face_index))
    });
    let mut accum: BTreeMap<SeamKey, DVec3> = BTreeMap::new();
    for patch in patches.iter() {
        for_each_border_vertex(patch.grid.side, |vi| {
            let p = patch.grid.positions[vi];
            let rn = patch.grid.raw_area_normals[vi];
            if p.is_finite() && rn.is_finite() {
                let entry = accum.entry(quantize_seam_key(p)).or_insert(DVec3::ZERO);
                *entry += rn;
            }
        });
    }
    for patch in patches.iter_mut() {
        for_each_border_vertex(patch.grid.side, |vi| {
            let p = patch.grid.positions[vi];
            if !p.is_finite() {
                return;
            }
            if let Some(&sum) = accum.get(&quantize_seam_key(p)) {
                let len = sum.length();
                if len > 1e-8 && sum.is_finite() {
                    patch.grid.normals[vi] = sum / len;
                }
            }
        });
    }
}

/// Emits all seam-smoothed pending displacement patches into the `SceneMesh` buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_pending_displacements(
    patches: &[PendingDispPatch<'_>],
    include_wireframe: bool,
    solid_vertices: &mut Vec<SolidVertex>,
    batches_by_mat: &mut BTreeMap<String, Vec<u32>>,
    line_vertices: &mut Vec<LineVertex>,
    wireframe_vertices: &mut Vec<LineVertex>,
    overlay_solid_vertices: &mut Vec<SolidVertex>,
    overlay_solid_indices: &mut Vec<u32>,
    bmin: &mut DVec3,
    bmax: &mut DVec3,
    has_bounds: &mut bool,
) {
    for patch in patches {
        append_displacement_face(
            &patch.grid,
            patch.src_face_ref,
            patch.mat_key.clone(),
            patch.tex_dims,
            patch.tint,
            patch.outline_col,
            include_wireframe,
            solid_vertices,
            batches_by_mat,
            line_vertices,
            wireframe_vertices,
            bmin,
            bmax,
            has_bounds,
        );
        if patch.face_selected {
            append_displacement_face_glow(
                &patch.grid,
                overlay_solid_vertices,
                overlay_solid_indices,
                line_vertices,
            );
        }
    }
}

/// Emits a sculpted 3D Face-Mode (`3`) selection glow strictly offset along the **smoothed**
/// vertex normals (`+ n * 0.5 HU`) plus crisp displaced boundary outline edges (`+ n * 0.6 HU`).
pub(crate) fn append_displacement_face_glow(
    grid: &ParsedDispGrid,
    overlay_verts: &mut Vec<SolidVertex>,
    overlay_indices: &mut Vec<u32>,
    lines: &mut Vec<LineVertex>,
) {
    let glow_col = [0.361, 0.612, 0.902, 0.28];
    let edge_col = [0.48, 0.76, 1.0, 0.96];
    let base = overlay_verts.len() as u32;
    for i in 0..grid.positions.len() {
        let n = unit_normal_or_up(grid.normals[i]);
        overlay_verts.push(SolidVertex {
            position: (grid.positions[i] + n * RELIEF_GLOW_OFFSET_HU)
                .as_vec3()
                .to_array(),
            normal: n.as_vec3().to_array(),
            uv: [0.0, 0.0],
            color: glow_col,
            tex_index: 2,
        });
    }
    for &idx in &grid.indices {
        overlay_indices.push(base + idx);
    }
    let s = grid.side;
    if s >= 2 {
        for i in 0..(s - 1) {
            for (a, b) in [
                (i, i + 1),
                ((s - 1) * s + i, (s - 1) * s + i + 1),
                (i * s, (i + 1) * s),
                (i * s + (s - 1), (i + 1) * s + (s - 1)),
            ] {
                let na = unit_normal_or_up(grid.normals[a]);
                let nb = unit_normal_or_up(grid.normals[b]);
                let pa = (grid.positions[a] + na * RELIEF_EDGE_OFFSET_HU)
                    .as_vec3()
                    .to_array();
                let pb = (grid.positions[b] + nb * RELIEF_EDGE_OFFSET_HU)
                    .as_vec3()
                    .to_array();
                push_line(lines, pa, pb, edge_col);
            }
        }
    }
}

#[inline]
fn unit_normal_or_up(raw: DVec3) -> DVec3 {
    let n = raw.normalize_or_zero();
    if n.is_finite() && n.length_squared() > 0.25 {
        n
    } else {
        DVec3::Z
    }
}
