//! Typed `f64` Source Engine displacement (`Arc<DisplacementGrid>`) triangulation & packing.
//!
//! Matches Valve `vbsp.exe` / Hammer alternating-diagonal checkerboard triangulation, base-quad
//! Hammer UV projection, and smooth area-weighted vertex normals so displacements render identically
//! to in-game Source Engine. Cross-tile seam smoothing lives in `displacement_seams.rs`.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Aabb, Block, DisplacementGrid, Face, UvAxis};

use crate::mesh::compute_hammer_uv;
use crate::overlays::push_line;
use crate::vertex::{LineVertex, SolidVertex};

/// Triangulated 3D Source Engine displacement patch in world Hammer Units (`f64`).
#[derive(Debug, Clone)]
pub struct ParsedDispGrid {
    pub power: u32,
    pub side: usize,
    pub positions: Vec<DVec3>,
    pub base_positions: Vec<DVec3>,
    /// Smooth vertex normals (updated in-place across tile seams by `smooth_displacement_seam_normals`).
    pub normals: Vec<DVec3>,
    /// Unnormalized area-weighted vertex normals accumulated across this tile's triangles only.
    pub raw_area_normals: Vec<DVec3>,
    pub alphas: Vec<f32>,
    pub indices: Vec<u32>,
}

/// Returns `true` if `block` contains at least one typed displacement face.
/// Source VBSP discards all non-displacement faces (`TOOLS/TOOLSNODRAW` sides) on such blocks.
#[inline]
pub fn block_has_displacement(block: &Block) -> bool {
    block.faces.iter().any(|f| f.displacement.is_some())
}

/// Resolves the effective displacement grid for `(block_id, face_index)`, preferring transient
/// `disp_overrides` during live sculpt drags without allocating when `overrides` is empty.
#[inline]
pub(crate) fn effective_displacement<'a>(
    block_id: &str,
    face_index: usize,
    src_face: &'a Face,
    overrides: &'a BTreeMap<(String, usize), Arc<DisplacementGrid>>,
) -> Option<&'a Arc<DisplacementGrid>> {
    if !overrides.is_empty()
        && let Some(ov) = overrides.get(&(block_id.to_owned(), face_index))
    {
        return Some(ov);
    }
    src_face.displacement.as_ref()
}

/// Computes the exact 3D world-space bounds of a displacement block (spanning all sculpted
/// displacement vertices rather than only the flat underlying base brush).
pub fn displacement_world_bounds(block: &Block) -> Option<Aabb> {
    if !block_has_displacement(block) {
        return None;
    }
    let rec = block.reconstruct().ok()?;
    let mut mn = DVec3::splat(f64::INFINITY);
    let mut mx = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for rface in &rec.faces {
        if let Some(disp) = block
            .faces
            .get(rface.face_index)
            .and_then(|f| f.displacement.as_deref())
            && let Some((positions, _)) =
                disp.eval_world_positions(&rface.vertices, rface.normal_out)
        {
            for p in positions {
                if p.is_finite() {
                    mn = mn.min(p);
                    mx = mx.max(p);
                    any = true;
                }
            }
        }
    }
    if any && mn.is_finite() && mx.is_finite() {
        Some(Aabb { min: mn, max: mx })
    } else {
        None
    }
}

/// Builds the exact Source Engine 3D displacement mesh from a typed [`DisplacementGrid`] over a
/// CCW-wound brush face (`quad_verts_ccw` from `Block::reconstruct()`).
pub fn triangulate_displacement_grid(
    disp: &DisplacementGrid,
    quad_verts_ccw: &[DVec3],
    normal_out: DVec3,
) -> Option<ParsedDispGrid> {
    let (positions, base_positions) = disp.eval_world_positions(quad_verts_ccw, normal_out)?;
    let side = disp.side();
    let total = side * side;
    if positions.len() != total || base_positions.len() != total || side < 2 {
        return None;
    }

    let face_n = {
        let n = normal_out.normalize_or_zero();
        if n.length_squared() > 0.25 {
            n
        } else {
            DVec3::Z
        }
    };

    let mut alphas = Vec::with_capacity(total);
    for i in 0..total {
        let raw_a = disp.alphas.get(i).copied().unwrap_or(0.0);
        let a = if raw_a.is_finite() {
            (raw_a / 255.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        alphas.push(a);
    }

    // Source Engine alternating checkerboard diagonal triangulation (CCW outward around `+normal_out`).
    let cells = (side - 1) * (side - 1);
    let mut indices = Vec::with_capacity(cells * 6);
    for r in 0..(side - 1) {
        for c in 0..(side - 1) {
            let i00 = (r * side + c) as u32;
            let i10 = (r * side + c + 1) as u32;
            let i01 = ((r + 1) * side + c) as u32;
            let i11 = ((r + 1) * side + c + 1) as u32;
            if ((r + c) & 1) == 0 {
                indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            } else {
                indices.extend_from_slice(&[i00, i10, i01, i10, i11, i01]);
            }
        }
    }

    // Preserve unnormalized area-weighted vertex normals for cross-tile seam smoothing.
    let mut raw_area_normals = vec![DVec3::ZERO; total];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let tn = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        if tn.is_finite() {
            raw_area_normals[a] += tn;
            raw_area_normals[b] += tn;
            raw_area_normals[c] += tn;
        }
    }

    let normals = raw_area_normals
        .iter()
        .map(|n| {
            let len = n.length();
            if len > 1e-8 { *n / len } else { face_n }
        })
        .collect();

    Some(ParsedDispGrid {
        power: u32::from(disp.power),
        side,
        positions,
        base_positions,
        normals,
        raw_area_normals,
        alphas,
        indices,
    })
}

/// Computes a Hammer UV directly from `(u_axis, v_axis)` without holding a `&Face` reference.
#[inline]
pub(crate) fn compute_uv_axes(
    u_axis: UvAxis,
    v_axis: UvAxis,
    pos: DVec3,
    tex_w: u32,
    tex_h: u32,
) -> [f32; 2] {
    let w = (tex_w.max(1)) as f64;
    let h = (tex_h.max(1)) as f64;
    let u_scale = if u_axis.scale.is_finite() && u_axis.scale.abs() > 1e-6 {
        u_axis.scale
    } else {
        0.25
    };
    let v_scale = if v_axis.scale.is_finite() && v_axis.scale.abs() > 1e-6 {
        v_axis.scale
    } else {
        0.25
    };
    let u = pos.dot(u_axis.axis) / u_scale / w + u_axis.offset / w;
    let v = pos.dot(v_axis.axis) / v_scale / h + v_axis.offset / h;
    [u as f32, v as f32]
}

/// Builds one `SolidVertex` for displacement vertex `i` with base-quad UV & exact blend alpha.
#[inline]
pub(crate) fn make_disp_vertex(
    pos: DVec3,
    normal: DVec3,
    uv: [f32; 2],
    alpha: f32,
    tint: [f32; 4],
) -> SolidVertex {
    let blend_a = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    };
    SolidVertex {
        position: pos.as_vec3().to_array(),
        normal: normal.as_vec3().to_array(),
        uv,
        color: [tint[0], tint[1], tint[2], blend_a],
        tex_index: 0,
    }
}

/// Emits a triangulated displacement face into the solid mesh batches, bounds, and optional wireframes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_displacement_face(
    grid: &ParsedDispGrid,
    src_face: &Face,
    mat_key: String,
    tex_dims: [u32; 2],
    tint: [f32; 4],
    outline_col: Option<[f32; 4]>,
    include_wireframe: bool,
    solid_vertices: &mut Vec<SolidVertex>,
    batches_by_mat: &mut BTreeMap<String, Vec<u32>>,
    line_vertices: &mut Vec<LineVertex>,
    wireframe_vertices: &mut Vec<LineVertex>,
    bmin: &mut DVec3,
    bmax: &mut DVec3,
    has_bounds: &mut bool,
) {
    let base_vertex = solid_vertices.len() as u32;
    let [tex_w, tex_h] = tex_dims;
    for i in 0..grid.positions.len() {
        let pos = grid.positions[i];
        *bmin = bmin.min(pos);
        *bmax = bmax.max(pos);
        *has_bounds = true;
        // Source VBSP projects displacement UVs from the undisplaced base quad so slopes stay crisp.
        let uv = compute_hammer_uv(src_face, grid.base_positions[i], tex_w, tex_h);
        solid_vertices.push(make_disp_vertex(
            pos,
            grid.normals[i],
            uv,
            grid.alphas[i],
            tint,
        ));
    }

    let batch = batches_by_mat.entry(mat_key).or_default();
    for &idx in &grid.indices {
        batch.push(base_vertex + idx);
    }

    if let Some(col) = outline_col {
        append_disp_grid_edges(grid, col, line_vertices);
    }
    if include_wireframe {
        let col = outline_col.unwrap_or([0.76, 0.80, 0.86, 0.90]);
        append_disp_grid_edges(grid, col, wireframe_vertices);
    }
}

/// Emits horizontal and vertical grid edges for a triangulated displacement patch.
pub(crate) fn append_disp_grid_edges(
    grid: &ParsedDispGrid,
    color: [f32; 4],
    out: &mut Vec<LineVertex>,
) {
    let s = grid.side;
    for r in 0..s {
        for c in 0..s {
            let p = grid.positions[r * s + c].as_vec3().to_array();
            if c + 1 < s {
                let pr = grid.positions[r * s + c + 1].as_vec3().to_array();
                push_line(out, p, pr, color);
            }
            if r + 1 < s {
                let pd = grid.positions[(r + 1) * s + c].as_vec3().to_array();
                push_line(out, p, pd, color);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangulates_typed_power3_displacement_with_exact_heights_and_raw_normals() {
        let mut disp = DisplacementGrid::flat(3, [0.0, 0.0, 0.0]).expect("flat power3");
        disp.elevation = 12.0;
        disp.distances[4 * 9 + 4] = 128.0;

        // CCW +Z quad starting at SW (0, 0, 0):
        let quad = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(512.0, 0.0, 0.0),
            DVec3::new(512.0, 512.0, 0.0),
            DVec3::new(0.0, 512.0, 0.0),
        ];
        let grid = triangulate_displacement_grid(&disp, &quad, DVec3::Z).expect("disp grid");
        assert_eq!(grid.power, 3);
        assert_eq!(grid.side, 9);
        assert_eq!(grid.positions.len(), 81);
        assert_eq!(grid.raw_area_normals.len(), 81);
        assert_eq!(grid.indices.len(), 8 * 8 * 2 * 3);
        let peak = grid.positions[4 * 9 + 4];
        assert!((peak.x - 256.0).abs() < 1e-6);
        assert!((peak.y - 256.0).abs() < 1e-6);
        assert!(
            (peak.z - 140.0).abs() < 1e-6,
            "elevation 12 + dist 128 = 140"
        );
        for (&n, &rn) in grid.normals.iter().zip(grid.raw_area_normals.iter()) {
            assert!(n.z > 0.0, "all displacement normals must face upward");
            assert!(rn.z > 0.0, "raw area normals must preserve upward winding");
        }
    }
}
