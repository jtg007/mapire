//! Deterministic non-uniform mesh scaling + Inverse-Transpose normal recomputation.
//!
//! Core mathematical building block for `docs/glb_import_and_true_scaling_spec.md` (Schutz 1 & 3):
//! - Scales vertices by `(sx, sy, sz)` in `f64` (with optional glTF 2.0 Y-Up meters -> Source Z-Up HU
//!   right-handed basis conversion `(x, -z, y) * hu_per_m` applied before Source-axis scaling).
//! - Recomputes vertex normals via the Inverse-Transpose `(1/sx, 1/sy, 1/sz)` in `f64` and
//!   renormalizes cleanly to unit length (`1.0 ± 1e-6`).
//! - Handles negative-determinant reflections (`sx * sy * sz < 0`) by flipping triangle winding
//!   `(i0, i1, i2) -> (i0, i2, i1)` so face orientation stays aligned with outward normals.
//! - Repairs zero / near-zero / non-finite normals deterministically via area-weighted incident
//!   triangle normals (when indices are provided) or canonical `(0, 0, 1)` fallback.

const DEGEN_NORM_EPS: f64 = 1e-12;

pub struct ScaleMeshOutput {
    pub vertices: Vec<f32>,
    pub normals: Option<Vec<f32>>,
    pub indices: Option<Vec<i32>>,
    pub winding_flipped: bool,
    pub degenerate_normals_repaired: usize,
}

#[inline]
fn apply_basis_and_scale_pos(
    x: f64,
    y: f64,
    z: f64,
    scale_xyz: [f64; 3],
    gltf_to_source_hu: f64,
) -> [f64; 3] {
    if gltf_to_source_hu > 0.0 {
        // Right-handed +90 deg X rotation: glTF (X right, Y up, Z forward) -> Source (X, -Z, Y).
        [
            x * gltf_to_source_hu * scale_xyz[0],
            -z * gltf_to_source_hu * scale_xyz[1],
            y * gltf_to_source_hu * scale_xyz[2],
        ]
    } else {
        [x * scale_xyz[0], y * scale_xyz[1], z * scale_xyz[2]]
    }
}

#[inline]
fn apply_basis_and_inv_transpose_norm(
    nx: f64,
    ny: f64,
    nz: f64,
    inv_scale: [f64; 3],
    gltf_to_source_hu: f64,
) -> [f64; 3] {
    if gltf_to_source_hu > 0.0 {
        [
            nx * inv_scale[0],
            -nz * inv_scale[1],
            ny * inv_scale[2],
        ]
    } else {
        [nx * inv_scale[0], ny * inv_scale[1], nz * inv_scale[2]]
    }
}

/// Deterministically transform mesh vertices, normals, and optional triangle indices.
pub fn transform_mesh_scale_normals_core(
    vertices: &[f32],
    normals: Option<&[f32]>,
    indices: Option<&[i32]>,
    scale_xyz: [f64; 3],
    gltf_to_source_hu: f64,
) -> ScaleMeshOutput {
    let n_verts = vertices.len() / 3;
    let det = scale_xyz[0] * scale_xyz[1] * scale_xyz[2];
    let winding_flipped = det < 0.0;

    // 1. Transform vertices in f64 -> f32.
    let mut out_verts_f64: Vec<f64> = Vec::with_capacity(n_verts * 3);
    let mut out_verts_f32: Vec<f32> = Vec::with_capacity(n_verts * 3);
    for i in 0..n_verts {
        let b = i * 3;
        let p = apply_basis_and_scale_pos(
            vertices[b] as f64,
            vertices[b + 1] as f64,
            vertices[b + 2] as f64,
            scale_xyz,
            gltf_to_source_hu,
        );
        out_verts_f64.push(p[0]);
        out_verts_f64.push(p[1]);
        out_verts_f64.push(p[2]);
        out_verts_f32.push(p[0] as f32);
        out_verts_f32.push(p[1] as f32);
        out_verts_f32.push(p[2] as f32);
    }

    // 2. Flip triangle winding when reflection (det < 0) occurred.
    let out_indices: Option<Vec<i32>> = indices.map(|idx| {
        let n_tris = idx.len() / 3;
        let mut out = Vec::with_capacity(n_tris * 3);
        if winding_flipped {
            for t in 0..n_tris {
                let b = t * 3;
                out.push(idx[b]);
                out.push(idx[b + 2]);
                out.push(idx[b + 1]);
            }
        } else {
            out.extend_from_slice(idx);
        }
        out
    });

    // 3. Recompute normals via Inverse-Transpose (1/sx, 1/sy, 1/sz) in f64 + degenerate fallback.
    let mut repaired = 0usize;
    let out_normals = normals.map(|norms| {
        let inv_scale = [1.0 / scale_xyz[0], 1.0 / scale_xyz[1], 1.0 / scale_xyz[2]];
        let mut res = vec![0.0f32; n_verts * 3];
        let mut bad_indices: Vec<usize> = Vec::new();

        for i in 0..n_verts {
            let b = i * 3;
            let nx = norms[b] as f64;
            let ny = norms[b + 1] as f64;
            let nz = norms[b + 2] as f64;
            if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
                bad_indices.push(i);
                continue;
            }
            let tn = apply_basis_and_inv_transpose_norm(nx, ny, nz, inv_scale, gltf_to_source_hu);
            let len_sq = tn[0] * tn[0] + tn[1] * tn[1] + tn[2] * tn[2];
            if !len_sq.is_finite() || len_sq <= DEGEN_NORM_EPS * DEGEN_NORM_EPS {
                bad_indices.push(i);
                continue;
            }
            let inv_l = 1.0 / len_sq.sqrt();
            res[b] = (tn[0] * inv_l) as f32;
            res[b + 1] = (tn[1] * inv_l) as f32;
            res[b + 2] = (tn[2] * inv_l) as f32;
        }

        if !bad_indices.is_empty() {
            repaired = bad_indices.len();
            // Accumulate area-weighted face normals from transformed triangles if available.
            let mut face_accum: Option<Vec<[f64; 3]>> = None;
            if let Some(ref tris) = out_indices {
                let mut accum = vec![[0.0f64; 3]; n_verts];
                let n_tris = tris.len() / 3;
                for t in 0..n_tris {
                    let b = t * 3;
                    let i0 = tris[b];
                    let i1 = tris[b + 1];
                    let i2 = tris[b + 2];
                    if i0 < 0 || i1 < 0 || i2 < 0 {
                        continue;
                    }
                    let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                    if u0 >= n_verts || u1 >= n_verts || u2 >= n_verts {
                        continue;
                    }
                    let v0 = [
                        out_verts_f64[u0 * 3],
                        out_verts_f64[u0 * 3 + 1],
                        out_verts_f64[u0 * 3 + 2],
                    ];
                    let v1 = [
                        out_verts_f64[u1 * 3],
                        out_verts_f64[u1 * 3 + 1],
                        out_verts_f64[u1 * 3 + 2],
                    ];
                    let v2 = [
                        out_verts_f64[u2 * 3],
                        out_verts_f64[u2 * 3 + 1],
                        out_verts_f64[u2 * 3 + 2],
                    ];
                    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                    let cx = e1[1] * e2[2] - e1[2] * e2[1];
                    let cy = e1[2] * e2[0] - e1[0] * e2[2];
                    let cz = e1[0] * e2[1] - e1[1] * e2[0];
                    if cx.is_finite() && cy.is_finite() && cz.is_finite() {
                        for u in [u0, u1, u2] {
                            accum[u][0] += cx;
                            accum[u][1] += cy;
                            accum[u][2] += cz;
                        }
                    }
                }
                face_accum = Some(accum);
            }

            for vi in bad_indices {
                let b = vi * 3;
                let mut fallback = [0.0f64, 0.0, 1.0];
                if let Some(ref accum) = face_accum {
                    let a = accum[vi];
                    let lsq = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
                    if lsq.is_finite() && lsq > DEGEN_NORM_EPS * DEGEN_NORM_EPS {
                        let inv_l = 1.0 / lsq.sqrt();
                        fallback = [a[0] * inv_l, a[1] * inv_l, a[2] * inv_l];
                    }
                }
                res[b] = fallback[0] as f32;
                res[b + 1] = fallback[1] as f32;
                res[b + 2] = fallback[2] as f32;
            }
        }

        res
    });

    ScaleMeshOutput {
        vertices: out_verts_f32,
        normals: out_normals,
        indices: out_indices,
        winding_flipped,
        degenerate_normals_repaired: repaired,
    }
}
