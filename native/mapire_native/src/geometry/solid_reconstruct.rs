//! Deterministic batched `f64` VMF brush-solid half-space face reconstruction.
//!
//! Computes exact convex face polygons for all solids of a VMF in a single GIL-detached
//! batch call (optionally parallelized with Rayon in fixed solid order so output is
//! 100% bit-identical regardless of thread count).
//!
//! Precision invariant: every plane cross product, normal normalization, plane offset,
//! tangent basis, half-space clip determinant/intersection, and vertex deduplication
//! executes in `f64` with matched Source Hammer Unit epsilon thresholds (`1e-3` HU clip
//! and vertex dedupe, `1e-12` edge denominator, `1e-7` plane normal, `65536.0` initial
//! quad radius, `65000.0` sanity clamp) so steep bevels and large coordinates
//! (±16,384 / ±32,768 HU) never lose or crack faces.

use rayon::prelude::*;

const INITIAL_QUAD_RADIUS: f64 = 65536.0;
const MAX_ABS_COORD: f64 = 65000.0;
const PLANE_NORMAL_EPS: f64 = 1e-7;
const BASIS_EPS: f64 = 1e-9;
const CLIP_EPS: f64 = 1e-3;
const DENOM_EPS: f64 = 1e-12;
const DEDUP_EPS: f64 = 1e-3;
const MICRO_EXTENT_HU: f64 = 1.0;

#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    #[inline]
    const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    #[inline]
    fn max_abs(self) -> f64 {
        self.x.abs().max(self.y.abs()).max(self.z.abs())
    }
}

#[derive(Clone, Copy)]
struct ValidPlane {
    global_side_idx: u32,
    n_in: Vec3,
    p0: Vec3,
    d_in: f64,
}

struct SolidReconstructOutput {
    valid: bool,
    is_micro: bool,
    degenerate_faces: u32,
    bmin: [f64; 3],
    bmax: [f64; 3],
    faces: Vec<(u32, Vec<Vec3>)>,
    /// Outward unit normal for each side belonging to this solid (global_side_idx, normal).
    side_normals: Vec<(u32, [f64; 3])>,
}

fn reconstruct_one_solid(
    planes_3pt: &[f64],
    side_start: usize,
    side_end: usize,
) -> SolidReconstructOutput {
    let n_sides = side_end - side_start;
    let mut side_normals: Vec<(u32, [f64; 3])> = Vec::with_capacity(n_sides);

    if n_sides < 4 {
        for s in side_start..side_end {
            side_normals.push((s as u32, [0.0, 0.0, 1.0]));
        }
        return SolidReconstructOutput {
            valid: false,
            is_micro: false,
            degenerate_faces: n_sides as u32,
            bmin: [0.0; 3],
            bmax: [0.0; 3],
            faces: Vec::new(),
            side_normals,
        };
    }

    let mut valid_planes: Vec<ValidPlane> = Vec::with_capacity(n_sides);
    let mut degenerate: u32 = 0;

    for s in side_start..side_end {
        let base = s * 9;
        let p0 = Vec3::new(planes_3pt[base], planes_3pt[base + 1], planes_3pt[base + 2]);
        let p1 = Vec3::new(
            planes_3pt[base + 3],
            planes_3pt[base + 4],
            planes_3pt[base + 5],
        );
        let p2 = Vec3::new(
            planes_3pt[base + 6],
            planes_3pt[base + 7],
            planes_3pt[base + 8],
        );
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            degenerate += 1;
            side_normals.push((s as u32, [0.0, 0.0, 1.0]));
            continue;
        }
        // Matches srctools.vmf.Side.normal(): cross(p1 - p0, p2 - p1).norm() (points INWARD).
        let e1 = p1.sub(p0);
        let e2 = p2.sub(p1);
        let raw_n = e1.cross(e2);
        let n_len = raw_n.norm();
        if !n_len.is_finite() || n_len < PLANE_NORMAL_EPS {
            degenerate += 1;
            side_normals.push((s as u32, [0.0, 0.0, 1.0]));
            continue;
        }
        let inv_l = 1.0 / n_len;
        let n_in = raw_n.scale(inv_l);
        let d_in = n_in.dot(p0);
        if !d_in.is_finite() {
            degenerate += 1;
            side_normals.push((s as u32, [0.0, 0.0, 1.0]));
            continue;
        }
        side_normals.push((s as u32, [-n_in.x, -n_in.y, -n_in.z]));
        valid_planes.push(ValidPlane {
            global_side_idx: s as u32,
            n_in,
            p0,
            d_in,
        });
    }

    if valid_planes.len() < 4 {
        return SolidReconstructOutput {
            valid: false,
            is_micro: false,
            degenerate_faces: n_sides as u32,
            bmin: [0.0; 3],
            bmax: [0.0; 3],
            faces: Vec::new(),
            side_normals,
        };
    }

    let mut faces: Vec<(u32, Vec<Vec3>)> = Vec::with_capacity(valid_planes.len());
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];

    let mut poly: Vec<Vec3> = Vec::with_capacity(16);
    let mut clipped: Vec<Vec3> = Vec::with_capacity(16);

    for i in 0..valid_planes.len() {
        let vp = valid_planes[i];
        let n_out = Vec3::new(-vp.n_in.x, -vp.n_in.y, -vp.n_in.z);
        let ref_axis = if n_out.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let u_raw = ref_axis.cross(n_out);
        let u_len = u_raw.norm();
        if !u_len.is_finite() || u_len < BASIS_EPS {
            degenerate += 1;
            continue;
        }
        let u = u_raw.scale(1.0 / u_len);
        let v = n_out.cross(u);

        let ur = u.scale(INITIAL_QUAD_RADIUS);
        let vr = v.scale(INITIAL_QUAD_RADIUS);

        poly.clear();
        poly.push(vp.p0.sub(ur).sub(vr));
        poly.push(vp.p0.add(ur).sub(vr));
        poly.push(vp.p0.add(ur).add(vr));
        poly.push(vp.p0.sub(ur).add(vr));

        for (j, other) in valid_planes.iter().enumerate() {
            if j == i {
                continue;
            }
            if poly.is_empty() {
                break;
            }
            clipped.clear();
            let mut prev = *poly.last().unwrap();
            let mut prev_d = other.n_in.dot(prev) - other.d_in;
            for &curr in &poly {
                let curr_d = other.n_in.dot(curr) - other.d_in;
                if curr_d >= -CLIP_EPS {
                    if prev_d < -CLIP_EPS {
                        let denom = prev_d - curr_d;
                        if denom.abs() > DENOM_EPS {
                            let t = prev_d / denom;
                            clipped.push(prev.add(curr.sub(prev).scale(t)));
                        }
                    }
                    clipped.push(curr);
                } else if prev_d >= -CLIP_EPS {
                    let denom = prev_d - curr_d;
                    if denom.abs() > DENOM_EPS {
                        let t = prev_d / denom;
                        clipped.push(prev.add(curr.sub(prev).scale(t)));
                    }
                }
                prev = curr;
                prev_d = curr_d;
            }
            std::mem::swap(&mut poly, &mut clipped);
        }

        if poly.len() < 3 {
            degenerate += 1;
            continue;
        }

        // Filter near-duplicate consecutive vertices in f64.
        let mut kept: Vec<Vec3> = Vec::with_capacity(poly.len());
        kept.push(poly[0]);
        for &pt in &poly[1..] {
            if pt.sub(*kept.last().unwrap()).norm() > DEDUP_EPS {
                kept.push(pt);
            }
        }
        if kept.len() >= 2 && kept.last().unwrap().sub(kept[0]).norm() <= DEDUP_EPS {
            kept.pop();
        }
        if kept.len() < 3 {
            degenerate += 1;
            continue;
        }

        let mut all_ok = true;
        for &pt in &kept {
            if !pt.is_finite() || pt.max_abs() > MAX_ABS_COORD {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            degenerate += 1;
            continue;
        }

        // Verify CCW orientation relative to n_out in f64 (re-sort by angle around centroid only
        // if numerical noise ever produced a non-CCW/self-crossed loop on steep bevels).
        let p0_k = kept[0];
        let mut signed_area_2 = 0.0f64;
        for k in 1..(kept.len() - 1) {
            let tri_cross = kept[k].sub(p0_k).cross(kept[k + 1].sub(p0_k));
            signed_area_2 += tri_cross.dot(n_out);
        }
        if signed_area_2 < 0.0 {
            let inv_n = 1.0 / (kept.len() as f64);
            let mut cx = 0.0;
            let mut cy = 0.0;
            let mut cz = 0.0;
            for &pt in &kept {
                cx += pt.x;
                cy += pt.y;
                cz += pt.z;
            }
            let centroid = Vec3::new(cx * inv_n, cy * inv_n, cz * inv_n);
            kept.sort_by(|a, b| {
                let da = a.sub(centroid);
                let db = b.sub(centroid);
                let ang_a = da.dot(v).atan2(da.dot(u));
                let ang_b = db.dot(v).atan2(db.dot(u));
                ang_a.total_cmp(&ang_b)
            });
        }

        for &pt in &kept {
            if pt.x < bmin[0] {
                bmin[0] = pt.x;
            }
            if pt.y < bmin[1] {
                bmin[1] = pt.y;
            }
            if pt.z < bmin[2] {
                bmin[2] = pt.z;
            }
            if pt.x > bmax[0] {
                bmax[0] = pt.x;
            }
            if pt.y > bmax[1] {
                bmax[1] = pt.y;
            }
            if pt.z > bmax[2] {
                bmax[2] = pt.z;
            }
        }

        faces.push((vp.global_side_idx, kept));
    }

    if faces.is_empty() {
        return SolidReconstructOutput {
            valid: false,
            is_micro: false,
            degenerate_faces: n_sides as u32,
            bmin: [0.0; 3],
            bmax: [0.0; 3],
            faces: Vec::new(),
            side_normals,
        };
    }

    let is_micro = (bmax[0] - bmin[0]) < MICRO_EXTENT_HU
        && (bmax[1] - bmin[1]) < MICRO_EXTENT_HU
        && (bmax[2] - bmin[2]) < MICRO_EXTENT_HU;

    SolidReconstructOutput {
        valid: true,
        is_micro,
        degenerate_faces: degenerate,
        bmin,
        bmax,
        faces,
        side_normals,
    }
}

pub struct BatchReconstructResult {
    pub poly_verts: Vec<f64>,
    pub poly_uvs: Vec<f32>,
    pub poly_vert_offsets: Vec<u32>,
    pub poly_side_indices: Vec<u32>,
    pub solid_poly_offsets: Vec<u32>,
    pub solid_bmin: Vec<f64>,
    pub solid_bmax: Vec<f64>,
    pub solid_degenerate_counts: Vec<u32>,
    pub solid_flags: Vec<u8>, // bit 0 = valid, bit 1 = is_micro
    pub side_normals_out: Vec<f64>,
}

/// Reconstruct all brush solids in one GIL-free, deterministic batch.
///
/// - `planes_3pt`: flat `[total_sides * 9]` `f64` (`p0.xyz, p1.xyz, p2.xyz` per side)
/// - `solid_side_offsets`: `[n_solids + 1]` `u32` offsets into `planes_3pt`
/// - `uv_axes`: optional flat `[total_sides * 10]` `f64` (`ux, uy, uz, u_off, u_scale, vx, vy, vz, v_off, v_scale`)
pub fn reconstruct_solids_batch_core(
    planes_3pt: &[f64],
    solid_side_offsets: &[u32],
    uv_axes: Option<&[f64]>,
) -> BatchReconstructResult {
    let n_solids = solid_side_offsets.len().saturating_sub(1);
    let total_sides = planes_3pt.len() / 9;

    // Parallelize across solids with Rayon while preserving exact 0..n_solids order.
    let per_solid: Vec<SolidReconstructOutput> = if n_solids >= 32 {
        (0..n_solids)
            .into_par_iter()
            .map(|s| {
                let start = solid_side_offsets[s] as usize;
                let end = solid_side_offsets[s + 1] as usize;
                reconstruct_one_solid(planes_3pt, start, end)
            })
            .collect()
    } else {
        (0..n_solids)
            .map(|s| {
                let start = solid_side_offsets[s] as usize;
                let end = solid_side_offsets[s + 1] as usize;
                reconstruct_one_solid(planes_3pt, start, end)
            })
            .collect()
    };

    let mut total_faces = 0usize;
    let mut total_verts = 0usize;
    for out in &per_solid {
        total_faces += out.faces.len();
        for (_, pts) in &out.faces {
            total_verts += pts.len();
        }
    }

    let mut poly_verts = Vec::with_capacity(total_verts * 3);
    let mut poly_uvs = Vec::with_capacity(if uv_axes.is_some() { total_verts * 2 } else { 0 });
    let mut poly_vert_offsets = Vec::with_capacity(total_faces + 1);
    let mut poly_side_indices = Vec::with_capacity(total_faces);
    let mut solid_poly_offsets = Vec::with_capacity(n_solids + 1);
    let mut solid_bmin = Vec::with_capacity(n_solids * 3);
    let mut solid_bmax = Vec::with_capacity(n_solids * 3);
    let mut solid_degenerate_counts = Vec::with_capacity(n_solids);
    let mut solid_flags = Vec::with_capacity(n_solids);
    let mut side_normals_out = vec![0.0f64; total_sides * 3];

    poly_vert_offsets.push(0u32);
    solid_poly_offsets.push(0u32);

    for out in per_solid {
        for (sid, n_out) in out.side_normals {
            let base = (sid as usize) * 3;
            side_normals_out[base] = n_out[0];
            side_normals_out[base + 1] = n_out[1];
            side_normals_out[base + 2] = n_out[2];
        }

        let mut flags = 0u8;
        if out.valid {
            flags |= 1;
        }
        if out.is_micro {
            flags |= 2;
        }
        solid_flags.push(flags);
        solid_degenerate_counts.push(out.degenerate_faces);
        solid_bmin.extend_from_slice(&out.bmin);
        solid_bmax.extend_from_slice(&out.bmax);

        for (side_idx, pts) in out.faces {
            poly_side_indices.push(side_idx);
            if let Some(axes) = uv_axes {
                let ab = (side_idx as usize) * 10;
                let ux = axes[ab];
                let uy = axes[ab + 1];
                let uz = axes[ab + 2];
                let u_off = axes[ab + 3];
                let u_scale = if axes[ab + 4].abs() > 1e-6 {
                    axes[ab + 4]
                } else {
                    0.25
                };
                let vx = axes[ab + 5];
                let vy = axes[ab + 6];
                let vz = axes[ab + 7];
                let v_off = axes[ab + 8];
                let v_scale = if axes[ab + 9].abs() > 1e-6 {
                    axes[ab + 9]
                } else {
                    0.25
                };
                let inv_us = 1.0 / u_scale;
                let inv_vs = 1.0 / v_scale;
                for pt in &pts {
                    poly_verts.push(pt.x);
                    poly_verts.push(pt.y);
                    poly_verts.push(pt.z);
                    let u = (pt.x * ux + pt.y * uy + pt.z * uz) * inv_us + u_off;
                    let v = (pt.x * vx + pt.y * vy + pt.z * vz) * inv_vs + v_off;
                    poly_uvs.push(u as f32);
                    poly_uvs.push(v as f32);
                }
            } else {
                for pt in &pts {
                    poly_verts.push(pt.x);
                    poly_verts.push(pt.y);
                    poly_verts.push(pt.z);
                }
            }
            poly_vert_offsets.push((poly_verts.len() / 3) as u32);
        }
        solid_poly_offsets.push(poly_side_indices.len() as u32);
    }

    BatchReconstructResult {
        poly_verts,
        poly_uvs,
        poly_vert_offsets,
        poly_side_indices,
        solid_poly_offsets,
        solid_bmin,
        solid_bmax,
        solid_degenerate_counts,
        solid_flags,
        side_normals_out,
    }
}
