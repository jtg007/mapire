//! Cache-friendly flat 32-byte-node BVH + CSR 2D XY grid + Z-refit + heightfield rasterizer.
//!
//! Stores all BVH nodes and reordered triangles contiguously in Rust memory (zero Python
//! per-node object overhead) with deterministic median-split construction and immutable
//! copy-on-write Z-refit for live displacement sculpting.

const LEAF_FLAG: u32 = 0x8000_0000;
const COUNT_MASK: u32 = 0x7FFF_FFFF;

pub const KIND_DISPLACEMENT: u8 = 2;
pub const KIND_WATER: u8 = 3;

/// Cache-friendly 32-byte BVH node (half a 64-byte CPU cache line).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BvhNode {
    pub bmin: [f32; 3],
    pub left_or_start: u32,
    pub bmax: [f32; 3],
    pub right_or_count: u32,
}

impl BvhNode {
    #[inline]
    pub fn is_leaf(&self) -> bool {
        (self.right_or_count & LEAF_FLAG) != 0
    }

    #[inline]
    pub fn leaf_range(&self) -> (usize, usize) {
        let s = self.left_or_start as usize;
        let c = (self.right_or_count & COUNT_MASK) as usize;
        (s, s + c)
    }

    #[inline]
    pub fn children(&self) -> (usize, usize) {
        (self.left_or_start as usize, self.right_or_count as usize)
    }

    #[inline]
    fn leaf(bmin: [f32; 3], bmax: [f32; 3], start: u32, count: u32) -> Self {
        Self {
            bmin,
            left_or_start: start,
            bmax,
            right_or_count: LEAF_FLAG | (count & COUNT_MASK),
        }
    }

    #[inline]
    fn internal(bmin: [f32; 3], bmax: [f32; 3], left: u32, right: u32) -> Self {
        Self {
            bmin,
            left_or_start: left,
            bmax,
            right_or_count: right,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BvhBounds {
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
    pub min_z: f64,
    pub max_z: f64,
}

impl BvhBounds {
    pub const EMPTY_DEFAULT: Self = Self {
        min_x: -512.0,
        max_x: 512.0,
        min_y: -512.0,
        max_y: 512.0,
        min_z: 0.0,
        max_z: 0.0,
    };

    #[inline]
    pub fn width_hu(&self) -> f64 {
        (self.max_x - self.min_x).max(0.0)
    }

    #[inline]
    pub fn height_hu(&self) -> f64 {
        (self.max_y - self.min_y).max(0.0)
    }

    #[inline]
    pub fn contains_xy(&self, x: f64, y: f64, eps: f64) -> bool {
        x >= self.min_x - eps
            && x <= self.max_x + eps
            && y >= self.min_y - eps
            && y <= self.max_y + eps
    }
}

#[derive(Clone, Debug)]
pub struct BvhData {
    pub n_raw_tris: usize,
    pub bounds: BvhBounds,
    pub nodes: Vec<BvhNode>,
    pub v0: Vec<[f32; 3]>,
    pub e1: Vec<[f32; 3]>,
    pub e2: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub slopes_deg: Vec<f32>,
    pub kinds: Vec<u8>,
    pub source_ids: Vec<i32>,
    pub orig_indices: Vec<[i32; 3]>,
    pub orig_tri_idx: Vec<u32>,
    pub tri_min_xy: Vec<[f32; 2]>,
    pub tri_max_xy: Vec<[f32; 2]>,
    pub xy_grid_nx: usize,
    pub xy_grid_ny: usize,
    pub xy_cell_w: f64,
    pub xy_cell_h: f64,
    pub xy_cell_offsets: Vec<u32>,
    pub xy_cell_tris: Vec<u32>,
}

struct BuildScratch {
    tri_min: Vec<[f32; 3]>,
    tri_max: Vec<[f32; 3]>,
    centroids: Vec<[f32; 3]>,
    orig_tri_idx: Vec<u32>,
}

fn build_node(
    order: &mut [u32],
    start: usize,
    end: usize,
    leaf_size: usize,
    scratch: &BuildScratch,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];

    for &idx_u32 in &order[start..end] {
        let i = idx_u32 as usize;
        let tmin = scratch.tri_min[i];
        let tmax = scratch.tri_max[i];
        let c = scratch.centroids[i];
        for a in 0..3 {
            if tmin[a] < bmin[a] {
                bmin[a] = tmin[a];
            }
            if tmax[a] > bmax[a] {
                bmax[a] = tmax[a];
            }
            if c[a] < cmin[a] {
                cmin[a] = c[a];
            }
            if c[a] > cmax[a] {
                cmax[a] = c[a];
            }
        }
    }

    let count = end - start;
    let node_idx = nodes.len() as u32;

    if count <= leaf_size {
        nodes.push(BvhNode::leaf(bmin, bmax, start as u32, count as u32));
        return node_idx;
    }

    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0usize
    } else if ext[1] >= ext[2] {
        1usize
    } else {
        2usize
    };

    if ext[axis] <= 1e-4 {
        nodes.push(BvhNode::leaf(bmin, bmax, start as u32, count as u32));
        return node_idx;
    }

    let mid_local = count / 2;
    let slice = &mut order[start..end];
    slice.select_nth_unstable_by(mid_local, |&a, &b| {
        let ca = scratch.centroids[a as usize][axis];
        let cb = scratch.centroids[b as usize][axis];
        ca.total_cmp(&cb)
            .then_with(|| scratch.orig_tri_idx[a as usize].cmp(&scratch.orig_tri_idx[b as usize]))
    });
    let mid = start + mid_local;

    // Reserve slot before recursing so parent index < child indices (enables O(N) reverse bottom-up refit).
    nodes.push(BvhNode::internal(bmin, bmax, 0, 0));
    let left_idx = build_node(order, start, mid, leaf_size, scratch, nodes);
    let right_idx = build_node(order, mid, end, leaf_size, scratch, nodes);
    nodes[node_idx as usize] = BvhNode::internal(bmin, bmax, left_idx, right_idx);
    node_idx
}

fn build_xy_grid(
    tri_min_xy: &[[f32; 2]],
    tri_max_xy: &[[f32; 2]],
    bounds: &BvhBounds,
) -> (usize, usize, f64, f64, Vec<u32>, Vec<u32>) {
    let n = tri_min_xy.len();
    if n == 0 {
        return (1, 1, 1024.0, 1024.0, vec![0, 0], Vec::new());
    }
    let w = bounds.width_hu().max(1.0);
    let h = bounds.height_hu().max(1.0);
    let longest = w.max(h);
    let cell = (longest / 64.0).max(128.0);
    let nx = ((w / cell).ceil() as usize).clamp(1, 96);
    let ny = ((h / cell).ceil() as usize).clamp(1, 96);
    let cell_w = w / (nx as f64);
    let cell_h = h / (ny as f64);
    let inv_cw = 1.0 / cell_w;
    let inv_ch = 1.0 / cell_h;
    let n_cells = nx * ny;

    let mut counts = vec![0u32; n_cells];
    let mut ranges: Vec<(u16, u16, u16, u16)> = Vec::with_capacity(n);

    for i in 0..n {
        let c0 = (((tri_min_xy[i][0] as f64 - bounds.min_x) * inv_cw).floor() as isize)
            .clamp(0, (nx - 1) as isize) as usize;
        let c1 = (((tri_max_xy[i][0] as f64 - bounds.min_x) * inv_cw).floor() as isize)
            .clamp(0, (nx - 1) as isize) as usize;
        let r0 = (((tri_min_xy[i][1] as f64 - bounds.min_y) * inv_ch).floor() as isize)
            .clamp(0, (ny - 1) as isize) as usize;
        let r1 = (((tri_max_xy[i][1] as f64 - bounds.min_y) * inv_ch).floor() as isize)
            .clamp(0, (ny - 1) as isize) as usize;
        ranges.push((c0 as u16, c1 as u16, r0 as u16, r1 as u16));
        for rr in r0..=r1 {
            let base = rr * nx;
            for cc in c0..=c1 {
                counts[base + cc] += 1;
            }
        }
    }

    let mut offsets = vec![0u32; n_cells + 1];
    let mut sum = 0u32;
    for c in 0..n_cells {
        offsets[c] = sum;
        sum += counts[c];
    }
    offsets[n_cells] = sum;

    let mut cursors = offsets[..n_cells].to_vec();
    let mut cell_tris = vec![0u32; sum as usize];

    for (tid, &(c0, c1, r0, r1)) in ranges.iter().enumerate() {
        let tid_u32 = tid as u32;
        for rr in (r0 as usize)..=(r1 as usize) {
            let base = rr * nx;
            for cc in (c0 as usize)..=(c1 as usize) {
                let cell_idx = base + cc;
                let dst = cursors[cell_idx] as usize;
                cell_tris[dst] = tid_u32;
                cursors[cell_idx] += 1;
            }
        }
    }

    (nx, ny, cell_w, cell_h, offsets, cell_tris)
}

impl BvhData {
    pub fn empty(n_raw_tris: usize) -> Self {
        Self {
            n_raw_tris,
            bounds: BvhBounds::EMPTY_DEFAULT,
            nodes: Vec::new(),
            v0: Vec::new(),
            e1: Vec::new(),
            e2: Vec::new(),
            normals: Vec::new(),
            slopes_deg: Vec::new(),
            kinds: Vec::new(),
            source_ids: Vec::new(),
            orig_indices: Vec::new(),
            orig_tri_idx: Vec::new(),
            tri_min_xy: Vec::new(),
            tri_max_xy: Vec::new(),
            xy_grid_nx: 1,
            xy_grid_ny: 1,
            xy_cell_w: 1024.0,
            xy_cell_h: 1024.0,
            xy_cell_offsets: vec![0, 0],
            xy_cell_tris: Vec::new(),
        }
    }

    pub fn build(
        vertices: &[f32],
        indices: &[i32],
        kinds: &[u8],
        source_ids: &[i32],
        requested_leaf_size: usize,
    ) -> Self {
        let n_verts = vertices.len() / 3;
        let n_raw_tris = indices.len() / 3;
        // Native Rust traversal has zero Python per-node overhead, so compact leaves (<= 16)
        // dramatically cut ray-triangle tests while keeping tree memory < 1 MB per 100k tris.
        let eff_leaf = requested_leaf_size.clamp(4, 16);
        if n_raw_tris == 0 || n_verts == 0 {
            return Self::empty(n_raw_tris);
        }

        let mut tmp_v0: Vec<[f32; 3]> = Vec::with_capacity(n_raw_tris);
        let mut tmp_e1: Vec<[f32; 3]> = Vec::with_capacity(n_raw_tris);
        let mut tmp_e2: Vec<[f32; 3]> = Vec::with_capacity(n_raw_tris);
        let mut tmp_norm: Vec<[f32; 3]> = Vec::with_capacity(n_raw_tris);
        let mut tmp_slope: Vec<f32> = Vec::with_capacity(n_raw_tris);
        let mut tmp_kind: Vec<u8> = Vec::with_capacity(n_raw_tris);
        let mut tmp_sid: Vec<i32> = Vec::with_capacity(n_raw_tris);
        let mut tmp_orig_idx: Vec<[i32; 3]> = Vec::with_capacity(n_raw_tris);
        let mut tmp_orig_tid: Vec<u32> = Vec::with_capacity(n_raw_tris);
        let mut tmp_min: Vec<[f32; 3]> = Vec::with_capacity(n_raw_tris);
        let mut tmp_max: Vec<[f32; 3]> = Vec::with_capacity(n_raw_tris);
        let mut tmp_cent: Vec<[f32; 3]> = Vec::with_capacity(n_raw_tris);

        let mut gmin = [f64::INFINITY; 3];
        let mut gmax = [f64::NEG_INFINITY; 3];

        for t in 0..n_raw_tris {
            let ib = t * 3;
            let i0 = indices[ib];
            let i1 = indices[ib + 1];
            let i2 = indices[ib + 2];
            if i0 < 0 || i1 < 0 || i2 < 0 {
                continue;
            }
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n_verts || u1 >= n_verts || u2 >= n_verts {
                continue;
            }
            let p0 = [vertices[u0 * 3], vertices[u0 * 3 + 1], vertices[u0 * 3 + 2]];
            let p1 = [vertices[u1 * 3], vertices[u1 * 3 + 1], vertices[u1 * 3 + 2]];
            let p2 = [vertices[u2 * 3], vertices[u2 * 3 + 1], vertices[u2 * 3 + 2]];

            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

            let cx = (e1[1] as f64) * (e2[2] as f64) - (e1[2] as f64) * (e2[1] as f64);
            let cy = (e1[2] as f64) * (e2[0] as f64) - (e1[0] as f64) * (e2[2] as f64);
            let cz = (e1[0] as f64) * (e2[1] as f64) - (e1[1] as f64) * (e2[0] as f64);
            let len = (cx * cx + cy * cy + cz * cz).sqrt();
            if !len.is_finite() || len <= 1e-4 {
                continue;
            }
            let inv_l = 1.0 / len;
            let nx = (cx * inv_l) as f32;
            let ny = (cy * inv_l) as f32;
            let nz = (cz * inv_l) as f32;
            let slope = (nz.abs().clamp(0.0, 1.0)).acos().to_degrees();

            let tmin = [
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
            ];
            let tmax = [
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            ];
            let cent = [
                (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
                (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
                (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
            ];

            for a in 0..3 {
                if (tmin[a] as f64) < gmin[a] {
                    gmin[a] = tmin[a] as f64;
                }
                if (tmax[a] as f64) > gmax[a] {
                    gmax[a] = tmax[a] as f64;
                }
            }

            tmp_v0.push(p0);
            tmp_e1.push(e1);
            tmp_e2.push(e2);
            tmp_norm.push([nx, ny, nz]);
            tmp_slope.push(slope);
            tmp_kind.push(kinds[t]);
            tmp_sid.push(source_ids[t]);
            tmp_orig_idx.push([i0, i1, i2]);
            tmp_orig_tid.push(t as u32);
            tmp_min.push(tmin);
            tmp_max.push(tmax);
            tmp_cent.push(cent);
        }

        let n_valid = tmp_v0.len();
        if n_valid == 0 {
            return Self::empty(n_raw_tris);
        }

        let bounds = BvhBounds {
            min_x: gmin[0],
            max_x: gmax[0],
            min_y: gmin[1],
            max_y: gmax[1],
            min_z: gmin[2],
            max_z: gmax[2],
        };

        let scratch = BuildScratch {
            tri_min: tmp_min,
            tri_max: tmp_max,
            centroids: tmp_cent,
            orig_tri_idx: tmp_orig_tid,
        };

        let mut order: Vec<u32> = (0..n_valid as u32).collect();
        let mut nodes: Vec<BvhNode> = Vec::with_capacity((2 * n_valid / eff_leaf).max(16));
        build_node(&mut order, 0, n_valid, eff_leaf, &scratch, &mut nodes);

        let mut v0 = Vec::with_capacity(n_valid);
        let mut e1 = Vec::with_capacity(n_valid);
        let mut e2 = Vec::with_capacity(n_valid);
        let mut normals = Vec::with_capacity(n_valid);
        let mut slopes_deg = Vec::with_capacity(n_valid);
        let mut o_kinds = Vec::with_capacity(n_valid);
        let mut o_sids = Vec::with_capacity(n_valid);
        let mut orig_indices = Vec::with_capacity(n_valid);
        let mut orig_tri_idx = Vec::with_capacity(n_valid);
        let mut tri_min_xy = Vec::with_capacity(n_valid);
        let mut tri_max_xy = Vec::with_capacity(n_valid);

        for &oi in &order {
            let i = oi as usize;
            v0.push(tmp_v0[i]);
            e1.push(tmp_e1[i]);
            e2.push(tmp_e2[i]);
            normals.push(tmp_norm[i]);
            slopes_deg.push(tmp_slope[i]);
            o_kinds.push(tmp_kind[i]);
            o_sids.push(tmp_sid[i]);
            orig_indices.push(tmp_orig_idx[i]);
            orig_tri_idx.push(scratch.orig_tri_idx[i]);
            tri_min_xy.push([scratch.tri_min[i][0], scratch.tri_min[i][1]]);
            tri_max_xy.push([scratch.tri_max[i][0], scratch.tri_max[i][1]]);
        }

        let (xy_grid_nx, xy_grid_ny, xy_cell_w, xy_cell_h, xy_cell_offsets, xy_cell_tris) =
            build_xy_grid(&tri_min_xy, &tri_max_xy, &bounds);

        Self {
            n_raw_tris,
            bounds,
            nodes,
            v0,
            e1,
            e2,
            normals,
            slopes_deg,
            kinds: o_kinds,
            source_ids: o_sids,
            orig_indices,
            orig_tri_idx,
            tri_min_xy,
            tri_max_xy,
            xy_grid_nx,
            xy_grid_ny,
            xy_cell_w,
            xy_cell_h,
            xy_cell_offsets,
            xy_cell_tris,
        }
    }

    /// Fast immutable Z-only refit returning `(Option<BvhData>, Option<[f64; 4]>, bool_unchanged)`.
    ///
    /// Returns `(None, changed_aabb, false)` if any modified triangle became degenerate
    /// (caller falls back to a full rebuild).
    pub fn refit_vertex_z(&self, new_z: &[f32]) -> (Option<Self>, Option<[f64; 4]>, bool) {
        let n_valid = self.v0.len();
        if n_valid == 0 || self.n_raw_tris != n_valid {
            return (None, None, false);
        }

        let n_verts = new_z.len();
        let mut changed_indices: Vec<usize> = Vec::new();
        let mut cmin_x = f64::INFINITY;
        let mut cmin_y = f64::INFINITY;
        let mut cmax_x = f64::NEG_INFINITY;
        let mut cmax_y = f64::NEG_INFINITY;

        let mut tri_min_z = vec![0.0f32; n_valid];
        let mut tri_max_z = vec![0.0f32; n_valid];

        for t in 0..n_valid {
            let [i0, i1, i2] = self.orig_indices[t];
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n_verts || u1 >= n_verts || u2 >= n_verts {
                return (None, None, false);
            }
            let z0 = new_z[u0];
            let z1 = new_z[u1];
            let z2 = new_z[u2];
            tri_min_z[t] = z0.min(z1).min(z2);
            tri_max_z[t] = z0.max(z1).max(z2);

            let e1z = z1 - z0;
            let e2z = z2 - z0;
            if z0 != self.v0[t][2] || e1z != self.e1[t][2] || e2z != self.e2[t][2] {
                changed_indices.push(t);
                let mn = self.tri_min_xy[t];
                let mx = self.tri_max_xy[t];
                if (mn[0] as f64) < cmin_x {
                    cmin_x = mn[0] as f64;
                }
                if (mn[1] as f64) < cmin_y {
                    cmin_y = mn[1] as f64;
                }
                if (mx[0] as f64) > cmax_x {
                    cmax_x = mx[0] as f64;
                }
                if (mx[1] as f64) > cmax_y {
                    cmax_y = mx[1] as f64;
                }
            }
        }

        if changed_indices.is_empty() {
            return (None, None, true);
        }

        let changed_aabb = [cmin_x, cmin_y, cmax_x, cmax_y];

        let mut v0 = self.v0.clone();
        let mut e1 = self.e1.clone();
        let mut e2 = self.e2.clone();
        let mut normals = self.normals.clone();
        let mut slopes_deg = self.slopes_deg.clone();

        for &t in &changed_indices {
            let [i0, i1, i2] = self.orig_indices[t];
            let z0 = new_z[i0 as usize];
            let z1 = new_z[i1 as usize];
            let z2 = new_z[i2 as usize];
            v0[t][2] = z0;
            e1[t][2] = z1 - z0;
            e2[t][2] = z2 - z0;

            let a = e1[t];
            let b = e2[t];
            let cx = (a[1] as f64) * (b[2] as f64) - (a[2] as f64) * (b[1] as f64);
            let cy = (a[2] as f64) * (b[0] as f64) - (a[0] as f64) * (b[2] as f64);
            let cz = (a[0] as f64) * (b[1] as f64) - (a[1] as f64) * (b[0] as f64);
            let len = (cx * cx + cy * cy + cz * cz).sqrt();
            if !len.is_finite() || len <= 1e-4 {
                return (None, Some(changed_aabb), false);
            }
            let inv_l = 1.0 / len;
            let nx = (cx * inv_l) as f32;
            let ny = (cy * inv_l) as f32;
            let nz = (cz * inv_l) as f32;
            normals[t] = [nx, ny, nz];
            slopes_deg[t] = (nz.abs().clamp(0.0, 1.0)).acos().to_degrees();
        }

        // Bottom-up Z refit in reverse node order (build guarantees parent_idx < child_idx).
        let mut nodes = self.nodes.clone();
        for ni in (0..nodes.len()).rev() {
            if nodes[ni].is_leaf() {
                let (s, e) = nodes[ni].leaf_range();
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for t in s..e {
                    if tri_min_z[t] < lo {
                        lo = tri_min_z[t];
                    }
                    if tri_max_z[t] > hi {
                        hi = tri_max_z[t];
                    }
                }
                nodes[ni].bmin[2] = lo;
                nodes[ni].bmax[2] = hi;
            } else {
                let (li, ri) = nodes[ni].children();
                let lo = nodes[li].bmin[2].min(nodes[ri].bmin[2]);
                let hi = nodes[li].bmax[2].max(nodes[ri].bmax[2]);
                nodes[ni].bmin[2] = lo;
                nodes[ni].bmax[2] = hi;
            }
        }

        let mut new_bounds = self.bounds;
        if let Some(root) = nodes.first() {
            new_bounds.min_z = root.bmin[2] as f64;
            new_bounds.max_z = root.bmax[2] as f64;
        }

        let mut cloned = self.clone();
        cloned.bounds = new_bounds;
        cloned.nodes = nodes;
        cloned.v0 = v0;
        cloned.e1 = e1;
        cloned.e2 = e2;
        cloned.normals = normals;
        cloned.slopes_deg = slopes_deg;

        (Some(cloned), Some(changed_aabb), false)
    }

    /// Rasterize upward-facing non-water triangles into a max-Z `(grid_height, grid_width)` `f64` grid,
    /// matching `core/scene/bvh_composite.py::rasterize_bvh_triangles_to_z_grid`.
    #[allow(clippy::too_many_arguments)]
    pub fn rasterize_heightfield_into(
        &self,
        z_grid: &mut [f64],
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        grid_width: usize,
        grid_height: usize,
        allow_vertical_fallback: bool,
        cell_clip: Option<(usize, usize, usize, usize)>,
        xy_filter: Option<(f64, f64, f64, f64)>,
    ) {
        let n = self.v0.len();
        if n == 0 || grid_width < 2 || grid_height < 2 {
            return;
        }

        let width_hu = (max_x - min_x).max(1e-9);
        let height_hu = (max_y - min_y).max(1e-9);
        let step_x = width_hu / ((grid_width - 1) as f64);
        let step_y = height_hu / ((grid_height - 1) as f64);
        let inv_sx = 1.0 / step_x;
        let inv_sy = 1.0 / step_y;

        let (clip_r0, clip_r1, clip_c0, clip_c1) =
            cell_clip.unwrap_or((0, grid_height - 1, 0, grid_width - 1));

        let mut any_upward = false;
        for t in 0..n {
            if self.kinds[t] == KIND_WATER {
                continue;
            }
            if let Some((fx0, fy0, fx1, fy1)) = xy_filter {
                let tmn = self.tri_min_xy[t];
                let tmx = self.tri_max_xy[t];
                if (tmx[0] as f64) < fx0 - 1e-3
                    || (tmn[0] as f64) > fx1 + 1e-3
                    || (tmx[1] as f64) < fy0 - 1e-3
                    || (tmn[1] as f64) > fy1 + 1e-3
                {
                    continue;
                }
            }
            let nz = self.normals[t][2];
            let is_disp = self.kinds[t] == KIND_DISPLACEMENT;
            if nz >= 0.1 || (is_disp && nz.abs() >= 0.1) {
                any_upward = true;
                break;
            }
        }
        if !any_upward && !allow_vertical_fallback {
            return;
        }
        let use_vertical_fallback = !any_upward;

        for t in 0..n {
            if self.kinds[t] == KIND_WATER {
                continue;
            }
            if let Some((fx0, fy0, fx1, fy1)) = xy_filter {
                let tmn = self.tri_min_xy[t];
                let tmx = self.tri_max_xy[t];
                if (tmx[0] as f64) < fx0 - 1e-3
                    || (tmn[0] as f64) > fx1 + 1e-3
                    || (tmx[1] as f64) < fy0 - 1e-3
                    || (tmn[1] as f64) > fy1 + 1e-3
                {
                    continue;
                }
            }
            if !use_vertical_fallback {
                let nz = self.normals[t][2];
                let is_disp = self.kinds[t] == KIND_DISPLACEMENT;
                if !(nz >= 0.1 || (is_disp && nz.abs() >= 0.1)) {
                    continue;
                }
            }

            let e1 = self.e1[t];
            let e2 = self.e2[t];
            let e1x = e1[0] as f64;
            let e1y = e1[1] as f64;
            let e1z = e1[2] as f64;
            let e2x = e2[0] as f64;
            let e2y = e2[1] as f64;
            let e2z = e2[2] as f64;
            let det = e1x * e2y - e1y * e2x;
            if det.abs() <= 1e-6 {
                continue;
            }
            let inv_det = 1.0 / det;

            let tmn = self.tri_min_xy[t];
            let tmx = self.tri_max_xy[t];
            let c0_i = (((tmn[0] as f64 - min_x) * inv_sx - 1e-5).ceil() as isize)
                .clamp(clip_c0 as isize, clip_c1 as isize);
            let c1_i = (((tmx[0] as f64 - min_x) * inv_sx + 1e-5).floor() as isize)
                .clamp(clip_c0 as isize, clip_c1 as isize);
            let r0_i = (((tmn[1] as f64 - min_y) * inv_sy - 1e-5).ceil() as isize)
                .clamp(clip_r0 as isize, clip_r1 as isize);
            let r1_i = (((tmx[1] as f64 - min_y) * inv_sy + 1e-5).floor() as isize)
                .clamp(clip_r0 as isize, clip_r1 as isize);

            if c1_i < c0_i || r1_i < r0_i {
                continue;
            }

            let v0 = self.v0[t];
            let v0x = v0[0] as f64;
            let v0y = v0[1] as f64;
            let v0z = v0[2] as f64;

            for gr in (r0_i as usize)..=(r1_i as usize) {
                let py = min_y + (gr as f64) * step_y;
                let dy = py - v0y;
                let row_off = gr * grid_width;
                for gc in (c0_i as usize)..=(c1_i as usize) {
                    let px = min_x + (gc as f64) * step_x;
                    let dx = px - v0x;
                    let u = (dx * e2y - dy * e2x) * inv_det;
                    if u < -1e-4 {
                        continue;
                    }
                    let v = (e1x * dy - e1y * dx) * inv_det;
                    if v < -1e-4 || u + v > 1.0 + 1e-4 {
                        continue;
                    }
                    let pz = v0z + u * e1z + v * e2z;
                    let cell = &mut z_grid[row_off + gc];
                    if pz > *cell {
                        *cell = pz;
                    }
                }
            }
        }
    }
}
