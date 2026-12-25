//! Watertight voxel-barrier grid, Cyrus-Beck solid clipping, and active cordon parser
//! supporting [`crate::voxel_seal`].

use glam::DVec3;

use crate::csg::block_has_displacement;
use crate::disp_water::is_water_material;
use crate::geometry::Aabb;
use crate::model::{Block, Map};

pub(crate) const CELL_STEPS: &[f64] = &[16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0];
pub(crate) const MAX_CELL_FALLBACK_HU: f64 = 1024.0;
pub(crate) const GRID_JITTER: DVec3 = DVec3::new(0.37, 0.41, 0.43);
pub(crate) const PLANE_EPS: f64 = 1e-4;

const NON_SEALING_TOOLS: &[&str] = &[
    "toolshint",
    "toolsskip",
    "toolstrigger",
    "toolsclip",
    "toolsplayerclip",
    "toolsnpcclip",
    "toolsblockbullets",
    "toolsblocklight",
    "toolsblocklos",
    "toolsoccluder",
    "toolsinvisible",
    "toolsinvisibleladder",
    "toolsfog",
    "toolsareaportal",
];

#[derive(Clone)]
pub(crate) struct SealingSolid {
    pub bounds: Aabb,
    pub planes: Vec<(DVec3, f64)>,
    pub is_aabb: bool,
}

pub(crate) struct VoxelGrid {
    origin: DVec3,
    pub cell: f64,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    block_x: Vec<u8>,
    block_y: Vec<u8>,
    block_z: Vec<u8>,
}

impl VoxelGrid {
    pub(crate) fn new(bounds: Aabb, cell: f64) -> Self {
        let pad = 2.0 * cell;
        let origin = bounds.min - DVec3::splat(pad) + GRID_JITTER;
        let span = (bounds.max + DVec3::splat(pad) + GRID_JITTER) - origin;
        let nx = ((span.x / cell).ceil() as usize).max(5);
        let ny = ((span.y / cell).ceil() as usize).max(5);
        let nz = ((span.z / cell).ceil() as usize).max(5);
        let total = nx * ny * nz;
        Self {
            origin,
            cell,
            nx,
            ny,
            nz,
            block_x: vec![0; total],
            block_y: vec![0; total],
            block_z: vec![0; total],
        }
    }

    #[inline]
    pub(crate) fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }

    #[inline]
    pub(crate) fn coords(&self, index: usize) -> (usize, usize, usize) {
        let nxy = self.nx * self.ny;
        let iz = index / nxy;
        let rem = index - iz * nxy;
        let iy = rem / self.nx;
        let ix = rem - iy * self.nx;
        (ix, iy, iz)
    }

    #[inline]
    pub(crate) fn center(&self, ix: usize, iy: usize, iz: usize) -> DVec3 {
        self.origin + DVec3::new(ix as f64 + 0.5, iy as f64 + 0.5, iz as f64 + 0.5) * self.cell
    }

    pub(crate) fn world_to_voxel(&self, p: DVec3) -> Option<(usize, usize, usize)> {
        let rel = (p - self.origin) / self.cell;
        if rel.x < 0.0 || rel.y < 0.0 || rel.z < 0.0 {
            return None;
        }
        let (ix, iy, iz) = (rel.x as usize, rel.y as usize, rel.z as usize);
        (ix < self.nx && iy < self.ny && iz < self.nz).then_some((ix, iy, iz))
    }

    pub(crate) fn rasterize(&mut self, solid: &SealingSolid) {
        let pad = 1.5 * self.cell;
        let lo = (solid.bounds.min - DVec3::splat(pad) - self.origin) / self.cell;
        let hi = (solid.bounds.max + DVec3::splat(pad) - self.origin) / self.cell;
        let ix0 = lo.x.floor().max(0.0) as usize;
        let iy0 = lo.y.floor().max(0.0) as usize;
        let iz0 = lo.z.floor().max(0.0) as usize;
        let ix1 = (hi.x.ceil().max(0.0) as usize).min(self.nx - 1);
        let iy1 = (hi.y.ceil().max(0.0) as usize).min(self.ny - 1);
        let iz1 = (hi.z.ceil().max(0.0) as usize).min(self.nz - 1);
        if ix0 > ix1 || iy0 > iy1 || iz0 > iz1 {
            return;
        }
        let dx = DVec3::new(self.cell, 0.0, 0.0);
        let dy = DVec3::new(0.0, self.cell, 0.0);
        let dz = DVec3::new(0.0, 0.0, self.cell);
        for iz in iz0..=iz1 {
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    let i = self.idx(ix, iy, iz);
                    let c = self.center(ix, iy, iz);
                    if ix + 1 < self.nx && self.block_x[i] == 0 && segment_hits(c, c + dx, solid) {
                        self.block_x[i] = 1;
                    }
                    if iy + 1 < self.ny && self.block_y[i] == 0 && segment_hits(c, c + dy, solid) {
                        self.block_y[i] = 1;
                    }
                    if iz + 1 < self.nz && self.block_z[i] == 0 && segment_hits(c, c + dz, solid) {
                        self.block_z[i] = 1;
                    }
                }
            }
        }
    }

    pub(crate) fn push_open_neighbors(&self, cur: usize, out: &mut [usize; 6]) -> usize {
        let (ix, iy, iz) = self.coords(cur);
        let mut n = 0;
        if ix + 1 < self.nx && self.block_x[cur] == 0 {
            out[n] = cur + 1;
            n += 1;
        }
        if ix > 0 && self.block_x[cur - 1] == 0 {
            out[n] = cur - 1;
            n += 1;
        }
        if iy + 1 < self.ny && self.block_y[cur] == 0 {
            out[n] = cur + self.nx;
            n += 1;
        }
        if iy > 0 && self.block_y[cur - self.nx] == 0 {
            out[n] = cur - self.nx;
            n += 1;
        }
        let nxy = self.nx * self.ny;
        if iz + 1 < self.nz && self.block_z[cur] == 0 {
            out[n] = cur + nxy;
            n += 1;
        }
        if iz > 0 && self.block_z[cur - nxy] == 0 {
            out[n] = cur - nxy;
            n += 1;
        }
        n
    }
}

pub(crate) fn sealing_solid_from_world_block(block: &Block) -> Option<SealingSolid> {
    if block_has_displacement(block)
        || block.faces.is_empty()
        || block
            .faces
            .iter()
            .any(|f| is_non_sealing_tool(&f.material) || is_water_material(&f.material))
    {
        return None;
    }
    solid_from_block_unfiltered(block)
}

pub(crate) fn solid_from_block_unfiltered(block: &Block) -> Option<SealingSolid> {
    let rec = block.reconstruct().ok()?;
    let is_aabb = rec.faces.len() == 6
        && rec
            .faces
            .iter()
            .all(|f| f.normal_out.abs().max_element() > 1.0 - 1e-5);
    let planes = rec
        .faces
        .iter()
        .filter_map(|f| Some((f.normal_out, f.normal_out.dot(*f.vertices.first()?))))
        .collect();
    Some(SealingSolid {
        bounds: rec.bounds,
        planes,
        is_aabb,
    })
}

fn is_non_sealing_tool(material: &str) -> bool {
    let norm = material.trim().replace('\\', "/").to_ascii_lowercase();
    let trimmed = norm.trim_start_matches('/');
    let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
    NON_SEALING_TOOLS
        .iter()
        .any(|&tool| base == tool || base.starts_with(tool))
}

pub(crate) fn choose_cell(span: DVec3, max_voxels: usize) -> f64 {
    let fits = |c: f64| -> bool {
        let nx = ((span.x / c).ceil() as usize).saturating_add(5);
        let ny = ((span.y / c).ceil() as usize).saturating_add(5);
        let nz = ((span.z / c).ceil() as usize).saturating_add(5);
        nx.saturating_mul(ny).saturating_mul(nz) <= max_voxels
    };
    for &c in CELL_STEPS {
        if fits(c) {
            return c;
        }
    }
    let mut c = 128.0;
    while c < MAX_CELL_FALLBACK_HU && !fits(c) {
        c *= 1.25;
    }
    c
}

pub(crate) fn union_solid_bounds(solids: &[SealingSolid]) -> Option<Aabb> {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for s in solids {
        min = min.min(s.bounds.min);
        max = max.max(s.bounds.max);
    }
    (!solids.is_empty() && min.is_finite() && max.is_finite()).then_some(Aabb { min, max })
}

#[inline]
pub(crate) fn aabb_contains(a: Aabb, p: DVec3) -> bool {
    p.x >= a.min.x - PLANE_EPS
        && p.x <= a.max.x + PLANE_EPS
        && p.y >= a.min.y - PLANE_EPS
        && p.y <= a.max.y + PLANE_EPS
        && p.z >= a.min.z - PLANE_EPS
        && p.z <= a.max.z + PLANE_EPS
}

#[inline]
pub(crate) fn aabb_overlaps_pad(a: Aabb, b: Aabb, pad: f64) -> bool {
    a.min.x <= b.max.x + pad
        && a.max.x >= b.min.x - pad
        && a.min.y <= b.max.y + pad
        && a.max.y >= b.min.y - pad
        && a.min.z <= b.max.z + pad
        && a.max.z >= b.min.z - pad
}

pub(crate) fn point_inside(p: DVec3, solid: &SealingSolid) -> bool {
    if !aabb_contains(solid.bounds, p) {
        return false;
    }
    solid.is_aabb || solid.planes.iter().all(|&(n, d)| n.dot(p) <= d + PLANE_EPS)
}

fn segment_hits(p0: DVec3, p1: DVec3, solid: &SealingSolid) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let dir = p1 - p0;
    for axis in 0..3 {
        let (orig, d) = (p0[axis], dir[axis]);
        let (lo, hi) = (
            solid.bounds.min[axis] - PLANE_EPS,
            solid.bounds.max[axis] + PLANE_EPS,
        );
        if d.abs() < 1e-12 {
            if orig < lo || orig > hi {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let (ta, tb) = ((lo - orig) * inv, (hi - orig) * inv);
            t0 = t0.max(ta.min(tb));
            t1 = t1.min(ta.max(tb));
            if t0 > t1 + 1e-9 {
                return false;
            }
        }
    }
    if solid.is_aabb {
        return true;
    }
    let (mut ct0, mut ct1) = (t0, t1);
    for &(n, d) in &solid.planes {
        let num = d + PLANE_EPS - n.dot(p0);
        let denom = n.dot(dir);
        if denom.abs() < 1e-12 {
            if num < 0.0 {
                return false;
            }
        } else {
            let t = num / denom;
            if denom > 0.0 {
                ct1 = ct1.min(t);
            } else {
                ct0 = ct0.max(t);
            }
            if ct0 > ct1 + 1e-9 {
                return false;
            }
        }
    }
    ct0 <= ct1 + 1e-9
}

pub(crate) fn simplify_polyline(pts: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    let mut dedup: Vec<[f64; 3]> = Vec::with_capacity(pts.len());
    for p in pts {
        let pv = DVec3::from_array(p);
        if dedup
            .last()
            .is_none_or(|&last| DVec3::from_array(last).distance_squared(pv) > 1e-6)
        {
            dedup.push(p);
        }
    }
    if dedup.len() <= 2 {
        return dedup;
    }
    let mut out = Vec::with_capacity(dedup.len());
    out.push(dedup[0]);
    for w in dedup.windows(3) {
        let (a, b, c) = (
            DVec3::from_array(w[0]),
            DVec3::from_array(w[1]),
            DVec3::from_array(w[2]),
        );
        let d0 = (b - a).normalize_or_zero();
        let d1 = (c - b).normalize_or_zero();
        if d0.cross(d1).length_squared() > 1e-8 || d0.dot(d1) <= 0.0 {
            out.push(w[1]);
        }
    }
    out.push(*dedup.last().expect("len > 2"));
    out
}

pub(crate) fn append_cordon_slabs(solids: &mut Vec<SealingSolid>, c: Aabb, t: f64) {
    let push_box = |solids: &mut Vec<SealingSolid>, min: DVec3, max: DVec3| {
        solids.push(SealingSolid {
            bounds: Aabb { min, max },
            planes: Vec::new(),
            is_aabb: true,
        });
    };
    let (lo, hi) = (c.min, c.max);
    push_box(
        solids,
        DVec3::new(lo.x - t, lo.y - t, lo.z - t),
        DVec3::new(lo.x, hi.y + t, hi.z + t),
    );
    push_box(
        solids,
        DVec3::new(hi.x, lo.y - t, lo.z - t),
        DVec3::new(hi.x + t, hi.y + t, hi.z + t),
    );
    push_box(
        solids,
        DVec3::new(lo.x - t, lo.y - t, lo.z - t),
        DVec3::new(hi.x + t, lo.y, hi.z + t),
    );
    push_box(
        solids,
        DVec3::new(lo.x - t, hi.y, lo.z - t),
        DVec3::new(hi.x + t, hi.y + t, hi.z + t),
    );
    push_box(
        solids,
        DVec3::new(lo.x - t, lo.y - t, lo.z - t),
        DVec3::new(hi.x + t, hi.y + t, lo.z),
    );
    push_box(
        solids,
        DVec3::new(lo.x - t, lo.y - t, hi.z),
        DVec3::new(hi.x + t, hi.y + t, hi.z + t),
    );
}

pub(crate) fn active_cordon_bounds(map: &Map) -> Option<Aabb> {
    if let Some(raw) = map.vmf_extra.cordon_raw.as_deref()
        && let Some(bb) = parse_active_cordon(raw)
    {
        return Some(bb);
    }
    map.vmf_extra
        .cordons_raw
        .as_deref()
        .and_then(parse_active_cordon)
}

fn parse_active_cordon(raw: &str) -> Option<Aabb> {
    let (mut depth, mut root_active) = (0usize, None);
    let (mut root_min, mut root_max) = (None, None);
    let mut subs: Vec<(bool, Option<DVec3>, Option<DVec3>)> = Vec::new();
    let mut cur: Option<(bool, Option<DVec3>, Option<DVec3>)> = None;
    for line in raw.lines().map(str::trim) {
        if line == "{" {
            depth += 1;
            if depth == 2 {
                cur = Some((false, None, None));
            }
            continue;
        }
        if line == "}" {
            if depth == 2
                && let Some(sub) = cur.take()
            {
                subs.push(sub);
            }
            depth = depth.saturating_sub(1);
            continue;
        }
        let Some((k, v)) = parse_quoted_pair(line) else {
            continue;
        };
        if depth <= 1 {
            if k.eq_ignore_ascii_case("active") {
                root_active = Some(v.trim() == "1");
            } else if k.eq_ignore_ascii_case("mins") {
                root_min = parse_paren_vec3(v);
            } else if k.eq_ignore_ascii_case("maxs") {
                root_max = parse_paren_vec3(v);
            }
        } else if let Some(sub) = cur.as_mut() {
            if depth == 2 && k.eq_ignore_ascii_case("active") {
                sub.0 = v.trim() == "1";
            } else if k.eq_ignore_ascii_case("mins") && sub.1.is_none() {
                sub.1 = parse_paren_vec3(v);
            } else if k.eq_ignore_ascii_case("maxs") && sub.2.is_none() {
                sub.2 = parse_paren_vec3(v);
            }
        }
    }
    let valid = |a: Option<DVec3>, b: Option<DVec3>| -> Option<Aabb> {
        let (p0, p1) = (a?, b?);
        let (min, max) = (p0.min(p1), p0.max(p1));
        ((max.x - min.x) >= 16.0 && (max.y - min.y) >= 16.0 && (max.z - min.z) >= 16.0)
            .then_some(Aabb { min, max })
    };
    if !subs.is_empty() {
        return root_active.unwrap_or(true).then(|| {
            subs.into_iter()
                .filter(|(on, _, _)| *on)
                .find_map(|(_, a, b)| valid(a, b))
        })?;
    }
    root_active
        .unwrap_or(false)
        .then(|| valid(root_min, root_max))?
}

fn parse_quoted_pair(line: &str) -> Option<(&str, &str)> {
    let s1 = line.find('"')?;
    let r1 = &line[s1 + 1..];
    let e1 = r1.find('"')?;
    let r2 = &r1[e1 + 1..];
    let s2 = r2.find('"')?;
    let r3 = &r2[s2 + 1..];
    let e2 = r3.find('"')?;
    Some((&r1[..e1], &r3[..e2]))
}

fn parse_paren_vec3(raw: &str) -> Option<DVec3> {
    let mut it = raw
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split_whitespace();
    let v = DVec3::new(
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
    );
    v.is_finite().then_some(v)
}
