//! Typed `f64` Valve Source Engine displacement grid (`Power 2/3/4`, `5×5` / `9×9` / `17×17`).

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::error::GeometryError;

const MIN_POWER: u8 = 2;
const MAX_POWER: u8 = 4;
const ZERO_CLEAN_EPS: f64 = 1e-12;
const DISP_EPS: f64 = 1e-9;

/// Canonical Source Engine displacement patch stored on a brush `Face`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplacementGrid {
    pub power: u8,
    pub start_pos: [f64; 3],
    pub elevation: f64,
    pub subdiv: bool,
    #[serde(default)]
    pub flags: u32,
    pub normals: Vec<[f64; 3]>,
    pub distances: Vec<f64>,
    pub offsets: Vec<[f64; 3]>,
    pub offset_normals: Vec<[f64; 3]>,
    pub alphas: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triangle_tags: Vec<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_verts: Option<[i32; 10]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_vmf_blocks: Vec<String>,
}

impl DisplacementGrid {
    /// Constructs a flat displacement grid with unit `+Z` normals and `allowed_verts = [-1; 10]`.
    pub fn flat(power: u8, start_pos: [f64; 3]) -> Result<Self, GeometryError> {
        validate_power(power)?;
        if !DVec3::from_array(start_pos).is_finite() {
            return Err(GeometryError::DegenerateBounds);
        }
        let n = side_for_power(power).pow(2);
        Ok(Self {
            power,
            start_pos: clean_vec3(start_pos),
            elevation: 0.0,
            subdiv: false,
            flags: 0,
            normals: vec![[0.0, 0.0, 1.0]; n],
            distances: vec![0.0; n],
            offsets: vec![[0.0, 0.0, 0.0]; n],
            offset_normals: vec![[0.0, 0.0, 1.0]; n],
            alphas: vec![0.0; n],
            triangle_tags: Vec::new(),
            allowed_verts: Some([-1; 10]),
            extra_vmf_blocks: Vec::new(),
        })
    }

    /// Constructs a grid from row-major world `Z` heights and `0..=255` alphas relative to `base_z`.
    pub fn from_height_grid(
        power: u8,
        start_pos: [f64; 3],
        base_z: f64,
        heights_z: &[f64],
        alphas: &[f32],
    ) -> Result<Self, GeometryError> {
        let mut grid = Self::flat(power, start_pos)?;
        let n = grid.vertex_count();
        if !base_z.is_finite() || heights_z.len() != n || alphas.len() != n {
            return Err(GeometryError::DegenerateBounds);
        }
        for i in 0..n {
            let z = heights_z[i];
            if !z.is_finite() {
                return Err(GeometryError::DegenerateBounds);
            }
            let dz = z - base_z;
            grid.normals[i] = if dz >= 0.0 {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, -1.0]
            };
            grid.distances[i] = clean_f64(dz.abs());
            grid.alphas[i] = clean_alpha(alphas[i]);
        }
        Ok(grid)
    }

    #[inline]
    pub fn side(&self) -> usize {
        side_for_power(self.power.min(MAX_POWER))
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        let s = self.side();
        s * s
    }

    #[inline]
    pub fn idx(&self, r: usize, c: usize) -> usize {
        r * self.side() + c
    }

    /// Validates `power`, array lengths, and finiteness of all stored numeric values.
    pub fn validate(&self) -> Result<(), GeometryError> {
        validate_power(self.power)?;
        let s = self.side();
        let n = s * s;
        let tags_ok =
            self.triangle_tags.is_empty() || self.triangle_tags.len() == 2 * (s - 1) * (s - 1);
        let len_ok = self.normals.len() == n
            && self.distances.len() == n
            && self.offsets.len() == n
            && self.offset_normals.len() == n
            && self.alphas.len() == n
            && tags_ok;
        let vecs_ok = |vs: &[[f64; 3]]| vs.iter().all(|&v| DVec3::from_array(v).is_finite());
        let fin_ok = DVec3::from_array(self.start_pos).is_finite()
            && self.elevation.is_finite()
            && vecs_ok(&self.normals)
            && vecs_ok(&self.offsets)
            && vecs_ok(&self.offset_normals)
            && self.distances.iter().all(|d| d.is_finite())
            && self.alphas.iter().all(|a| a.is_finite());
        if len_ok && fin_ok {
            Ok(())
        } else {
            Err(GeometryError::DegenerateBounds)
        }
    }

    /// Evaluates `(positions, base_positions)` using exact Hammer/VBSP corner orientation.
    pub fn eval_world_positions(
        &self,
        quad_ccw: &[DVec3],
        face_normal: DVec3,
    ) -> Option<(Vec<DVec3>, Vec<DVec3>)> {
        if !(MIN_POWER..=MAX_POWER).contains(&self.power) {
            return None;
        }
        let s = self.side();
        let n = s * s;
        if self.normals.len() != n || self.distances.len() != n || self.offsets.len() != n {
            return None;
        }
        let quad = reduce_face_to_quad_ccw(quad_ccw)?;
        let sp = DVec3::from_array(self.start_pos);
        let s0 = if sp.is_finite() {
            (0..4)
                .min_by(|&a, &b| {
                    (quad[a] - sp)
                        .length_squared()
                        .total_cmp(&(quad[b] - sp).length_squared())
                })
                .unwrap_or(0)
        } else {
            0
        };
        let (v0, v1, v2, v3) = (
            quad[s0],
            quad[(s0 + 1) % 4],
            quad[(s0 + 2) % 4],
            quad[(s0 + 3) % 4],
        );
        let elev_vec = sanitize_face_normal(face_normal) * finite_or_zero(self.elevation);
        let inv = 1.0 / ((s - 1) as f64);
        let (mut pos, mut base) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for r in 0..s {
            let vt = (r as f64) * inv;
            for c in 0..s {
                let ut = (c as f64) * inv;
                let i = r * s + c;
                let bp = v0.lerp(v1, ut).lerp(v3.lerp(v2, ut), vt);
                let p = bp
                    + elev_vec
                    + DVec3::from_array(self.normals[i]) * self.distances[i]
                    + DVec3::from_array(self.offsets[i]);
                base.push(bp);
                pos.push(if p.is_finite() { p } else { bp });
            }
        }
        Some((pos, base))
    }

    /// Writes `(normal, distance, offset)` for vertex `(r, c)` so it lands at `target_world_pos`.
    pub fn set_vertex_world_pos(
        &mut self,
        r: usize,
        c: usize,
        base_pos: DVec3,
        face_normal: DVec3,
        target_world_pos: DVec3,
    ) {
        let s = self.side();
        let i = r * s + c;
        if r >= s
            || c >= s
            || i >= self
                .normals
                .len()
                .min(self.distances.len())
                .min(self.offsets.len())
            || !base_pos.is_finite()
            || !target_world_pos.is_finite()
        {
            return;
        }
        let d = target_world_pos
            - base_pos
            - sanitize_face_normal(face_normal) * finite_or_zero(self.elevation);
        let len = d.length();
        if len.is_finite() && len > DISP_EPS && d.is_finite() {
            self.normals[i] = clean_vec3((d / len).to_array());
            self.distances[i] = clean_f64(len);
        } else {
            self.normals[i] = [0.0, 0.0, 1.0];
            self.distances[i] = 0.0;
        }
        self.offsets[i] = [0.0, 0.0, 0.0];
    }

    /// Translates `start_pos` in world Hammer Units by `delta`.
    pub fn translate(&mut self, delta: DVec3) {
        if delta.is_finite() && delta.length_squared() >= 1e-18 {
            self.start_pos = clean_vec3((DVec3::from_array(self.start_pos) + delta).to_array());
        }
    }

    /// Rotates `start_pos` around `pivot` and all directional vector grids by `quat`.
    pub fn rotate(&mut self, pivot: DVec3, quat: DQuat) {
        if !pivot.is_finite() || !quat.is_finite() {
            return;
        }
        self.start_pos =
            clean_vec3((pivot + quat * (DVec3::from_array(self.start_pos) - pivot)).to_array());
        for grid in [
            &mut self.normals,
            &mut self.offsets,
            &mut self.offset_normals,
        ] {
            for v in grid.iter_mut() {
                *v = clean_vec3((quat * DVec3::from_array(*v)).to_array());
            }
        }
    }

    /// Mirrors across `(pivot, unit_axis)` and transposes all grids and `triangle_tags` so CCW
    /// corner reversal preserves every displaced 3D vertex identically.
    pub fn flip(&mut self, pivot: DVec3, unit_axis: DVec3) {
        let len = unit_axis.length();
        if !pivot.is_finite() || !unit_axis.is_finite() || !len.is_finite() || len < DISP_EPS {
            return;
        }
        let unit = unit_axis / len;
        let reflect = |v: DVec3| v - unit * (2.0 * v.dot(unit));
        self.start_pos =
            clean_vec3((pivot + reflect(DVec3::from_array(self.start_pos) - pivot)).to_array());
        for grid in [
            &mut self.normals,
            &mut self.offsets,
            &mut self.offset_normals,
        ] {
            for v in grid.iter_mut() {
                *v = clean_vec3(reflect(DVec3::from_array(*v)).to_array());
            }
        }
        let s = self.side();
        if self.normals.len() == s * s {
            transpose_square(&mut self.normals, s);
            transpose_square(&mut self.distances, s);
            transpose_square(&mut self.offsets, s);
            transpose_square(&mut self.offset_normals, s);
            transpose_square(&mut self.alphas, s);
        }
        let cells = s.saturating_sub(1);
        if cells > 0 && self.triangle_tags.len() == 2 * cells * cells {
            let mut out = vec![0u16; self.triangle_tags.len()];
            for r in 0..cells {
                for c in 0..cells {
                    let (src, dst) = ((r * cells + c) * 2, (c * cells + r) * 2);
                    let swap = usize::from(((r + c) & 1) == 0);
                    out[dst] = self.triangle_tags[src + swap];
                    out[dst + 1] = self.triangle_tags[src + (1 - swap)];
                }
            }
            self.triangle_tags = out;
        }
    }

    /// Returns a canonicalized copy (`-0.0 -> 0.0`, non-finite clamped, `alphas` in `0..=255`).
    pub fn normalized(&self) -> Self {
        let nv = |v: &[f64; 3], fb| {
            if DVec3::from_array(*v).is_finite() {
                clean_vec3(*v)
            } else {
                fb
            }
        };
        Self {
            power: self.power,
            start_pos: nv(&self.start_pos, [0.0; 3]),
            elevation: clean_f64(finite_or_zero(self.elevation)),
            subdiv: self.subdiv,
            flags: self.flags,
            normals: self
                .normals
                .iter()
                .map(|v| nv(v, [0.0, 0.0, 1.0]))
                .collect(),
            distances: self
                .distances
                .iter()
                .map(|&d| clean_f64(finite_or_zero(d)))
                .collect(),
            offsets: self.offsets.iter().map(|v| nv(v, [0.0; 3])).collect(),
            offset_normals: self
                .offset_normals
                .iter()
                .map(|v| nv(v, [0.0, 0.0, 1.0]))
                .collect(),
            alphas: self.alphas.iter().map(|&a| clean_alpha(a)).collect(),
            triangle_tags: self.triangle_tags.clone(),
            allowed_verts: self.allowed_verts,
            extra_vmf_blocks: self.extra_vmf_blocks.clone(),
        }
    }

    /// Feeds canonicalized binary contents into a streaming hash sink.
    pub fn content_hash_into(&self, hasher: &mut dyn FnMut(&[u8])) {
        let g = self.normalized();
        hasher(&[g.power, u8::from(g.subdiv)]);
        hash_v3(hasher, g.start_pos);
        hash_f64(hasher, g.elevation);
        hasher(&g.flags.to_le_bytes());
        hash_v3s(hasher, &g.normals);
        hasher(&(g.distances.len() as u64).to_le_bytes());
        g.distances.iter().for_each(|&d| hash_f64(hasher, d));
        hash_v3s(hasher, &g.offsets);
        hash_v3s(hasher, &g.offset_normals);
        hasher(&(g.alphas.len() as u64).to_le_bytes());
        g.alphas
            .iter()
            .for_each(|&a| hasher(&(if a == 0.0 { 0.0 } else { a }).to_le_bytes()));
        hasher(&(g.triangle_tags.len() as u64).to_le_bytes());
        g.triangle_tags
            .iter()
            .for_each(|&t| hasher(&t.to_le_bytes()));
        match g.allowed_verts {
            Some(av) => {
                hasher(&[1]);
                av.iter().for_each(|&v| hasher(&v.to_le_bytes()));
            }
            None => hasher(&[0]),
        }
        hasher(&(g.extra_vmf_blocks.len() as u64).to_le_bytes());
        for blk in &g.extra_vmf_blocks {
            hasher(&(blk.len() as u64).to_le_bytes());
            hasher(blk.as_bytes());
        }
    }
}

/// Reduces a CCW polygon (`>= 4` vertices) to its 4 sharpest quad corners (`Preview = Export`).
pub fn reduce_face_to_quad_ccw(verts: &[DVec3]) -> Option<[DVec3; 4]> {
    if verts.len() < 4 {
        return None;
    }
    if verts.len() == 4 {
        return Some([verts[0], verts[1], verts[2], verts[3]]);
    }
    let n = verts.len();
    let mut scored: Vec<(usize, f64)> = (0..n)
        .map(|i| {
            let e0 = (verts[i] - verts[(i + n - 1) % n]).normalize_or_zero();
            let e1 = (verts[(i + 1) % n] - verts[i]).normalize_or_zero();
            (i, e0.dot(e1))
        })
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut kept: Vec<usize> = scored.into_iter().take(4).map(|(i, _)| i).collect();
    kept.sort_unstable();
    Some([
        verts[kept[0]],
        verts[kept[1]],
        verts[kept[2]],
        verts[kept[3]],
    ])
}

#[inline]
pub(crate) fn side_for_power(power: u8) -> usize {
    (1usize << power) + 1
}
#[inline]
pub(crate) fn validate_power(power: u8) -> Result<(), GeometryError> {
    if (MIN_POWER..=MAX_POWER).contains(&power) {
        Ok(())
    } else {
        Err(GeometryError::DegenerateBounds)
    }
}
#[inline]
pub(crate) fn sanitize_face_normal(n: DVec3) -> DVec3 {
    let u = n.normalize_or_zero();
    if u.length_squared() > 0.25 {
        u
    } else {
        DVec3::Z
    }
}
#[inline]
pub(crate) fn clean_f64(v: f64) -> f64 {
    if v.abs() < ZERO_CLEAN_EPS { 0.0 } else { v }
}
#[inline]
pub(crate) fn clean_vec3(v: [f64; 3]) -> [f64; 3] {
    [clean_f64(v[0]), clean_f64(v[1]), clean_f64(v[2])]
}
#[inline]
pub(crate) fn clean_alpha(a: f32) -> f32 {
    if !a.is_finite() {
        0.0
    } else {
        let c = a.clamp(0.0, 255.0);
        if c == 0.0 { 0.0 } else { c }
    }
}
#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}
fn transpose_square<T>(grid: &mut [T], side: usize) {
    for r in 0..side {
        for c in (r + 1)..side {
            grid.swap(r * side + c, c * side + r);
        }
    }
}
#[inline]
fn hash_f64(h: &mut dyn FnMut(&[u8]), v: f64) {
    h(&(if v == 0.0 { 0.0 } else { v }).to_le_bytes());
}
#[inline]
fn hash_v3(h: &mut dyn FnMut(&[u8]), v: [f64; 3]) {
    v.into_iter().for_each(|c| hash_f64(h, c));
}
fn hash_v3s(h: &mut dyn FnMut(&[u8]), vs: &[[f64; 3]]) {
    h(&(vs.len() as u64).to_le_bytes());
    vs.iter().for_each(|&v| hash_v3(h, v));
}
