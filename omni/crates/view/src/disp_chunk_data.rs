//! CPU tile metadata, border-seam smoothing index, vertex packing, and topology hashing
//! supporting `DispChunkStore`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Aabb, Block, DisplacementGrid, Map, UvAxis, reduce_face_to_quad_ccw};

use crate::displacement::{
    ParsedDispGrid, append_disp_grid_edges, compute_uv_axes, effective_displacement,
    make_disp_vertex, triangulate_displacement_grid,
};
use crate::displacement_seams::{
    SeamKey, append_displacement_face_glow, for_each_border_vertex, quantize_seam_key,
};
use crate::gpu_buffers::align_up_u64;
use crate::mesh::SelectionState;
use crate::overlays::append_selection_cage;
use crate::textures::{DEFAULT_TEXTURE_SIZE, canonical_material_key};
use crate::vertex::{LineVertex, SolidVertex};

#[derive(Debug, Clone)]
pub(crate) struct DispGpuBatch {
    pub mat_key: String,
    pub blend_index: u32,
    pub first_index: u32,
    pub index_count: u32,
}

pub(crate) struct DispTile {
    pub block_id: String,
    pub entity_idx: Option<usize>,
    pub block_idx: usize,
    pub face_index: usize,
    pub quad_ccw: [DVec3; 4],
    pub face_normal: DVec3,
    pub u_axis: UvAxis,
    pub v_axis: UvAxis,
    pub mat_key: String,
    pub tex_dims: [u32; 2],
    pub tint: [f32; 4],
    pub outline_col: Option<[f32; 4]>,
    pub block_selected: bool,
    pub face_selected: bool,
    /// Strong clone guarantees zero ABA address reuse during `Arc::ptr_eq` change detection.
    pub disp_arc: Arc<DisplacementGrid>,
    pub power: u8,
    pub vertex_offset: u32,
    pub wire_offset: u32,
    pub grid: ParsedDispGrid,
    pub border_keys: Vec<(u16, SeamKey)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_block_tiles(
    block: &Block,
    entity_idx: Option<usize>,
    block_idx: usize,
    block_selected: bool,
    outline_col: Option<[f32; 4]>,
    selection: &SelectionState,
    overrides: &BTreeMap<(String, usize), Arc<DisplacementGrid>>,
    tex_dims_map: &BTreeMap<String, [u32; 2]>,
    out: &mut Vec<DispTile>,
) {
    let Ok(rec) = block.reconstruct() else {
        return;
    };
    let tint = if block_selected {
        [0.97, 0.985, 1.0, 1.0]
    } else {
        [1.0, 1.0, 1.0, 1.0]
    };
    for rface in &rec.faces {
        let Some(src_face) = block.faces.get(rface.face_index) else {
            continue;
        };
        let Some(disp) = effective_displacement(&block.id, rface.face_index, src_face, overrides)
        else {
            continue;
        };
        let Some(quad_ccw) = reduce_face_to_quad_ccw(&rface.vertices) else {
            continue;
        };
        let Some(grid) = triangulate_displacement_grid(disp, &quad_ccw, rface.normal_out) else {
            continue;
        };
        let mat_key = canonical_material_key(&src_face.material);
        let tex_dims = tex_dims_map
            .get(&mat_key)
            .copied()
            .unwrap_or(DEFAULT_TEXTURE_SIZE);
        let face_selected = selection
            .selected_faces
            .contains(&(block.id.clone(), rface.face_index));
        out.push(DispTile {
            block_id: block.id.clone(),
            entity_idx,
            block_idx,
            face_index: rface.face_index,
            quad_ccw,
            face_normal: rface.normal_out,
            u_axis: src_face.u_axis,
            v_axis: src_face.v_axis,
            mat_key,
            tex_dims,
            tint,
            outline_col,
            block_selected,
            face_selected,
            disp_arc: Arc::clone(disp),
            power: disp.power,
            vertex_offset: 0,
            wire_offset: 0,
            grid,
            border_keys: Vec::new(),
        });
    }
}

pub(crate) fn resolve_tile_arc<'a>(
    tile: &DispTile,
    map: &'a Map,
    overrides: &'a BTreeMap<(String, usize), Arc<DisplacementGrid>>,
) -> Option<&'a Arc<DisplacementGrid>> {
    let block = match tile.entity_idx {
        None => map.blocks.get(tile.block_idx)?,
        Some(ei) => map.entities.get(ei)?.blocks.get(tile.block_idx)?,
    };
    let face = block.faces.get(tile.face_index)?;
    effective_displacement(&tile.block_id, tile.face_index, face, overrides)
}

pub(crate) fn register_tile_borders(
    ti: usize,
    tile: &mut DispTile,
    border_index: &mut BTreeMap<SeamKey, Vec<(usize, u16)>>,
    keys_out: &mut BTreeSet<SeamKey>,
) {
    for_each_border_vertex(tile.grid.side, |vi| {
        let p = tile.grid.positions[vi];
        if p.is_finite() {
            let key = quantize_seam_key(p);
            let vi16 = vi as u16;
            tile.border_keys.push((vi16, key));
            border_index.entry(key).or_default().push((ti, vi16));
            keys_out.insert(key);
        }
    });
}

pub(crate) fn remove_border_entry(
    border_index: &mut BTreeMap<SeamKey, Vec<(usize, u16)>>,
    key: SeamKey,
    entry: (usize, u16),
) {
    if let Some(list) = border_index.get_mut(&key) {
        if let Some(pos) = list.iter().position(|&x| x == entry) {
            list.swap_remove(pos);
        }
        if list.is_empty() {
            border_index.remove(&key);
        }
    }
}

pub(crate) fn smooth_seam_keys(
    tiles: &mut [DispTile],
    border_index: &BTreeMap<SeamKey, Vec<(usize, u16)>>,
    keys: &BTreeSet<SeamKey>,
) -> BTreeSet<usize> {
    let mut touched = BTreeSet::new();
    for key in keys {
        let Some(members) = border_index.get(key) else {
            continue;
        };
        let mut sum = DVec3::ZERO;
        for &(ti, vi) in members {
            let rn = tiles[ti].grid.raw_area_normals[vi as usize];
            if rn.is_finite() {
                sum += rn;
            }
        }
        let len = sum.length();
        let unit = (len > 1e-8 && sum.is_finite()).then_some(sum / len);
        for &(ti, vi) in members {
            if let Some(n) = unit {
                tiles[ti].grid.normals[vi as usize] = n;
            }
            touched.insert(ti);
        }
    }
    touched
}

pub(crate) fn pack_tile_vertices(tile: &DispTile, out: &mut Vec<u8>) {
    let [tw, th] = tile.tex_dims;
    for i in 0..tile.grid.positions.len() {
        let uv = compute_uv_axes(
            tile.u_axis,
            tile.v_axis,
            tile.grid.base_positions[i],
            tw,
            th,
        );
        make_disp_vertex(
            tile.grid.positions[i],
            tile.grid.normals[i],
            uv,
            tile.grid.alphas[i],
            tile.tint,
        )
        .write_le_bytes(out);
    }
}

pub(crate) fn pack_tile_wireframe(
    tile: &DispTile,
    scratch: &mut Vec<LineVertex>,
    out: &mut Vec<u8>,
) {
    scratch.clear();
    let col = tile.outline_col.unwrap_or([0.76, 0.80, 0.86, 0.90]);
    append_disp_grid_edges(&tile.grid, col, scratch);
    for v in scratch.iter() {
        v.write_le_bytes(out);
    }
}

pub(crate) fn build_selection_overlay_buffers(
    tiles: &[DispTile],
    selected_tile_indices: &[usize],
    selected_block_tiles: &BTreeMap<String, Vec<usize>>,
) -> (Vec<LineVertex>, Vec<SolidVertex>, Vec<u32>) {
    let mut lines = Vec::new();
    let mut glow_verts = Vec::new();
    let mut glow_indices = Vec::new();
    for tile_list in selected_block_tiles.values() {
        let mut mn = DVec3::splat(f64::INFINITY);
        let mut mx = DVec3::splat(f64::NEG_INFINITY);
        for &ti in tile_list {
            for &p in &tiles[ti].grid.positions {
                mn = mn.min(p);
                mx = mx.max(p);
            }
        }
        if mn.is_finite() && mx.is_finite() {
            append_selection_cage(Aabb { min: mn, max: mx }, false, &mut lines);
        }
    }
    for &ti in selected_tile_indices {
        let tile = &tiles[ti];
        if let Some(col) = tile.outline_col {
            append_disp_grid_edges(&tile.grid, col, &mut lines);
        }
        if tile.face_selected {
            append_displacement_face_glow(
                &tile.grid,
                &mut glow_verts,
                &mut glow_indices,
                &mut lines,
            );
        }
    }
    (lines, glow_verts, glow_indices)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_and_write(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buf: &mut Option<wgpu::Buffer>,
    cap: &mut u64,
    len: &mut u64,
    label: &'static str,
    usage: wgpu::BufferUsages,
    bytes: &[u8],
) {
    *len = bytes.len() as u64;
    if bytes.is_empty() {
        return;
    }
    let req = align_up_u64(bytes.len() as u64, 4);
    if req > *cap || buf.is_none() {
        let new_cap = req.next_power_of_two().max(256);
        *buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: new_cap,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        *cap = new_cap;
    }
    if let Some(b) = buf.as_ref() {
        queue.write_buffer(b, 0, bytes);
    }
}

pub(crate) fn compute_disp_topology_hash(map: &Map) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    mix_u64(&mut h, map.blocks.len() as u64);
    for b in &map.blocks {
        hash_block_base(&mut h, b);
    }
    mix_u64(&mut h, map.entities.len() as u64);
    for e in &map.entities {
        mix_str(&mut h, &e.id);
        mix_str(&mut h, &e.classname);
        mix_u64(&mut h, e.properties.len() as u64);
        for (k, v) in &e.properties {
            mix_str(&mut h, k);
            mix_str(&mut h, v);
        }
        mix_u64(&mut h, e.blocks.len() as u64);
        for b in &e.blocks {
            hash_block_base(&mut h, b);
        }
    }
    h
}

fn hash_block_base(h: &mut u64, b: &Block) {
    mix_str(h, &b.id);
    mix_u64(h, b.faces.len() as u64);
    for f in &b.faces {
        for v in [
            f.plane.normal.x,
            f.plane.normal.y,
            f.plane.normal.z,
            f.plane.distance,
            f.u_axis.axis.x,
            f.u_axis.axis.y,
            f.u_axis.axis.z,
            f.u_axis.offset,
            f.u_axis.scale,
            f.v_axis.axis.x,
            f.v_axis.axis.y,
            f.v_axis.axis.z,
            f.v_axis.offset,
            f.v_axis.scale,
        ] {
            mix_u64(h, v.to_bits());
        }
        mix_str(h, &f.material);
        mix_u64(
            h,
            f.displacement
                .as_ref()
                .map_or(0, |d| u64::from(d.power) + 1),
        );
    }
}

#[inline]
fn mix_u64(h: &mut u64, v: u64) {
    *h = (*h ^ v).wrapping_mul(0x517cc1b727220a95);
}

#[inline]
fn mix_str(h: &mut u64, s: &str) {
    mix_u64(h, s.len() as u64);
    let mut chunks = s.as_bytes().chunks_exact(8);
    for c in &mut chunks {
        mix_u64(h, u64::from_le_bytes(c.try_into().unwrap()));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        mix_u64(h, u64::from_le_bytes(buf));
    }
}
