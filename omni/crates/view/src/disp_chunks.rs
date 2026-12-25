//! Incremental GPU chunk store for live `>= 60 FPS` sculpting across hundreds of displacements.
//!
//! Stores all displacement tiles inside one shared vertex/index buffer grouped by material and
//! patches only changed `Arc<DisplacementGrid>` tiles plus immediate border-seam neighbors via
//! `queue.write_buffer`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use omni_map::{DisplacementGrid, Map};

use crate::disp_blend::DispBlendStore;
use crate::disp_chunk_data::{
    DispGpuBatch, DispTile, build_selection_overlay_buffers, collect_block_tiles,
    compute_disp_topology_hash, ensure_and_write, pack_tile_vertices, pack_tile_wireframe,
    register_tile_borders, remove_border_entry, resolve_tile_arc, smooth_seam_keys,
};
use crate::displacement::{block_has_displacement, triangulate_displacement_grid};
use crate::displacement_seams::SeamKey;
use crate::entity_bounds::entity_color;
use crate::gpu_buffers::GrowableBuffer;
use crate::mesh::SelectionState;
use crate::textures::TextureCache;
use crate::vertex::{LineVertex, SolidVertex, pack_line_vertices, pack_u32_indices};

struct GpuBufSlot {
    buf: Option<wgpu::Buffer>,
    cap: u64,
    len: u64,
}

impl GpuBufSlot {
    const fn empty() -> Self {
        Self {
            buf: None,
            cap: 0,
            len: 0,
        }
    }
}

/// Shared GPU storage for all visible displacement tiles in the active map.
pub(crate) struct DispChunkStore {
    active: bool,
    topology_hash: u64,
    has_wireframe: bool,
    tiles: Vec<DispTile>,
    tile_lookup: BTreeMap<(String, usize), usize>,
    border_index: BTreeMap<SeamKey, Vec<(usize, u16)>>,
    prev_override_keys: BTreeSet<(String, usize)>,
    selected_tile_indices: Vec<usize>,
    selected_block_tiles: BTreeMap<String, Vec<usize>>,
    batches: Vec<DispGpuBatch>,
    triangle_count: usize,
    vb: GpuBufSlot,
    ib: GpuBufSlot,
    wire_vb: GpuBufSlot,
    overlay_line_vb: GrowableBuffer,
    overlay_line_count: u32,
    overlay_glow_vb: GrowableBuffer,
    overlay_glow_ib: GrowableBuffer,
    overlay_glow_index_count: u32,
    pack_buf: Vec<u8>,
    wire_pack_buf: Vec<u8>,
}

impl DispChunkStore {
    pub(crate) fn new() -> Self {
        Self {
            active: false,
            topology_hash: 0,
            has_wireframe: false,
            tiles: Vec::new(),
            tile_lookup: BTreeMap::new(),
            border_index: BTreeMap::new(),
            prev_override_keys: BTreeSet::new(),
            selected_tile_indices: Vec::new(),
            selected_block_tiles: BTreeMap::new(),
            batches: Vec::new(),
            triangle_count: 0,
            vb: GpuBufSlot::empty(),
            ib: GpuBufSlot::empty(),
            wire_vb: GpuBufSlot::empty(),
            overlay_line_vb: GrowableBuffer::new(
                "omni_view_disp_overlay_lines",
                wgpu::BufferUsages::VERTEX,
            ),
            overlay_line_count: 0,
            overlay_glow_vb: GrowableBuffer::new(
                "omni_view_disp_glow_vb",
                wgpu::BufferUsages::VERTEX,
            ),
            overlay_glow_ib: GrowableBuffer::new(
                "omni_view_disp_glow_ib",
                wgpu::BufferUsages::INDEX,
            ),
            overlay_glow_index_count: 0,
            pack_buf: Vec::with_capacity(289 * SolidVertex::STRIDE as usize),
            wire_pack_buf: Vec::with_capacity(1088 * LineVertex::STRIDE as usize),
        }
    }

    #[inline]
    pub(crate) const fn is_active(&self) -> bool {
        self.active
    }
    #[inline]
    pub(crate) const fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    pub(crate) fn clear(&mut self) {
        self.active = false;
        self.topology_hash = 0;
        self.has_wireframe = false;
        self.tiles.clear();
        self.tile_lookup.clear();
        self.border_index.clear();
        self.prev_override_keys.clear();
        self.selected_tile_indices.clear();
        self.selected_block_tiles.clear();
        self.batches.clear();
        self.triangle_count = 0;
        self.vb.len = 0;
        self.ib.len = 0;
        self.wire_vb.len = 0;
        self.overlay_line_count = 0;
        self.overlay_glow_index_count = 0;
    }

    /// Rebuilds the displacement store grouped by material and smoothed across all tile seams.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rebuild(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        disp_blend: &mut DispBlendStore,
        map: &Map,
        selection: &SelectionState,
        overrides: &BTreeMap<(String, usize), Arc<DisplacementGrid>>,
        include_wireframe: bool,
    ) {
        self.clear();
        let tex_dims = textures.dimensions_map();
        let sel_outline = [0.361, 0.612, 0.902, 0.90];
        let mut tiles = Vec::new();
        for (bi, blk) in map.blocks.iter().enumerate() {
            if !selection.hidden_ids.contains(&blk.id) && block_has_displacement(blk) {
                let sel = selection.selected_blocks.contains(&blk.id);
                collect_block_tiles(
                    blk,
                    None,
                    bi,
                    sel,
                    sel.then_some(sel_outline),
                    selection,
                    overrides,
                    tex_dims,
                    &mut tiles,
                );
            }
        }
        for (ei, ent) in map.entities.iter().enumerate() {
            if !ent.is_brush_entity() || selection.hidden_ids.contains(&ent.id) {
                continue;
            }
            let esel = selection.selected_entities.contains(&ent.id);
            let out = if esel {
                [0.361, 0.612, 0.902, 1.0]
            } else {
                entity_color(&ent.classname)
            };
            for (bi, blk) in ent.blocks.iter().enumerate() {
                if !selection.hidden_ids.contains(&blk.id) && block_has_displacement(blk) {
                    let sel = esel || selection.selected_blocks.contains(&blk.id);
                    collect_block_tiles(
                        blk,
                        Some(ei),
                        bi,
                        sel,
                        Some(out),
                        selection,
                        overrides,
                        tex_dims,
                        &mut tiles,
                    );
                }
            }
        }
        tiles.sort_by(|a, b| {
            a.mat_key
                .cmp(&b.mat_key)
                .then_with(|| a.block_id.cmp(&b.block_id))
                .then_with(|| a.face_index.cmp(&b.face_index))
        });

        let mut all_keys = BTreeSet::new();
        let (mut vc, mut ic, mut wc) = (0u32, 0u32, 0u32);
        let mut batch_ranges: Vec<(String, u32, u32)> = Vec::new();
        for (ti, tile) in tiles.iter_mut().enumerate() {
            tile.vertex_offset = vc;
            tile.wire_offset = wc;
            let i_count = tile.grid.indices.len() as u32;
            match batch_ranges.last_mut() {
                Some((m, _, c)) if *m == tile.mat_key => *c += i_count,
                _ => batch_ranges.push((tile.mat_key.clone(), ic, i_count)),
            }
            self.tile_lookup
                .insert((tile.block_id.clone(), tile.face_index), ti);
            if tile.face_selected || tile.outline_col.is_some() {
                self.selected_tile_indices.push(ti);
            }
            if tile.block_selected {
                self.selected_block_tiles
                    .entry(tile.block_id.clone())
                    .or_default()
                    .push(ti);
            }
            register_tile_borders(ti, tile, &mut self.border_index, &mut all_keys);
            vc += tile.grid.positions.len() as u32;
            ic += i_count;
            wc += (4 * tile.grid.side * (tile.grid.side - 1)) as u32;
        }
        self.tiles = tiles;
        smooth_seam_keys(&mut self.tiles, &self.border_index, &all_keys);

        let mut vb_bytes = Vec::with_capacity(vc as usize * SolidVertex::STRIDE as usize);
        let mut indices = Vec::with_capacity(ic as usize);
        let mut wire_bytes = if include_wireframe {
            Vec::with_capacity(wc as usize * LineVertex::STRIDE as usize)
        } else {
            Vec::new()
        };
        let mut scratch = Vec::new();
        for tile in &self.tiles {
            pack_tile_vertices(tile, &mut vb_bytes);
            indices.extend(
                tile.grid
                    .indices
                    .iter()
                    .map(|&idx| tile.vertex_offset + idx),
            );
            if include_wireframe {
                pack_tile_wireframe(tile, &mut scratch, &mut wire_bytes);
            }
        }
        let ib_bytes = pack_u32_indices(&indices);
        ensure_and_write(
            device,
            queue,
            &mut self.vb.buf,
            &mut self.vb.cap,
            &mut self.vb.len,
            "omni_view_disp_vb",
            wgpu::BufferUsages::VERTEX,
            &vb_bytes,
        );
        ensure_and_write(
            device,
            queue,
            &mut self.ib.buf,
            &mut self.ib.cap,
            &mut self.ib.len,
            "omni_view_disp_ib",
            wgpu::BufferUsages::INDEX,
            &ib_bytes,
        );
        if include_wireframe {
            ensure_and_write(
                device,
                queue,
                &mut self.wire_vb.buf,
                &mut self.wire_vb.cap,
                &mut self.wire_vb.len,
                "omni_view_disp_wire_vb",
                wgpu::BufferUsages::VERTEX,
                &wire_bytes,
            );
        }
        for (mat, first_index, index_count) in batch_ranges {
            let blend_index = disp_blend.ensure_material(device, queue, textures, &mat);
            self.batches.push(DispGpuBatch {
                mat_key: mat,
                blend_index,
                first_index,
                index_count,
            });
        }
        self.triangle_count = (ic / 3) as usize;
        self.has_wireframe = include_wireframe;
        self.topology_hash = compute_disp_topology_hash(map);
        self.prev_override_keys = overrides.keys().cloned().collect();
        self.active = true;
        self.rebuild_selection_overlays(device, queue);
    }

    /// Re-resolves cached blend bind-group indices after a texture or blend upload.
    pub(crate) fn refresh_blend_bindings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        disp_blend: &mut DispBlendStore,
    ) {
        for batch in &mut self.batches {
            batch.blend_index = disp_blend.ensure_material(device, queue, textures, &batch.mat_key);
        }
    }

    /// O(overrides) incremental update when `scene_version` is unchanged during live dragging.
    pub(crate) fn sync_overrides(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &Map,
        overrides: &BTreeMap<(String, usize), Arc<DisplacementGrid>>,
    ) -> Option<bool> {
        if !self.active || (overrides.is_empty() && self.prev_override_keys.is_empty()) {
            return Some(false);
        }
        let mut dirty = Vec::new();
        let mut seen = BTreeSet::new();
        for key in overrides.keys().chain(self.prev_override_keys.iter()) {
            if !seen.insert(key) {
                continue;
            }
            let Some(&ti) = self.tile_lookup.get(key) else {
                continue;
            };
            let next_arc = resolve_tile_arc(&self.tiles[ti], map, overrides)?;
            if !Arc::ptr_eq(&self.tiles[ti].disp_arc, next_arc) {
                if next_arc.power != self.tiles[ti].power {
                    return None;
                }
                dirty.push((ti, Arc::clone(next_arc)));
            }
        }
        self.prev_override_keys = overrides.keys().cloned().collect();
        if dirty.is_empty() {
            return Some(false);
        }
        self.patch_dirty_tiles(device, queue, dirty)
    }

    /// Incremental committed update: patches only tiles whose `Arc<DisplacementGrid>` changed.
    /// Returns `None` if map topology, materials, UVs, or tile `power` changed.
    pub(crate) fn try_sync_committed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &Map,
        overrides: &BTreeMap<(String, usize), Arc<DisplacementGrid>>,
    ) -> Option<bool> {
        if !self.active || compute_disp_topology_hash(map) != self.topology_hash {
            return None;
        }
        let mut dirty = Vec::new();
        for (ti, tile) in self.tiles.iter().enumerate() {
            let next_arc = resolve_tile_arc(tile, map, overrides)?;
            if !Arc::ptr_eq(&tile.disp_arc, next_arc) {
                if next_arc.power != tile.power {
                    return None;
                }
                dirty.push((ti, Arc::clone(next_arc)));
            }
        }
        self.prev_override_keys = overrides.keys().cloned().collect();
        if dirty.is_empty() {
            return Some(false);
        }
        self.patch_dirty_tiles(device, queue, dirty)
    }

    fn patch_dirty_tiles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dirty: Vec<(usize, Arc<DisplacementGrid>)>,
    ) -> Option<bool> {
        let mut affected_keys = BTreeSet::new();
        let mut gpu_dirty = BTreeSet::new();
        for (ti, next_arc) in dirty {
            let tile = &mut self.tiles[ti];
            for &(vi, key) in &tile.border_keys {
                affected_keys.insert(key);
                remove_border_entry(&mut self.border_index, key, (ti, vi));
            }
            tile.border_keys.clear();
            let grid = triangulate_displacement_grid(&next_arc, &tile.quad_ccw, tile.face_normal)?;
            if grid.positions.len() != tile.grid.positions.len() {
                return None;
            }
            tile.grid = grid;
            tile.disp_arc = next_arc;
            register_tile_borders(ti, tile, &mut self.border_index, &mut affected_keys);
            gpu_dirty.insert(ti);
        }
        gpu_dirty.extend(smooth_seam_keys(
            &mut self.tiles,
            &self.border_index,
            &affected_keys,
        ));

        let mut overlay_dirty = false;
        let mut scratch = Vec::new();
        if let Some(vb) = &self.vb.buf {
            for &ti in &gpu_dirty {
                let tile = &self.tiles[ti];
                overlay_dirty |=
                    tile.block_selected || tile.face_selected || tile.outline_col.is_some();
                self.pack_buf.clear();
                pack_tile_vertices(tile, &mut self.pack_buf);
                queue.write_buffer(
                    vb,
                    u64::from(tile.vertex_offset) * SolidVertex::STRIDE,
                    &self.pack_buf,
                );
                if self.has_wireframe
                    && let Some(wvb) = &self.wire_vb.buf
                {
                    self.wire_pack_buf.clear();
                    pack_tile_wireframe(tile, &mut scratch, &mut self.wire_pack_buf);
                    queue.write_buffer(
                        wvb,
                        u64::from(tile.wire_offset) * LineVertex::STRIDE,
                        &self.wire_pack_buf,
                    );
                }
            }
        }
        if overlay_dirty {
            self.rebuild_selection_overlays(device, queue);
        }
        Some(true)
    }

    fn rebuild_selection_overlays(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.selected_tile_indices.is_empty() && self.selected_block_tiles.is_empty() {
            self.overlay_line_count = 0;
            self.overlay_glow_index_count = 0;
            return;
        }
        let (lines, glow_verts, glow_indices) = build_selection_overlay_buffers(
            &self.tiles,
            &self.selected_tile_indices,
            &self.selected_block_tiles,
        );
        self.overlay_line_vb
            .write(device, queue, &pack_line_vertices(&lines));
        self.overlay_line_count = lines.len() as u32;
        if glow_indices.is_empty() {
            self.overlay_glow_index_count = 0;
        } else {
            let mut bytes = Vec::with_capacity(glow_verts.len() * SolidVertex::STRIDE as usize);
            glow_verts.iter().for_each(|v| v.write_le_bytes(&mut bytes));
            self.overlay_glow_vb.write(device, queue, &bytes);
            self.overlay_glow_ib
                .write(device, queue, &pack_u32_indices(&glow_indices));
            self.overlay_glow_index_count = glow_indices.len() as u32;
        }
    }

    pub(crate) fn draw_opaque(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        disp_blend: &DispBlendStore,
        cam_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
    ) -> usize {
        let (Some(vb), Some(ib)) = (&self.vb.buf, &self.ib.buf) else {
            return 0;
        };
        if !self.active || self.batches.is_empty() || self.vb.len == 0 || self.ib.len == 0 {
            return 0;
        }
        pass.set_pipeline(disp_blend.pipeline());
        pass.set_bind_group(0, cam_bg, &[]);
        pass.set_bind_group(2, lighting_bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(0..self.vb.len));
        pass.set_index_buffer(ib.slice(0..self.ib.len), wgpu::IndexFormat::Uint32);
        for b in &self.batches {
            pass.set_bind_group(1, disp_blend.bind_group_for(b.blend_index), &[]);
            pass.draw_indexed(b.first_index..(b.first_index + b.index_count), 0, 0..1);
        }
        self.batches.len()
    }

    pub(crate) fn draw_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        shadow_bg: &wgpu::BindGroup,
    ) {
        let (Some(vb), Some(ib)) = (&self.vb.buf, &self.ib.buf) else {
            return;
        };
        if !self.active || self.batches.is_empty() || self.vb.len == 0 || self.ib.len == 0 {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, shadow_bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(0..self.vb.len));
        pass.set_index_buffer(ib.slice(0..self.ib.len), wgpu::IndexFormat::Uint32);
        for b in &self.batches {
            pass.draw_indexed(b.first_index..(b.first_index + b.index_count), 0, 0..1);
        }
    }

    pub(crate) fn draw_glow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        cam_bg: &wgpu::BindGroup,
        white_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
    ) -> usize {
        if !self.active || self.overlay_glow_index_count == 0 {
            return 0;
        }
        let (Some(vb), Some(ib)) = (self.overlay_glow_vb.buffer(), self.overlay_glow_ib.buffer())
        else {
            return 0;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, cam_bg, &[]);
        pass.set_bind_group(1, white_bg, &[]);
        pass.set_bind_group(2, lighting_bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(0..self.overlay_glow_vb.len_bytes()));
        pass.set_index_buffer(
            ib.slice(0..self.overlay_glow_ib.len_bytes()),
            wgpu::IndexFormat::Uint32,
        );
        pass.draw_indexed(0..self.overlay_glow_index_count, 0, 0..1);
        1
    }

    pub(crate) fn draw_lines_slot(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        cam_bg: &wgpu::BindGroup,
        wireframe: bool,
    ) -> usize {
        if !self.active {
            return 0;
        }
        let (buf, len, count) = if wireframe {
            if !self.has_wireframe {
                return 0;
            }
            (
                self.wire_vb.buf.as_ref(),
                self.wire_vb.len,
                (self.wire_vb.len / LineVertex::STRIDE) as u32,
            )
        } else {
            (
                self.overlay_line_vb.buffer(),
                self.overlay_line_vb.len_bytes(),
                self.overlay_line_count,
            )
        };
        let Some(vb) = buf.filter(|_| count > 0) else {
            return 0;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, cam_bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(0..len));
        pass.draw(0..count, 0..1);
        1
    }
}
