//! Draws `info_overlay` and `infodecal` images on the surfaces they cover.
//!
//! Decals live in their own GPU buffers so terrain sculpting only refreshes them, never the whole
//! scene. Triangles are pulled towards the camera in the vertex shader (`mat_kind == 6`), which
//! avoids z-fighting without moving the geometry that picking and snapping rely on.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    DEFAULT_DECAL_SIZE_HU, DisplacementGrid, Entity, Map, OverlayFrame, ProjectedOverlay,
    is_overlay_or_decal, project_overlays,
};

use crate::gpu_buffers::GrowableBuffer;
use crate::mesh::{MaterialBatch, SelectionState};
use crate::overlays::push_line;
use crate::pipelines::RendererPipelines;
use crate::renderer_dynamic::GpuDrawBatch;
use crate::textures::{TextureCache, canonical_material_key};
use crate::vertex::{
    DisplayMode, LineVertex, SolidVertex, pack_line_vertices, pack_solid_vertices, pack_u32_indices,
};

/// Key prefix for decal versions of a material (alpha prepared for blending on a surface).
pub const DECAL_TEXTURE_PREFIX: &str = "omni_decal/";
/// `SolidVertex::tex_index` value of decal triangles.
pub const DECAL_MAT_KIND: u32 = 6;

const SELECTED_COLOR: [f32; 4] = [0.361, 0.612, 0.902, 1.0];
const LOST_COLOR: [f32; 4] = [0.98, 0.62, 0.20, 1.0];
pub(crate) const LOST_MARKER_HU: f64 = 12.0;

/// Texture cache key under which the decal version of `material` is uploaded.
pub fn decal_texture_key(material: &str) -> String {
    format!("{DECAL_TEXTURE_PREFIX}{}", canonical_material_key(material))
}

/// CPU mesh of all visible overlays and decals.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecalMesh {
    pub vertices: Vec<SolidVertex>,
    pub indices: Vec<u32>,
    pub batches: Vec<MaterialBatch>,
    pub lines: Vec<LineVertex>,
}

type DispOverrides = BTreeMap<(String, usize), Arc<DisplacementGrid>>;

/// World size of a decal material from `sizes` (keyed by [`decal_texture_key`]).
pub(crate) fn decal_size_from(sizes: &BTreeMap<String, [f64; 2]>, material: &str) -> [f64; 2] {
    sizes
        .get(&decal_texture_key(material))
        .copied()
        .unwrap_or(DEFAULT_DECAL_SIZE_HU)
}

pub(crate) fn project_visible(
    map: &Map,
    hidden_ids: &BTreeSet<String>,
    sizes: &BTreeMap<String, [f64; 2]>,
    disp_overrides: &DispOverrides,
) -> Vec<ProjectedOverlay> {
    // The lookup returns grids borrowed from the map, so live overrides are applied on a copy of
    // the affected blocks only while terrain is being sculpted.
    let decal_size = |material: &str| decal_size_from(sizes, material);
    if disp_overrides.is_empty() {
        return project_overlays(map, hidden_ids, &decal_size);
    }
    let mut live = map.clone();
    for ((block_id, face), grid) in disp_overrides {
        let owned = live.entities.iter_mut().flat_map(|e| e.blocks.iter_mut());
        for block in live.blocks.iter_mut().chain(owned) {
            if block.id == *block_id
                && let Some(face) = block.faces.get_mut(*face)
            {
                face.displacement = Some(Arc::clone(grid));
            }
        }
    }
    project_overlays(&live, hidden_ids, &decal_size)
}

/// Builds triangles, outlines of selected images and markers for images without a surface.
pub fn build_decal_mesh(
    map: &Map,
    selection: &SelectionState,
    sizes: &BTreeMap<String, [f64; 2]>,
    disp_overrides: &DispOverrides,
) -> DecalMesh {
    let mut projected = project_visible(map, &selection.hidden_ids, sizes, disp_overrides);
    projected.sort_by_cached_key(|p| {
        (
            p.render_order,
            decal_texture_key(&p.material),
            p.entity_index,
        )
    });
    let mut mesh = DecalMesh::default();
    for image in &projected {
        let entity = &map.entities[image.entity_index];
        let material = decal_texture_key(&image.material);
        let first_index = mesh.indices.len() as u32;
        for polygon in &image.polygons {
            let base = mesh.vertices.len() as u32;
            mesh.vertices.extend(polygon.iter().map(|v| SolidVertex {
                position: v.position.as_vec3().to_array(),
                normal: v.normal.as_vec3().to_array(),
                uv: v.uv.map(|c| c as f32),
                color: [1.0; 4],
                tex_index: DECAL_MAT_KIND,
            }));
            for k in 1..polygon.len() as u32 - 1 {
                mesh.indices.extend([base, base + k, base + k + 1]);
            }
        }
        let count = mesh.indices.len() as u32 - first_index;
        match mesh.batches.last_mut() {
            Some(last) if last.material == material => last.index_count += count,
            _ => mesh.batches.push(MaterialBatch {
                material,
                first_index,
                index_count: count,
            }),
        }
        if selection.selected_entities.contains(&entity.id) {
            append_contour(image, &mut mesh.lines);
        }
    }

    let shown: BTreeSet<usize> = projected.iter().map(|p| p.entity_index).collect();
    for (index, entity) in map.entities.iter().enumerate() {
        if is_overlay_or_decal(entity)
            && !shown.contains(&index)
            && !selection.hidden_ids.contains(&entity.id)
            && let Some(origin) = image_origin(entity)
        {
            let color = if selection.selected_entities.contains(&entity.id) {
                SELECTED_COLOR
            } else {
                LOST_COLOR
            };
            append_lost_marker(origin, color, &mut mesh.lines);
        }
    }
    mesh
}

/// `true` when the overlay or decal `entity_id` touches no surface and so stays invisible.
pub fn image_is_lost(map: &Map, entity_id: &str, sizes: &BTreeMap<String, [f64; 2]>) -> bool {
    let others: BTreeSet<String> = map
        .entities
        .iter()
        .filter(|e| e.id != entity_id && is_overlay_or_decal(e))
        .map(|e| e.id.clone())
        .collect();
    project_overlays(map, &others, &|m| decal_size_from(sizes, m)).is_empty()
}

/// Position of an overlay or decal, also for overlays that only carry `BasisOrigin`.
pub(crate) fn image_origin(entity: &Entity) -> Option<DVec3> {
    OverlayFrame::from_entity(entity)
        .map(|f| f.origin)
        .or_else(|| entity.origin())
}

/// Outer edges of the projected polygons; inner clip edges appear twice and cancel out.
fn append_contour(image: &ProjectedOverlay, lines: &mut Vec<LineVertex>) {
    type Key = [i64; 3];
    let key = |p: DVec3| -> Key { (p * 32.0).round().to_array().map(|c| c as i64) };
    let mut edges: BTreeMap<(Key, Key), Option<[DVec3; 2]>> = BTreeMap::new();
    for polygon in &image.polygons {
        for i in 0..polygon.len() {
            let (a, b) = (&polygon[i], &polygon[(i + 1) % polygon.len()]);
            let (ka, kb) = (key(a.position), key(b.position));
            if ka == kb {
                continue;
            }
            let ends = [a, b].map(|v| v.position + v.normal);
            edges
                .entry((ka.min(kb), ka.max(kb)))
                .and_modify(|e| *e = None)
                .or_insert(Some(ends));
        }
    }
    for [a, b] in edges.into_values().flatten() {
        push_line(
            lines,
            a.as_vec3().to_array(),
            b.as_vec3().to_array(),
            SELECTED_COLOR,
        );
    }
}

fn append_lost_marker(origin: DVec3, color: [f32; 4], lines: &mut Vec<LineVertex>) {
    let axes = [DVec3::X, DVec3::Y, DVec3::Z].map(|a| a * LOST_MARKER_HU);
    for i in 0..3 {
        let (a, b) = (axes[i], axes[(i + 1) % 3]);
        for (p, q) in [(a, b), (b, -a), (-a, -b), (-b, a)] {
            push_line(
                lines,
                (origin + p).as_vec3().to_array(),
                (origin + q).as_vec3().to_array(),
                color,
            );
        }
    }
}

/// GPU buffers for [`DecalMesh`] plus the inputs they were built from.
pub(crate) struct DecalStore {
    vertices: GrowableBuffer,
    indices: GrowableBuffer,
    lines: GrowableBuffer,
    line_count: u32,
    batches: Vec<GpuDrawBatch>,
    last_overrides: DispOverrides,
}

impl DecalStore {
    pub(crate) fn new() -> Self {
        Self {
            vertices: GrowableBuffer::new("omni_view_decal_vb", wgpu::BufferUsages::VERTEX),
            indices: GrowableBuffer::new("omni_view_decal_ib", wgpu::BufferUsages::INDEX),
            lines: GrowableBuffer::new("omni_view_decal_lines_vb", wgpu::BufferUsages::VERTEX),
            line_count: 0,
            batches: Vec::new(),
            last_overrides: BTreeMap::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.line_count = 0;
        self.batches.clear();
        self.last_overrides.clear();
    }

    /// Rebuilds when the scene changed or live sculpt grids moved. Returns `true` on upload.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        map: &Map,
        selection: &SelectionState,
        disp_overrides: &DispOverrides,
        scene_changed: bool,
    ) -> bool {
        if !scene_changed && same_grids(&self.last_overrides, disp_overrides) {
            return false;
        }
        self.last_overrides.clone_from(disp_overrides);
        if !map.entities.iter().any(is_overlay_or_decal) {
            let had_content = self.line_count > 0 || !self.batches.is_empty();
            self.line_count = 0;
            self.batches.clear();
            return had_content;
        }
        let mesh = build_decal_mesh(map, selection, textures.decal_sizes(), disp_overrides);
        self.vertices
            .write(device, queue, &pack_solid_vertices(&mesh.vertices));
        self.indices
            .write(device, queue, &pack_u32_indices(&mesh.indices));
        self.lines
            .write(device, queue, &pack_line_vertices(&mesh.lines));
        self.line_count = mesh.lines.len() as u32;
        self.batches = mesh
            .batches
            .iter()
            .map(|batch| GpuDrawBatch {
                tex_index: textures.ensure_material(device, queue, &batch.material),
                first_index: batch.first_index,
                index_count: batch.index_count,
                casts_shadow: false,
            })
            .collect();
        true
    }

    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &RendererPipelines,
        textures: &TextureCache,
        cam_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
        display_mode: DisplayMode,
    ) -> usize {
        let mut draws = 0;
        if display_mode != DisplayMode::Wireframe
            && !self.batches.is_empty()
            && let (Some(vb), Some(ib)) = (self.vertices.buffer(), self.indices.buffer())
        {
            pass.set_pipeline(&pipelines.solid_translucent);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_bind_group(2, lighting_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(0..self.vertices.len_bytes()));
            pass.set_index_buffer(
                ib.slice(0..self.indices.len_bytes()),
                wgpu::IndexFormat::Uint32,
            );
            for batch in &self.batches {
                pass.set_bind_group(1, textures.bind_group_for(batch.tex_index), &[]);
                pass.draw_indexed(
                    batch.first_index..batch.first_index + batch.index_count,
                    0,
                    0..1,
                );
                draws += 1;
            }
        }
        if self.line_count > 0
            && let Some(lines) = self.lines.buffer()
        {
            pass.set_pipeline(&pipelines.line);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_vertex_buffer(0, lines.slice(0..self.lines.len_bytes()));
            pass.draw(0..self.line_count, 0..1);
            draws += 1;
        }
        draws
    }
}

fn same_grids(a: &DispOverrides, b: &DispOverrides) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|((ka, ga), (kb, gb))| ka == kb && Arc::ptr_eq(ga, gb))
}
