//! Scene GPU buffer management and per-viewport render-pass recording extracted from `renderer.rs`.

use std::collections::{BTreeMap, BTreeSet};

use crate::decals::DecalStore;
use crate::disp_blend::DispBlendStore;
use crate::disp_chunks::DispChunkStore;
use crate::displacement::block_has_displacement;
use crate::gpu_buffers::{
    CameraUniformSlots, GizmoGpuBuffers, GrowableBuffer, OverlayBlendGpuBuffers,
    clamp_viewport_rect,
};
use crate::instancing::{TranslucentDrawItem, TranslucentDrawKind, sort_translucent_back_to_front};
use crate::instancing_store::InstancedModelStore;
use crate::mesh::{SceneMesh, SceneMeshBuilder, SelectionState};
use crate::model_mesh::{ViewModelAsset, is_tool_material_no_shadow};
use crate::overlay_compile::{clone_static_overlays, static_overlays_eq};
use crate::overlay_playtest::PlaytestOverlay;
use crate::overlays::{OverlayState, SculptBrushPreview};
use crate::particle_gpu::{ParticleGpuCache, ParticlePipelineSet};
use crate::pipelines::RendererPipelines;
use crate::renderer_dynamic::DynamicLineOverlays;
pub(crate) use crate::renderer_dynamic::{GpuDrawBatch, update_scene_env};
use crate::skybox::SkyboxGpuState;
use crate::textures::TextureCache;
use crate::vertex::{DisplayMode, pack_line_vertices, pack_solid_vertices, pack_u32_indices};
use crate::viewport::ViewportRect;

/// GPU vertex/index buffers, instanced StudioMDL store, and translucent draw items.
pub(crate) struct SceneDrawState {
    pub solid_vb: GrowableBuffer,
    pub solid_ib: GrowableBuffer,
    pub line_vb: GrowableBuffer,
    pub wire_vb: GrowableBuffer,
    pub overlay_blend: OverlayBlendGpuBuffers,
    pub gizmo: GizmoGpuBuffers,
    pub instanced_models: InstancedModelStore,
    pub disp_chunks: DispChunkStore,
    pub dynamic_lines: DynamicLineOverlays,
    pub decals: DecalStore,
    pub batches: Vec<GpuDrawBatch>,
    pub translucent_brush_items: Vec<TranslucentDrawItem>,
    pub line_vertex_count: u32,
    pub wire_vertex_count: u32,
}

impl SceneDrawState {
    pub(crate) fn new() -> Self {
        Self {
            solid_vb: GrowableBuffer::new("omni_view_solid_vb", wgpu::BufferUsages::VERTEX),
            solid_ib: GrowableBuffer::new("omni_view_solid_ib", wgpu::BufferUsages::INDEX),
            line_vb: GrowableBuffer::new("omni_view_line_vb", wgpu::BufferUsages::VERTEX),
            wire_vb: GrowableBuffer::new("omni_view_wire_vb", wgpu::BufferUsages::VERTEX),
            overlay_blend: OverlayBlendGpuBuffers::new(),
            gizmo: GizmoGpuBuffers::new(),
            instanced_models: InstancedModelStore::new(),
            disp_chunks: DispChunkStore::new(),
            dynamic_lines: DynamicLineOverlays::new(),
            decals: DecalStore::new(),
            batches: Vec::new(),
            translucent_brush_items: Vec::new(),
            line_vertex_count: 0,
            wire_vertex_count: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        models: &BTreeMap<String, ViewModelAsset>,
        pending_model_uploads: &mut BTreeSet<String>,
        mesh: &SceneMesh,
        has_wireframe: bool,
    ) -> usize {
        let solid_bytes = pack_solid_vertices(&mesh.solid_vertices);
        let index_bytes = pack_u32_indices(&mesh.solid_indices);
        let line_bytes = pack_line_vertices(&mesh.line_vertices);

        self.solid_vb.write(device, queue, &solid_bytes);
        self.solid_ib.write(device, queue, &index_bytes);
        self.line_vb.write(device, queue, &line_bytes);
        self.line_vertex_count = mesh.line_vertices.len() as u32;

        if has_wireframe {
            let wire_bytes = pack_line_vertices(&mesh.wireframe_vertices);
            self.wire_vb.write(device, queue, &wire_bytes);
            self.wire_vertex_count = mesh.wireframe_vertices.len() as u32;
        } else {
            self.wire_vertex_count = 0;
        }

        self.overlay_blend.upload(
            device,
            queue,
            &mesh.overlay_solid_vertices,
            &mesh.overlay_solid_indices,
        );
        self.gizmo.upload(
            device,
            queue,
            &mesh.gizmo_solid_vertices,
            &mesh.gizmo_solid_indices,
            &mesh.gizmo_blend_indices,
            &mesh.gizmo_line_vertices,
        );

        self.batches.clear();
        for batch in &mesh.solid_batches {
            let tex_index = textures.ensure_material(device, queue, &batch.material);
            self.batches.push(GpuDrawBatch {
                tex_index,
                first_index: batch.first_index,
                index_count: batch.index_count,
                casts_shadow: !is_tool_material_no_shadow(&batch.material),
            });
        }

        self.translucent_brush_items.clear();
        for tb in &mesh.translucent_brush_batches {
            let tex_index = textures.ensure_material(device, queue, &tb.material);
            self.translucent_brush_items.push(TranslucentDrawItem {
                world_center: tb.world_center,
                kind: TranslucentDrawKind::BrushBatch {
                    tex_index,
                    first_index: tb.first_index,
                    index_count: tb.index_count,
                },
            });
        }

        self.instanced_models.ensure_models_uploaded(
            device,
            queue,
            textures,
            models,
            pending_model_uploads,
        );
        self.instanced_models
            .sync_placements(device, queue, &mesh.model_instances);

        mesh.solid_triangle_count + self.instanced_models.triangle_count()
    }

    /// Synchronizes static mesh + incremental `DispChunkStore`, returning `(did_full_rebuild, changed)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_with_chunks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        disp_blend: &mut DispBlendStore,
        models: &BTreeMap<String, ViewModelAsset>,
        pending_model_uploads: &mut BTreeSet<String>,
        base_fresh: bool,
        same_version: bool,
        map: &omni_map::Map,
        selection: &SelectionState,
        overlays: &OverlayState,
        need_wire: bool,
        show_tool_brushes: bool,
        static_tris_out: &mut usize,
        total_tris_out: &mut usize,
        last_selection: &mut SelectionState,
        last_static_overlays: &mut OverlayState,
        last_brush_preview: &mut Option<SculptBrushPreview>,
        last_playtest: &mut Option<PlaytestOverlay>,
    ) -> (bool, bool) {
        if base_fresh
            && same_version
            && *last_selection == *selection
            && static_overlays_eq(last_static_overlays, overlays)
        {
            let mut changed = false;
            if self.disp_chunks.is_active() {
                match self
                    .disp_chunks
                    .sync_overrides(device, queue, map, &overlays.disp_overrides)
                {
                    Some(true) => changed = true,
                    Some(false) => {}
                    None => {
                        self.rebuild_split(
                            device,
                            queue,
                            textures,
                            disp_blend,
                            models,
                            pending_model_uploads,
                            map,
                            selection,
                            overlays,
                            need_wire,
                            show_tool_brushes,
                            static_tris_out,
                            total_tris_out,
                            last_selection,
                            last_static_overlays,
                            last_brush_preview,
                            last_playtest,
                        );
                        return (true, true);
                    }
                }
            }
            let pt_dirty = *last_playtest != overlays.playtest_overlay
                || (!pending_model_uploads.is_empty()
                    && overlays
                        .playtest_overlay
                        .as_ref()
                        .is_some_and(|p| p.active && !p.dynamic_models.is_empty()));
            if pt_dirty {
                self.instanced_models.sync_playtest_models(
                    device,
                    queue,
                    textures,
                    models,
                    pending_model_uploads,
                    overlays.playtest_overlay.as_ref(),
                );
                changed = true;
            }
            changed |= self.dynamic_lines.sync_incremental(
                device,
                queue,
                overlays,
                last_brush_preview,
                last_playtest,
            );
            return (false, changed);
        }
        if base_fresh
            && self.disp_chunks.is_active()
            && *last_selection == *selection
            && static_overlays_eq(last_static_overlays, overlays)
            && let Some(disp_changed) =
                self.disp_chunks
                    .try_sync_committed(device, queue, map, &overlays.disp_overrides)
        {
            let mut changed = disp_changed;
            let pt_dirty = *last_playtest != overlays.playtest_overlay
                || (!pending_model_uploads.is_empty()
                    && overlays
                        .playtest_overlay
                        .as_ref()
                        .is_some_and(|p| p.active && !p.dynamic_models.is_empty()));
            if pt_dirty {
                self.instanced_models.sync_playtest_models(
                    device,
                    queue,
                    textures,
                    models,
                    pending_model_uploads,
                    overlays.playtest_overlay.as_ref(),
                );
                changed = true;
            }
            changed |= self.dynamic_lines.sync_incremental(
                device,
                queue,
                overlays,
                last_brush_preview,
                last_playtest,
            );
            *total_tris_out = *static_tris_out + self.disp_chunks.triangle_count();
            return (false, changed);
        }
        self.rebuild_split(
            device,
            queue,
            textures,
            disp_blend,
            models,
            pending_model_uploads,
            map,
            selection,
            overlays,
            need_wire,
            show_tool_brushes,
            static_tris_out,
            total_tris_out,
            last_selection,
            last_static_overlays,
            last_brush_preview,
            last_playtest,
        );
        (true, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild_split(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        disp_blend: &mut DispBlendStore,
        models: &BTreeMap<String, ViewModelAsset>,
        pending_model_uploads: &mut BTreeSet<String>,
        map: &omni_map::Map,
        selection: &SelectionState,
        overlays: &OverlayState,
        need_wire: bool,
        show_tool_brushes: bool,
        static_tris_out: &mut usize,
        total_tris_out: &mut usize,
        last_selection: &mut SelectionState,
        last_static_overlays: &mut OverlayState,
        last_brush_preview: &mut Option<SculptBrushPreview>,
        last_playtest: &mut Option<PlaytestOverlay>,
    ) {
        let has_disp = map.blocks.iter().any(block_has_displacement)
            || map
                .entities
                .iter()
                .any(|e| e.is_brush_entity() && e.blocks.iter().any(block_has_displacement));
        let mesh = SceneMeshBuilder::build_for_renderer(
            map,
            selection,
            overlays,
            textures.dimensions_map(),
            models,
            need_wire,
            show_tool_brushes,
            has_disp,
        );
        let static_tris = self.upload(
            device,
            queue,
            textures,
            models,
            pending_model_uploads,
            &mesh,
            need_wire,
        );
        if overlays
            .playtest_overlay
            .as_ref()
            .is_some_and(|p| p.active && !p.dynamic_models.is_empty())
        {
            self.instanced_models.sync_playtest_models(
                device,
                queue,
                textures,
                models,
                pending_model_uploads,
                overlays.playtest_overlay.as_ref(),
            );
        }
        if has_disp {
            self.disp_chunks.rebuild(
                device,
                queue,
                textures,
                disp_blend,
                map,
                selection,
                &overlays.disp_overrides,
                need_wire,
            );
            *static_tris_out = static_tris;
            *total_tris_out = static_tris + self.disp_chunks.triangle_count();
        } else {
            self.disp_chunks.clear();
            *static_tris_out = static_tris;
            *total_tris_out = static_tris;
        }
        self.dynamic_lines.upload_brush_preview(
            device,
            queue,
            overlays.sculpt_brush_preview.as_ref(),
        );
        self.dynamic_lines.upload_playtest_overlay(
            device,
            queue,
            overlays.playtest_overlay.as_ref(),
        );
        *last_brush_preview = overlays.sculpt_brush_preview;
        *last_playtest = overlays.playtest_overlay.clone();
        *last_selection = selection.clone();
        *last_static_overlays = clone_static_overlays(overlays);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_viewport(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &RendererPipelines,
        particle_pipelines: &ParticlePipelineSet,
        particles: &ParticleGpuCache,
        camera_slots: &CameraUniformSlots,
        textures: &TextureCache,
        disp_blend: &DispBlendStore,
        skybox: &SkyboxGpuState,
        lighting_bg: &wgpu::BindGroup,
        display_mode: DisplayMode,
        show_grid: bool,
        skip_backdrop: bool,
        slot: usize,
        camera_pos: [f32; 3],
        rect: ViewportRect,
        width: u32,
        height: u32,
    ) -> (usize, usize) {
        let Some((vx, vy, vw, vh)) =
            clamp_viewport_rect(rect.x, rect.y, rect.width, rect.height, width, height)
        else {
            return (0, 0);
        };
        pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
        pass.set_scissor_rect(vx, vy, vw, vh);

        let cam_bg = camera_slots.bind_group(slot);
        let mut draw_calls = 0usize;
        let mut instanced_draws = 0usize;

        // 1. Real Source 6-face skybox cubemap / studio sky dome / ortho drafting board.
        if !skip_backdrop {
            pass.set_pipeline(&pipelines.backdrop);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_bind_group(1, skybox.bind_group(), &[]);
            pass.draw(0..3, 0..1);
            draw_calls += 1;
        }

        // 2. Opaque solid brushes, terrain, skybox, and sculpted 3D entity beacons.
        if let (Some(vb), Some(ib)) = (self.solid_vb.buffer(), self.solid_ib.buffer())
            && !self.batches.is_empty()
        {
            pass.set_pipeline(&pipelines.solid);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_bind_group(2, lighting_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(0..self.solid_vb.len_bytes()));
            pass.set_index_buffer(
                ib.slice(0..self.solid_ib.len_bytes()),
                wgpu::IndexFormat::Uint32,
            );
            for batch in &self.batches {
                pass.set_bind_group(1, textures.bind_group_for(batch.tex_index), &[]);
                pass.draw_indexed(
                    batch.first_index..(batch.first_index + batch.index_count),
                    0,
                    0..1,
                );
                draw_calls += 1;
            }
        }

        // 2b. Incremental displacement chunk store (batched by material, true WVT blend shader).
        draw_calls += self
            .disp_chunks
            .draw_opaque(pass, disp_blend, cam_bg, lighting_bg);

        // 3. Opaque hardware-instanced StudioMDL props (1 draw call per model/submesh).
        let opaque_inst = self.instanced_models.draw_opaque(
            pass,
            &pipelines.instanced_opaque,
            cam_bg,
            lighting_bg,
            textures,
        );
        draw_calls += opaque_inst;
        instanced_draws += opaque_inst;

        // 4. Infinite analytical multi-scale GPU studio grid (depth-tested against opaque geometry).
        if show_grid {
            pass.set_pipeline(&pipelines.grid);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.draw(0..3, 0..1);
            draw_calls += 1;
        }

        // 4b. Overlays and decals lie on opaque surfaces, so they go below water and glass.
        draw_calls +=
            self.decals
                .draw(pass, pipelines, textures, cam_bg, lighting_bg, display_mode);

        // 5. Back-to-front sorted translucent brush faces and translucent instanced props.
        let model_trans = self.instanced_models.translucent_items();
        if !self.translucent_brush_items.is_empty() || !model_trans.is_empty() {
            let mut items =
                Vec::with_capacity(self.translucent_brush_items.len() + model_trans.len());
            items.extend(self.translucent_brush_items.iter().cloned());
            items.extend(model_trans.iter().cloned());
            sort_translucent_back_to_front(&mut items, camera_pos);
            for item in &items {
                match &item.kind {
                    TranslucentDrawKind::BrushBatch {
                        tex_index,
                        first_index,
                        index_count,
                    } => {
                        if let (Some(vb), Some(ib)) =
                            (self.solid_vb.buffer(), self.solid_ib.buffer())
                        {
                            pass.set_pipeline(&pipelines.solid_translucent);
                            pass.set_bind_group(0, cam_bg, &[]);
                            pass.set_bind_group(1, textures.bind_group_for(*tex_index), &[]);
                            pass.set_bind_group(2, lighting_bg, &[]);
                            pass.set_vertex_buffer(0, vb.slice(0..self.solid_vb.len_bytes()));
                            pass.set_index_buffer(
                                ib.slice(0..self.solid_ib.len_bytes()),
                                wgpu::IndexFormat::Uint32,
                            );
                            pass.draw_indexed(*first_index..(*first_index + *index_count), 0, 0..1);
                            draw_calls += 1;
                        }
                    }
                    TranslucentDrawKind::InstancedModel {
                        model_key,
                        submesh_idx,
                        instance_index,
                    } => {
                        let d = self.instanced_models.draw_translucent_one(
                            pass,
                            &pipelines.instanced_translucent,
                            cam_bg,
                            lighting_bg,
                            textures,
                            model_key,
                            *submesh_idx,
                            *instance_index,
                        );
                        draw_calls += d;
                        instanced_draws += d;
                    }
                }
            }
        }

        // 5b. Depth-tested alpha/additive 3D particle billboards & trails.
        draw_calls += particles.draw(pass, particle_pipelines, cam_bg, textures, slot);

        // 6. Depth-tested translucent scene overlays (Face-Mode blue glow + relief glow).
        draw_calls += self.overlay_blend.draw(
            pass,
            &pipelines.overlay_blend,
            cam_bg,
            textures.bind_group_for(0),
            lighting_bg,
        );
        draw_calls += self.disp_chunks.draw_glow(
            pass,
            &pipelines.overlay_blend,
            cam_bg,
            textures.bind_group_for(0),
            lighting_bg,
        );

        if display_mode == DisplayMode::Wireframe {
            if self.wire_vertex_count > 0
                && let Some(wire_vb) = self.wire_vb.buffer()
            {
                pass.set_pipeline(&pipelines.line);
                pass.set_bind_group(0, cam_bg, &[]);
                pass.set_vertex_buffer(0, wire_vb.slice(0..self.wire_vb.len_bytes()));
                pass.draw(0..self.wire_vertex_count, 0..1);
                draw_calls += 1;
            }
            draw_calls += self
                .disp_chunks
                .draw_lines_slot(pass, &pipelines.line, cam_bg, true);
        }

        if self.line_vertex_count > 0
            && let Some(line_vb) = self.line_vb.buffer()
        {
            pass.set_pipeline(&pipelines.line);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_vertex_buffer(0, line_vb.slice(0..self.line_vb.len_bytes()));
            pass.draw(0..self.line_vertex_count, 0..1);
            draw_calls += 1;
        }
        draw_calls += self
            .disp_chunks
            .draw_lines_slot(pass, &pipelines.line, cam_bg, false);

        draw_calls += self.dynamic_lines.draw(pass, &pipelines.line, cam_bg);

        (draw_calls, instanced_draws)
    }
}
