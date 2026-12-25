//! Lightweight dynamic line overlay buffers (sculpt brush preview, Playtest 3D overlays) and
//! scene environment uniform tracking extracted from `renderer_draw.rs`.

use omni_map::Map;

use crate::gpu_buffers::GrowableBuffer;
use crate::overlay_compile::append_sculpt_brush_preview;
use crate::overlay_playtest::{PlaytestOverlay, append_playtest_overlay};
use crate::overlays::{OverlayState, SculptBrushPreview};
use crate::vertex::{LineVertex, pack_line_vertices};

#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuDrawBatch {
    pub tex_index: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub casts_shadow: bool,
}

/// Dynamic GPU line buffers updated in O(1) without triggering full `SceneMesh` rebuilds.
pub(crate) struct DynamicLineOverlays {
    brush_preview_vb: GrowableBuffer,
    brush_preview_vertex_count: u32,
    playtest_vb: GrowableBuffer,
    playtest_vertex_count: u32,
}

impl DynamicLineOverlays {
    pub(crate) fn new() -> Self {
        Self {
            brush_preview_vb: GrowableBuffer::new(
                "omni_view_sculpt_brush_vb",
                wgpu::BufferUsages::VERTEX,
            ),
            brush_preview_vertex_count: 0,
            playtest_vb: GrowableBuffer::new("omni_view_playtest_vb", wgpu::BufferUsages::VERTEX),
            playtest_vertex_count: 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.brush_preview_vertex_count = 0;
        self.playtest_vertex_count = 0;
    }

    pub(crate) fn upload_brush_preview(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preview: Option<&SculptBrushPreview>,
    ) {
        let Some(p) = preview else {
            self.brush_preview_vertex_count = 0;
            return;
        };
        let mut lines = Vec::with_capacity(200);
        append_sculpt_brush_preview(p, &mut lines);
        if lines.is_empty() {
            self.brush_preview_vertex_count = 0;
            return;
        }
        self.brush_preview_vb
            .write(device, queue, &pack_line_vertices(&lines));
        self.brush_preview_vertex_count = lines.len() as u32;
    }

    pub(crate) fn upload_playtest_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        playtest: Option<&PlaytestOverlay>,
    ) {
        let Some(pt) = playtest.filter(|p| p.active) else {
            self.playtest_vertex_count = 0;
            return;
        };
        let mut lines: Vec<LineVertex> = Vec::with_capacity(160);
        append_playtest_overlay(pt, &mut lines);
        if lines.is_empty() {
            self.playtest_vertex_count = 0;
            return;
        }
        self.playtest_vb
            .write(device, queue, &pack_line_vertices(&lines));
        self.playtest_vertex_count = lines.len() as u32;
    }

    pub(crate) fn sync_incremental(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlays: &OverlayState,
        last_brush_preview: &mut Option<SculptBrushPreview>,
        last_playtest: &mut Option<PlaytestOverlay>,
    ) -> bool {
        let mut changed = false;
        if *last_brush_preview != overlays.sculpt_brush_preview {
            self.upload_brush_preview(device, queue, overlays.sculpt_brush_preview.as_ref());
            *last_brush_preview = overlays.sculpt_brush_preview;
            changed = true;
        }
        if *last_playtest != overlays.playtest_overlay {
            self.upload_playtest_overlay(device, queue, overlays.playtest_overlay.as_ref());
            *last_playtest = overlays.playtest_overlay.clone();
            changed = true;
        }
        changed
    }

    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        line_pipeline: &wgpu::RenderPipeline,
        cam_bg: &wgpu::BindGroup,
    ) -> usize {
        let mut draws = 0usize;
        if self.brush_preview_vertex_count > 0
            && let Some(bvb) = self.brush_preview_vb.buffer()
        {
            pass.set_pipeline(line_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_vertex_buffer(0, bvb.slice(0..self.brush_preview_vb.len_bytes()));
            pass.draw(0..self.brush_preview_vertex_count, 0..1);
            draws += 1;
        }
        if self.playtest_vertex_count > 0
            && let Some(pvb) = self.playtest_vb.buffer()
        {
            pass.set_pipeline(line_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_vertex_buffer(0, pvb.slice(0..self.playtest_vb.len_bytes()));
            pass.draw(0..self.playtest_vertex_count, 0..1);
            draws += 1;
        }
        draws
    }
}

pub(crate) fn update_scene_env(
    grid_size: &mut f32,
    grid_plane_z: &mut f32,
    show_grid: &mut bool,
    sun_dir: &mut [f32; 3],
    z_cutaway_max: &mut Option<f64>,
    map: &Map,
    overlays: &OverlayState,
) -> (bool, bool) {
    let next_size = if overlays.grid_size.is_finite() {
        overlays.grid_size.clamp(1.0, 1024.0) as f32
    } else {
        64.0
    };
    let next_z = if overlays.grid_plane_z.is_finite() {
        overlays.grid_plane_z as f32
    } else {
        0.0
    };
    let line_grid_changed =
        (*grid_plane_z - next_z).abs() > 1e-4 || *show_grid != overlays.show_grid;
    let mut env_changed = (*grid_size - next_size).abs() > 1e-4 || line_grid_changed;
    if env_changed {
        *grid_size = next_size;
        *grid_plane_z = next_z;
        *show_grid = overlays.show_grid;
    }
    let next_sun = crate::model_mesh::extract_map_sun_dir(map);
    if (0..3).any(|i| (sun_dir[i] - next_sun[i]).abs() > 1e-4) {
        *sun_dir = next_sun;
        env_changed = true;
    }
    if crate::overlay_compile::sync_cutaway(z_cutaway_max, overlays.z_cutaway_max) {
        env_changed = true;
    }
    (env_changed, line_grid_changed)
}
