use crate::camera::Camera;
use crate::skybox::pack_grid_flags;
use crate::vertex::{
    CameraUniform, DisplayMode, LineVertex, SolidVertex, pack_line_vertices, pack_solid_vertices,
    pack_u32_indices,
};
use crate::viewport::ViewportRect;

/// Maximum viewports rendered in a single pass (1 for Single, 4 for Quad).
pub(crate) const MAX_VIEWPORT_SLOTS: usize = 4;

/// Dynamic GPU buffer written exclusively via `queue.write_buffer` (never persistently mapped).
pub(crate) struct GrowableBuffer {
    label: &'static str,
    usage: wgpu::BufferUsages,
    buffer: Option<wgpu::Buffer>,
    capacity: u64,
    len_bytes: u64,
}

impl GrowableBuffer {
    pub(crate) fn new(label: &'static str, usage: wgpu::BufferUsages) -> Self {
        Self {
            label,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            buffer: None,
            capacity: 0,
            len_bytes: 0,
        }
    }

    /// Uploads `bytes` via `queue.write_buffer`, reallocating only when capacity must grow.
    pub(crate) fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        self.len_bytes = bytes.len() as u64;
        if bytes.is_empty() {
            return;
        }
        // wgpu requires copy sizes to be 4-byte aligned; vertex/index payloads are already aligned.
        let required = align_up_u64(bytes.len() as u64, 4);
        if required > self.capacity || self.buffer.is_none() {
            let new_cap = required.next_power_of_two().max(256);
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap,
                usage: self.usage,
                mapped_at_creation: false,
            }));
            self.capacity = new_cap;
        }
        if let Some(buf) = &self.buffer {
            queue.write_buffer(buf, 0, bytes);
        }
    }

    #[inline]
    pub(crate) fn buffer(&self) -> Option<&wgpu::Buffer> {
        if self.len_bytes == 0 {
            None
        } else {
            self.buffer.as_ref()
        }
    }

    #[inline]
    pub(crate) fn len_bytes(&self) -> u64 {
        self.len_bytes
    }
}

/// Pre-allocated per-viewport camera uniform buffers so a 4-view quad renders in one submission
/// without overwriting earlier viewports' uniform data.
pub(crate) struct CameraUniformSlots {
    layout: wgpu::BindGroupLayout,
    buffers: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
}

impl CameraUniformSlots {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("omni_view_camera_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(CameraUniform::BYTE_SIZE as u64),
                },
                count: None,
            }],
        });

        let mut buffers = Vec::with_capacity(MAX_VIEWPORT_SLOTS);
        let mut bind_groups = Vec::with_capacity(MAX_VIEWPORT_SLOTS);
        for slot in 0..MAX_VIEWPORT_SLOTS {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("omni_view_camera_uniform"),
                size: CameraUniform::BYTE_SIZE as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if slot == 0 {
                    "omni_view_camera_bg_0"
                } else {
                    "omni_view_camera_bg_sub"
                }),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            buffers.push(buf);
            bind_groups.push(bg);
        }

        Self {
            layout,
            buffers,
            bind_groups,
        }
    }

    pub(crate) fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    pub(crate) fn write_slot(&self, queue: &wgpu::Queue, slot: usize, uniform: &CameraUniform) {
        let bytes = uniform.to_le_bytes();
        queue.write_buffer(&self.buffers[slot], 0, &bytes);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_viewports(
        &self,
        queue: &wgpu::Queue,
        viewports: &[(Camera, ViewportRect)],
        display_mode: DisplayMode,
        sun_dir: [f32; 3],
        grid_size: f32,
        grid_plane_z: f32,
        show_grid: bool,
        has_skybox: bool,
        z_cutaway_max: Option<f64>,
    ) {
        let flags = pack_grid_flags(show_grid, has_skybox);
        for (slot, (cam, rect)) in viewports.iter().take(MAX_VIEWPORT_SLOTS).enumerate() {
            let aspect = rect.aspect() as f32;
            let (fwd, _, _) = cam.basis();
            let uniform = CameraUniform::new(
                cam.view_proj_matrix(aspect),
                cam.position.as_vec3().to_array(),
                display_mode,
            )
            .with_sun_dir(sun_dir)
            .with_viewport_meta(
                cam.kind.shader_code(),
                [grid_size, grid_plane_z, flags, cam.ortho_half_height as f32],
                fwd.as_vec3().to_array(),
                aspect,
            )
            .with_z_cutaway(z_cutaway_max);
            self.write_slot(queue, slot, &uniform);
        }
    }

    pub(crate) fn bind_group(&self, slot: usize) -> &wgpu::BindGroup {
        &self.bind_groups[slot]
    }
}

#[inline]
pub(crate) const fn align_up_u64(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[inline]
pub(crate) const fn align_up_u32(value: u32, align: u32) -> u32 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Computes clipped pixel viewport `(x, y, w, h)` clamped inside `(target_w, target_h)`.
#[inline]
pub(crate) fn clamp_viewport_rect(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    target_w: u32,
    target_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    if w == 0 || h == 0 || target_w == 0 || target_h == 0 {
        return None;
    }
    let vx = x.min(target_w.saturating_sub(1));
    let vy = y.min(target_h.saturating_sub(1));
    let vw = w.min(target_w.saturating_sub(vx));
    let vh = h.min(target_h.saturating_sub(vy));
    (vw > 0 && vh > 0).then_some((vx, vy, vw, vh))
}

/// GPU buffers for depth-tested translucent scene overlays (e.g. Face-Mode blue glow).
pub(crate) struct OverlayBlendGpuBuffers {
    pub vb: GrowableBuffer,
    pub ib: GrowableBuffer,
    pub index_count: u32,
}

impl OverlayBlendGpuBuffers {
    pub(crate) fn new() -> Self {
        Self {
            vb: GrowableBuffer::new("omni_view_overlay_blend_vb", wgpu::BufferUsages::VERTEX),
            ib: GrowableBuffer::new("omni_view_overlay_blend_ib", wgpu::BufferUsages::INDEX),
            index_count: 0,
        }
    }

    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        verts: &[SolidVertex],
        indices: &[u32],
    ) {
        let vb = pack_solid_vertices(verts);
        let ib = pack_u32_indices(indices);
        self.vb.write(device, queue, &vb);
        self.ib.write(device, queue, &ib);
        self.index_count = indices.len() as u32;
    }

    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        cam_bg: &wgpu::BindGroup,
        tex_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
    ) -> usize {
        if self.index_count == 0 {
            return 0;
        }
        let (Some(vb), Some(ib)) = (self.vb.buffer(), self.ib.buffer()) else {
            return 0;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, cam_bg, &[]);
        pass.set_bind_group(1, tex_bg, &[]);
        pass.set_bind_group(2, lighting_bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(0..self.vb.len_bytes()));
        pass.set_index_buffer(ib.slice(0..self.ib.len_bytes()), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
        1
    }
}

/// GPU buffers for the always-on-top minimalist Move / Face-Pull Gizmo pass.
pub(crate) struct GizmoGpuBuffers {
    pub vb: GrowableBuffer,
    pub ib: GrowableBuffer,
    pub blend_ib: GrowableBuffer,
    pub line_vb: GrowableBuffer,
    pub index_count: u32,
    pub blend_index_count: u32,
    pub line_count: u32,
}

impl GizmoGpuBuffers {
    pub(crate) fn new() -> Self {
        Self {
            vb: GrowableBuffer::new("omni_view_gizmo_vb", wgpu::BufferUsages::VERTEX),
            ib: GrowableBuffer::new("omni_view_gizmo_ib", wgpu::BufferUsages::INDEX),
            blend_ib: GrowableBuffer::new("omni_view_gizmo_blend_ib", wgpu::BufferUsages::INDEX),
            line_vb: GrowableBuffer::new("omni_view_gizmo_line_vb", wgpu::BufferUsages::VERTEX),
            index_count: 0,
            blend_index_count: 0,
            line_count: 0,
        }
    }

    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        verts: &[SolidVertex],
        opaque_indices: &[u32],
        blend_indices: &[u32],
        lines: &[LineVertex],
    ) {
        let gv = pack_solid_vertices(verts);
        let gi = pack_u32_indices(opaque_indices);
        let gbi = pack_u32_indices(blend_indices);
        let gl = pack_line_vertices(lines);
        self.vb.write(device, queue, &gv);
        self.ib.write(device, queue, &gi);
        self.blend_ib.write(device, queue, &gbi);
        self.line_vb.write(device, queue, &gl);
        self.index_count = opaque_indices.len() as u32;
        self.blend_index_count = blend_indices.len() as u32;
        self.line_count = lines.len() as u32;
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.index_count == 0 && self.blend_index_count == 0 && self.line_count == 0
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        solid_pipeline: &wgpu::RenderPipeline,
        blend_pipeline: &wgpu::RenderPipeline,
        line_pipeline: &wgpu::RenderPipeline,
        cam_bg: &wgpu::BindGroup,
        tex_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
    ) -> usize {
        let mut draws = 0usize;
        if self.index_count > 0
            && let (Some(vb), Some(ib)) = (self.vb.buffer(), self.ib.buffer())
        {
            pass.set_pipeline(solid_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_bind_group(1, tex_bg, &[]);
            pass.set_bind_group(2, lighting_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(0..self.vb.len_bytes()));
            pass.set_index_buffer(ib.slice(0..self.ib.len_bytes()), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
            draws += 1;
        }
        if self.blend_index_count > 0
            && let (Some(vb), Some(ib)) = (self.vb.buffer(), self.blend_ib.buffer())
        {
            pass.set_pipeline(blend_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_bind_group(1, tex_bg, &[]);
            pass.set_bind_group(2, lighting_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(0..self.vb.len_bytes()));
            pass.set_index_buffer(
                ib.slice(0..self.blend_ib.len_bytes()),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed(0..self.blend_index_count, 0, 0..1);
            draws += 1;
        }
        if self.line_count > 0
            && let Some(lvb) = self.line_vb.buffer()
        {
            pass.set_pipeline(line_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_vertex_buffer(0, lvb.slice(0..self.line_vb.len_bytes()));
            pass.draw(0..self.line_count, 0..1);
            draws += 1;
        }
        draws
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_overlay_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        msaa_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
        solid_pipeline: &wgpu::RenderPipeline,
        blend_pipeline: &wgpu::RenderPipeline,
        line_pipeline: &wgpu::RenderPipeline,
        camera_slots: &CameraUniformSlots,
        tex_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
        viewports: &[(crate::camera::Camera, crate::viewport::ViewportRect)],
        width: u32,
        height: u32,
    ) -> usize {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("omni_view_gizmo_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: msaa_view,
                depth_slice: None,
                resolve_target: Some(target_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let mut draws = 0usize;
        for (slot, (_, rect)) in viewports.iter().enumerate() {
            let Some((vx, vy, vw, vh)) =
                clamp_viewport_rect(rect.x, rect.y, rect.width, rect.height, width, height)
            else {
                continue;
            };
            pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
            pass.set_scissor_rect(vx, vy, vw, vh);
            draws += self.draw(
                &mut pass,
                solid_pipeline,
                blend_pipeline,
                line_pipeline,
                camera_slots.bind_group(slot),
                tex_bg,
                lighting_bg,
            );
        }
        draws
    }
}
