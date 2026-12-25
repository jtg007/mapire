//! GPU billboard & trail particle pipeline and per-viewport batch cache for `ViewRenderer`.

use glam::{DVec2, DVec3};

use crate::camera::Camera;
use crate::gpu_buffers::{GrowableBuffer, MAX_VIEWPORT_SLOTS};
use crate::particle_sprites::synthesize_particle_sprite_rgba;
use crate::particles::ParticleBillboard;
use crate::pipelines::MSAA_SAMPLE_COUNT;
use crate::renderer::DEPTH_FORMAT;
use crate::textures::{TextureCache, TextureUpload, canonical_material_key};
use crate::viewport::ViewportRect;

/// Packed particle billboard vertex (36 bytes, locations 0..=2 in `shaders.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ParticleVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl ParticleVertex {
    const STRIDE: u64 = 36;
    const ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x2,
        },
        wgpu::VertexAttribute {
            offset: 20,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x4,
        },
    ];
    const fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: Self::STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
    #[inline]
    fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for v in self.pos.into_iter().chain(self.uv).chain(self.color) {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Alpha + Additive particle render pipelines sharing `camera_bgl`, `texture_bgl`, and MSAA.
pub(crate) struct ParticlePipelineSet {
    pub alpha: wgpu::RenderPipeline,
    pub additive: wgpu::RenderPipeline,
}

impl ParticlePipelineSet {
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_bgl: &wgpu::BindGroupLayout,
        texture_bgl: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("omni_view_particle_shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        Self {
            alpha: build_particle_pipeline(
                device,
                "omni_view_particle_alpha_pipeline",
                &shader,
                camera_bgl,
                texture_bgl,
                color_format,
                wgpu::BlendState::ALPHA_BLENDING,
            ),
            additive: build_particle_pipeline(
                device,
                "omni_view_particle_additive_pipeline",
                &shader,
                camera_bgl,
                texture_bgl,
                color_format,
                additive_blend,
            ),
        }
    }
}

fn build_particle_pipeline(
    device: &wgpu::Device,
    label: &'static str,
    shader: &wgpu::ShaderModule,
    camera_bgl: &wgpu::BindGroupLayout,
    texture_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omni_view_particle_pipeline_layout"),
        bind_group_layouts: &[Some(camera_bgl), Some(texture_bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_particle"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(ParticleVertex::buffer_layout())],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: MSAA_SAMPLE_COUNT,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_particle"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[derive(Debug, Clone, Copy)]
struct ParticleBatch {
    additive: bool,
    tex_index: u32,
    first_vertex: u32,
    vertex_count: u32,
}

/// Per-viewport sorted particle billboard vertex buffers + procedural sprite cache integration.
pub(crate) struct ParticleGpuCache {
    billboards: Vec<ParticleBillboard>,
    vertex_bufs: [GrowableBuffer; MAX_VIEWPORT_SLOTS],
    batches: [Vec<ParticleBatch>; MAX_VIEWPORT_SLOTS],
}

impl ParticleGpuCache {
    pub(crate) fn new() -> Self {
        Self {
            billboards: Vec::new(),
            vertex_bufs: [
                GrowableBuffer::new("omni_view_particles_vb_0", wgpu::BufferUsages::VERTEX),
                GrowableBuffer::new("omni_view_particles_vb_1", wgpu::BufferUsages::VERTEX),
                GrowableBuffer::new("omni_view_particles_vb_2", wgpu::BufferUsages::VERTEX),
                GrowableBuffer::new("omni_view_particles_vb_3", wgpu::BufferUsages::VERTEX),
            ],
            batches: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }
    }

    /// Updates cached world-space billboards; returns `true` when content changed.
    pub(crate) fn sync_billboards(&mut self, next: &[ParticleBillboard]) -> bool {
        if self.billboards.as_slice() == next {
            return false;
        }
        self.billboards.clear();
        self.billboards.extend_from_slice(next);
        true
    }

    /// Drops built batch lists after `TextureCache::clear()` so texture indices are re-resolved.
    pub(crate) fn invalidate_batches(&mut self) {
        for b in &mut self.batches {
            b.clear();
        }
    }

    /// Resolves particle textures (synthesizing soft fallbacks on demand) and builds sorted
    /// camera-facing vertex buffers for every active viewport slot before the render pass begins.
    pub(crate) fn prepare_viewports(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        viewports: &[(Camera, ViewportRect)],
    ) {
        if self.billboards.is_empty() {
            self.invalidate_batches();
            return;
        }
        let tex_indices: Vec<u32> = self
            .billboards
            .iter()
            .map(|bb| ensure_particle_texture(device, queue, textures, &bb.material, bb.additive))
            .collect();
        let active = viewports.len().min(MAX_VIEWPORT_SLOTS);
        let mut order: Vec<(f64, usize)> = Vec::with_capacity(self.billboards.len());
        let mut verts: Vec<ParticleVertex> = Vec::with_capacity(self.billboards.len() * 6);
        let mut bytes: Vec<u8> = Vec::with_capacity(self.billboards.len() * 6 * 36);

        for (slot, (cam, _)) in viewports.iter().take(active).enumerate() {
            let (fwd, right, up) = cam.basis();
            order.clear();
            for (idx, bb) in self.billboards.iter().enumerate() {
                let p = DVec3::from_array(bb.pos);
                if p.is_finite() && bb.radius.is_finite() && bb.radius > 0.05 {
                    order.push(((p - cam.position).dot(fwd), idx));
                }
            }
            order.sort_by(|a, b| b.0.total_cmp(&a.0));

            verts.clear();
            let slot_batches = &mut self.batches[slot];
            slot_batches.clear();
            for &(_, idx) in &order {
                let bb = &self.billboards[idx];
                let tex_index = tex_indices[idx];
                let first_v = verts.len() as u32;
                append_billboard_quad(bb, fwd, right, up, &mut verts);
                let added = (verts.len() as u32) - first_v;
                if added == 0 {
                    continue;
                }
                if let Some(last) = slot_batches.last_mut()
                    && last.additive == bb.additive
                    && last.tex_index == tex_index
                {
                    last.vertex_count += added;
                } else {
                    slot_batches.push(ParticleBatch {
                        additive: bb.additive,
                        tex_index,
                        first_vertex: first_v,
                        vertex_count: added,
                    });
                }
            }
            bytes.clear();
            for v in &verts {
                v.write_le_bytes(&mut bytes);
            }
            self.vertex_bufs[slot].write(device, queue, &bytes);
        }
        for slot in active..MAX_VIEWPORT_SLOTS {
            self.batches[slot].clear();
        }
    }

    /// Records batched alpha/additive particle draw calls for viewport `slot`.
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &ParticlePipelineSet,
        cam_bg: &wgpu::BindGroup,
        textures: &TextureCache,
        slot: usize,
    ) -> usize {
        let Some(batches) = self.batches.get(slot) else {
            return 0;
        };
        let Some(vb) = self.vertex_bufs[slot].buffer() else {
            return 0;
        };
        if batches.is_empty() {
            return 0;
        }
        let (mut draws, mut cur_additive) = (0usize, None);
        for batch in batches {
            if cur_additive != Some(batch.additive) {
                pass.set_pipeline(if batch.additive {
                    &pipelines.additive
                } else {
                    &pipelines.alpha
                });
                pass.set_bind_group(0, cam_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(0..self.vertex_bufs[slot].len_bytes()));
                cur_additive = Some(batch.additive);
            }
            pass.set_bind_group(1, textures.bind_group_for(batch.tex_index), &[]);
            pass.draw(
                batch.first_vertex..(batch.first_vertex + batch.vertex_count),
                0..1,
            );
            draws += 1;
        }
        draws
    }
}

fn ensure_particle_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    textures: &mut TextureCache,
    material: &str,
    additive: bool,
) -> u32 {
    if !material.is_empty() && textures.has_real_texture(material) {
        return textures.ensure_material(device, queue, material);
    }
    let proc_key = format!(
        "__particle_proc__/{}/{}",
        canonical_material_key(material),
        u8::from(additive)
    );
    if textures.has_real_texture(&proc_key) {
        return textures.ensure_material(device, queue, &proc_key);
    }
    let rgba8 = synthesize_particle_sprite_rgba(material, additive, 64);
    textures.upload(
        device,
        queue,
        &TextureUpload {
            material: proc_key,
            width: 64,
            height: 64,
            rgba8,
        },
    )
}

fn append_billboard_quad(
    bb: &ParticleBillboard,
    cam_fwd: DVec3,
    cam_right: DVec3,
    cam_up: DVec3,
    out: &mut Vec<ParticleVertex>,
) {
    let (pos, r, [u0, v0, u1, v1]) = (DVec3::from_array(bb.pos), f64::from(bb.radius), bb.uv_rect);
    let (p0, p1, p2, p3) = if bb.is_trail {
        let dir = DVec3::from_array(bb.vel).normalize_or_zero();
        let axis = if dir.length_squared() > 0.25 {
            dir
        } else {
            cam_up
        };
        let mut side = axis.cross(cam_fwd).normalize_or_zero();
        if side.length_squared() < 0.25 {
            side = cam_right;
        }
        let tail = pos - axis * f64::from(bb.trail_len.max(bb.radius * 2.0));
        (
            tail - side * r,
            tail + side * r,
            pos + side * r,
            pos - side * r,
        )
    } else {
        let sc = DVec2::from_angle(f64::from(bb.rotation_rad));
        let rx = (cam_right * sc.x + cam_up * sc.y) * r;
        let ry = (-cam_right * sc.y + cam_up * sc.x) * r;
        (pos - rx - ry, pos + rx - ry, pos + rx + ry, pos - rx + ry)
    };
    let c = bb.color_rgba;
    let v = |p: DVec3, u: f32, vv: f32| ParticleVertex {
        pos: p.as_vec3().to_array(),
        uv: [u, vv],
        color: c,
    };
    out.extend_from_slice(&[
        v(p0, u0, v1),
        v(p1, u1, v1),
        v(p2, u1, v0),
        v(p0, u0, v1),
        v(p2, u1, v0),
        v(p3, u0, v0),
    ]);
}
