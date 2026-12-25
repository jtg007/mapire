//! `2048x2048` `Depth32Float` directional sun shadow map, comparison sampler, `@group(2)`
//! lighting bind group, and depth-only shadow pipelines for solids, instances, and displacements.

use crate::instancing::{InstanceRaw, InstancedModelVertex};
use crate::realtime_lighting::{LightingUniform, SHADOW_MAP_SIZE};
use crate::renderer::DEPTH_FORMAT;
use crate::renderer_draw::SceneDrawState;
use crate::vertex::SolidVertex;

/// GPU resources for directional sun shadow mapping and live `LightingUniform` shading.
pub(crate) struct ShadowMapResources {
    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    _shadow_sampler: wgpu::Sampler,
    lighting_buf: wgpu::Buffer,
    lighting_bgl: wgpu::BindGroupLayout,
    lighting_bg: wgpu::BindGroup,
    shadow_pass_bg: wgpu::BindGroup,
    solid_pipeline: wgpu::RenderPipeline,
    instanced_pipeline: wgpu::RenderPipeline,
    disp_pipeline: wgpu::RenderPipeline,
}

impl ShadowMapResources {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("omni_view_sun_shadow_map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("omni_view_sun_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            anisotropy_clamp: 1,
            ..Default::default()
        });

        let lighting_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("omni_view_lighting_uniform"),
            size: LightingUniform::BYTE_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&lighting_buf, 0, &LightingUniform::default().to_le_bytes());

        let lighting_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("omni_view_lighting_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(LightingUniform::BYTE_SIZE as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let lighting_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("omni_view_lighting_bg"),
            layout: &lighting_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lighting_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let shadow_pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("omni_view_shadow_pass_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(LightingUniform::BYTE_SIZE as u64),
                },
                count: None,
            }],
        });
        let shadow_pass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("omni_view_shadow_pass_bg"),
            layout: &shadow_pass_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: lighting_buf.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("omni_view_shadow_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shadow.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("omni_view_shadow_pipeline_layout"),
            bind_group_layouts: &[Some(&shadow_pass_bgl)],
            immediate_size: 0,
        });

        // Render front faces (`cull_mode: Back`) with balanced hardware slope bias + shader normal
        // offset so 16-HU roofs & walls write their outer lit surface into the shadow map (zero
        // interior ceiling-corner light-leak sawtooth), while grazing sunlit walls stay acne-free.
        let shadow_bias = wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 2.2,
            clamp: 0.01,
        };
        let solid_pipeline = create_depth_pipeline(
            device,
            "omni_view_shadow_solid_pipeline",
            &layout,
            &shader,
            "vs_shadow_solid",
            &[Some(SolidVertex::buffer_layout())],
            Some(wgpu::Face::Back),
            shadow_bias,
        );
        let disp_pipeline = create_depth_pipeline(
            device,
            "omni_view_shadow_disp_pipeline",
            &layout,
            &shader,
            "vs_shadow_disp",
            &[Some(SolidVertex::buffer_layout())],
            Some(wgpu::Face::Back),
            shadow_bias,
        );
        let instanced_pipeline = create_depth_pipeline(
            device,
            "omni_view_shadow_instanced_pipeline",
            &layout,
            &shader,
            "vs_shadow_instanced",
            &[
                Some(InstancedModelVertex::buffer_layout()),
                Some(InstanceRaw::buffer_layout()),
            ],
            Some(wgpu::Face::Back),
            shadow_bias,
        );

        Self {
            _shadow_tex: shadow_tex,
            shadow_view,
            _shadow_sampler: shadow_sampler,
            lighting_buf,
            lighting_bgl,
            lighting_bg,
            shadow_pass_bg,
            solid_pipeline,
            instanced_pipeline,
            disp_pipeline,
        }
    }

    #[inline]
    pub(crate) fn lighting_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.lighting_bgl
    }

    #[inline]
    pub(crate) fn lighting_bg(&self) -> &wgpu::BindGroup {
        &self.lighting_bg
    }

    pub(crate) fn write_lighting(&self, queue: &wgpu::Queue, uniform: &LightingUniform) {
        queue.write_buffer(&self.lighting_buf, 0, &uniform.to_le_bytes());
    }

    /// Renders opaque solids, displacements, and instanced props into the `2048x2048` sun depth map.
    pub(crate) fn render_shadow_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        draw_state: &SceneDrawState,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("omni_view_sun_shadow_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(
            0.0,
            0.0,
            SHADOW_MAP_SIZE as f32,
            SHADOW_MAP_SIZE as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);

        if let (Some(vb), Some(ib)) = (draw_state.solid_vb.buffer(), draw_state.solid_ib.buffer())
            && !draw_state.batches.is_empty()
        {
            pass.set_pipeline(&self.solid_pipeline);
            pass.set_bind_group(0, &self.shadow_pass_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(0..draw_state.solid_vb.len_bytes()));
            pass.set_index_buffer(
                ib.slice(0..draw_state.solid_ib.len_bytes()),
                wgpu::IndexFormat::Uint32,
            );
            for batch in &draw_state.batches {
                if !batch.casts_shadow {
                    continue;
                }
                pass.draw_indexed(
                    batch.first_index..(batch.first_index + batch.index_count),
                    0,
                    0..1,
                );
            }
        }

        draw_state
            .disp_chunks
            .draw_depth(&mut pass, &self.disp_pipeline, &self.shadow_pass_bg);
        draw_state.instanced_models.draw_depth_opaque(
            &mut pass,
            &self.instanced_pipeline,
            &self.shadow_pass_bg,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn create_depth_pipeline(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vs_entry: &'static str,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    cull_mode: Option<wgpu::Face>,
    bias: wgpu::DepthBiasState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias,
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}
