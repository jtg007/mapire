use crate::instancing::{InstanceRaw, InstancedModelVertex};
use crate::renderer::DEPTH_FORMAT;
use crate::vertex::{LineVertex, SolidVertex};

pub(crate) use crate::viewport_target::MsaaAttachments;

/// Hardware MSAA sample count across the entire 3D Studio Viewport (guaranteed on Vulkan/D3D12/GL).
pub const MSAA_SAMPLE_COUNT: u32 = 4;

/// Bundled render pipelines for `ViewRenderer` (4× MSAA).
pub(crate) struct RendererPipelines {
    pub backdrop: wgpu::RenderPipeline,
    pub grid: wgpu::RenderPipeline,
    pub solid: wgpu::RenderPipeline,
    pub solid_translucent: wgpu::RenderPipeline,
    pub instanced_opaque: wgpu::RenderPipeline,
    pub instanced_translucent: wgpu::RenderPipeline,
    pub overlay_blend: wgpu::RenderPipeline,
    pub line: wgpu::RenderPipeline,
}

impl RendererPipelines {
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        lighting_bgl: &wgpu::BindGroupLayout,
        skybox_bgl: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("omni_view_shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let bg_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("omni_view_grid_backdrop_shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("grid_backdrop.wgsl").into()),
        });
        Self {
            backdrop: create_backdrop_pipeline(
                device,
                &bg_shader,
                camera_bgl,
                skybox_bgl,
                color_format,
            ),
            grid: create_grid_pipeline(device, &bg_shader, camera_bgl, color_format),
            solid: create_solid_pipeline(
                device,
                &shader,
                camera_bgl,
                material_bgl,
                lighting_bgl,
                color_format,
                false,
            ),
            solid_translucent: create_solid_pipeline(
                device,
                &shader,
                camera_bgl,
                material_bgl,
                lighting_bgl,
                color_format,
                true,
            ),
            instanced_opaque: create_instanced_pipeline(
                device,
                &shader,
                camera_bgl,
                material_bgl,
                lighting_bgl,
                color_format,
                false,
            ),
            instanced_translucent: create_instanced_pipeline(
                device,
                &shader,
                camera_bgl,
                material_bgl,
                lighting_bgl,
                color_format,
                true,
            ),
            overlay_blend: create_overlay_blend_pipeline(
                device,
                &shader,
                camera_bgl,
                material_bgl,
                lighting_bgl,
                color_format,
            ),
            line: create_line_pipeline(device, &shader, camera_bgl, color_format),
        }
    }
}

fn msaa_state() -> wgpu::MultisampleState {
    wgpu::MultisampleState {
        count: MSAA_SAMPLE_COUNT,
        mask: !0,
        alpha_to_coverage_enabled: false,
    }
}

/// Fullscreen Source cubemap / studio sky dome & ortho drafting board pipeline.
pub(crate) fn create_backdrop_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    camera_bgl: &wgpu::BindGroupLayout,
    skybox_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omni_view_backdrop_pipeline_layout"),
        bind_group_layouts: &[Some(camera_bgl), Some(skybox_bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("omni_view_backdrop_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_fullscreen"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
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
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_backdrop"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Infinite analytical `fwidth()` multi-scale GPU studio grid pipeline (depth-tested, alpha-blended).
pub(crate) fn create_grid_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    camera_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omni_view_grid_pipeline_layout"),
        bind_group_layouts: &[Some(camera_bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("omni_view_grid_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_fullscreen"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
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
        multisample: msaa_state(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_grid"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_lit_pipeline(
    device: &wgpu::Device,
    label: &'static str,
    shader: &wgpu::ShaderModule,
    vs_entry: &'static str,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    camera_bgl: &wgpu::BindGroupLayout,
    material_bgl: &wgpu::BindGroupLayout,
    lighting_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
    cull_mode: Option<wgpu::Face>,
    depth_write: bool,
    bias: wgpu::DepthBiasState,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omni_view_lit_pipeline_layout"),
        bind_group_layouts: &[Some(camera_bgl), Some(material_bgl), Some(lighting_bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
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
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias,
        }),
        multisample: msaa_state(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_solid"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn create_solid_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    camera_bgl: &wgpu::BindGroupLayout,
    material_bgl: &wgpu::BindGroupLayout,
    lighting_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
    translucent: bool,
) -> wgpu::RenderPipeline {
    let bias = if translucent {
        wgpu::DepthBiasState::default()
    } else {
        wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 1.0,
            clamp: 0.0,
        }
    };
    build_lit_pipeline(
        device,
        if translucent {
            "omni_view_solid_translucent_pipeline"
        } else {
            "omni_view_solid_pipeline"
        },
        shader,
        "vs_solid",
        &[Some(SolidVertex::buffer_layout())],
        camera_bgl,
        material_bgl,
        lighting_bgl,
        color_format,
        Some(wgpu::Face::Back),
        !translucent,
        bias,
    )
}

pub(crate) fn create_instanced_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    camera_bgl: &wgpu::BindGroupLayout,
    material_bgl: &wgpu::BindGroupLayout,
    lighting_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
    translucent: bool,
) -> wgpu::RenderPipeline {
    build_lit_pipeline(
        device,
        if translucent {
            "omni_view_instanced_translucent_pipeline"
        } else {
            "omni_view_instanced_opaque_pipeline"
        },
        shader,
        "vs_instanced",
        &[
            Some(InstancedModelVertex::buffer_layout()),
            Some(InstanceRaw::buffer_layout()),
        ],
        camera_bgl,
        material_bgl,
        lighting_bgl,
        color_format,
        Some(wgpu::Face::Back),
        !translucent,
        wgpu::DepthBiasState::default(),
    )
}

/// Translucent double-sided overlay pipeline (depth-tested, depth-write disabled, alpha-blended)
/// used for Face-Mode translucent blue face glow and gizmo corner plane-drag squares.
pub(crate) fn create_overlay_blend_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    camera_bgl: &wgpu::BindGroupLayout,
    material_bgl: &wgpu::BindGroupLayout,
    lighting_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    build_lit_pipeline(
        device,
        "omni_view_overlay_blend_pipeline",
        shader,
        "vs_solid",
        &[Some(SolidVertex::buffer_layout())],
        camera_bgl,
        material_bgl,
        lighting_bgl,
        color_format,
        None,
        false,
        wgpu::DepthBiasState::default(),
    )
}

pub(crate) fn create_line_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    camera_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omni_view_line_pipeline_layout"),
        bind_group_layouts: &[Some(camera_bgl)],
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("omni_view_line_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_line"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(LineVertex::buffer_layout())],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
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
        multisample: msaa_state(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_line"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}
