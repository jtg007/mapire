//! Stateless GPU descriptor, pipeline, uniform, and offline fallback helpers for `disp_blend`.

use crate::pipelines::MSAA_SAMPLE_COUNT;
use crate::renderer::DEPTH_FORMAT;
use crate::textures::{TextureUpload, upload_mipmapped_rgba};
use crate::vertex::SolidVertex;

pub(crate) const IDENTITY_TRANSFORM: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
const FALLBACK_BASE2_SIZE: u32 = 128;

#[derive(Debug, Clone, Copy)]
pub(crate) struct DispBlendUniform {
    pub base_transform: [f32; 4],
    pub base2_transform: [f32; 4],
    pub mask_transform: [f32; 4],
    pub flags: [f32; 4],
}

impl DispBlendUniform {
    pub(crate) const BYTE_SIZE: u64 = 64;

    pub(crate) fn to_le_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        for (vi, vec) in [
            self.base_transform,
            self.base2_transform,
            self.mask_transform,
            self.flags,
        ]
        .into_iter()
        .enumerate()
        {
            for (ci, val) in vec.into_iter().enumerate() {
                let off = vi * 16 + ci * 4;
                out[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        out
    }
}

pub(crate) struct GpuOwnedTex {
    _tex: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl GpuOwnedTex {
    pub(crate) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        w: u32,
        h: u32,
        rgba: &[u8],
        mips: bool,
    ) -> Self {
        let (_tex, view) = upload_mipmapped_rgba(device, queue, label, w, h, rgba, mips);
        Self { _tex, view }
    }
}

pub(crate) fn create_disp_blend_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("omni_view_disp_blend_bgl"),
        entries: &[
            tex_entry(0),
            tex_entry(1),
            tex_entry(2),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(DispBlendUniform::BYTE_SIZE),
                },
                count: None,
            },
        ],
    })
}

pub(crate) fn create_disp_blend_pipeline(
    device: &wgpu::Device,
    camera_bgl: &wgpu::BindGroupLayout,
    blend_bgl: &wgpu::BindGroupLayout,
    lighting_bgl: &wgpu::BindGroupLayout,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("omni_view_disp_blend_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("disp_blend.wgsl").into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omni_view_disp_blend_pipeline_layout"),
        bind_group_layouts: &[Some(camera_bgl), Some(blend_bgl), Some(lighting_bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("omni_view_disp_blend_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_disp_blend"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(SolidVertex::buffer_layout())],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState {
            count: MSAA_SAMPLE_COUNT,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_disp_blend"),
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
pub(crate) fn make_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    base1: &wgpu::TextureView,
    base2: &wgpu::TextureView,
    modulate: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(base1),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(base2),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(modulate),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: uniform.as_entire_binding(),
            },
        ],
    })
}

pub(crate) fn make_uniform(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: DispBlendUniform,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: DispBlendUniform::BYTE_SIZE,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &data.to_le_bytes());
    buffer
}

#[inline]
pub(crate) fn is_valid_upload(u: &TextureUpload) -> bool {
    let expected = (u.width as usize)
        .saturating_mul(u.height as usize)
        .saturating_mul(4);
    u.width > 0 && u.height > 0 && u.rgba8.len() == expected
}

#[inline]
pub(crate) fn sanitize_transform(t: [f32; 4]) -> [f32; 4] {
    if t.iter().all(|v| v.is_finite()) {
        t
    } else {
        IDENTITY_TRANSFORM
    }
}

/// Deterministic earthy/rocky secondary fallback texture for offline `"blend"` materials.
pub(crate) fn generate_fallback_base2_rgba(key: &str) -> (u32, u32, Vec<u8>) {
    let hash = key.bytes().fold(2166136261u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(16777619)
    });
    let a = [
        118u8.saturating_add((hash & 0x17) as u8),
        92u8.saturating_add(((hash >> 5) & 0x13) as u8),
        66u8.saturating_add(((hash >> 10) & 0x0F) as u8),
    ];
    let b = [
        a[0].saturating_sub(16),
        a[1].saturating_sub(14),
        a[2].saturating_sub(11),
    ];
    let edge = [
        b[0].saturating_sub(10),
        b[1].saturating_sub(10),
        b[2].saturating_sub(8),
    ];
    let size = FALLBACK_BASE2_SIZE as usize;
    let mut rgba = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let col = if x % 32 == 0 || y % 32 == 0 {
                edge
            } else if ((x / 32) + (y / 32)) % 2 == 0 {
                a
            } else {
                b
            };
            let i = (y * size + x) * 4;
            rgba[i..i + 4].copy_from_slice(&[col[0], col[1], col[2], 255]);
        }
    }
    (FALLBACK_BASE2_SIZE, FALLBACK_BASE2_SIZE, rgba)
}
