//! GPU 6-face Source Engine skybox cubemap state & translucent tool-brush overlay helpers (`omni-view`).
//!
//! Expects faces in WebGPU cube layer order `[ft (+X), bk (-X), up (+Y), dn (-Y), rt (+Z), lf (-Z)]`
//! sampled in `grid_backdrop.wgsl` via `vec3<f32>(ray_dir.x, ray_dir.z, ray_dir.y)`.

use glam::DVec3;

use crate::vertex::SolidVertex;

/// Packs `(show_grid, has_skybox)` into the `grid_params.z` shader bitfield (`bit0=grid, bit1=skybox`).
#[inline]
pub(crate) fn pack_grid_flags(show_grid: bool, has_skybox: bool) -> f32 {
    let bits = u32::from(show_grid) | (u32::from(has_skybox) << 1);
    bits as f32
}

/// Emits a translucent unlit glass quad (`mat_kind = 2`) into the overlay-blend buffers for
/// `TOOLS/TOOLSSKYBOX` / `TOOLS/TOOLSNODRAW` faces when `show_tool_brushes` edit mode is enabled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_translucent_tool_face(
    verts: &[DVec3],
    normal_out: DVec3,
    is_skybox: bool,
    highlighted: bool,
    outline_col: Option<[f32; 4]>,
    overlay_verts: &mut Vec<SolidVertex>,
    overlay_indices: &mut Vec<u32>,
) -> [f32; 4] {
    let (fill, edge) = if is_skybox {
        let a = if highlighted { 0.28 } else { 0.14 };
        (
            [0.32, 0.68, 0.98, a],
            outline_col.unwrap_or([0.42, 0.76, 1.0, 0.72]),
        )
    } else {
        let a = if highlighted { 0.38 } else { 0.24 };
        (
            [0.94, 0.76, 0.26, a],
            outline_col.unwrap_or([0.94, 0.76, 0.26, 0.72]),
        )
    };
    if verts.len() >= 3 {
        let n = normal_out.as_vec3().to_array();
        let base = overlay_verts.len() as u32;
        for &p in verts {
            overlay_verts.push(SolidVertex {
                position: p.as_vec3().to_array(),
                normal: n,
                uv: [0.0, 0.0],
                color: fill,
                tex_index: 2,
            });
        }
        for k in 1..(verts.len() - 1) {
            overlay_indices.push(base);
            overlay_indices.push(base + k as u32);
            overlay_indices.push(base + (k + 1) as u32);
        }
    }
    edge
}

/// Plain 6-face RGBA8 skybox cubemap upload handed from `omni-app` into `omni-view`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkyboxUpload {
    pub skyname: String,
    pub face_size: u32,
    pub faces_rgba8: [Vec<u8>; 6],
}

/// GPU cubemap texture, sampler, and `@group(1)` bind group for `fs_backdrop`.
pub(crate) struct SkyboxGpuState {
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    _texture: wgpu::Texture,
    _view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    has_skybox: bool,
    loaded_skyname: String,
}

impl SkyboxGpuState {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("omni_view_skybox_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("omni_view_skybox_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 1.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });

        let dummy_faces = [
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
        ];
        let (texture, view, bind_group) =
            create_cube_resources(device, queue, &bind_group_layout, &sampler, 1, &dummy_faces);

        Self {
            bind_group_layout,
            sampler,
            _texture: texture,
            _view: view,
            bind_group,
            has_skybox: false,
            loaded_skyname: String::new(),
        }
    }

    #[inline]
    pub(crate) fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    #[inline]
    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    #[inline]
    pub(crate) const fn has_skybox(&self) -> bool {
        self.has_skybox
    }

    #[inline]
    pub(crate) fn loaded_skyname(&self) -> Option<&str> {
        self.has_skybox.then_some(self.loaded_skyname.as_str())
    }

    /// Uploads a validated 6-face RGBA8 cubemap. Returns `true` if GPU state changed.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &SkyboxUpload,
    ) -> bool {
        let sz = upload.face_size;
        let expected = (sz as usize).saturating_mul(sz as usize).saturating_mul(4);
        if sz == 0 || expected == 0 || upload.faces_rgba8.iter().any(|f| f.len() != expected) {
            return false;
        }
        let (texture, view, bind_group) = create_cube_resources(
            device,
            queue,
            &self.bind_group_layout,
            &self.sampler,
            sz,
            &upload.faces_rgba8,
        );
        self._texture = texture;
        self._view = view;
        self.bind_group = bind_group;
        self.has_skybox = true;
        self.loaded_skyname = upload.skyname.trim().to_ascii_lowercase();
        true
    }

    /// Resets back to the procedural studio sky dome (`has_skybox = false`).
    pub(crate) fn clear(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.has_skybox && self.loaded_skyname.is_empty() {
            return;
        }
        let dummy = [
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
            vec![36u8, 46, 62, 255],
        ];
        let (texture, view, bind_group) = create_cube_resources(
            device,
            queue,
            &self.bind_group_layout,
            &self.sampler,
            1,
            &dummy,
        );
        self._texture = texture;
        self._view = view;
        self.bind_group = bind_group;
        self.has_skybox = false;
        self.loaded_skyname.clear();
    }
}

fn create_cube_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    face_size: u32,
    faces: &[Vec<u8>; 6],
) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("omni_view_skybox_cube"),
        size: wgpu::Extent3d {
            width: face_size,
            height: face_size,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    for (layer, rgba) in faces.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(face_size * 4),
                rows_per_image: Some(face_size),
            },
            wgpu::Extent3d {
                width: face_size,
                height: face_size,
                depth_or_array_layers: 1,
            },
        );
    }

    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("omni_view_skybox_cube_view"),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("omni_view_skybox_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    (texture, view, bind_group)
}
