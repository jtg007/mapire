use std::collections::BTreeMap;

use crate::decals::{DECAL_TEXTURE_PREFIX, decal_texture_key};

/// Default Hammer texture dimensions in texels when a material's VTF has not been loaded yet.
pub const DEFAULT_TEXTURE_SIZE: [u32; 2] = [256, 256];

/// Reserved internal material key for solid unlit overlay geometry (e.g. leak ribbons).
pub const UNLIT_MATERIAL_KEY: &str = "__omni_unlit__";

const FALLBACK_TEX_SIZE: u32 = 128;

/// Plain RGBA8 texture payload handed from `omni-app` (decoded by `omni-source`) into `omni-view`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureUpload {
    pub material: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Normalizes a Source material path (`\` -> `/`, lowercase, trim leading `/`).
pub fn canonical_material_key(material: &str) -> String {
    material
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

/// Half-transparent orange checker shown while a decal texture is loading or missing.
fn missing_decal_rgba() -> (u32, u32, Vec<u8>) {
    const SIZE: usize = 32;
    let mut rgba = Vec::with_capacity(SIZE * SIZE * 4);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let border = x < 2 || y < 2 || x >= SIZE - 2 || y >= SIZE - 2;
            let alpha = match (border, (x / 8 + y / 8) % 2 == 0) {
                (true, _) => 230,
                (false, true) => 120,
                (false, false) => 50,
            };
            rgba.extend([250, 158, 51, alpha]);
        }
    }
    (SIZE as u32, SIZE as u32, rgba)
}

/// Generates a deterministic crisp dev-grid checkerboard fallback texture (`128x128` RGBA8)
/// tinted by material category so untextured or pre-VPK maps stay legible and distinct.
pub fn generate_fallback_rgba(material: &str) -> (u32, u32, Vec<u8>) {
    let key = canonical_material_key(material);
    if key == UNLIT_MATERIAL_KEY {
        return (4, 4, vec![255u8; 4 * 4 * 4]);
    }
    if key.starts_with(DECAL_TEXTURE_PREFIX) {
        return missing_decal_rgba();
    }

    let (base_a, base_b, line_col) = fallback_palette(&key);
    let size = FALLBACK_TEX_SIZE as usize;
    let mut rgba = vec![0u8; size * size * 4];

    for y in 0..size {
        for x in 0..size {
            let is_top_bevel = y < 2 || x < 2;
            let is_bot_bevel = y >= size - 2 || x >= size - 2;
            let is_mid_line = x == size / 2 || y == size / 2;
            let is_minor_grid = (x % 32 == 0) || (y % 32 == 0);
            let is_sub_tick = (x % 16 == 0 && (y < 5 || y >= size - 5))
                || (y % 16 == 0 && (x < 5 || x >= size - 5));
            let checker = ((x / 32) + (y / 32)) % 2 == 0;

            let col = if is_bot_bevel {
                blend_rgb(base_b, [18, 20, 26], 0.42)
            } else if is_top_bevel {
                blend_rgb(base_a, line_col, 0.72)
            } else if is_sub_tick {
                blend_rgb(base_a, line_col, 0.50)
            } else if is_mid_line {
                blend_rgb(base_b, line_col, 0.48)
            } else if is_minor_grid {
                blend_rgb(base_a, line_col, 0.24)
            } else if checker {
                base_a
            } else {
                base_b
            };

            let idx = (y * size + x) * 4;
            rgba[idx] = col[0];
            rgba[idx + 1] = col[1];
            rgba[idx + 2] = col[2];
            rgba[idx + 3] = 255;
        }
    }

    (FALLBACK_TEX_SIZE, FALLBACK_TEX_SIZE, rgba)
}

fn fallback_palette(key: &str) -> ([u8; 3], [u8; 3], [u8; 3]) {
    if key.starts_with("omni_sky/skybox_") {
        ([72, 86, 64], [60, 74, 54], [92, 106, 82])
    } else if key.starts_with("omni_sky/water_skybox_") {
        ([58, 92, 120], [50, 82, 110], [82, 118, 146])
    } else if key.contains("skybox") || key.contains("sky") {
        ([78, 112, 152], [72, 105, 144], [110, 146, 186])
    } else if key.contains("nodraw") {
        ([180, 148, 72], [160, 130, 60], [216, 186, 108])
    } else if key.contains("trigger") || key.contains("clip") {
        ([196, 118, 64], [172, 100, 52], [230, 160, 108])
    } else if key.contains("door") {
        ([92, 114, 138], [80, 100, 122], [136, 162, 188])
    } else if key.contains("roof") || key.contains("shingle") || key.contains("metal") {
        ([134, 96, 84], [118, 84, 74], [172, 134, 122])
    } else if key.contains("floor")
        || key.contains("concrete")
        || key.contains("ground")
        || key.contains("generic")
    {
        // Calm studio charcoal-slate floor avoiding high-contrast distant checker moire.
        ([61, 67, 78], [52, 57, 66], [96, 104, 118])
    } else if key.contains("wall")
        || key.contains("brick")
        || key.contains("wood")
        || key.contains("plaster")
    {
        ([148, 132, 114], [134, 118, 102], [188, 172, 152])
    } else {
        // Deterministic subtle hue variation from FNV-1a hash of the material key.
        let mut hash = 2166136261u32;
        for b in key.as_bytes() {
            hash ^= u32::from(*b);
            hash = hash.wrapping_mul(16777619);
        }
        let r = 98 + ((hash & 0x1F) as u8);
        let g = 102 + (((hash >> 5) & 0x1F) as u8);
        let b = 108 + (((hash >> 10) & 0x1F) as u8);
        (
            [r, g, b],
            [
                r.saturating_sub(12),
                g.saturating_sub(12),
                b.saturating_sub(12),
            ],
            [
                r.saturating_add(32),
                g.saturating_add(32),
                b.saturating_add(32),
            ],
        )
    }
}

fn blend_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let inv = 1.0 - t;
    [
        (a[0] as f32 * inv + b[0] as f32 * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (a[1] as f32 * inv + b[1] as f32 * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (a[2] as f32 * inv + b[2] as f32 * t)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

struct GpuTextureEntry {
    _texture: wgpu::Texture,
    _view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    is_real_upload: bool,
}

/// GPU texture cache storing uploaded VTF textures and procedural dev-grid fallbacks.
pub struct TextureCache {
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    key_to_index: BTreeMap<String, u32>,
    dimensions: BTreeMap<String, [u32; 2]>,
    decal_sizes: BTreeMap<String, [f64; 2]>,
    entries: Vec<GpuTextureEntry>,
    upload_count: u64,
}

impl TextureCache {
    /// Creates a new texture cache and pre-registers index `0` as the unlit white texture.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("omni_view_material_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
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
            label: Some("omni_view_material_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 8,
            border_color: None,
        });

        let mut cache = Self {
            bind_group_layout,
            sampler,
            key_to_index: BTreeMap::new(),
            dimensions: BTreeMap::new(),
            decal_sizes: BTreeMap::new(),
            entries: Vec::new(),
            upload_count: 0,
        };
        cache.ensure_material(device, queue, UNLIT_MATERIAL_KEY);
        cache
    }

    /// Returns the `@group(1)` bind group layout for material textures.
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Returns the map of canonical material keys to uploaded `[width, height]` texel dimensions.
    ///
    /// Materials without an explicit `TextureUpload` are absent so UV calculation uses `256x256`.
    pub fn dimensions_map(&self) -> &BTreeMap<String, [u32; 2]> {
        &self.dimensions
    }

    /// Returns the texel dimensions `[width, height]` for `material`, defaulting to `[256, 256]`.
    pub fn dimensions_for(&self, material: &str) -> [u32; 2] {
        let key = canonical_material_key(material);
        self.dimensions
            .get(&key)
            .copied()
            .unwrap_or(DEFAULT_TEXTURE_SIZE)
    }

    /// World size in Hammer Units of every uploaded decal texture, keyed by `decal_texture_key`.
    pub fn decal_sizes(&self) -> &BTreeMap<String, [f64; 2]> {
        &self.decal_sizes
    }

    /// Uploads the decal version of a material together with its world size.
    pub fn upload_decal(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &TextureUpload,
        size_hu: [f64; 2],
    ) -> u32 {
        let key = decal_texture_key(&upload.material);
        self.decal_sizes.insert(key.clone(), size_hu);
        let keyed = TextureUpload {
            material: key,
            ..upload.clone()
        };
        self.upload(device, queue, &keyed)
    }

    /// Total GPU texture uploads performed so far.
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }

    /// Uploads or replaces a real RGBA8 material texture via `queue.write_texture`.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &TextureUpload,
    ) -> u32 {
        let key = canonical_material_key(&upload.material);
        let expected_len = (upload.width as usize)
            .saturating_mul(upload.height as usize)
            .saturating_mul(4);
        if upload.width == 0 || upload.height == 0 || upload.rgba8.len() != expected_len {
            return self.ensure_material(device, queue, &key);
        }

        let entry = self.create_gpu_entry(
            device,
            queue,
            &key,
            upload.width,
            upload.height,
            &upload.rgba8,
            true,
        );
        self.dimensions
            .insert(key.clone(), [upload.width, upload.height]);
        self.upload_count += 1;

        if let Some(&existing_idx) = self.key_to_index.get(&key) {
            self.entries[existing_idx as usize] = entry;
            existing_idx
        } else {
            let idx = self.entries.len() as u32;
            self.entries.push(entry);
            self.key_to_index.insert(key, idx);
            idx
        }
    }

    /// Ensures a material has a GPU texture (real upload if present, else deterministic fallback).
    pub fn ensure_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material: &str,
    ) -> u32 {
        let key = canonical_material_key(material);
        if let Some(&idx) = self.key_to_index.get(&key) {
            return idx;
        }
        let (w, h, rgba) = generate_fallback_rgba(&key);
        let entry = self.create_gpu_entry(device, queue, &key, w, h, &rgba, false);
        let idx = self.entries.len() as u32;
        self.entries.push(entry);
        self.key_to_index.insert(key, idx);
        self.upload_count += 1;
        idx
    }

    /// Returns whether `material` has a real uploaded texture (not just a procedural fallback).
    pub fn has_real_texture(&self, material: &str) -> bool {
        let key = canonical_material_key(material);
        self.key_to_index
            .get(&key)
            .and_then(|&idx| self.entries.get(idx as usize))
            .is_some_and(|e| e.is_real_upload)
    }

    /// Drops all uploaded GPU textures except slot `0` (reserved unlit white) so switching maps
    /// releases GPU VRAM and reloads modified loose textures cleanly.
    pub fn clear(&mut self) {
        self.entries.truncate(1);
        self.key_to_index.clear();
        self.key_to_index.insert(UNLIT_MATERIAL_KEY.to_owned(), 0);
        self.dimensions.clear();
        self.decal_sizes.clear();
    }

    /// Looks up the bind group for a previously registered `tex_index` (falls back to index 0).
    pub fn bind_group_for(&self, tex_index: u32) -> &wgpu::BindGroup {
        self.entries
            .get(tex_index as usize)
            .unwrap_or(&self.entries[0])
            .bind_group
            .as_ref_identity()
    }

    /// Returns the texture view for a previously registered `tex_index` (falls back to index 0).
    pub(crate) fn view_for(&self, tex_index: u32) -> &wgpu::TextureView {
        &self
            .entries
            .get(tex_index as usize)
            .unwrap_or(&self.entries[0])
            ._view
    }

    #[allow(clippy::too_many_arguments)]
    fn create_gpu_entry(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
        is_real_upload: bool,
    ) -> GpuTextureEntry {
        let (texture, view) =
            upload_mipmapped_rgba(device, queue, label, width, height, rgba, true);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        GpuTextureEntry {
            _texture: texture,
            _view: view,
            bind_group,
            is_real_upload,
        }
    }
}

/// Uploads an RGBA8 texture (with optional 2x2 box-filter mipmap chain) and returns its view.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_mipmapped_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
    generate_mips: bool,
) -> (wgpu::Texture, wgpu::TextureView) {
    let mip_level_count = if generate_mips {
        width.max(height).ilog2() + 1
    } else {
        1
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let (mut mip_w, mut mip_h, mut mip_data) = (width, height, rgba.to_vec());
    for level in 0..mip_level_count {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &mip_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(mip_w * 4),
                rows_per_image: Some(mip_h),
            },
            wgpu::Extent3d {
                width: mip_w,
                height: mip_h,
                depth_or_array_layers: 1,
            },
        );
        if level + 1 < mip_level_count {
            (mip_w, mip_h, mip_data) = downsample_rgba_box(mip_w, mip_h, &mip_data);
        }
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

trait BindGroupRef {
    fn as_ref_identity(&self) -> &wgpu::BindGroup;
}

impl BindGroupRef for wgpu::BindGroup {
    #[inline]
    fn as_ref_identity(&self) -> &wgpu::BindGroup {
        self
    }
}

/// 2x2 box-filter RGBA8 mipmap downsampler eliminating grazing-angle checker moire.
fn downsample_rgba_box(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw as usize) * (nh as usize) * 4];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let idx = [
                ((sy0 * w + sx0) * 4) as usize,
                ((sy0 * w + sx1) * 4) as usize,
                ((sy1 * w + sx0) * 4) as usize,
                ((sy1 * w + sx1) * 4) as usize,
            ];
            let out_i = ((y * nw + x) * 4) as usize;
            for ch in 0..4 {
                let sum = u32::from(src[idx[0] + ch])
                    + u32::from(src[idx[1] + ch])
                    + u32::from(src[idx[2] + ch])
                    + u32::from(src[idx[3] + ch]);
                dst[out_i + ch] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw, nh, dst)
}
