//! GPU `WorldVertexTransition` + `$blendmodulatetexture` material cache for displacements.

use std::collections::BTreeMap;

use crate::disp_blend_gpu::{
    DispBlendUniform, GpuOwnedTex, IDENTITY_TRANSFORM, create_disp_blend_bgl,
    create_disp_blend_pipeline, generate_fallback_base2_rgba, is_valid_upload, make_bg,
    make_uniform, sanitize_transform,
};
use crate::textures::{TextureCache, TextureUpload, canonical_material_key};

/// Uploaded 2-texture Source `WorldVertexTransition` payload (`$basetexture`, `$basetexture2`,
/// optional `$blendmodulatetexture`, and `[sx, sy, tx, ty]` UV transforms).
#[derive(Debug, Clone, PartialEq)]
pub struct BlendMaterialUpload {
    pub material: String,
    pub base: TextureUpload,
    pub base2: Option<TextureUpload>,
    pub blend_modulate: Option<TextureUpload>,
    pub base_transform: [f32; 4],
    pub base2_transform: [f32; 4],
    pub blend_mask_transform: [f32; 4],
    /// `$seamless_scale`: repeats per HU of a texture projected from three sides.
    pub seamless_scale: Option<f32>,
}

struct DispBlendEntry {
    _base2: Option<GpuOwnedTex>,
    _modulate: Option<GpuOwnedTex>,
    _uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    is_real_blend: bool,
}

/// Manages the dedicated 4× MSAA displacement blend pipeline and cached `@group(1)` bindings.
pub(crate) struct DispBlendStore {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    fallback_white: GpuOwnedTex,
    fallback_modulate: GpuOwnedTex,
    fallback_bg: wgpu::BindGroup,
    key_to_index: BTreeMap<String, u32>,
    entries: Vec<Option<DispBlendEntry>>,
    free_slots: Vec<u32>,
}

impl DispBlendStore {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_bgl: &wgpu::BindGroupLayout,
        lighting_bgl: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let bgl = create_disp_blend_bgl(device);
        let pipeline =
            create_disp_blend_pipeline(device, camera_bgl, &bgl, lighting_bgl, color_format);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("omni_view_disp_blend_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let fallback_white = GpuOwnedTex::upload(
            device,
            queue,
            "disp_fb_white",
            1,
            1,
            &[255, 255, 255, 255],
            false,
        );
        let fallback_modulate = GpuOwnedTex::upload(
            device,
            queue,
            "disp_fb_mod",
            1,
            1,
            &[128, 128, 128, 255],
            false,
        );
        let fb_u = make_uniform(
            device,
            queue,
            "disp_fb_u",
            DispBlendUniform {
                base_transform: IDENTITY_TRANSFORM,
                base2_transform: IDENTITY_TRANSFORM,
                mask_transform: IDENTITY_TRANSFORM,
                flags: [0.0; 4],
            },
        );
        let fallback_bg = make_bg(
            device,
            "disp_fb_bg",
            &bgl,
            &fallback_white.view,
            &fallback_white.view,
            &fallback_modulate.view,
            &sampler,
            &fb_u,
        );
        Self {
            bgl,
            pipeline,
            sampler,
            fallback_white,
            fallback_modulate,
            fallback_bg,
            key_to_index: BTreeMap::new(),
            entries: Vec::new(),
            free_slots: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }

    #[inline]
    pub(crate) fn bind_group_for(&self, blend_index: u32) -> &wgpu::BindGroup {
        self.entries
            .get(blend_index as usize)
            .and_then(Option::as_ref)
            .map_or(&self.fallback_bg, |e| &e.bind_group)
    }

    /// Uploads a real `WorldVertexTransition` material, also updating `textures` dimensions.
    pub(crate) fn upload_blend(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        upload: &BlendMaterialUpload,
    ) -> u32 {
        let key = canonical_material_key(&upload.material);
        let mut base_upload = upload.base.clone();
        base_upload.material.clone_from(&key);
        let base1_idx = textures.upload(device, queue, &base_upload);
        let base2 = upload
            .base2
            .as_ref()
            .filter(|u| is_valid_upload(u))
            .map(|u| {
                GpuOwnedTex::upload(
                    device,
                    queue,
                    &format!("{key}#base2"),
                    u.width,
                    u.height,
                    &u.rgba8,
                    true,
                )
            });
        let modulate = upload
            .blend_modulate
            .as_ref()
            .filter(|u| is_valid_upload(u))
            .map(|u| {
                GpuOwnedTex::upload(
                    device,
                    queue,
                    &format!("{key}#mod"),
                    u.width,
                    u.height,
                    &u.rgba8,
                    true,
                )
            });
        let flags = [
            f32::from(u8::from(base2.is_some())),
            f32::from(u8::from(modulate.is_some())),
            0.0,
            upload
                .seamless_scale
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(0.0),
        ];
        self.store_entry(
            device,
            queue,
            key,
            textures.view_for(base1_idx),
            base2,
            modulate,
            DispBlendUniform {
                base_transform: sanitize_transform(upload.base_transform),
                base2_transform: sanitize_transform(upload.base2_transform),
                mask_transform: sanitize_transform(upload.blend_mask_transform),
                flags,
            },
            true,
        )
    }

    /// Returns a cached blend slot or creates a single-texture / offline-fallback binding.
    pub(crate) fn ensure_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        material: &str,
    ) -> u32 {
        let key = canonical_material_key(material);
        if let Some(&idx) = self.key_to_index.get(&key) {
            return idx;
        }
        let base1_idx = textures.ensure_material(device, queue, &key);
        let has_real = textures.has_real_texture(&key);
        let (base2, flags) = if !has_real && key.contains("blend") {
            let (w, h, rgba) = generate_fallback_base2_rgba(&key);
            let tex = GpuOwnedTex::upload(device, queue, &format!("{key}#fb2"), w, h, &rgba, true);
            (Some(tex), [1.0, 0.0, 0.0, 0.0])
        } else {
            (None, [0.0, 0.0, f32::from(u8::from(!has_real)), 0.0])
        };
        self.store_entry(
            device,
            queue,
            key,
            textures.view_for(base1_idx),
            base2,
            None,
            DispBlendUniform {
                base_transform: IDENTITY_TRANSFORM,
                base2_transform: IDENTITY_TRANSFORM,
                mask_transform: IDENTITY_TRANSFORM,
                flags,
            },
            false,
        )
    }

    /// Returns `true` when `material` already holds an uploaded real `BlendMaterialUpload`.
    pub(crate) fn has_real_blend(&self, material: &str) -> bool {
        let key = canonical_material_key(material);
        self.key_to_index
            .get(&key)
            .and_then(|&idx| self.entries.get(idx as usize))
            .and_then(Option::as_ref)
            .is_some_and(|e| e.is_real_blend)
    }

    /// Invalidates a cached blend entry so a subsequent `ensure_material` picks up a new upload.
    pub(crate) fn invalidate_material(&mut self, material: &str) -> bool {
        let key = canonical_material_key(material);
        let Some(idx) = self.key_to_index.remove(&key) else {
            return false;
        };
        if let Some(slot) = self.entries.get_mut(idx as usize) {
            *slot = None;
            self.free_slots.push(idx);
        }
        true
    }

    /// Clears all cached displacement blend entries on map reload.
    pub(crate) fn clear(&mut self) {
        self.key_to_index.clear();
        self.entries.clear();
        self.free_slots.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn store_entry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: String,
        base1_view: &wgpu::TextureView,
        base2: Option<GpuOwnedTex>,
        modulate: Option<GpuOwnedTex>,
        data: DispBlendUniform,
        is_real_blend: bool,
    ) -> u32 {
        let uniform = make_uniform(device, queue, &format!("{key}#u"), data);
        let bind_group = make_bg(
            device,
            &format!("{key}#bg"),
            &self.bgl,
            base1_view,
            base2
                .as_ref()
                .map_or(&self.fallback_white.view, |t| &t.view),
            modulate
                .as_ref()
                .map_or(&self.fallback_modulate.view, |t| &t.view),
            &self.sampler,
            &uniform,
        );
        let entry = DispBlendEntry {
            _base2: base2,
            _modulate: modulate,
            _uniform: uniform,
            bind_group,
            is_real_blend,
        };
        if let Some(&existing) = self.key_to_index.get(&key) {
            self.entries[existing as usize] = Some(entry);
            return existing;
        }
        let idx = if let Some(reused) = self.free_slots.pop() {
            self.entries[reused as usize] = Some(entry);
            reused
        } else {
            self.entries.push(Some(entry));
            (self.entries.len() - 1) as u32
        };
        self.key_to_index.insert(key, idx);
        idx
    }
}
