//! GPU buffer store for hardware-instanced StudioMDL meshes and instance arrays.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;

use crate::gpu_buffers::GrowableBuffer;
use crate::instancing::{
    INSTANCE_FLAG_ALPHA_TEST, INSTANCE_FLAG_SELECTED, INSTANCE_FLAG_TRANSLUCENT,
    INSTANCE_FLAG_UNLIT, InstanceRaw, InstancedModelVertex, ModelInstancePlacement,
    OpaqueInstanceBatch, TranslucentDrawItem, TranslucentDrawKind, build_model_placement,
};
use crate::model_mesh::{ViewModelAsset, ViewModelSubmesh};
use crate::overlay_playtest::PlaytestOverlay;
use crate::textures::{TextureCache, canonical_material_key};
use crate::vertex::pack_u32_indices;

pub(crate) struct GpuModelSubmesh {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub tex_index: u32,
    pub alpha_test: bool,
    pub translucent: bool,
    pub unlit: bool,
    pub tint_rgb: [f32; 3],
}

pub(crate) struct GpuModelAsset {
    pub submeshes: Vec<GpuModelSubmesh>,
}

/// GPU cache holding each StudioMDL's vertex/index buffers ONCE plus contiguous instance buffers.
pub(crate) struct InstancedModelStore {
    gpu_models: BTreeMap<String, GpuModelAsset>,
    base_placements: Vec<ModelInstancePlacement>,
    opaque_vb: GrowableBuffer,
    translucent_vb: GrowableBuffer,
    opaque_batches: Vec<OpaqueInstanceBatch>,
    translucent_model_items: Vec<TranslucentDrawItem>,
    prop_count: usize,
    triangle_count: usize,
}

impl InstancedModelStore {
    pub(crate) fn new() -> Self {
        Self {
            gpu_models: BTreeMap::new(),
            base_placements: Vec::new(),
            opaque_vb: GrowableBuffer::new("omni_view_inst_opaque_vb", wgpu::BufferUsages::VERTEX),
            translucent_vb: GrowableBuffer::new(
                "omni_view_inst_trans_vb",
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_batches: Vec::new(),
            translucent_model_items: Vec::new(),
            prop_count: 0,
            triangle_count: 0,
        }
    }

    /// Uploads any model keys in `pending_keys` (or missing from GPU cache) exactly once.
    pub(crate) fn ensure_models_uploaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        models: &BTreeMap<String, ViewModelAsset>,
        pending_keys: &mut BTreeSet<String>,
    ) {
        let keys: Vec<String> = models
            .keys()
            .filter(|k| pending_keys.contains(*k) || !self.gpu_models.contains_key(*k))
            .cloned()
            .collect();
        for key in keys {
            if let Some(asset) = models.get(&key) {
                let gpu = upload_gpu_model(device, queue, textures, asset);
                self.gpu_models.insert(key, gpu);
            }
        }
        pending_keys.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.gpu_models.clear();
        self.base_placements.clear();
        self.opaque_batches.clear();
        self.translucent_model_items.clear();
        self.prop_count = 0;
        self.triangle_count = 0;
    }

    pub(crate) fn sync_placements(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        placements: &[ModelInstancePlacement],
    ) {
        self.base_placements.clear();
        self.base_placements.extend_from_slice(placements);
        self.upload_combined_placements(device, queue, placements);
    }

    /// Uploads any pending playtest vehicle `.mdl` meshes and appends their dynamic instances onto
    /// `base_placements` without rebuilding the static scene mesh.
    pub(crate) fn sync_playtest_models(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        models: &BTreeMap<String, ViewModelAsset>,
        pending_keys: &mut BTreeSet<String>,
        playtest: Option<&PlaytestOverlay>,
    ) {
        self.ensure_models_uploaded(device, queue, textures, models, pending_keys);
        let dyn_list = playtest
            .filter(|p| p.active)
            .map(|p| p.dynamic_models.as_slice())
            .unwrap_or(&[]);
        if dyn_list.is_empty() {
            let base = self.base_placements.clone();
            self.upload_combined_placements(device, queue, &base);
            return;
        }
        let mut combined = Vec::with_capacity(self.base_placements.len() + dyn_list.len());
        combined.extend_from_slice(&self.base_placements);
        for dm in dyn_list {
            if !self.gpu_models.contains_key(&dm.model_key) {
                continue;
            }
            let (bmin, bmax) = models
                .get(&dm.model_key)
                .map_or(([-32.0; 3], [32.0; 3]), |a| (a.bounds_min, a.bounds_max));
            combined.push(build_model_placement(
                &dm.model_key,
                DVec3::from_array(dm.origin),
                dm.angles_deg,
                bmin,
                bmax,
                false,
            ));
        }
        self.upload_combined_placements(device, queue, &combined);
    }

    fn upload_combined_placements(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        placements: &[ModelInstancePlacement],
    ) {
        let mut grouped_opaque: BTreeMap<(String, usize), Vec<InstanceRaw>> = BTreeMap::new();
        let mut trans_raws: Vec<InstanceRaw> = Vec::new();
        self.opaque_batches.clear();
        self.translucent_model_items.clear();
        self.prop_count = 0;
        self.triangle_count = 0;

        for p in placements {
            let Some(gpu) = self.gpu_models.get(&p.model_key) else {
                continue;
            };
            self.prop_count += 1;
            for (sub_idx, sub) in gpu.submeshes.iter().enumerate() {
                if sub.index_count < 3 {
                    continue;
                }
                self.triangle_count += (sub.index_count / 3) as usize;
                let (tint, flags) = instance_tint_and_flags(sub, p.selected);
                let raw = InstanceRaw::from_transform_and_tint(p.transform, tint, flags);
                if sub.translucent {
                    let instance_index = trans_raws.len() as u32;
                    trans_raws.push(raw);
                    self.translucent_model_items.push(TranslucentDrawItem {
                        world_center: p.world_center,
                        kind: TranslucentDrawKind::InstancedModel {
                            model_key: p.model_key.clone(),
                            submesh_idx: sub_idx,
                            instance_index,
                        },
                    });
                } else {
                    grouped_opaque
                        .entry((p.model_key.clone(), sub_idx))
                        .or_default()
                        .push(raw);
                }
            }
        }

        let mut opaque_raws = Vec::new();
        for ((model_key, submesh_idx), mut list) in grouped_opaque {
            let start_instance = opaque_raws.len() as u32;
            let instance_count = list.len() as u32;
            opaque_raws.append(&mut list);
            self.opaque_batches.push(OpaqueInstanceBatch {
                model_key,
                submesh_idx,
                start_instance,
                instance_count,
            });
        }

        let opaque_bytes = pack_instances(&opaque_raws);
        let trans_bytes = pack_instances(&trans_raws);
        self.opaque_vb.write(device, queue, &opaque_bytes);
        self.translucent_vb.write(device, queue, &trans_bytes);
    }

    #[inline]
    pub(crate) const fn prop_count(&self) -> usize {
        self.prop_count
    }

    #[inline]
    pub(crate) const fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    #[inline]
    pub(crate) fn translucent_items(&self) -> &[TranslucentDrawItem] {
        &self.translucent_model_items
    }

    pub(crate) fn draw_opaque(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        cam_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
        textures: &TextureCache,
    ) -> usize {
        let Some(inst_vb) = self.opaque_vb.buffer() else {
            return 0;
        };
        if self.opaque_batches.is_empty() {
            return 0;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, cam_bg, &[]);
        pass.set_bind_group(2, lighting_bg, &[]);
        pass.set_vertex_buffer(1, inst_vb.slice(0..self.opaque_vb.len_bytes()));
        let mut draws = 0usize;
        for batch in &self.opaque_batches {
            let Some(sub) = self
                .gpu_models
                .get(&batch.model_key)
                .and_then(|m| m.submeshes.get(batch.submesh_idx))
            else {
                continue;
            };
            pass.set_bind_group(1, textures.bind_group_for(sub.tex_index), &[]);
            pass.set_vertex_buffer(0, sub.vertex_buffer.slice(..));
            pass.set_index_buffer(sub.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            let end = batch.start_instance + batch.instance_count;
            pass.draw_indexed(0..sub.index_count, 0, batch.start_instance..end);
            draws += 1;
        }
        draws
    }

    pub(crate) fn draw_depth_opaque(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        shadow_bg: &wgpu::BindGroup,
    ) {
        let Some(inst_vb) = self.opaque_vb.buffer() else {
            return;
        };
        if self.opaque_batches.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, shadow_bg, &[]);
        pass.set_vertex_buffer(1, inst_vb.slice(0..self.opaque_vb.len_bytes()));
        for batch in &self.opaque_batches {
            let Some(sub) = self
                .gpu_models
                .get(&batch.model_key)
                .and_then(|m| m.submeshes.get(batch.submesh_idx))
            else {
                continue;
            };
            pass.set_vertex_buffer(0, sub.vertex_buffer.slice(..));
            pass.set_index_buffer(sub.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            let end = batch.start_instance + batch.instance_count;
            pass.draw_indexed(0..sub.index_count, 0, batch.start_instance..end);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_translucent_one(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        cam_bg: &wgpu::BindGroup,
        lighting_bg: &wgpu::BindGroup,
        textures: &TextureCache,
        model_key: &str,
        submesh_idx: usize,
        instance_index: u32,
    ) -> usize {
        let Some(inst_vb) = self.translucent_vb.buffer() else {
            return 0;
        };
        let Some(sub) = self
            .gpu_models
            .get(model_key)
            .and_then(|m| m.submeshes.get(submesh_idx))
        else {
            return 0;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, cam_bg, &[]);
        pass.set_bind_group(1, textures.bind_group_for(sub.tex_index), &[]);
        pass.set_bind_group(2, lighting_bg, &[]);
        pass.set_vertex_buffer(0, sub.vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, inst_vb.slice(0..self.translucent_vb.len_bytes()));
        pass.set_index_buffer(sub.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..sub.index_count, 0, instance_index..(instance_index + 1));
        1
    }
}

fn instance_tint_and_flags(sub: &GpuModelSubmesh, selected: bool) -> ([f32; 3], u32) {
    let sel = if selected {
        [1.04f32, 1.08, 1.14]
    } else {
        [1.0; 3]
    };
    let tint = [0, 1, 2].map(|i| (sub.tint_rgb[i] * sel[i]).clamp(0.0, 1.25));
    let mut flags = u32::from(selected) * INSTANCE_FLAG_SELECTED;
    if sub.alpha_test {
        flags |= INSTANCE_FLAG_ALPHA_TEST;
    } else if sub.unlit {
        flags |= INSTANCE_FLAG_UNLIT;
    } else if sub.translucent {
        flags |= INSTANCE_FLAG_TRANSLUCENT;
    }
    (tint, flags)
}

fn upload_gpu_model(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    textures: &mut TextureCache,
    asset: &ViewModelAsset,
) -> GpuModelAsset {
    let mut submeshes = Vec::with_capacity(asset.submeshes.len());
    for sub in &asset.submeshes {
        let mat_key = canonical_material_key(&sub.material);
        let tex_index = textures.ensure_material(device, queue, &mat_key);
        let (verts, indices) = pack_submesh_geometry(sub);
        let v_bytes = pack_instanced_vertices(&verts);
        let i_bytes = pack_u32_indices(&indices);
        let is_translucent = sub.translucent && !sub.alpha_test;
        submeshes.push(GpuModelSubmesh {
            vertex_buffer: create_static_buffer(
                device,
                queue,
                wgpu::BufferUsages::VERTEX,
                &v_bytes,
            ),
            index_buffer: create_static_buffer(device, queue, wgpu::BufferUsages::INDEX, &i_bytes),
            index_count: indices.len() as u32,
            tex_index,
            alpha_test: sub.alpha_test,
            translucent: is_translucent,
            unlit: sub.unlit,
            tint_rgb: sub.tint_rgb,
        });
    }
    GpuModelAsset { submeshes }
}

fn pack_submesh_geometry(sub: &ViewModelSubmesh) -> (Vec<InstancedModelVertex>, Vec<u32>) {
    let double_sided = sub.no_cull || sub.alpha_test || sub.translucent;
    let v_count = sub.vertices.len() as u32;
    let mut verts: Vec<InstancedModelVertex> = sub
        .vertices
        .iter()
        .map(|v| InstancedModelVertex {
            position: v.position,
            normal: v.normal,
            uv: v.uv,
        })
        .collect();
    if double_sided {
        verts.extend(sub.vertices.iter().map(|v| InstancedModelVertex {
            position: v.position,
            normal: [-v.normal[0], -v.normal[1], -v.normal[2]],
            uv: v.uv,
        }));
    }
    let mut indices = Vec::with_capacity(sub.indices.len() * if double_sided { 2 } else { 1 });
    for tri in sub.indices.chunks_exact(3) {
        if tri[0] >= v_count || tri[1] >= v_count || tri[2] >= v_count {
            continue;
        }
        indices.extend_from_slice(tri);
        if double_sided {
            indices.extend_from_slice(&[v_count + tri[0], v_count + tri[2], v_count + tri[1]]);
        }
    }
    (verts, indices)
}

fn create_static_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    usage: wgpu::BufferUsages,
    bytes: &[u8],
) -> wgpu::Buffer {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("omni_view_inst_model_buf"),
        size: (bytes.len() as u64).max(16),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

fn pack_instanced_vertices(verts: &[InstancedModelVertex]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * (InstancedModelVertex::STRIDE as usize));
    for v in verts {
        v.write_le_bytes(&mut out);
    }
    out
}

fn pack_instances(instances: &[InstanceRaw]) -> Vec<u8> {
    let mut out = Vec::with_capacity(instances.len() * (InstanceRaw::STRIDE as usize));
    for inst in instances {
        inst.write_le_bytes(&mut out);
    }
    out
}
