//! Projected `1:16 -> 1:1` world-space 3D skybox preview extracted from `sky_camera`.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Aabb, Block, Entity, Map};

use crate::camera::Camera;
use crate::displacement::{block_has_displacement, triangulate_displacement_grid};
use crate::gpu_buffers::{CameraUniformSlots, GrowableBuffer, clamp_viewport_rect};
use crate::mesh::compute_hammer_uv;
use crate::model_mesh::{is_non_solid_tool_material, is_skybox_material};
use crate::pipelines::RendererPipelines;
use crate::renderer_dynamic::GpuDrawBatch;
use crate::skybox::SkyboxGpuState;
use crate::textures::{DEFAULT_TEXTURE_SIZE, TextureCache, canonical_material_key};
use crate::vertex::{DisplayMode, SolidVertex, pack_solid_vertices, pack_u32_indices};
use crate::viewport::ViewportRect;

const DEFAULT_SKY_SCALE: f64 = 16.0;
const FALLBACK_SKY_RADIUS_HU: f64 = 1024.0;
const SKY_FAR_CLIP_HU: f64 = 524_288.0;
const SKY_NEAR_CLIP_HU: f64 = 32.0;

/// GPU buffers and extended-far camera uniforms for the background 3D skybox pre-pass.
pub(crate) struct Skybox3dPreview {
    vb: GrowableBuffer,
    ib: GrowableBuffer,
    batches: Vec<GpuDrawBatch>,
    cam_slots: CameraUniformSlots,
    has_geometry: bool,
}

impl Skybox3dPreview {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            vb: GrowableBuffer::new("omni_view_sky3d_vb", wgpu::BufferUsages::VERTEX),
            ib: GrowableBuffer::new("omni_view_sky3d_ib", wgpu::BufferUsages::INDEX),
            batches: Vec::new(),
            cam_slots: CameraUniformSlots::new(device),
            has_geometry: false,
        }
    }

    #[inline]
    pub(crate) const fn has_geometry(&self) -> bool {
        self.has_geometry
    }

    pub(crate) fn clear(&mut self) {
        self.batches.clear();
        self.has_geometry = false;
    }

    /// Extracts projected skybox-compartment brushes/displacements from `map` and uploads them.
    pub(crate) fn rebuild(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &mut TextureCache,
        map: &Map,
    ) {
        self.clear();
        let Some((sky_origin, scale)) = find_sky_camera(map) else {
            return;
        };
        let tex_dims = textures.dimensions_map();
        let playable_centers = collect_playable_centers(map, sky_origin);
        let shell_bounds = find_skybox_shell_bounds(map, sky_origin, &playable_centers);
        let (mut verts, mut by_mat) = (Vec::new(), BTreeMap::<String, Vec<u32>>::new());
        let world_blocks = map.blocks.iter().map(|b| (b, None));
        let ent_blocks = map
            .entities
            .iter()
            .filter(|e| e.is_brush_entity() && !e.classname.eq_ignore_ascii_case("sky_camera"))
            .flat_map(|e| e.blocks.iter().map(move |b| (b, Some(e))));
        for (block, ent) in world_blocks.chain(ent_blocks) {
            if is_skybox_block(block, ent, sky_origin, shell_bounds, &playable_centers) {
                append_projected_block(block, sky_origin, scale, tex_dims, &mut verts, &mut by_mat);
            }
        }
        if by_mat.is_empty() || verts.is_empty() {
            return;
        }
        let fallback_nature = textures
            .dimensions_map()
            .keys()
            .find(|k| {
                k.starts_with("nature/")
                    || k.starts_with("omni_synth/")
                    || k.starts_with("omni/terrain/")
            })
            .cloned();
        let mut indices = Vec::new();
        for (mat, mut mat_indices) in by_mat {
            if mat_indices.is_empty() {
                continue;
            }
            let effective_mat =
                if mat.starts_with("omni_sky/") && !textures.dimensions_map().contains_key(&mat) {
                    if mat.starts_with("omni_sky/skyboxfade_")
                        || mat.starts_with("omni_sky/cloud_abyss_sea_")
                    {
                        continue;
                    }
                    if mat.starts_with("omni_sky/skybox_")
                        && let Some(ref nature) = fallback_nature
                    {
                        nature.as_str()
                    } else {
                        mat.as_str()
                    }
                } else {
                    mat.as_str()
                };
            let tex_index = textures.ensure_material(device, queue, effective_mat);
            let first_index = indices.len() as u32;
            let index_count = mat_indices.len() as u32;
            indices.append(&mut mat_indices);
            self.batches.push(GpuDrawBatch {
                tex_index,
                first_index,
                index_count,
                casts_shadow: false,
            });
        }
        if indices.is_empty() {
            return;
        }
        self.vb.write(device, queue, &pack_solid_vertices(&verts));
        self.ib.write(device, queue, &pack_u32_indices(&indices));
        self.has_geometry = true;
    }

    /// Writes extended-far camera uniforms so `1:16 -> 1:1` horizon ridges never clip on `far`.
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
    ) {
        let extended: Vec<(Camera, ViewportRect)> = viewports
            .iter()
            .map(|(cam, rect)| {
                let mut sky_cam = *cam;
                if !sky_cam.kind.is_ortho() {
                    sky_cam.near = SKY_NEAR_CLIP_HU;
                    sky_cam.far = SKY_FAR_CLIP_HU;
                }
                (sky_cam, *rect)
            })
            .collect();
        self.cam_slots.write_viewports(
            queue,
            &extended,
            display_mode,
            sun_dir,
            grid_size,
            grid_plane_z,
            show_grid,
            has_skybox,
            None,
        );
    }

    /// Renders backdrop + projected 3D skybox into MSAA color before the main scene clears depth.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_pre_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        msaa_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        pipelines: &RendererPipelines,
        skybox: &SkyboxGpuState,
        textures: &TextureCache,
        lighting_bg: &wgpu::BindGroup,
        viewports: &[(Camera, ViewportRect)],
        clear_color: [f32; 4],
        width: u32,
        height: u32,
    ) -> usize {
        let clear = wgpu::Color {
            r: f64::from(clear_color[0]),
            g: f64::from(clear_color[1]),
            b: f64::from(clear_color[2]),
            a: f64::from(clear_color[3]),
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("omni_view_skybox_3d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: msaa_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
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
        let (Some(vb), Some(ib)) = (self.vb.buffer(), self.ib.buffer()) else {
            return 0;
        };
        let mut draws = 0usize;
        for (slot, (cam, rect)) in viewports.iter().enumerate() {
            let Some((vx, vy, vw, vh)) =
                clamp_viewport_rect(rect.x, rect.y, rect.width, rect.height, width, height)
            else {
                continue;
            };
            pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
            pass.set_scissor_rect(vx, vy, vw, vh);
            let sky_cam_bg = self.cam_slots.bind_group(slot);
            pass.set_pipeline(&pipelines.backdrop);
            pass.set_bind_group(0, sky_cam_bg, &[]);
            pass.set_bind_group(1, skybox.bind_group(), &[]);
            pass.draw(0..3, 0..1);
            draws += 1;
            if cam.kind.is_ortho() {
                continue;
            }
            pass.set_pipeline(&pipelines.solid);
            pass.set_bind_group(0, sky_cam_bg, &[]);
            pass.set_bind_group(2, lighting_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(0..self.vb.len_bytes()));
            pass.set_index_buffer(ib.slice(0..self.ib.len_bytes()), wgpu::IndexFormat::Uint32);
            for b in &self.batches {
                pass.set_bind_group(1, textures.bind_group_for(b.tex_index), &[]);
                pass.draw_indexed(b.first_index..(b.first_index + b.index_count), 0, 0..1);
                draws += 1;
            }
        }
        draws
    }
}

fn find_sky_camera(map: &Map) -> Option<(DVec3, f64)> {
    let ent = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))?;
    let origin = ent.origin().filter(|p| p.is_finite())?;
    let scale = ent
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("scale"))
        .and_then(|(_, v)| v.trim().parse::<f64>().ok())
        .filter(|&v| v.is_finite() && v > 0.0 && v <= 256.0)
        .unwrap_or(DEFAULT_SKY_SCALE);
    Some((origin, scale))
}

fn is_tagged_skybox(block: &Block, entity: Option<&Entity>) -> bool {
    let tagged_name = |s: &str| s.starts_with("sky3d_") || s.contains("_omni_skybox_ring");
    tagged_name(&block.id)
        || block.name.as_deref().is_some_and(tagged_name)
        || block.editor_meta.as_ref().is_some_and(|m| {
            m.extra_properties.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("_omni_skybox_ring")
                    || (k.eq_ignore_ascii_case("_omni_63b_tag")
                        && v.eq_ignore_ascii_case("skybox_3d_ring"))
            })
        })
        || entity.is_some_and(|e| {
            e.properties.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("_omni_skybox_ring")
                    || (k.eq_ignore_ascii_case("_omni_63b_tag")
                        && v.eq_ignore_ascii_case("skybox_3d_ring"))
            })
        })
}

fn collect_playable_centers(map: &Map, sky_origin: DVec3) -> Vec<DVec3> {
    let mut out = Vec::new();
    for block in &map.blocks {
        if is_tagged_skybox(block, None)
            || block.faces.iter().any(|f| is_skybox_material(&f.material))
        {
            continue;
        }
        if let Ok(rec) = block.reconstruct() {
            let c = rec.bounds.center();
            if (c - sky_origin).length() > FALLBACK_SKY_RADIUS_HU {
                out.push(c);
            }
        }
    }
    out
}

fn find_skybox_shell_bounds(
    map: &Map,
    sky_origin: DVec3,
    playable_centers: &[DVec3],
) -> Option<Aabb> {
    let (mut mn, mut mx, mut found) = (
        DVec3::splat(f64::INFINITY),
        DVec3::splat(f64::NEG_INFINITY),
        false,
    );
    for block in &map.blocks {
        if !block.faces.iter().any(|f| is_skybox_material(&f.material)) {
            continue;
        }
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        let c = rec.bounds.center();
        let d_sky = (c - sky_origin).length();
        if d_sky > FALLBACK_SKY_RADIUS_HU {
            continue;
        }
        let closer_to_playable = playable_centers.iter().any(|&pc| {
            let inside = (rec.bounds.min.x..=rec.bounds.max.x).contains(&pc.x)
                && (rec.bounds.min.y..=rec.bounds.max.y).contains(&pc.y)
                && (rec.bounds.min.z..=rec.bounds.max.z).contains(&pc.z);
            inside || (c - pc).length() <= d_sky
        });
        if closer_to_playable {
            continue;
        }
        mn = mn.min(rec.bounds.min);
        mx = mx.max(rec.bounds.max);
        found = true;
    }
    found.then(|| Aabb::new(mn, mx).ok()).flatten()
}

fn is_skybox_block(
    block: &Block,
    entity: Option<&Entity>,
    sky_origin: DVec3,
    shell: Option<Aabb>,
    playable_centers: &[DVec3],
) -> bool {
    if is_tagged_skybox(block, entity) {
        return true;
    }
    if playable_centers.is_empty() {
        return false;
    }
    let Ok(rec) = block.reconstruct() else {
        return false;
    };
    let c = rec.bounds.center();
    let d_sky = (c - sky_origin).length();
    let nearer_to_main = playable_centers
        .iter()
        .any(|&pc| (c - pc).length() <= d_sky);
    if nearer_to_main {
        return false;
    }
    if let Some(sh) = shell
        && (sh.min.x..=sh.max.x).contains(&c.x)
        && (sh.min.y..=sh.max.y).contains(&c.y)
        && (sh.min.z..=sh.max.z).contains(&c.z)
    {
        return true;
    }
    d_sky <= FALLBACK_SKY_RADIUS_HU
}

fn append_projected_block(
    block: &Block,
    sky_origin: DVec3,
    scale: f64,
    texture_dims: &BTreeMap<String, [u32; 2]>,
    verts: &mut Vec<SolidVertex>,
    by_mat: &mut BTreeMap<String, Vec<u32>>,
) {
    let Ok(rec) = block.reconstruct() else {
        return;
    };
    let has_disp = block_has_displacement(block);
    for rface in &rec.faces {
        if rface.vertices.len() < 3 {
            continue;
        }
        let Some(src_face) = block.faces.get(rface.face_index) else {
            continue;
        };
        if is_non_solid_tool_material(&src_face.material) {
            continue;
        }
        let mat_key = canonical_material_key(&src_face.material);
        let [tex_w, tex_h] = texture_dims
            .get(&mat_key)
            .copied()
            .unwrap_or(DEFAULT_TEXTURE_SIZE);
        let batch = by_mat.entry(mat_key).or_default();
        if let Some(disp) = &src_face.displacement
            && let Some(grid) =
                triangulate_displacement_grid(disp, &rface.vertices, rface.normal_out)
        {
            let base = verts.len() as u32;
            for (i, &pos) in grid.positions.iter().enumerate() {
                let wp = (pos - sky_origin) * scale;
                let n = grid.normals.get(i).copied().unwrap_or(rface.normal_out);
                verts.push(SolidVertex {
                    position: wp.as_vec3().to_array(),
                    normal: n.as_vec3().to_array(),
                    uv: compute_hammer_uv(src_face, pos, tex_w, tex_h),
                    color: [1.0, 1.0, 1.0, 1.0],
                    tex_index: 0,
                });
            }
            batch.extend(grid.indices.iter().map(|&idx| base + idx));
            continue;
        }
        if has_disp {
            continue;
        }
        let base = verts.len() as u32;
        let normal = rface.normal_out.as_vec3().to_array();
        for &pos in &rface.vertices {
            let wp = (pos - sky_origin) * scale;
            verts.push(SolidVertex {
                position: wp.as_vec3().to_array(),
                normal,
                uv: compute_hammer_uv(src_face, pos, tex_w, tex_h),
                color: [1.0, 1.0, 1.0, 1.0],
                tex_index: 0,
            });
        }
        for k in 1..(rface.vertices.len() - 1) {
            batch.extend_from_slice(&[base, base + k as u32, base + (k + 1) as u32]);
        }
    }
}
