use std::collections::{BTreeMap, BTreeSet};

use omni_map::Map;

use crate::camera::Camera;
use crate::disp_blend::{BlendMaterialUpload, DispBlendStore};
use crate::gpu_buffers::{CameraUniformSlots, MAX_VIEWPORT_SLOTS};
use crate::mesh::{SceneMesh, SelectionState};
use crate::model_mesh::{DEFAULT_STUDIO_SUN_DIR, ViewModelAsset};
use crate::overlay_playtest::PlaytestOverlay;
use crate::overlays::{OverlayState, SculptBrushPreview};
use crate::particle_gpu::{ParticleGpuCache, ParticlePipelineSet};
use crate::pipelines::{MsaaAttachments, RendererPipelines};
use crate::realtime_lighting::{CachedMapLights, RealtimeOpticsConfig};
use crate::renderer_draw::{SceneDrawState, update_scene_env};
use crate::renderer_frame::record_frame_passes;
use crate::shadow_map::ShadowMapResources;
use crate::skybox::{SkyboxGpuState, SkyboxUpload};
use crate::skybox_3d_preview::Skybox3dPreview;
use crate::textures::{TextureCache, TextureUpload};
use crate::vertex::DisplayMode;
use crate::viewport::ViewportRect;

/// Depth texture format used by `ViewRenderer`.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Default Mapire "Terrain Forge" dark studio viewport background (`#151618`).
pub const DEFAULT_CLEAR_COLOR: [f32; 4] = [0.082, 0.086, 0.094, 1.0];

/// Core `wgpu` 30 3D viewport renderer shared by live `egui-wgpu` and headless offscreen capture.
///
/// Enforces an explicit `dirty` idle-repaint gate (`render_if_dirty` performs zero GPU work when
/// neither scene nor camera nor target size has changed) and uploads all geometry exclusively via
/// `queue.write_buffer`.
pub struct ViewRenderer {
    color_format: wgpu::TextureFormat,
    pipelines: RendererPipelines,
    particle_pipelines: ParticlePipelineSet,
    camera_slots: CameraUniformSlots,
    textures: TextureCache,
    disp_blend: DispBlendStore,
    particles: ParticleGpuCache,
    skybox: SkyboxGpuState,
    skybox_3d: Skybox3dPreview,
    shadow_map: ShadowMapResources,
    cached_lights: CachedMapLights,
    realtime_optics: RealtimeOpticsConfig,
    models: BTreeMap<String, ViewModelAsset>,
    pending_model_uploads: BTreeSet<String>,
    models_dirty: bool,
    textures_dirty: bool,
    show_tool_brushes: bool,
    tool_brushes_dirty: bool,
    sun_dir: [f32; 3],
    draw_state: SceneDrawState,
    attachments: MsaaAttachments,
    grid_size: f32,
    grid_plane_z: f32,
    show_grid: bool,
    z_cutaway_max: Option<f64>,
    display_mode: DisplayMode,
    scene_version: u64,
    camera_version: u64,
    has_scene_uploaded: bool,
    uploaded_wireframe: bool,
    dirty: bool,
    render_count: u64,
    upload_count: u64,
    last_draw_calls: usize,
    last_instanced_draw_calls: usize,
    last_triangle_count: usize,
    last_clear_color: [f32; 4],
    static_triangle_count: usize,
    last_selection: SelectionState,
    last_static_overlays: OverlayState,
    last_brush_preview: Option<SculptBrushPreview>,
    last_playtest_overlay: Option<PlaytestOverlay>,
}

impl ViewRenderer {
    /// Creates 4× MSAA pipelines, studio sky & grid shaders, texture cache, and uniform slots.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let camera_slots = CameraUniformSlots::new(device);
        let textures = TextureCache::new(device, queue);
        let shadow_map = ShadowMapResources::new(device, queue);
        let disp_blend = DispBlendStore::new(
            device,
            queue,
            camera_slots.layout(),
            shadow_map.lighting_bgl(),
            color_format,
        );
        let skybox = SkyboxGpuState::new(device, queue);
        let skybox_3d = Skybox3dPreview::new(device);
        let pipelines = RendererPipelines::new(
            device,
            camera_slots.layout(),
            textures.bind_group_layout(),
            shadow_map.lighting_bgl(),
            skybox.bind_group_layout(),
            color_format,
        );
        let particle_pipelines = ParticlePipelineSet::new(
            device,
            camera_slots.layout(),
            textures.bind_group_layout(),
            color_format,
        );

        Self {
            color_format,
            pipelines,
            particle_pipelines,
            camera_slots,
            textures,
            disp_blend,
            particles: ParticleGpuCache::new(),
            skybox,
            skybox_3d,
            shadow_map,
            cached_lights: CachedMapLights::default(),
            realtime_optics: RealtimeOpticsConfig::default(),
            models: BTreeMap::new(),
            pending_model_uploads: BTreeSet::new(),
            models_dirty: false,
            textures_dirty: false,
            show_tool_brushes: false,
            tool_brushes_dirty: false,
            sun_dir: DEFAULT_STUDIO_SUN_DIR,
            draw_state: SceneDrawState::new(),
            attachments: MsaaAttachments::new(color_format),
            grid_size: 64.0,
            grid_plane_z: 0.0,
            show_grid: true,
            z_cutaway_max: None,
            display_mode: DisplayMode::Textured,
            scene_version: 0,
            camera_version: 0,
            has_scene_uploaded: false,
            uploaded_wireframe: false,
            dirty: true,
            render_count: 0,
            upload_count: 0,
            last_draw_calls: 0,
            last_instanced_draw_calls: 0,
            last_triangle_count: 0,
            last_clear_color: DEFAULT_CLEAR_COLOR,
            static_triangle_count: 0,
            last_selection: SelectionState::default(),
            last_static_overlays: OverlayState::default(),
            last_brush_preview: None,
            last_playtest_overlay: None,
        }
    }

    #[inline]
    pub const fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }
    #[inline]
    pub fn textures(&self) -> &TextureCache {
        &self.textures
    }

    /// Uploads a decoded RGBA8 material texture via `queue.write_texture` and marks dirty.
    pub fn upload_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &TextureUpload,
    ) -> u32 {
        let prev_dims = self.textures.dimensions_for(&upload.material);
        let idx = self.textures.upload(device, queue, upload);
        if !self.disp_blend.has_real_blend(&upload.material)
            && self.disp_blend.invalidate_material(&upload.material)
        {
            self.draw_state.disp_chunks.refresh_blend_bindings(
                device,
                queue,
                &mut self.textures,
                &mut self.disp_blend,
            );
        }
        let next_dims = self.textures.dimensions_for(&upload.material);
        if prev_dims != next_dims {
            self.textures_dirty = true;
        }
        self.upload_count += 1;
        self.dirty = true;
        idx
    }

    /// Uploads the decal version of a material; `size_hu` is its natural size on a surface.
    pub fn upload_decal_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &TextureUpload,
        size_hu: [f64; 2],
    ) -> u32 {
        let idx = self.textures.upload_decal(device, queue, upload, size_hu);
        self.textures_dirty = true;
        self.upload_count += 1;
        self.dirty = true;
        idx
    }

    /// Uploads a 2-texture `WorldVertexTransition` blend material and refreshes disp bindings.
    pub fn upload_blend_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &BlendMaterialUpload,
    ) -> u32 {
        let prev_dims = self.textures.dimensions_for(&upload.material);
        let idx = self
            .disp_blend
            .upload_blend(device, queue, &mut self.textures, upload);
        self.draw_state.disp_chunks.refresh_blend_bindings(
            device,
            queue,
            &mut self.textures,
            &mut self.disp_blend,
        );
        let next_dims = self.textures.dimensions_for(&upload.material);
        if prev_dims != next_dims {
            self.textures_dirty = true;
        }
        self.upload_count += 1;
        self.dirty = true;
        idx
    }

    /// Registers a parsed StudioMDL LOD0 model mesh for real 3D instanced rendering and marks dirty.
    pub fn upload_model(&mut self, asset: ViewModelAsset) {
        self.pending_model_uploads.insert(asset.key.clone());
        self.models.insert(asset.key.clone(), asset);
        self.models_dirty = true;
        self.dirty = true;
    }

    /// Releases cached GPU material textures, StudioMDL meshes, and skybox on map reload.
    pub fn clear_asset_caches(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.models.clear();
        self.pending_model_uploads.clear();
        self.draw_state.instanced_models.clear();
        self.draw_state.disp_chunks.clear();
        self.draw_state.dynamic_lines.clear();
        self.draw_state.decals.clear();
        self.last_brush_preview = None;
        self.last_playtest_overlay = None;
        self.particles.invalidate_batches();
        self.disp_blend.clear();
        self.textures.clear();
        self.skybox.clear(device, queue);
        self.skybox_3d.clear();
        self.cached_lights = CachedMapLights::default();
        self.models_dirty = true;
        self.textures_dirty = true;
        self.dirty = true;
    }

    /// Uploads a 6-face Source skybox cubemap for real in-game sky rendering in 3D viewports.
    pub fn upload_skybox(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, up: &SkyboxUpload) {
        if self.skybox.upload(device, queue, up) {
            self.upload_count += 1;
            self.dirty = true;
        }
    }

    /// Clears the loaded skybox cubemap back to the procedural studio sky dome.
    pub fn clear_skybox(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.skybox.clear(device, queue);
        self.dirty = true;
    }

    #[inline]
    pub fn skybox_name(&self) -> Option<&str> {
        self.skybox.loaded_skyname()
    }
    /// Toggles translucent rendering of `TOOLS/TOOLSSKYBOX` & `TOOLS/TOOLSNODRAW` brushes.
    pub fn set_show_tool_brushes(&mut self, show: bool) {
        if self.show_tool_brushes != show {
            self.show_tool_brushes = show;
            self.tool_brushes_dirty = true;
            self.dirty = true;
        }
    }
    #[inline]
    pub const fn show_tool_brushes(&self) -> bool {
        self.show_tool_brushes
    }
    #[inline]
    pub fn has_model(&self, key: &str) -> bool {
        self.models.contains_key(key)
    }
    pub fn set_display_mode(&mut self, mode: DisplayMode) {
        if self.display_mode != mode {
            self.display_mode = mode;
            self.dirty = true;
        }
    }
    /// Updates real-time optics settings (sun shadows, live lights, 3D skybox, water clock).
    pub fn set_realtime_optics(&mut self, cfg: RealtimeOpticsConfig) {
        if self.realtime_optics != cfg {
            self.realtime_optics = cfg;
            self.dirty = true;
        }
    }
    #[inline]
    pub const fn realtime_optics(&self) -> RealtimeOpticsConfig {
        self.realtime_optics
    }
    #[inline]
    pub const fn display_mode(&self) -> DisplayMode {
        self.display_mode
    }
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }
    #[inline]
    pub const fn render_count(&self) -> u64 {
        self.render_count
    }
    #[inline]
    pub const fn upload_count(&self) -> u64 {
        self.upload_count
    }
    #[inline]
    pub const fn scene_version(&self) -> u64 {
        self.scene_version
    }
    #[inline]
    pub const fn camera_version(&self) -> u64 {
        self.camera_version
    }
    #[inline]
    pub const fn last_draw_calls(&self) -> usize {
        self.last_draw_calls
    }
    #[inline]
    pub const fn last_instanced_draw_calls(&self) -> usize {
        self.last_instanced_draw_calls
    }
    #[inline]
    pub const fn last_instanced_prop_count(&self) -> usize {
        self.draw_state.instanced_models.prop_count()
    }
    #[inline]
    pub const fn last_triangle_count(&self) -> usize {
        self.last_triangle_count
    }

    /// Rebuilds and uploads canonical map geometry ONLY when `scene_version` changed (or wireframe
    /// edges are needed for the first time). Returns `true` if buffers were rebuilt and uploaded.
    pub fn sync_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_version: u64,
        map: &Map,
        selection: &SelectionState,
        overlays: &OverlayState,
    ) -> bool {
        let (env_changed, line_grid_changed) = update_scene_env(
            &mut self.grid_size,
            &mut self.grid_plane_z,
            &mut self.show_grid,
            &mut self.sun_dir,
            &mut self.z_cutaway_max,
            map,
            overlays,
        );
        if env_changed {
            self.dirty = true;
        }
        if self
            .particles
            .sync_billboards(&overlays.particle_billboards)
        {
            self.dirty = true;
        }

        let need_wire = self.display_mode == DisplayMode::Wireframe;
        let base_fresh = self.has_scene_uploaded
            && !line_grid_changed
            && !self.models_dirty
            && !self.textures_dirty
            && !self.tool_brushes_dirty
            && (!need_wire || self.uploaded_wireframe);
        let (rebuilt, changed) = self.draw_state.sync_with_chunks(
            device,
            queue,
            &mut self.textures,
            &mut self.disp_blend,
            &self.models,
            &mut self.pending_model_uploads,
            base_fresh,
            self.scene_version == scene_version,
            map,
            selection,
            overlays,
            need_wire,
            self.show_tool_brushes,
            &mut self.static_triangle_count,
            &mut self.last_triangle_count,
            &mut self.last_selection,
            &mut self.last_static_overlays,
            &mut self.last_brush_preview,
            &mut self.last_playtest_overlay,
        );
        let scene_changed = rebuilt || self.scene_version != scene_version;
        let changed = changed
            | self.draw_state.decals.sync(
                device,
                queue,
                &mut self.textures,
                map,
                selection,
                &overlays.disp_overrides,
                scene_changed,
            );
        if rebuilt {
            self.cached_lights = CachedMapLights::from_map(map);
            self.skybox_3d
                .rebuild(device, queue, &mut self.textures, map);
            self.scene_version = scene_version;
            self.has_scene_uploaded = true;
            self.uploaded_wireframe = need_wire;
            self.models_dirty = false;
            self.textures_dirty = false;
            self.tool_brushes_dirty = false;
            self.upload_count += 1;
            self.dirty = true;
            return true;
        }
        if self.scene_version != scene_version {
            self.cached_lights = CachedMapLights::from_map(map);
            self.skybox_3d
                .rebuild(device, queue, &mut self.textures, map);
        }
        self.scene_version = scene_version;
        if changed {
            self.upload_count += 1;
            self.dirty = true;
        }
        changed
    }

    /// Uploads a pre-built `SceneMesh` to GPU buffers using `queue.write_buffer`.
    pub fn upload_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &SceneMesh,
        has_wireframe: bool,
    ) {
        self.draw_state.disp_chunks.clear();
        self.draw_state.dynamic_lines.clear();
        self.draw_state.decals.clear();
        self.last_brush_preview = None;
        self.last_playtest_overlay = None;
        let total_tris = self.draw_state.upload(
            device,
            queue,
            &mut self.textures,
            &self.models,
            &mut self.pending_model_uploads,
            mesh,
            has_wireframe,
        );
        self.static_triangle_count = total_tris;
        self.uploaded_wireframe = has_wireframe;

        self.last_triangle_count = total_tris;
        self.upload_count += 1;
        self.dirty = true;
    }

    /// Convenience wrapper rendering a single full-target camera when dirty.
    #[allow(clippy::too_many_arguments)]
    pub fn render_single_if_dirty(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        camera_version: u64,
        camera: &Camera,
        clear_color: [f32; 4],
    ) -> bool {
        let rect = ViewportRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        self.render_if_dirty(
            device,
            queue,
            target_view,
            width,
            height,
            camera_version,
            &[(*camera, rect)],
            clear_color,
        )
    }

    /// Renders one or more sub-viewports (Single or 4-view Quad) into `target_view` ONLY when
    /// dirty, camera version changed, clear color changed, or target size changed.
    ///
    /// Performs **zero GPU work** and returns `false` when idle.
    #[allow(clippy::too_many_arguments)]
    pub fn render_if_dirty(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        camera_version: u64,
        viewports: &[(Camera, ViewportRect)],
        clear_color: [f32; 4],
    ) -> bool {
        if width == 0 || height == 0 || viewports.is_empty() {
            return false;
        }
        let size_changed = self.attachments.needs_resize(width, height);
        let camera_changed = camera_version != self.camera_version;
        let clear_changed = clear_color != self.last_clear_color;

        if !self.dirty && !size_changed && !camera_changed && !clear_changed {
            return false;
        }

        self.attachments.ensure(device, width, height);
        let active_count = viewports.len().min(MAX_VIEWPORT_SLOTS);
        let (draw_calls, instanced_draws) = record_frame_passes(
            device,
            queue,
            target_view,
            width,
            height,
            &viewports[..active_count],
            clear_color,
            self.display_mode,
            self.sun_dir,
            self.grid_size,
            self.grid_plane_z,
            self.show_grid,
            self.z_cutaway_max,
            self.realtime_optics,
            &self.cached_lights,
            &self.shadow_map,
            &self.skybox_3d,
            &self.attachments,
            &self.pipelines,
            &self.particle_pipelines,
            &mut self.particles,
            &self.camera_slots,
            &mut self.textures,
            &self.disp_blend,
            &self.skybox,
            &self.draw_state,
        );
        self.dirty = false;
        self.camera_version = camera_version;
        self.last_clear_color = clear_color;
        self.last_draw_calls = draw_calls;
        self.last_instanced_draw_calls = instanced_draws;
        self.render_count += 1;
        true
    }
}
