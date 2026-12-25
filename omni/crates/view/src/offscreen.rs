use std::sync::mpsc;
use std::time::Instant;

use omni_map::Map;

use crate::camera::Camera;
use crate::contact_sheet_81::ContactSheetOptions;
use crate::disp_blend::BlendMaterialUpload;
use crate::error::{ViewError, block_on};
use crate::gpu_buffers::align_up_u32;
use crate::mesh::SelectionState;
use crate::model_mesh::ViewModelAsset;
use crate::overlays::OverlayState;
use crate::png_encode::encode_rgba_png;
use crate::prop_preview::render_model_preview_software;
use crate::realtime_lighting::RealtimeOpticsConfig;
use crate::renderer::{DEFAULT_CLEAR_COLOR, ViewRenderer};
use crate::skybox::SkyboxUpload;
use crate::textures::TextureUpload;
use crate::vertex::DisplayMode;
use crate::viewport::{QuadCameras, ViewportLayout, ViewportRect};

const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Configuration for headless offscreen map rendering and PNG capture.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub display_mode: DisplayMode,
    pub selection: SelectionState,
    pub overlays: OverlayState,
    pub textures: Vec<TextureUpload>,
    pub models: Vec<ViewModelAsset>,
    pub skybox: Option<SkyboxUpload>,
    pub show_tool_brushes: bool,
    pub clear_color: [f32; 4],
    pub realtime_optics: RealtimeOpticsConfig,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            display_mode: DisplayMode::Textured,
            selection: SelectionState::default(),
            overlays: OverlayState::default(),
            textures: Vec::new(),
            models: Vec::new(),
            skybox: None,
            show_tool_brushes: false,
            clear_color: DEFAULT_CLEAR_COLOR,
            realtime_optics: RealtimeOpticsConfig::default(),
        }
    }
}

/// Measured GPU frame-rate statistics from `OffscreenRenderer::benchmark_frames`.
#[derive(Debug, Clone)]
pub struct BenchmarkStats {
    pub frames: u32,
    pub elapsed_secs: f64,
    pub fps: f64,
    pub triangle_count: usize,
    pub draw_calls: usize,
    pub instanced_draw_calls: usize,
    pub instanced_prop_count: usize,
    pub upload_count: u64,
    pub render_count: u64,
    pub adapter_name: String,
}

/// Headless `wgpu` 30 renderer for offscreen PNG capture (`look` tool, visual QA, GPU benchmarks).
pub struct OffscreenRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    renderer: ViewRenderer,
    color_texture: Option<wgpu::Texture>,
    color_view: Option<wgpu::TextureView>,
    target_size: (u32, u32),
    next_scene_version: u64,
    next_camera_version: u64,
}

impl OffscreenRenderer {
    /// Initializes a headless `wgpu` device and `ViewRenderer` (Vulkan/DX12/GLES).
    pub fn new() -> Result<Self, ViewError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) {
            Ok(adapter) => adapter,
            Err(_) => block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
            .map_err(|_| ViewError::NoGpuAdapter)?,
        };

        let adapter_name = adapter.get_info().name;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("omni_view_offscreen_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|err| ViewError::DeviceRequest(err.to_string()))?;

        let renderer = ViewRenderer::new(&device, &queue, OFFSCREEN_FORMAT);
        Ok(Self {
            device,
            queue,
            adapter_name,
            renderer,
            color_texture: None,
            color_view: None,
            target_size: (0, 0),
            next_scene_version: 1,
            next_camera_version: 1,
        })
    }

    #[inline]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    #[inline]
    pub fn renderer(&self) -> &ViewRenderer {
        &self.renderer
    }

    #[inline]
    pub fn renderer_mut(&mut self) -> &mut ViewRenderer {
        &mut self.renderer
    }

    /// Uploads a material texture into the internal `ViewRenderer`.
    pub fn upload_texture(&mut self, upload: &TextureUpload) -> u32 {
        self.renderer
            .upload_texture(&self.device, &self.queue, upload)
    }

    /// Uploads an overlay/decal image together with its natural size on the wall.
    pub fn upload_decal_texture(&mut self, upload: &TextureUpload, size_hu: [f64; 2]) {
        self.renderer
            .upload_decal_texture(&self.device, &self.queue, upload, size_hu);
    }

    /// Uploads a 2-texture `WorldVertexTransition` blend material into the internal `ViewRenderer`.
    pub fn upload_blend_material(&mut self, upload: &BlendMaterialUpload) -> u32 {
        self.renderer
            .upload_blend_material(&self.device, &self.queue, upload)
    }

    /// Registers a parsed StudioMDL LOD0 model mesh into the internal `ViewRenderer`.
    pub fn upload_model(&mut self, asset: ViewModelAsset) {
        self.renderer.upload_model(asset);
    }

    /// Releases cached textures, models, and skybox on the internal `ViewRenderer`.
    pub fn clear_asset_caches(&mut self) {
        self.renderer.clear_asset_caches(&self.device, &self.queue);
    }

    /// Clears any loaded skybox cubemap back to the procedural studio sky dome.
    pub fn clear_skybox(&mut self) {
        self.renderer.clear_skybox(&self.device, &self.queue);
    }

    /// Ensures the internal offscreen color target exists at `(width, height)` and returns its view.
    pub fn ensure_color_target(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<&wgpu::TextureView, ViewError> {
        if width == 0 || height == 0 {
            return Err(ViewError::InvalidDimensions { width, height });
        }
        if self.target_size != (width, height) || self.color_view.is_none() {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("omni_view_offscreen_color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: OFFSCREEN_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.color_texture = Some(tex);
            self.color_view = Some(view);
            self.target_size = (width, height);
            self.renderer.mark_dirty();
        }
        Ok(self.color_view.as_ref().expect("color view created above"))
    }

    /// Renders a rotated 3D thumbnail preview of a StudioMDL asset into RGBA8 pixels.
    ///
    /// Delegates cleanly to [`render_model_preview_software`] so thumbnails never contend with the
    /// active viewport GPU pass and behave identically on Linux, Windows, and Wine.
    pub fn render_model_preview_rgba(
        &mut self,
        asset: &ViewModelAsset,
        textures: &[TextureUpload],
        yaw_deg: f64,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ViewError> {
        if width == 0 || height == 0 {
            return Err(ViewError::InvalidDimensions { width, height });
        }
        Ok(render_model_preview_software(
            asset, textures, yaw_deg, width, height,
        ))
    }

    /// Renders `map` from a single `camera` into tightly packed RGBA8 pixels (`width * height * 4`).
    pub fn render_rgba(
        &mut self,
        map: &Map,
        camera: &Camera,
        opts: &RenderOptions,
    ) -> Result<Vec<u8>, ViewError> {
        let rect = ViewportRect {
            x: 0,
            y: 0,
            width: opts.width,
            height: opts.height,
        };
        self.render_viewports_rgba(map, &[(*camera, rect)], opts)
    }

    /// Renders `map` from a single `camera` and encodes the result as valid PNG bytes.
    pub fn render_map_png(
        &mut self,
        map: &Map,
        camera: &Camera,
        opts: &RenderOptions,
    ) -> Result<Vec<u8>, ViewError> {
        let rgba = self.render_rgba(map, camera, opts)?;
        encode_rgba_png(opts.width, opts.height, &rgba)
    }

    /// Renders a 2x2 Hammer-style quad view (`3D`, `TopXY`, `FrontXZ`, `SideYZ`) to PNG bytes.
    pub fn render_quad_png(
        &mut self,
        map: &Map,
        cameras: &QuadCameras,
        opts: &RenderOptions,
    ) -> Result<Vec<u8>, ViewError> {
        let rects = ViewportLayout::Quad.sub_viewports(opts.width, opts.height);
        let viewports: Vec<(Camera, ViewportRect)> = rects
            .into_iter()
            .map(|(kind, rect)| (*cameras.get(kind), rect))
            .collect();
        let rgba = self.render_viewports_rgba(map, &viewports, opts)?;
        encode_rgba_png(opts.width, opts.height, &rgba)
    }

    /// Renders a 2x2 4-panel Visual-QA contact sheet (`OVERVIEW 3D`, `DETAIL / EYE`,
    /// `OPPOSITE 3D`, `TOP-DOWN`) into raw RGBA8 pixels.
    pub fn render_contact_sheet_rgba(
        &mut self,
        map: &Map,
        sheet: &ContactSheetOptions,
        opts: &RenderOptions,
    ) -> Result<Vec<u8>, ViewError> {
        crate::contact_sheet_81::render_contact_sheet_rgba(self, map, sheet, opts)
    }

    /// Renders a 2x2 4-panel Visual-QA contact sheet (`OVERVIEW 3D`, `DETAIL / EYE`,
    /// `OPPOSITE 3D`, `TOP-DOWN`) with dividers, bitmap label pills, and focus crosshair.
    pub fn render_contact_sheet_png(
        &mut self,
        map: &Map,
        sheet: &ContactSheetOptions,
        opts: &RenderOptions,
    ) -> Result<Vec<u8>, ViewError> {
        crate::contact_sheet_81::render_contact_sheet_png(self, map, sheet, opts)
    }

    /// Renders arbitrary sub-viewports into RGBA8 pixels via GPU readback.
    pub fn render_viewports_rgba(
        &mut self,
        map: &Map,
        viewports: &[(Camera, ViewportRect)],
        opts: &RenderOptions,
    ) -> Result<Vec<u8>, ViewError> {
        if opts.width == 0 || opts.height == 0 {
            return Err(ViewError::InvalidDimensions {
                width: opts.width,
                height: opts.height,
            });
        }
        self.ensure_color_target(opts.width, opts.height)?;

        for tex in &opts.textures {
            self.renderer.upload_texture(&self.device, &self.queue, tex);
        }
        for mdl in &opts.models {
            self.renderer.upload_model(mdl.clone());
        }
        self.sync_skybox_for_map(map, opts.skybox.as_ref());
        self.renderer.set_show_tool_brushes(opts.show_tool_brushes);
        self.renderer.set_display_mode(opts.display_mode);
        self.renderer.set_realtime_optics(opts.realtime_optics);

        let scene_ver = self.next_scene_version;
        self.next_scene_version += 1;
        let cam_ver = self.next_camera_version;
        self.next_camera_version += 1;

        self.renderer.sync_scene(
            &self.device,
            &self.queue,
            scene_ver,
            map,
            &opts.selection,
            &opts.overlays,
        );
        let target_view = self
            .color_view
            .as_ref()
            .expect("color target initialized above");
        self.renderer.render_if_dirty(
            &self.device,
            &self.queue,
            target_view,
            opts.width,
            opts.height,
            cam_ver,
            viewports,
            opts.clear_color,
        );

        self.readback_rgba(opts.width, opts.height)
    }

    /// Uploads `map` once and benchmarks `frames` real GPU offscreen frames at `opts.width x height`.
    ///
    /// Performs a warm-up frame first, then renders `frames` consecutive camera-updated frames and
    /// waits for full GPU completion via `device.poll(PollType::wait_indefinitely())`.
    pub fn benchmark_frames(
        &mut self,
        map: &Map,
        camera: &Camera,
        opts: &RenderOptions,
        frames: u32,
    ) -> Result<BenchmarkStats, ViewError> {
        if opts.width == 0 || opts.height == 0 || frames == 0 {
            return Err(ViewError::InvalidDimensions {
                width: opts.width,
                height: opts.height,
            });
        }
        self.ensure_color_target(opts.width, opts.height)?;
        for tex in &opts.textures {
            self.renderer.upload_texture(&self.device, &self.queue, tex);
        }
        for mdl in &opts.models {
            self.renderer.upload_model(mdl.clone());
        }
        self.sync_skybox_for_map(map, opts.skybox.as_ref());
        self.renderer.set_show_tool_brushes(opts.show_tool_brushes);
        self.renderer.set_display_mode(opts.display_mode);
        self.renderer.set_realtime_optics(opts.realtime_optics);

        let scene_ver = self.next_scene_version;
        self.next_scene_version += 1;
        self.renderer.sync_scene(
            &self.device,
            &self.queue,
            scene_ver,
            map,
            &opts.selection,
            &opts.overlays,
        );

        let rect = ViewportRect {
            x: 0,
            y: 0,
            width: opts.width,
            height: opts.height,
        };
        let target_view = self
            .color_view
            .as_ref()
            .expect("color target initialized above");

        // Warm-up render so shader pipeline compilation / initial residency don't skew FPS.
        let warmup_cam = self.next_camera_version;
        self.next_camera_version += 1;
        self.renderer.render_if_dirty(
            &self.device,
            &self.queue,
            target_view,
            opts.width,
            opts.height,
            warmup_cam,
            &[(*camera, rect)],
            opts.clear_color,
        );
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let start = Instant::now();
        let mut cam = *camera;
        for _ in 0..frames {
            cam.rotate_look(0.004, 0.0);
            let cam_ver = self.next_camera_version;
            self.next_camera_version += 1;
            self.renderer.render_if_dirty(
                &self.device,
                &self.queue,
                target_view,
                opts.width,
                opts.height,
                cam_ver,
                &[(cam, rect)],
                opts.clear_color,
            );
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let elapsed_secs = start.elapsed().as_secs_f64().max(1e-9);

        Ok(BenchmarkStats {
            frames,
            elapsed_secs,
            fps: f64::from(frames) / elapsed_secs,
            triangle_count: self.renderer.last_triangle_count(),
            draw_calls: self.renderer.last_draw_calls(),
            instanced_draw_calls: self.renderer.last_instanced_draw_calls(),
            instanced_prop_count: self.renderer.last_instanced_prop_count(),
            upload_count: self.renderer.upload_count(),
            render_count: self.renderer.render_count(),
            adapter_name: self.adapter_name.clone(),
        })
    }

    fn sync_skybox_for_map(&mut self, map: &Map, skybox: Option<&SkyboxUpload>) {
        if let Some(sky) = skybox {
            self.renderer.upload_skybox(&self.device, &self.queue, sky);
            return;
        }
        if let Some(loaded) = self.renderer.skybox_name() {
            let map_sky = map
                .world_properties
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("skyname"))
                .map(|(_, v)| v.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty());
            if map_sky.as_deref() != Some(loaded) {
                self.renderer.clear_skybox(&self.device, &self.queue);
            }
        }
    }

    fn readback_rgba(&self, width: u32, height: u32) -> Result<Vec<u8>, ViewError> {
        let unpadded_bpr = width * 4;
        let padded_bpr = align_up_u32(unpadded_bpr, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buf_size = u64::from(padded_bpr) * u64::from(height);

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("omni_view_readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let color_tex = self
            .color_texture
            .as_ref()
            .expect("color texture initialized above");

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("omni_view_readback_encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|err| ViewError::BufferMap(err.to_string()))?
            .map_err(|err| ViewError::BufferMap(err.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|err| ViewError::BufferMap(err.to_string()))?;
        let mut rgba = Vec::with_capacity((unpadded_bpr as usize) * (height as usize));
        for row in 0..(height as usize) {
            let start = row * (padded_bpr as usize);
            rgba.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
        }
        drop(mapped);
        readback.unmap();
        Ok(rgba)
    }
}
