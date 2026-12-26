//! `wgpu` 30 + `egui_winit` / `egui_wgpu` window surface lifecycle and `PendingTexturesDelta`
//! accumulator extracted from `window.rs` / `workspace_host.rs` (`<= 600` lines per file).

use std::sync::Arc;
use std::time::{Duration, Instant};

use omni_session::GraphicsBackend;
use omni_view::{ViewRenderer, ViewportTarget};
use winit::dpi::LogicalSize;
use winit::event_loop::ActiveEventLoop;
use winit::window::{Icon, Window, WindowAttributes};

use crate::gui::workspace_host::{StudioHost, block_on_simple};

pub(crate) const SURFACE_RETRY_DELAY: Duration = Duration::from_millis(16);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SurfaceHealth {
    Ready,
    NeedsConfigure,
    NeedsRecreate,
}

#[derive(Clone, Copy)]
pub(crate) enum NextFrame {
    Idle,
    Immediate,
    After(Duration),
}

// Field drop order is intentional: clear pending texture deltas and release GPU/egui resources
// before dropping `surface`, `device`, `instance`, and finally `window`.
pub(crate) struct GpuWindowState {
    pub(crate) pending_textures_delta: PendingTexturesDelta,
    pub(crate) egui_renderer: egui_wgpu::Renderer,
    pub(crate) view_renderer: ViewRenderer,
    pub(crate) viewport_target: ViewportTarget,
    pub(crate) viewport_tex_id: Option<egui::TextureId>,
    pub(crate) egui_state: egui_winit::State,
    pub(crate) egui_ctx: egui::Context,
    pub(crate) surface: Option<wgpu::Surface<'static>>,
    pub(crate) surface_config: wgpu::SurfaceConfiguration,
    pub(crate) surface_health: SurfaceHealth,
    pub(crate) queue: wgpu::Queue,
    pub(crate) device: wgpu::Device,
    pub(crate) instance: wgpu::Instance,
    pub(crate) window: Arc<Window>,
    pub(crate) active_gpu_info: String,
    pub(crate) fallback_notice: Option<String>,
    pub(crate) last_frame_instant: Instant,
}

impl GpuWindowState {
    pub(crate) fn ensure_surface_ready(&mut self) -> bool {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            self.surface_health = SurfaceHealth::NeedsConfigure;
            return false;
        }
        if self.surface_health == SurfaceHealth::NeedsRecreate || self.surface.is_none() {
            // Drop old surface first: DirectComposition on Windows allows one surface per window.
            self.surface = None;
            match self.instance.create_surface(Arc::clone(&self.window)) {
                Ok(surface) => {
                    self.surface = Some(surface);
                    self.surface_health = SurfaceHealth::NeedsConfigure;
                }
                Err(err) => {
                    eprintln!("Mapire: failed to recreate GPU surface: {err}");
                    return false;
                }
            }
        }
        let size_changed =
            self.surface_config.width != size.width || self.surface_config.height != size.height;
        if self.surface_health == SurfaceHealth::NeedsConfigure || size_changed {
            self.surface_config.width = size.width;
            self.surface_config.height = size.height;
            let Some(surface) = self.surface.as_ref() else {
                return false;
            };
            surface.configure(&self.device, &self.surface_config);
            self.surface_health = SurfaceHealth::Ready;
            self.view_renderer.mark_dirty();
        }
        true
    }
}

/// 64 x 64 pixels of `packaging/mapire.svg`.
const ICON_RGBA: &[u8] = include_bytes!("../../assets/icon_64.rgba");
const ICON_PX: u32 = 64;

fn window_attributes() -> WindowAttributes {
    let attributes = Window::default_attributes()
        .with_title("Mapire")
        .with_inner_size(LogicalSize::new(1440.0, 900.0))
        .with_window_icon(Icon::from_rgba(ICON_RGBA.to_vec(), ICON_PX, ICON_PX).ok());
    // Desktops on Linux find the icon through this name, see `packaging/linux/mapire.desktop`.
    #[cfg(target_os = "linux")]
    let attributes = {
        use winit::platform::{wayland, x11};
        let named = wayland::WindowAttributesExtWayland::with_name(attributes, "mapire", "mapire");
        x11::WindowAttributesExtX11::with_name(named, "mapire", "mapire")
    };
    attributes
}

fn is_running_under_wine() -> bool {
    cfg!(windows)
        && (std::env::var_os("WINELOADER").is_some()
            || std::env::var_os("WINEPREFIX").is_some()
            || std::path::Path::new(r"C:\windows\system32\winevulkan.dll").exists())
}

fn backend_candidates(preferred: GraphicsBackend) -> Vec<(wgpu::Backends, GraphicsBackend)> {
    let mut out = Vec::new();
    let mut push_unique = |b: wgpu::Backends, k: GraphicsBackend| {
        if !out.iter().any(|&(eb, _)| eb == b) {
            out.push((b, k));
        }
    };
    match preferred {
        GraphicsBackend::Vulkan => push_unique(wgpu::Backends::VULKAN, GraphicsBackend::Vulkan),
        GraphicsBackend::Dx12 => push_unique(wgpu::Backends::DX12, GraphicsBackend::Dx12),
        GraphicsBackend::Gl => push_unique(wgpu::Backends::GL, GraphicsBackend::Gl),
        GraphicsBackend::Auto => {
            if let Some(env_b) = wgpu::Backends::from_env() {
                push_unique(env_b, GraphicsBackend::Auto);
            }
        }
    }
    if cfg!(windows) {
        if is_running_under_wine() {
            push_unique(wgpu::Backends::VULKAN, GraphicsBackend::Vulkan);
            push_unique(wgpu::Backends::DX12, GraphicsBackend::Dx12);
            push_unique(wgpu::Backends::GL, GraphicsBackend::Gl);
        } else {
            push_unique(wgpu::Backends::DX12, GraphicsBackend::Dx12);
            push_unique(wgpu::Backends::VULKAN, GraphicsBackend::Vulkan);
            push_unique(wgpu::Backends::GL, GraphicsBackend::Gl);
        }
    } else {
        push_unique(wgpu::Backends::VULKAN, GraphicsBackend::Vulkan);
        push_unique(wgpu::Backends::GL, GraphicsBackend::Gl);
    }
    out
}

pub(crate) fn init_gpu_window(
    event_loop: &ActiveEventLoop,
    preferred: GraphicsBackend,
) -> Result<GpuWindowState, String> {
    let window = Arc::new(
        event_loop
            .create_window(window_attributes())
            .map_err(|err| format!("create window: {err}"))?,
    );
    let mut last_err = String::from("no compatible GPU adapter found");
    let candidates = backend_candidates(preferred);
    let mut chosen = None;
    // Try hardware adapters across ALL candidate backends before falling back to software WARP/llvmpipe.
    'search: for force_fallback_adapter in [false, true] {
        for (idx, &(backends, kind)) in candidates.iter().enumerate() {
            let mut desc = wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
                event_loop.owned_display_handle(),
            ));
            desc.backends = backends;
            let instance = wgpu::Instance::new(desc);
            let Ok(surface) = instance.create_surface(Arc::clone(&window)) else {
                last_err = format!("create surface for {}", kind.label());
                continue;
            };
            let req_adapter = |power_preference| {
                let req = wgpu::RequestAdapterOptions {
                    power_preference,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter,
                    ..Default::default()
                };
                block_on_simple(instance.request_adapter(&req)).ok()
            };
            let adapter = if force_fallback_adapter {
                req_adapter(wgpu::PowerPreference::LowPower)
            } else {
                req_adapter(wgpu::PowerPreference::HighPerformance)
                    .or_else(|| req_adapter(wgpu::PowerPreference::LowPower))
            };
            let Some(adapter) = adapter else {
                last_err = format!("no GPU adapter for {}", kind.label());
                continue;
            };
            let Ok((device, queue)) =
                block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("omni_window_device"),
                    ..Default::default()
                }))
            else {
                last_err = format!("request GPU device for {}", kind.label());
                continue;
            };
            let size = window.inner_size();
            let Some(surface_config) =
                surface.get_default_config(&adapter, size.width.max(1), size.height.max(1))
            else {
                last_err = format!("unsupported surface config for {}", kind.label());
                continue;
            };
            let fallback_notice = (idx > 0 && preferred != GraphicsBackend::Auto).then(|| {
                format!(
                    "Requested {} renderer was unavailable; using {:?} instead.",
                    preferred.label(),
                    adapter.get_info().backend
                )
            });
            chosen = Some((
                instance,
                surface,
                adapter,
                device,
                queue,
                surface_config,
                fallback_notice,
            ));
            break 'search;
        }
    }
    let (instance, surface, adapter, device, queue, mut surface_config, fallback_notice) =
        chosen.ok_or_else(|| format!("request GPU adapter: {last_err}"))?;
    let info = adapter.get_info();
    let active_gpu_info = format!("{:?} · {}", info.backend, info.name);

    let size = window.inner_size();
    let caps = surface.get_capabilities(&adapter);
    if let Some(non_srgb) = caps.formats.iter().copied().find(|f| !f.is_srgb()) {
        surface_config.format = non_srgb;
    }
    if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
        surface_config.present_mode = wgpu::PresentMode::Fifo;
    }
    let surface_health = if size.width > 0 && size.height > 0 {
        surface.configure(&device, &surface_config);
        SurfaceHealth::Ready
    } else {
        SurfaceHealth::NeedsConfigure
    };

    let egui_ctx = egui::Context::default();
    let max_tex = device.limits().max_texture_dimension_2d as usize;
    let scale = Some(window.scale_factor() as f32);
    let egui_state = egui_winit::State::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        window.as_ref(),
        scale,
        Some(winit::window::Theme::Dark),
        Some(max_tex),
    );
    let egui_renderer =
        egui_wgpu::Renderer::new(&device, surface_config.format, Default::default());
    let view_fmt = wgpu::TextureFormat::Rgba8Unorm;
    Ok(GpuWindowState {
        pending_textures_delta: PendingTexturesDelta::default(),
        egui_renderer,
        view_renderer: ViewRenderer::new(&device, &queue, view_fmt),
        viewport_target: ViewportTarget::new(view_fmt),
        viewport_tex_id: None,
        egui_state,
        egui_ctx,
        surface: Some(surface),
        surface_config,
        surface_health,
        queue,
        device,
        instance,
        window,
        active_gpu_info,
        fallback_notice,
        last_frame_instant: Instant::now(),
    })
}

pub(crate) fn render_frame(host: &mut StudioHost, gpu: &mut GpuWindowState) -> NextFrame {
    if !gpu.ensure_surface_ready() {
        return if gpu.surface_health == SurfaceHealth::NeedsRecreate {
            NextFrame::After(SURFACE_RETRY_DELAY)
        } else {
            NextFrame::Idle
        };
    }

    let now = Instant::now();
    let frame_dt = (now - gpu.last_frame_instant).as_secs_f64();
    gpu.last_frame_instant = now;
    let playtest_ticking = host.tick_playtest_frame(frame_dt);

    let prev_desired = host.viewport_desired_px();
    host.sync_viewport_texture(
        &mut gpu.view_renderer,
        &mut gpu.viewport_target,
        &mut gpu.egui_renderer,
        &mut gpu.viewport_tex_id,
        &gpu.device,
        &gpu.queue,
    );
    let prev_versions = host.live_frame_versions();

    let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
    let tex_id = gpu.viewport_tex_id;
    let full_output = gpu.egui_ctx.run_ui(raw_input, |ui| {
        let _ = host.draw_ui(ui, tex_id);
    });
    gpu.egui_state
        .handle_platform_output(&gpu.window, full_output.platform_output);
    gpu.pending_textures_delta
        .absorb(full_output.textures_delta);

    let repaint_delay = full_output
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .map_or(Duration::MAX, |vp| vp.repaint_delay);
    let viewport_resized = host.viewport_desired_px() != prev_desired;
    let scene_or_cam_updated = host.live_frame_versions() != prev_versions;

    let Some(surface) = gpu.surface.as_ref() else {
        gpu.surface_health = SurfaceHealth::NeedsRecreate;
        return NextFrame::Immediate;
    };
    use wgpu::CurrentSurfaceTexture as SurfaceTex;
    let frame = match surface.get_current_texture() {
        SurfaceTex::Success(tex) => tex,
        SurfaceTex::Suboptimal(tex) => {
            gpu.surface_health = SurfaceHealth::NeedsConfigure;
            tex
        }
        SurfaceTex::Outdated => {
            gpu.surface_health = SurfaceHealth::NeedsConfigure;
            return NextFrame::Immediate;
        }
        SurfaceTex::Lost => {
            gpu.surface_health = SurfaceHealth::NeedsRecreate;
            return NextFrame::Immediate;
        }
        SurfaceTex::Timeout | SurfaceTex::Validation => {
            return NextFrame::After(SURFACE_RETRY_DELAY);
        }
        SurfaceTex::Occluded => return NextFrame::Idle,
    };

    let tris = gpu
        .egui_ctx
        .tessellate(full_output.shapes, full_output.pixels_per_point);
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [frame.texture.width(), frame.texture.height()],
        pixels_per_point: full_output.pixels_per_point,
    };
    gpu.pending_textures_delta.apply_set(|id, delta| {
        gpu.egui_renderer
            .update_texture(&gpu.device, &gpu.queue, id, delta);
    });

    let surface_view = frame.texture.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let user_cmd_bufs =
        gpu.egui_renderer
            .update_buffers(&gpu.device, &gpu.queue, &mut encoder, &tris, &screen);
    let color_att = wgpu::RenderPassColorAttachment {
        view: &surface_view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            store: wgpu::StoreOp::Store,
        },
    };
    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("omni_egui_pass"),
        color_attachments: &[Some(color_att)],
        ..Default::default()
    });
    gpu.egui_renderer
        .render(&mut pass.forget_lifetime(), &tris, &screen);
    gpu.queue
        .submit(user_cmd_bufs.into_iter().chain(Some(encoder.finish())));
    gpu.pending_textures_delta
        .apply_free(|id| gpu.egui_renderer.free_texture(id));
    gpu.window.pre_present_notify();
    gpu.queue.present(frame);

    if playtest_ticking || viewport_resized || scene_or_cam_updated || repaint_delay.is_zero() {
        NextFrame::Immediate
    } else if repaint_delay < Duration::MAX {
        NextFrame::After(repaint_delay)
    } else {
        NextFrame::Idle
    }
}

/// Accumulates `epaint 0.38` [`egui::TexturesDelta`] across skipped frames, drains on apply,
/// and clears on drop so `TexturesDelta::drop` never panics on surface errors or window exit.
#[derive(Default)]
pub(crate) struct PendingTexturesDelta(egui::TexturesDelta);

impl PendingTexturesDelta {
    pub(crate) fn absorb(&mut self, newer: egui::TexturesDelta) {
        self.0.append(newer);
    }

    pub(crate) fn apply_set(
        &mut self,
        mut f: impl FnMut(egui::TextureId, &egui::epaint::ImageDelta),
    ) {
        for (id, deltas) in self.0.set.drain() {
            for delta in &deltas {
                f(id, delta);
            }
        }
    }

    pub(crate) fn apply_free(&mut self, mut f: impl FnMut(&egui::TextureId)) {
        for id in self.0.free.drain() {
            f(&id);
        }
        self.0.clear();
    }
}

impl Drop for PendingTexturesDelta {
    fn drop(&mut self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::PendingTexturesDelta;

    #[test]
    fn pending_textures_delta_handles_real_egui_frame_skipped_frames_and_drop() {
        let ctx = egui::Context::default();
        let out1 = ctx.run_ui(egui::RawInput::default(), |ui| {
            ui.label("Mapire");
        });
        assert!(!out1.textures_delta.is_empty());

        let mut pending = PendingTexturesDelta::default();
        pending.absorb(out1.textures_delta);

        // Simulate a skipped frame (`Outdated`/`Lost`/`Occluded`) accumulating another delta:
        let mut skipped = egui::TexturesDelta::default();
        let px = egui::ColorImage::filled([2, 2], egui::Color32::WHITE);
        skipped.push(
            egui::TextureId::Managed(0),
            egui::epaint::ImageDelta::partial([0, 0], px, egui::TextureOptions::LINEAR),
        );
        skipped.free(egui::TextureId::Managed(99));
        pending.absorb(skipped);

        let mut is_partial = Vec::new();
        let mut frees = 0usize;
        pending.apply_set(|_, delta| is_partial.push(delta.pos.is_some()));
        pending.apply_free(|_| frees += 1);
        assert!(is_partial.len() >= 2 && !is_partial[0] && *is_partial.last().unwrap());
        assert!(frees == 1 && pending.0.is_empty());

        // Dropping with unapplied pending deltas (e.g. closing while minimized) must never panic.
        let mut dangling = egui::TexturesDelta::default();
        dangling.free(egui::TextureId::Managed(100));
        pending.absorb(dangling);
        assert!(!pending.0.is_empty());
        drop(pending);
    }
}

#[cfg(test)]
mod icon_tests {
    use super::*;

    #[test]
    fn window_icon_is_valid() {
        assert!(Icon::from_rgba(ICON_RGBA.to_vec(), ICON_PX, ICON_PX).is_ok());
    }
}
