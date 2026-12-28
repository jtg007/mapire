use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use omni_mcp::{IpcServer, LocalSessionBackend, McpBackend, default_window_endpoint};
use winit::application::ApplicationHandler;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::WindowId;

use crate::gui::i18n::Lang;
use crate::gui::keymap_profiles::lookup_logical_for_profile;
use crate::gui::look_adapter::{ViewLookProvider, capture_map_png_to_file};
use crate::gui::viewport_input::{
    intercept_non_text_shortcut, intercept_nudge_shortcut, map_winit_logical_key,
};
use crate::gui::window_gpu::{
    GpuWindowState, NextFrame, SurfaceHealth, init_gpu_window, render_frame,
};
use crate::gui::window_mouselook::MouselookCursor;
use crate::gui::workspace_host::{StudioHost, open_initial_session_with_handover};

const EXTERNAL_POLL_INTERVAL: Duration = Duration::from_millis(250);
const BACKGROUND_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Smooth camera flight and glow while the agent builds.
const AGENT_POLL_INTERVAL: Duration = Duration::from_millis(16);

const fn is_fly_key(code: KeyCode) -> bool {
    use KeyCode::*;
    matches!(code, KeyW | KeyA | KeyS | KeyD | KeyQ | KeyE)
}

/// Configuration for launching `omni edit`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GuiLaunchOptions {
    pub project_dir: Option<PathBuf>,
    /// Starting map for a new project (`--new-empires[=ground:size:sky:seed]`).
    pub starter: Option<omni_session::StarterOptions>,
    pub ipc_endpoint: Option<String>,
    pub headless_screenshot: Option<PathBuf>,
    /// Explicit `--lang` override (`None` auto-detects the OS system locale `DE`/`EN`).
    pub lang: Option<Lang>,
    /// Optional `--renderer` override (`auto|vulkan|dx12|gl`); `None` uses saved user setting.
    pub renderer: Option<omni_session::GraphicsBackend>,
}

impl GuiLaunchOptions {
    /// Resolves the active UI language (`--lang` override, otherwise OS system locale).
    pub fn resolved_lang(&self) -> Lang {
        self.lang.unwrap_or_else(Lang::detect_system)
    }
}

/// Launches the interactive desktop window (`winit 0.30` + `wgpu 30` + `egui 0.38`) or renders a
/// headless PNG screenshot when `--headless-screenshot` is set.
pub fn run_gui(opts: GuiLaunchOptions) -> Result<(), String> {
    if let Some(out_png) = &opts.headless_screenshot {
        let session = open_initial_session_with_handover(
            opts.project_dir.as_deref(),
            opts.starter.as_ref(),
            None,
        )?;
        let capture = capture_map_png_to_file(&session, out_png, "perspective")?;
        println!("{}", capture.summary);
        return Ok(());
    }

    let settings_path = omni_session::default_settings_path();
    let (settings, settings_warning) = settings_path
        .as_deref()
        .map_or_else(Default::default, omni_session::UserSettings::load);

    let endpoint = match &opts.ipc_endpoint {
        Some(ep) => ep.clone(),
        None => default_window_endpoint("main")
            .map_err(|err| format!("resolve default IPC endpoint: {err}"))?,
    };
    let mut session = open_initial_session_with_handover(
        opts.project_dir.as_deref(),
        opts.starter.as_ref(),
        Some(&endpoint),
    )?;
    let _ = session.set_owner_ipc_endpoint(Some(endpoint.clone()), false);

    let backend = Arc::new(LocalSessionBackend::new(session));
    let look_provider = Arc::new(ViewLookProvider::new());
    backend.set_look_provider(Arc::clone(&look_provider) as Arc<dyn omni_session::LookProvider>);
    let ipc_server = IpcServer::bind(&endpoint, backend.clone() as Arc<dyn McpBackend>)
        .map_err(|err| format!("start IPC server `{endpoint}`: {err}"))?;
    eprintln!("Mapire IPC listening on {endpoint}");

    let event_loop = EventLoop::new().map_err(|err| format!("create event loop: {err}"))?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let now = Instant::now();
    let mut host = StudioHost::new_with_endpoint(backend, opts.resolved_lang(), Some(endpoint));
    host.attach_user_settings(settings_path, &settings, opts.lang);
    if let Some(warning) = settings_warning {
        host.ui_state.compile_log.push(warning);
    }
    if let Some(opened) = opts.project_dir.as_deref().filter(|p| p.exists()) {
        host.remember_recent_file(opened);
    }
    host.set_look_provider(look_provider);
    let preferred_renderer = opts.renderer.unwrap_or(settings.renderer);
    let mut app = OmniWindowApp {
        host,
        _ipc_server: ipc_server,
        gpu: None,
        preferred_renderer,
        modifiers: ModifiersState::empty(),
        rmb_down: false,
        mouselook_cursor: MouselookCursor::default(),
        mmb_down: false,
        rmb_press_pos: None,
        rmb_drag_dist: 0.0,
        rmb_flew: false,
        last_cursor: None,
        fly_keys: BTreeSet::new(),
        last_tick: now,
        repaint_deadline: None,
        next_external_poll: now + EXTERNAL_POLL_INTERVAL,
        init_error: None,
    };

    event_loop
        .run_app(&mut app)
        .map_err(|err| format!("run event loop: {err}"))?;
    app.init_error.map_or(Ok(()), Err)
}

struct OmniWindowApp {
    host: StudioHost,
    _ipc_server: IpcServer,
    gpu: Option<GpuWindowState>,
    preferred_renderer: omni_session::GraphicsBackend,
    modifiers: ModifiersState,
    rmb_down: bool,
    mouselook_cursor: MouselookCursor,
    mmb_down: bool,
    rmb_press_pos: Option<(f64, f64)>,
    rmb_drag_dist: f64,
    rmb_flew: bool,
    last_cursor: Option<(f64, f64)>,
    fly_keys: BTreeSet<KeyCode>,
    last_tick: Instant,
    repaint_deadline: Option<Instant>,
    next_external_poll: Instant,
    init_error: Option<String>,
}

impl OmniWindowApp {
    /// WASD moves the camera while the right mouse button is held or in mouselook.
    const fn is_flying(&self) -> bool {
        self.rmb_down || self.host.is_mouselook_active()
    }

    fn step_flight(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_tick).as_secs_f64().clamp(0.0, 0.1);
        self.last_tick = now;
        if !self.is_flying() || self.fly_keys.is_empty() {
            return;
        }
        self.rmb_flew = true;
        let axis = |p, n| {
            f64::from(i32::from(self.fly_keys.contains(&p)) - i32::from(self.fly_keys.contains(&n)))
        };
        use KeyCode as K;
        let speed_mult = if self.modifiers.shift_key() {
            3.0
        } else if self.modifiers.alt_key() {
            0.3
        } else {
            1.0
        };
        self.host.fly_camera_scaled(
            axis(K::KeyW, K::KeyS),
            axis(K::KeyD, K::KeyA),
            axis(K::KeyE, K::KeyQ),
            dt,
            speed_mult,
        );
    }

    fn handle_redraw(&mut self) {
        self.repaint_deadline = None;
        self.step_flight();
        let flying = self.is_flying();
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        self.mouselook_cursor.sync(&self.host, &gpu.window);
        let next = render_frame(&mut self.host, gpu);
        let now = Instant::now();
        if (flying && !self.fly_keys.is_empty()) || matches!(next, NextFrame::Immediate) {
            gpu.window.request_redraw();
        } else if let NextFrame::After(delay) = next {
            self.repaint_deadline = now.checked_add(delay);
        }
    }

    fn reset_inputs(&mut self) {
        self.rmb_down = false;
        self.mmb_down = false;
        self.rmb_press_pos = None;
        self.rmb_drag_dist = 0.0;
        self.rmb_flew = false;
        self.host.ui_state.studio_43a.rmb_flying = false;
        self.fly_keys.clear();
        self.host.clear_playtest_keys();
        self.modifiers = ModifiersState::empty();
        self.last_cursor = None;
        self.host.set_mouselook(false);
        self.host.cancel_active_interaction();
        if let Some(gpu) = &self.gpu {
            self.mouselook_cursor.sync(&self.host, &gpu.window);
        }
    }
}

impl ApplicationHandler for OmniWindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        match init_gpu_window(event_loop, self.preferred_renderer) {
            Ok(state) => {
                self.host.ui_state.settings.active_gpu_info = Some(state.active_gpu_info.clone());
                if let Some(notice) = state.fallback_notice.clone() {
                    self.host.ui_state.compile_log.push(notice.clone());
                    self.host.ui_state.settings.notice = Some(notice);
                }
                state.window.request_redraw();
                self.gpu = Some(state);
            }
            Err(err) => {
                self.init_error = Some(err);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            if !self.host.request_close_window() {
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.window.request_redraw();
                }
                return;
            }
            self.reset_inputs();
            event_loop.exit();
            return;
        }
        let flying = self.is_flying();
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        if MouselookCursor::intercept(&mut self.host, &event) {
            self.mouselook_cursor.sync(&self.host, &gpu.window);
            gpu.window.request_redraw();
            return;
        }
        if self.host.handle_drop_window_event(&event) {
            gpu.window.request_redraw();
            return;
        }

        let text_editing = gpu.egui_ctx.text_edit_focused();
        if !text_editing
            && !self.host.ui_state.show_search
            && !self.host.is_playtest_active()
            && !self.rmb_down
            && let Some(action) = intercept_non_text_shortcut(&event, self.modifiers)
        {
            self.host.handle_shortcut(action);
            gpu.window.request_redraw();
            return;
        }
        let widget_has_keys =
            !self.host.is_viewport_hovered() && gpu.egui_ctx.memory(|m| m.focused().is_some());
        if !text_editing
            && !widget_has_keys
            && !self.host.ui_state.show_search
            && !flying
            && let Some((action, held)) = intercept_nudge_shortcut(&event, self.modifiers)
            && self.host.nudge(action, held)
        {
            gpu.window.request_redraw();
            return;
        }
        let egui_resp = gpu.egui_state.on_window_event(&gpu.window, &event);
        // `egui_winit` returns `repaint: true` for `RedrawRequested` / `Destroyed`; skip those
        // or the window spins at 100% CPU while idle.
        if egui_resp.repaint
            && !matches!(event, WindowEvent::RedrawRequested | WindowEvent::Destroyed)
        {
            gpu.window.request_redraw();
        }

        match event {
            WindowEvent::Resized(size) => {
                gpu.surface_health = SurfaceHealth::NeedsConfigure;
                if size.width > 0 && size.height > 0 {
                    gpu.ensure_surface_ready();
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                gpu.surface_health = SurfaceHealth::NeedsConfigure;
                gpu.view_renderer.mark_dirty();
                gpu.window.request_redraw();
            }
            WindowEvent::Occluded(false) => gpu.window.request_redraw(),
            WindowEvent::Focused(false) => self.reset_inputs(),
            WindowEvent::CursorLeft { .. } => self.last_cursor = None,
            WindowEvent::ModifiersChanged(mods) => self.modifiers = mods.state(),
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let allow_cam = !pressed || self.host.is_viewport_hovered();
                match button {
                    MouseButton::Right if !pressed || (allow_cam && !self.modifiers.alt_key()) => {
                        if pressed {
                            if !self.rmb_down {
                                self.last_tick = Instant::now();
                                self.rmb_press_pos = self.last_cursor;
                                self.rmb_drag_dist = 0.0;
                                self.rmb_flew = false;
                            }
                            self.rmb_down = true;
                            self.host.ui_state.studio_43a.rmb_flying = true;
                        } else {
                            let should_menu = self.rmb_down
                                && !self.host.is_playtest_active()
                                && !self.modifiers.alt_key()
                                && !self.rmb_flew
                                && self.rmb_drag_dist < 5.0
                                && self.host.is_viewport_hovered();
                            self.rmb_down = false;
                            self.host.ui_state.studio_43a.rmb_flying = false;
                            if should_menu
                                && let Some((px, py)) = self.last_cursor.or(self.rmb_press_pos)
                            {
                                let sf = gpu.window.scale_factor().max(1.0);
                                self.host.open_context_menu(egui::pos2(
                                    (px / sf) as f32,
                                    (py / sf) as f32,
                                ));
                                gpu.window.request_redraw();
                            }
                            self.rmb_press_pos = None;
                        }
                    }
                    MouseButton::Middle if allow_cam && !self.host.is_playtest_active() => {
                        self.mmb_down = pressed;
                    }
                    _ => {}
                }
                if pressed && (self.rmb_down || self.mmb_down) {
                    self.host.begin_camera_drag();
                } else if !self.rmb_down && !self.mmb_down {
                    self.host.end_camera_drag();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((lx, ly)) = self.last_cursor {
                    let (dx, dy) = (position.x - lx, position.y - ly);
                    if self.rmb_down {
                        let sf = gpu.window.scale_factor().max(1.0);
                        self.rmb_drag_dist += ((dx * dx + dy * dy).sqrt()) / sf;
                        if self.host.is_playtest_active() {
                            self.host.playtest_mouse_look(dx, dy);
                        } else {
                            self.host.orbit_camera(dx, dy);
                        }
                        gpu.window.request_redraw();
                    } else if self.mmb_down && !self.host.is_playtest_active() {
                        let (w, h) = self.host.viewport_desired_px();
                        self.host.pan_camera(dx, dy, w, h);
                        gpu.window.request_redraw();
                    }
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. }
                if self.host.is_viewport_hovered() || !egui_resp.consumed =>
            {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                };
                if self.host.is_playtest_active() {
                    self.host.adjust_playtest_zoom_72(steps);
                } else if flying {
                    self.rmb_flew = true;
                    self.host.adjust_fly_speed(steps);
                } else if self.modifiers.alt_key() {
                    if self.host.is_viewport_hovered() {
                        self.host.adjust_z_cutaway(steps);
                    }
                } else {
                    self.host
                        .zoom_camera_scaled(steps, self.modifiers.shift_key());
                }
                gpu.window.request_redraw();
            }
            WindowEvent::KeyboardInput {
                event: key_ev,
                is_synthetic,
                ..
            } => {
                let pressed = key_ev.state == ElementState::Pressed;
                if is_synthetic && pressed {
                    return;
                }
                if !text_editing
                    && !self.host.ui_state.show_search
                    && self.host.is_playtest_active()
                {
                    let is_ctrl_k = pressed
                        && self.modifiers.control_key()
                        && !self.modifiers.shift_key()
                        && !self.modifiers.alt_key()
                        && matches!(
                            key_ev.logical_key,
                            winit::keyboard::Key::Character(ref c) if c.eq_ignore_ascii_case("k")
                        );
                    if let PhysicalKey::Code(code) = key_ev.physical_key {
                        if self.host.handle_playtest_key_72(
                            code,
                            pressed,
                            key_ev.repeat,
                            self.modifiers,
                        ) {
                            gpu.window.request_redraw();
                            return;
                        }
                    } else if !is_ctrl_k {
                        return;
                    }
                    if !is_ctrl_k {
                        return;
                    }
                }
                // Physical scancodes ONLY for flight (BAUPLAN.md §8).
                if let PhysicalKey::Code(code) = key_ev.physical_key
                    && is_fly_key(code)
                {
                    if pressed {
                        if self.fly_keys.is_empty() {
                            self.last_tick = Instant::now();
                        }
                        self.fly_keys.insert(code);
                        if flying {
                            gpu.window.request_redraw();
                        }
                    } else {
                        self.fly_keys.remove(&code);
                    }
                }
                if pressed
                    && !key_ev.repeat
                    && !self.rmb_down
                    && !text_editing
                    && matches!(
                        key_ev.logical_key,
                        winit::keyboard::Key::Named(winit::keyboard::NamedKey::Backspace)
                    )
                    && self.host.ui_state.tool == crate::gui::state::ToolKind::Block
                    && self.host.ui_state.block_preset
                        == crate::gui::state::BlockShapePreset::Polygon
                    && self.host.pop_polygon_vertex()
                {
                    gpu.window.request_redraw();
                } else if pressed
                    && !key_ev.repeat
                    && !self.rmb_down
                    && !text_editing
                    && !(flying
                        && matches!(key_ev.physical_key, PhysicalKey::Code(c) if is_fly_key(c)))
                    && let Some(logical) = map_winit_logical_key(&key_ev.logical_key)
                    && let Some(action) = lookup_logical_for_profile(
                        self.host.ui_state.studio_43a.keymap_profile,
                        logical,
                        self.modifiers.control_key(),
                        self.modifiers.shift_key(),
                        self.modifiers.alt_key(),
                    )
                {
                    self.host.handle_shortcut(action);
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => self.handle_redraw(),
            _ => {}
        }
    }

    fn device_event(&mut self, _loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.host.is_mouselook_active()
            && let Some(gpu) = self.gpu.as_ref()
        {
            self.host.orbit_camera(dx, dy);
            gpu.window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.host.take_pending_window_exit() {
            self.reset_inputs();
            event_loop.exit();
            return;
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        let now = Instant::now();
        let mut requested = false;
        if self.repaint_deadline.is_some_and(|d| now >= d) {
            self.repaint_deadline = None;
            gpu.window.request_redraw();
            requested = true;
        }
        let bg_active = self.host.has_pending_background_work();
        let poll_interval = if self.host.is_showing_agent_work() {
            AGENT_POLL_INTERVAL
        } else if bg_active {
            BACKGROUND_POLL_INTERVAL
        } else {
            EXTERNAL_POLL_INTERVAL
        };
        if bg_active {
            self.next_external_poll = self.next_external_poll.min(now + poll_interval);
        }
        if now >= self.next_external_poll {
            self.next_external_poll = now + poll_interval;
            if self.host.poll_external_updates() && !requested {
                gpu.window.request_redraw();
                requested = true;
            }
        }
        let wake = self
            .repaint_deadline
            .map_or(self.next_external_poll, |d| d.min(self.next_external_poll));
        event_loop.set_control_flow(if requested {
            ControlFlow::Wait
        } else {
            ControlFlow::WaitUntil(wake)
        });
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // Release active gesture gate, surface, device, and window while display connection is alive.
        self.reset_inputs();
        self.gpu = None;
    }
}
