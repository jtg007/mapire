//! Viewport pointer dispatch, GestureGate cancellation, UI delta synchronization, and
//! screen-space gizmo calibration on [`StudioHost`].

use omni_session::Session;
use omni_view::{
    Camera, DEFAULT_CLEAR_COLOR, DisplayMode as ViewDisplayMode, ViewKind, ViewRenderer,
    ViewportLayout, ViewportTarget,
};

use crate::gui::gizmo_overlay_2d::compute_pane_gizmo_radius;
use crate::gui::state::{DisplayMode, EditMode, EditorUiState};
use crate::gui::tools::ToolController;
use crate::gui::viewport_input::{
    UiStateSnapshot, ViewportInputFrame, ViewportPointerEvent, pane_kind_for_view,
};
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub fn active_view_kind(&self) -> ViewKind {
        crate::gui::viewport_input::view_kind_for_pane(self.ui_state.active_pane)
    }

    pub fn active_camera_mut(&mut self) -> &mut Camera {
        let kind = if self.ui_state.quad_view {
            self.cam_drag_pane
                .or(self.hovered_pane)
                .unwrap_or_else(|| self.active_view_kind())
        } else {
            self.active_view_kind()
        };
        self.cameras.get_mut(kind)
    }

    pub(crate) fn begin_camera_drag(&mut self) {
        if self.cam_drag_pane.is_none() {
            let kind = if self.ui_state.quad_view {
                self.hovered_pane.unwrap_or_else(|| self.active_view_kind())
            } else {
                self.active_view_kind()
            };
            self.cam_drag_pane = Some(kind);
        }
    }

    pub(crate) fn end_camera_drag(&mut self) {
        self.cam_drag_pane = None;
    }

    pub(crate) fn orbit_camera(&mut self, dx: f64, dy: f64) {
        self.active_camera_mut()
            .rotate_look(-dx * 0.004, -dy * 0.004);
        self.bump_camera();
    }

    pub(crate) fn pan_camera(&mut self, dx: f64, dy: f64, width: u32, height: u32) {
        let scale = if self.ui_state.quad_view { 0.5 } else { 1.0 };
        let (w, h) = (
            (f64::from(width.max(1)) * scale).max(1.0),
            (f64::from(height.max(1)) * scale).max(1.0),
        );
        let bounds = self.cached_map_bounds;
        let fly_speed = self.fly_speed_hu_s();
        let cam = self.active_camera_mut();
        let dist = crate::gui::look_adapter::distance_to_aabb(cam.position, &bounds);
        let span_y = (dist * 0.9).max(fly_speed * 1.2).clamp(512.0, 24_000.0);
        cam.pan_with_span(dx / w, dy / h, w / h, span_y);
        self.bump_camera();
    }

    pub fn zoom_camera_scaled(&mut self, steps: f64, shift_boost: bool) {
        let bounds = self.cached_map_bounds;
        let fly_speed = self.fly_speed_hu_s();
        let cam = self.active_camera_mut();
        if cam.kind.is_ortho() {
            let eff_steps = if shift_boost { steps * 2.5 } else { steps };
            cam.zoom(eff_steps);
        } else {
            let dist = crate::gui::look_adapter::distance_to_aabb(cam.position, &bounds);
            let base = (dist * 0.18).max(fly_speed * 0.22).clamp(64.0, 4_096.0);
            let step_hu = if shift_boost {
                (base * 3.0).min(8_192.0)
            } else {
                base
            };
            cam.zoom_with_step(steps, step_hu);
        }
        self.bump_camera();
    }

    pub fn fly_camera_scaled(
        &mut self,
        fwd: f64,
        right: f64,
        up: f64,
        dt_secs: f64,
        speed_mult: f64,
    ) {
        let mult = if speed_mult.is_finite() {
            speed_mult.clamp(0.1, 4.0)
        } else {
            1.0
        };
        let speed = self.fly_speed_hu_s() * mult;
        self.active_camera_mut()
            .fly(fwd, right, up, speed * dt_secs);
        self.bump_camera();
    }

    pub(crate) fn process_viewport_input(&mut self, frame: &ViewportInputFrame) {
        if frame.hovered_pane.is_none() {
            if self.tools.clear_hover() {
                self.bump_scene();
            }
            if !self.terrain_tool.is_dragging()
                && self.ui_state.terrain_sculpt.hover_hit.take().is_some()
            {
                self.bump_overlay();
            }
            if self
                .ui_state
                .studio_42b
                .tactics_62
                .zone
                .hover_xy
                .take()
                .is_some()
                || self.ui_state.studio_42b.opt.hover_xy.take().is_some()
            {
                self.bump_overlay();
            }
        }
        if frame.events.is_empty() {
            return;
        }
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let sync_pane_scale = |view: ViewKind,
                               sess: &Session,
                               ui_state: &EditorUiState,
                               cam: &omni_view::Camera,
                               tools: &mut ToolController| {
            let pane_h = frame
                .panes
                .iter()
                .find(|(v, _, _)| *v == view)
                .map_or(640.0, |(_, r, _)| f64::from(r.height().max(64.0)));
            tools.set_pane_h_px(pane_h);
            if let Some(scale) = compute_pane_gizmo_radius(sess, ui_state, cam, pane_h) {
                tools.set_gizmo_scale_hu(scale);
            }
        };
        let mut alt_wraps = Vec::new();
        for &ev in &frame.events {
            match ev {
                ViewportPointerEvent::AltRightClick {
                    view,
                    norm,
                    aspect,
                    shift,
                } => {
                    alt_wraps.push((view, norm, aspect, shift));
                }
                ViewportPointerEvent::Hover {
                    view,
                    norm,
                    aspect,
                    ctrl,
                } => {
                    if self.playtest_pointer_hover(view, norm, aspect)
                        || self.try_opt_hover(&sess, view, norm, aspect)
                        || self.try_terrain_hover(&sess, view, norm, aspect)
                        || self.try_zone_hover(&sess, view, norm, aspect, ctrl)
                        || self.try_chalk_hover(&sess, view, norm, aspect)
                    {
                        continue;
                    }
                    let cam = *self.cameras.get(view);
                    sync_pane_scale(view, &sess, &self.ui_state, &cam, &mut self.tools);
                    if self.tools.update_hover_with_ctrl(
                        &sess,
                        &self.ui_state,
                        &cam,
                        norm,
                        aspect,
                        ctrl,
                    ) {
                        self.bump_scene();
                    }
                }
                ViewportPointerEvent::Click {
                    view,
                    norm,
                    aspect,
                    shift,
                    ctrl,
                    alt,
                } => {
                    self.ui_state.active_pane = pane_kind_for_view(view);
                    if self.playtest_pointer_click(view, norm, aspect)
                        || self.try_pick_io_pipette(&sess, view, norm, aspect)
                        || self.try_opt_click(&mut sess, view, norm, aspect)
                    {
                        continue;
                    }
                    if self.try_pick_targetname_pipette(&mut sess, view, norm, aspect)
                        || self.try_plant_click(&mut sess, view, norm, aspect, shift || alt)
                        || self.try_zone_click(&mut sess, view, norm, aspect, ctrl)
                        || self.try_chalk_click(&mut sess, view, norm, aspect)
                    {
                        continue;
                    }
                    let cam = *self.cameras.get(view);
                    sync_pane_scale(view, &sess, &self.ui_state, &cam, &mut self.tools);
                    match self.tools.mouse_click_with_input(
                        &mut sess,
                        &mut self.ui_state,
                        &cam,
                        norm,
                        aspect,
                        shift,
                        ctrl,
                    ) {
                        Ok(_) => {
                            self.ui_state.surface_images.notice = None;
                            self.bump_scene();
                        }
                        Err(err) => {
                            self.ui_state.compile_log.push(format!("Click: {err}"));
                            self.ui_state.surface_images.notice = Some(err);
                        }
                    }
                }
                ViewportPointerEvent::DragStart {
                    view,
                    norm,
                    aspect,
                    shift,
                    ctrl,
                    alt,
                } => {
                    if self.is_playtest_active() || self.ui_state.studio_42b.opt.draw_mode.is_some()
                    {
                        continue;
                    }
                    self.ui_state.active_pane = pane_kind_for_view(view);
                    if self.try_cordon_drag_start(&sess, frame, view, norm, aspect)
                        || self.try_fgd_radius_drag_start(&sess, frame, view, norm, aspect)
                        || self.try_plant_drag_start(&sess, view, norm, aspect, shift || alt)
                        || self.try_terrain_drag_start(&sess, view, norm, aspect, shift, alt)
                        || self.try_zone_drag_start(&sess, view, norm, aspect, ctrl)
                        || self.try_chalk_drag_start(&sess, view, norm, aspect)
                    {
                        continue;
                    }
                    let cam = *self.cameras.get(view);
                    sync_pane_scale(view, &sess, &self.ui_state, &cam, &mut self.tools);
                    if let Err(err) = self.tools.mouse_drag_begin_viewport(
                        &sess,
                        &self.ui_state,
                        &cam,
                        norm,
                        aspect,
                        shift,
                        ctrl,
                        alt,
                    ) {
                        self.ui_state.compile_log.push(format!("Drag: {err}"));
                    } else {
                        self.bump_scene();
                    }
                }
                ViewportPointerEvent::DragMove {
                    view,
                    norm,
                    aspect,
                    ctrl,
                } => {
                    if self.is_playtest_active() || self.ui_state.studio_42b.opt.draw_mode.is_some()
                    {
                        continue;
                    }
                    if self.try_cordon_drag_move(view, norm, aspect, ctrl)
                        || self.try_fgd_radius_drag_move(view, norm, aspect, ctrl)
                        || self.try_terrain_drag_move(&sess, view, norm, aspect)
                        || self.try_zone_drag_move(&sess, view, norm, aspect, ctrl)
                        || self.try_chalk_drag_move(&sess, view, norm, aspect)
                    {
                        continue;
                    }
                    let cam = *self.cameras.get(view);
                    if self.tools.mouse_drag_move_in_session(
                        &sess,
                        &self.ui_state,
                        &cam,
                        norm,
                        aspect,
                        ctrl,
                    ) {
                        self.bump_scene();
                    }
                }
                ViewportPointerEvent::DragEnd {
                    view,
                    norm,
                    aspect,
                    shift,
                    ctrl,
                } => {
                    if self.is_playtest_active() || self.ui_state.studio_42b.opt.draw_mode.is_some()
                    {
                        continue;
                    }
                    if self.try_cordon_drag_end(&mut sess)
                        || self.try_fgd_radius_drag_end(&mut sess)
                        || self.try_plant_drag_end(&mut sess)
                        || self.try_terrain_drag_end(&mut sess)
                        || self.try_zone_drag_end(&mut sess, view, norm, aspect, ctrl)
                        || self.try_chalk_drag_end(&mut sess, view, norm, aspect)
                    {
                        continue;
                    }
                    let cam = *self.cameras.get(view);
                    match self.tools.mouse_drag_end(
                        &mut sess,
                        &mut self.ui_state,
                        &cam,
                        norm,
                        aspect,
                        shift,
                        ctrl,
                    ) {
                        Ok(_) => self.bump_scene(),
                        Err(err) => self.ui_state.compile_log.push(format!("Drag: {err}")),
                    }
                }
                ViewportPointerEvent::DragCancel => {
                    self.cancel_cordon_drag();
                    self.cancel_fgd_radius_drag();
                    self.cancel_terrain_drag();
                    self.cancel_zone_draft();
                    self.cancel_chalk_drag();
                    self.cancel_opt_draw();
                    self.tools.cancel();
                    self.bump_scene();
                }
            }
        }
        drop(sess);
        for (view, norm, aspect, shift) in alt_wraps {
            self.handle_alt_rmb_wrap(view, norm, aspect, shift);
        }
    }

    /// Cancels any active drag/clip/hover/camera-drag state (e.g. on focus loss, exit, or map
    /// reload) so `GestureGate` is guaranteed to be released cleanly.
    pub(crate) fn cancel_active_interaction(&mut self) {
        let had_state = self.tools.is_dragging()
            || self.terrain_tool.is_dragging()
            || self.tools.clip_point_count() > 0
            || self.tools.has_measure_or_polygon()
            || self.tools.clear_hover();
        self.tools.cancel();
        self.cancel_cordon_drag();
        self.cancel_fgd_radius_drag();
        self.cancel_terrain_drag();
        self.cancel_zone_draft();
        self.cancel_chalk_drag();
        self.cancel_opt_draw();
        self.end_camera_drag();
        self.ui_state.hovered_drop_path = None;
        if had_state {
            self.bump_scene();
        }
    }

    /// Propagates direct chrome mutations (`Tool`, `Object/Face`, `Snap`, `3D/4 Views`, pane focus)
    /// into scene/camera invalidation and safe gesture cancellation.
    pub(crate) fn sync_ui_state_deltas(&mut self, prev: UiStateSnapshot) {
        let cur = UiStateSnapshot::capture(&self.ui_state);
        if (cur.tool, cur.block_preset, cur.edit_mode, cur.gizmo_mode)
            != (
                prev.tool,
                prev.block_preset,
                prev.edit_mode,
                prev.gizmo_mode,
            )
        {
            self.tools.cancel();
            self.cancel_terrain_drag();
            self.cancel_zone_draft();
            self.cancel_chalk_drag();
            self.cancel_opt_draw();
            self.tools.clear_hover();
            self.ui_state.clear_sub_selection();
            if cur.tool != crate::gui::state::ToolKind::Terrain {
                self.ui_state.terrain_sculpt.hover_hit = None;
            }
            if cur.tool != crate::gui::state::ToolKind::Chalk {
                self.ui_state.chalk_81.hovered_world = None;
            }
            if cur.edit_mode != EditMode::Face {
                self.ui_state.selected_face = None;
            }
            if cur.tool == crate::gui::state::ToolKind::Entity && prev.tool != cur.tool {
                self.asset_streamer.warm_audio_vfx_background();
            }
            self.bump_scene();
        } else if (cur.selected_face, cur.grid_size, cur.show_tool_brushes)
            != (prev.selected_face, prev.grid_size, prev.show_tool_brushes)
        {
            self.tools.clear_hover();
            self.bump_scene();
        }
        if cur.quad_view != prev.quad_view {
            self.tools.cancel();
            self.cancel_terrain_drag();
            self.cancel_zone_draft();
            self.tools.clear_hover();
            self.hovered_pane = None;
            self.cam_drag_pane = None;
            self.bump_camera();
            self.bump_scene();
        } else if cur.active_pane != prev.active_pane {
            self.bump_camera();
            if self.tools.clip_point_count() > 0 {
                self.bump_scene();
            }
        }
    }

    /// Calibrates the screen-space gizmo world radius (`~88 dp`) from the active/hovered camera.
    pub(crate) fn update_screen_space_gizmo_scale(&mut self, sess: &Session) {
        let kind = if self.ui_state.quad_view {
            self.hovered_pane.unwrap_or_else(|| self.active_view_kind())
        } else {
            self.active_view_kind()
        };
        let cam = self.cameras.get(kind);
        if let Some(next) =
            compute_pane_gizmo_radius(sess, &self.ui_state, cam, self.tools.pane_h_px())
        {
            self.tools.set_gizmo_scale_hu(next);
        }
    }

    /// Lazily uploads newly referenced Empires VPK textures and renders the 3D/4-view target ONLY
    /// when dirty (zero GPU redraws when idle!). Returns `(target_reallocated, gpu_rendered)`.
    pub fn render_viewport_if_dirty(
        &mut self,
        renderer: &mut ViewRenderer,
        target: &mut ViewportTarget,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (bool, bool) {
        let (w, h) = self.viewport_desired_px;
        let reallocated = target.ensure_size(device, w.max(64), h.max(64));
        if reallocated {
            renderer.mark_dirty();
        }

        renderer.set_display_mode(map_display_mode(self.ui_state.display_mode));
        renderer
            .set_show_tool_brushes(self.ui_state.show_tool_brushes && !self.is_playtest_active());
        renderer.set_realtime_optics(self.realtime_optics_config_72());

        if self.pending_cache_reset {
            renderer.clear_asset_caches(device, queue);
            self.pending_cache_reset = false;
        }
        for upload in self.pending_blend_uploads.drain(..) {
            renderer.upload_blend_material(device, queue, &upload);
        }

        let sess_arc = self.backend().session();
        let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());

        if self.last_assets_sync_version != self.scene_version {
            self.enqueue_map_assets_async(sess.map(), renderer, device, queue);
            self.last_assets_sync_version = self.scene_version;
        }
        let uploaded_now = self.pump_asset_streamer(renderer, device, queue);
        if uploaded_now > 0 {
            self.last_assets_sync_version = self.scene_version;
        }

        self.update_screen_space_gizmo_scale(&sess);
        self.ui_state
            .studio_42b
            .refresh_visgroup_hidden_ids(sess.map(), sess.revision());
        let mut sel_state = self.live_selection_state(&sess);
        self.apply_playtest_hidden_ids(sess.map(), &mut sel_state);
        let active_cam = *self.cameras.get(self.active_view_kind());
        let mut overlays = self.build_overlay_state(&sess);
        overlays.render_3d_gizmo_handles = false;

        renderer.sync_scene(
            device,
            queue,
            self.scene_version,
            sess.map(),
            &sel_state,
            &overlays,
        );
        drop(sess);

        let (tw, th) = target.size();
        self.last_rendered_px = Some((tw, th));
        let Some(view) = target.view() else {
            return (reallocated, false);
        };
        let rendered = if self.ui_state.quad_view {
            let sub = ViewportLayout::Quad.sub_viewports(tw, th);
            let pairs: Vec<(Camera, omni_view::ViewportRect)> = sub
                .into_iter()
                .map(|(kind, rect)| (*self.cameras.get(kind), rect))
                .collect();
            renderer.render_if_dirty(
                device,
                queue,
                view,
                tw,
                th,
                self.camera_version,
                &pairs,
                DEFAULT_CLEAR_COLOR,
            )
        } else {
            renderer.render_single_if_dirty(
                device,
                queue,
                view,
                tw,
                th,
                self.camera_version,
                &active_cam,
                DEFAULT_CLEAR_COLOR,
            )
        };

        (reallocated, rendered)
    }

    /// Renders the 3D viewport when dirty and keeps its `egui_wgpu` native texture handle in sync.
    pub(crate) fn sync_viewport_texture(
        &mut self,
        view_renderer: &mut ViewRenderer,
        viewport_target: &mut ViewportTarget,
        egui_renderer: &mut egui_wgpu::Renderer,
        viewport_tex_id: &mut Option<egui::TextureId>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let (reallocated, _) =
            self.render_viewport_if_dirty(view_renderer, viewport_target, device, queue);
        if (reallocated || viewport_tex_id.is_none())
            && let Some(view) = viewport_target.view()
        {
            if let Some(id) = *viewport_tex_id {
                egui_renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    view,
                    wgpu::FilterMode::Linear,
                    id,
                );
            } else {
                *viewport_tex_id = Some(egui_renderer.register_native_texture(
                    device,
                    view,
                    wgpu::FilterMode::Linear,
                ));
            }
        }
    }
}

fn map_display_mode(mode: DisplayMode) -> ViewDisplayMode {
    match mode {
        DisplayMode::Textured => ViewDisplayMode::Textured,
        DisplayMode::Shaded => ViewDisplayMode::Shaded,
        DisplayMode::Wireframe => ViewDisplayMode::Wireframe,
    }
}
