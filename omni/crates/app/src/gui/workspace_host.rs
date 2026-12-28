use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use omni_mcp::LocalSessionBackend;
use omni_session::{CheckReport, Session};
use omni_view::{QuadCameras, SelectionState, ViewKind};

use crate::gui::chrome::{UiFrameMetrics, draw_studio_ui_with_report};
use crate::gui::clipboard::StudioClipboard;
use crate::gui::file_dialogs::FileDialogController;
pub(crate) use crate::gui::host_actions::block_on_simple;
pub(crate) use crate::gui::host_files::{doc_identity, open_initial_session_with_handover};
use crate::gui::host_play::ActivePlayWorker;
use crate::gui::i18n::Lang;
use crate::gui::look_adapter::{
    compute_map_bounds, large_map_editor_start_pose, recommended_fly_speed_for_bounds,
};
use crate::gui::luxel_overlay_2d::LuxelOverlayCache;
use crate::gui::shortcuts::ShortcutAction;
use crate::gui::state::EditorUiState;
use crate::gui::theme::apply_terrain_forge_theme;
use crate::gui::tools::ToolController;
use crate::gui::viewport_input::{
    QuadTileBehavior, UiStateSnapshot, ViewportInputFrame, build_live_selection_state,
    build_quad_tile_tree, paint_interactive_viewport_pane, pane_kind_for_view,
};

/// Integrated studio controller tying together `LocalSessionBackend` (Session + MCP + GestureGate),
/// `EditorUiState`, `ToolController`, `QuadCameras`, `egui_tiles`, and `ViewRenderer`.
pub struct StudioHost {
    backend: Arc<LocalSessionBackend>,
    ipc_endpoint: Option<String>,
    pub ui_state: EditorUiState,
    pub cameras: QuadCameras,
    pub tools: ToolController,
    pub clipboard: StudioClipboard,
    tile_tree: egui_tiles::Tree<ViewKind>,
    pub(crate) scene_version: u64,
    pub(crate) camera_version: u64,
    pub(crate) overlay_version: u64,
    pub(crate) last_session_revision: u64,
    last_agent_seq: u64,
    pub(crate) agent_live: crate::gui::agent_live::AgentLive,
    pub(crate) last_ghost_preview_id: Option<u64>,
    pub(crate) cache_81: crate::gui::host_actions_81::Cache81,
    pub(crate) last_viewport_panes: Vec<(ViewKind, egui::Rect, f64)>,
    pub(crate) cached_map_bounds: omni_session::Aabb,
    pub(crate) last_doc_identity: (Option<PathBuf>, Option<PathBuf>),
    cached_check_key: Option<(u64, u32, u32)>,
    cached_check_report: Option<CheckReport>,
    pub(crate) uploaded_materials: BTreeSet<String>,
    pub(crate) pending_blend_uploads: Vec<omni_view::BlendMaterialUpload>,
    pub(crate) attempted_models: BTreeSet<String>,
    pub(crate) asset_streamer: omni_session::AssetStreamer,
    pub(crate) last_assets_sync_version: u64,
    pub(crate) pending_cache_reset: bool,
    pub(crate) pending_window_exit: bool,
    pub(crate) play_worker: Option<ActivePlayWorker>,
    pub(crate) release_worker: Option<crate::gui::host_actions_63a::ActiveReleaseWorker>,
    pub(crate) picker_63b: Option<crate::gui::host_actions_63b_workers::Active63bFilePicker>,
    pub(crate) worker_63b: Option<crate::gui::host_actions_63b_workers::Active63bTaskWorker>,
    pub(crate) picker_71a: Option<crate::gui::host_actions_71a_workers::Active71aFilePicker>,
    pub(crate) worker_71a: Option<crate::gui::host_actions_71a_workers::Active71aTaskWorker>,
    pub(crate) picker_73: Option<crate::gui::host_actions_73_workers::Active73FilePicker>,
    pub(crate) discover_73: Option<crate::gui::host_actions_73_workers::Active73DiscoverWorker>,
    pub(crate) worker_73: Option<crate::gui::host_actions_73_workers::Active73TaskWorker>,
    pub(crate) playtest_session: Option<omni_session::PlaytestSession>,
    pub(crate) playtest_saved_camera: Option<omni_view::Camera>,
    pub(crate) playtest_saved_quad_view: Option<bool>,
    pub(crate) playtest_keys: crate::gui::host_playtest_72::PlaytestHeldKeys,
    pub(crate) look_provider: Option<Arc<crate::gui::look_adapter::ViewLookProvider>>,
    pub(crate) minimap_terrain_cache: Option<(
        (u64, u64),
        omni_session::MinimapTerrainCache,
        omni_session::MinimapOverview,
    )>,
    pub(crate) settings: crate::gui::host_settings::HostSettings,
    pub(crate) dialogs: FileDialogController,
    pub(crate) viewport_desired_px: (u32, u32),
    pub(crate) last_rendered_px: Option<(u32, u32)>,
    pub hovered_pane: Option<ViewKind>,
    pub(crate) cam_drag_pane: Option<ViewKind>,
    pub(crate) nudge_run: Option<crate::gui::host_nudge::NudgeRun>,
    pub(crate) luxel_cache: LuxelOverlayCache,
    pub(crate) terrain_tool: crate::gui::tools_terrain::TerrainToolSession,
}

impl StudioHost {
    pub fn new(backend: Arc<LocalSessionBackend>, lang: Lang) -> Self {
        Self::new_with_endpoint(backend, lang, None)
    }

    pub fn new_with_endpoint(
        backend: Arc<LocalSessionBackend>,
        lang: Lang,
        ipc_endpoint: Option<String>,
    ) -> Self {
        let gesture_gate = backend.gesture_gate();
        let mut ui_state = EditorUiState {
            lang,
            agent_ipc_endpoint: ipc_endpoint.clone(),
            ..EditorUiState::default()
        };

        let (initial_rev, doc_id, initial_bounds, initial_start_pose, mats, ents) = {
            let guard = backend.session();
            let sess = guard.lock().unwrap_or_else(|e| e.into_inner());
            let rev = sess.revision();
            let doc_id = doc_identity(&sess);
            let bounds = compute_map_bounds(sess.map());
            let start_pose = large_map_editor_start_pose(sess.map(), &bounds);
            let mats = sess.search_materials("", 64);
            let ents: Vec<String> = sess
                .search_entity_classes("", 64)
                .into_iter()
                .map(|c| c.classname)
                .collect();
            (rev, doc_id, bounds, start_pose, mats, ents)
        };

        if !mats.is_empty() {
            ui_state.available_materials = mats;
        }
        if !ents.is_empty() {
            ui_state.available_entities = ents;
        }

        let mut cameras = QuadCameras::default();
        cameras.frame_all(&initial_bounds);
        if let Some((eye, target)) = initial_start_pose {
            cameras.perspective.look_at(eye, target);
        }
        ui_state.studio_43a.fly_speed_hu_s = recommended_fly_speed_for_bounds(&initial_bounds);

        let mut host = Self {
            backend,
            ipc_endpoint,
            ui_state,
            cameras,
            tools: ToolController::new(gesture_gate),
            clipboard: StudioClipboard::default(),
            tile_tree: build_quad_tile_tree(),
            scene_version: 1,
            camera_version: 1,
            overlay_version: 1,
            last_session_revision: initial_rev,
            last_agent_seq: u64::MAX,
            agent_live: crate::gui::agent_live::AgentLive::default(),
            last_ghost_preview_id: None,
            cache_81: crate::gui::host_actions_81::Cache81::default(),
            last_viewport_panes: Vec::new(),
            cached_map_bounds: initial_bounds,
            last_doc_identity: doc_id,
            cached_check_key: None,
            cached_check_report: None,
            uploaded_materials: BTreeSet::new(),
            pending_blend_uploads: Vec::new(),
            attempted_models: BTreeSet::new(),
            asset_streamer: omni_session::AssetStreamer::new(),
            last_assets_sync_version: 0,
            pending_cache_reset: false,
            pending_window_exit: false,
            play_worker: None,
            release_worker: None,
            picker_63b: None,
            worker_63b: None,
            picker_71a: None,
            worker_71a: None,
            picker_73: None,
            discover_73: None,
            worker_73: None,
            playtest_session: None,
            playtest_saved_camera: None,
            playtest_saved_quad_view: None,
            playtest_keys: crate::gui::host_playtest_72::PlaytestHeldKeys::default(),
            look_provider: None,
            minimap_terrain_cache: None,
            settings: crate::gui::host_settings::HostSettings::default(),
            dialogs: FileDialogController::default(),
            viewport_desired_px: (1024, 640),
            last_rendered_px: None,
            hovered_pane: None,
            cam_drag_pane: None,
            nudge_run: None,
            luxel_cache: LuxelOverlayCache::default(),
            terrain_tool: crate::gui::tools_terrain::TerrainToolSession::default(),
        };
        host.queue_project_synth_materials();
        host
    }

    /// Frames a newly opened/generated map for interactive editing: ortho views show the full map,
    /// large outdoor maps position the 3D camera close to the playable center, and fly speed
    /// auto-scales to map extent.
    pub(crate) fn apply_editor_map_framing(
        &mut self,
        bounds: &omni_session::Aabb,
        start_pose: Option<(glam::DVec3, glam::DVec3)>,
    ) {
        self.cached_map_bounds = *bounds;
        self.cameras.frame_all(bounds);
        if let Some((eye, target)) = start_pose {
            self.cameras.perspective.look_at(eye, target);
        }
        self.ui_state.studio_43a.fly_speed_hu_s =
            crate::gui::look_adapter::recommended_fly_speed_for_bounds(bounds);
    }

    pub fn backend(&self) -> Arc<LocalSessionBackend> {
        Arc::clone(&self.backend)
    }

    pub fn ipc_endpoint(&self) -> Option<&str> {
        self.ipc_endpoint.as_deref()
    }

    pub fn viewport_desired_px(&self) -> (u32, u32) {
        self.viewport_desired_px
    }

    pub(crate) fn invalidate_cached_checks(&mut self) {
        self.cached_check_key = None;
        self.cached_check_report = None;
    }

    pub fn bump_scene(&mut self) {
        self.scene_version += 1;
    }
    pub fn bump_camera(&mut self) {
        self.camera_version += 1;
    }
    /// Marks transient overlays (e.g. 3D sculpt brush ring / `disp_overrides`) dirty for an
    /// immediate GPU redraw WITHOUT bumping `scene_version` (zero static `SceneMesh` rebuild).
    pub fn bump_overlay(&mut self) {
        self.overlay_version += 1;
    }
    pub const fn render_versions(&self) -> (u64, u64) {
        (self.scene_version, self.camera_version)
    }
    pub const fn live_frame_versions(&self) -> (u64, u64, u64) {
        (
            self.scene_version,
            self.camera_version,
            self.overlay_version,
        )
    }
    pub const fn is_viewport_hovered(&self) -> bool {
        self.hovered_pane.is_some()
    }

    /// Returns the live viewport `SelectionState` (including Face-Mode `selected_faces` and
    /// linked prop companions while actively dragging so lights/sprites move visibly in real time).
    pub fn live_selection_state(&self, sess: &Session) -> SelectionState {
        let mut sel = build_live_selection_state(sess, &self.ui_state);
        if self.tools.move_preview_delta().is_some() {
            crate::gui::prop_companions::append_move_preview_companions(
                &mut sel,
                sess,
                &self.ui_state,
            );
        }
        sel
    }

    pub fn is_showing_agent_work(&self) -> bool {
        self.agent_live.is_moving()
    }

    pub fn has_pending_background_work(&self) -> bool {
        self.play_worker.is_some()
            || self.release_worker.is_some()
            || self.has_63b_background_work()
            || self.has_71a_background_work()
            || self.has_73_background_work()
            || self.agent_live.is_moving()
            || self.dialogs.is_busy()
            || self.settings.is_busy()
            || self.asset_streamer.pending_count() > 0
    }

    /// Detects live mutations from MCP IPC, Play worker, and non-blocking native file dialogs
    /// in `O(1)` using `Session::revision()` and `LocalSessionBackend::activity_seq()`.
    pub fn poll_external_updates(&mut self) -> bool {
        let mut changed = false;

        if let Some(outcome) = self.dialogs.poll() {
            self.apply_dialog_outcome(outcome);
            changed = true;
        }

        if self.poll_settings() {
            changed = true;
        }
        if self.poll_play_worker() {
            changed = true;
        }
        if self.poll_release_worker() {
            changed = true;
        }
        if self.poll_63b_workers() {
            changed = true;
        }
        if self.poll_71a_workers() {
            changed = true;
        }
        if self.poll_73_workers() {
            changed = true;
        }
        let pending_assets = self.asset_streamer.pending_count();
        if pending_assets != self.ui_state.studio_43b.streaming_pending {
            self.ui_state.studio_43b.streaming_pending = pending_assets;
            changed = true;
        }
        if pending_assets > 0 {
            changed = true;
        }

        let act_seq = self.backend.activity_seq();
        if act_seq != self.last_agent_seq {
            let first_init = self.last_agent_seq == u64::MAX;
            self.last_agent_seq = act_seq;
            let act = self.backend.agent_activity();
            self.ui_state.agent_paused = act.paused;
            self.ui_state.agent_status = if act.status == "Idle" {
                String::new()
            } else {
                act.status
            };
            self.ui_state.agent_last_tool = act.last_tool;
            self.ui_state.agent_last_summary = act.last_summary;
            self.ui_state.agent_can_undo = act.can_undo_last_agent_step;
            if !first_init {
                changed = true;
            }
        }
        if self.tick_agent_live() {
            changed = true;
        }
        if self.sync_81_agent_and_ghost() {
            changed = true;
        }

        let (cur_rev, cur_doc, maybe_new_frame) = {
            let sess_arc = self.backend.session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            let doc = doc_identity(&sess);
            let frame = (doc != self.last_doc_identity).then(|| {
                let bounds = compute_map_bounds(sess.map());
                let pose = large_map_editor_start_pose(sess.map(), &bounds);
                (bounds, pose)
            });
            (sess.revision(), doc, frame)
        };
        if let Some((bounds, start_pose)) = maybe_new_frame {
            self.last_doc_identity = cur_doc;
            self.apply_editor_map_framing(&bounds, start_pose);
            self.reset_session_ui_state();
            self.bump_camera();
            changed = true;
        }
        if cur_rev != self.last_session_revision {
            self.last_session_revision = cur_rev;
            self.sync_viewport_rebase_delta_from_session();
            self.scene_version += 1;
            changed = true;
        }
        changed
    }

    /// Executes an authoritative `BAUPLAN.md` §8 shortcut and dispatches any resulting action.
    pub fn handle_shortcut(&mut self, action: ShortcutAction) {
        if self.is_playtest_active() {
            match action {
                ShortcutAction::Cancel => {
                    self.exit_playtest_72();
                    return;
                }
                ShortcutAction::PlaytestInfantry
                | ShortcutAction::PlaytestVehicle
                | ShortcutAction::PlaytestCommander
                | ShortcutAction::ToggleSearch => {}
                _ => return,
            }
        }
        if self.try_keyboard_edit(action) {
            return;
        }
        let had_chalk_drag = if action == ShortcutAction::Cancel {
            let had_drag = self.cancel_chalk_drag();
            self.cancel_fgd_radius_drag();
            self.cancel_terrain_drag();
            self.cancel_zone_draft();
            had_drag
        } else {
            false
        };
        let had_chalk_tool = action == ShortcutAction::Cancel
            && !had_chalk_drag
            && self.ui_state.tool == crate::gui::state::ToolKind::Chalk
            && !self.has_any_open_overlay_for_cancel();
        if action == ShortcutAction::ViewMaximize
            && let Some(hp) = self.hovered_pane
        {
            self.ui_state.active_pane = pane_kind_for_view(hp);
        }
        let sess_arc = self.backend.session();
        self.tools.clear_hover();
        let maybe_action = {
            let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            self.tools
                .apply_shortcut(&mut sess, &mut self.ui_state, &mut self.cameras, action)
        };
        self.camera_version += 1;
        self.scene_version += 1;
        match maybe_action {
            Ok(Some(ui_action)) => self.execute_ui_action(ui_action),
            Ok(None) => {
                if had_chalk_tool {
                    self.ui_state
                        .activate_tool(crate::gui::state::ToolKind::Select);
                }
            }
            Err(err) => self.ui_state.compile_log.push(err),
        }
    }

    /// Draws the full studio UI (chrome + inspector + docked viewport tiles) and executes actions.
    pub fn draw_ui(
        &mut self,
        ui: &mut egui::Ui,
        viewport_tex_id: Option<egui::TextureId>,
    ) -> UiFrameMetrics {
        self.poll_external_updates();
        apply_terrain_forge_theme(ui.ctx());
        self.ui_state.camera_basis = self.cameras.get(self.active_view_kind()).basis();
        let active_cam_pos = self.cameras.get(self.active_view_kind()).position;
        self.ui_state.studio_42b.tactics_62.camera_pos_xy = [active_cam_pos.x, active_cam_pos.y];
        self.ui_state.last_measure_readout = self.tools.measure_readout(&self.ui_state);

        let prev_ui = UiStateSnapshot::capture(&self.ui_state);
        let mut desired_px = self.viewport_desired_px;
        let rendered_px = self.last_rendered_px;
        let quad_view = self.ui_state.quad_view;
        let ui_lang = self.ui_state.lang;
        let active_pane = self.ui_state.active_pane;
        let mut clicked_quad_pane = None;
        let active_view = self.active_view_kind();
        let marquee = self.tools.marquee_rect();
        let mut vp_input = ViewportInputFrame::default();

        if self.ui_state.studio_42b.release_63a.open {
            self.sync_minimap_preview(None);
        }
        let tile_tree = &mut self.tile_tree;

        let (mut actions, metrics) = {
            let sess_arc = self.backend.session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            self.ui_state
                .studio_42b
                .refresh_visgroup_hidden_ids(sess.map(), sess.revision());
            if self.ui_state.studio_43b.particle_playing
                && crate::gui::particle_viewport::has_active_streamed_map_particles(
                    &sess,
                    &self.ui_state,
                )
            {
                let tick =
                    (self.ui_state.studio_43b.particle_sim_time_sec().max(0.0) * 30.0) as u64;
                if tick != self.ui_state.studio_43b.particle_last_tick {
                    self.ui_state.studio_43b.particle_last_tick = tick;
                }
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(33));
            }
            let key = (
                sess.revision(),
                sess.target_players(),
                sess.structural_grid_hu(),
            );
            if self.cached_check_key != Some(key) || self.cached_check_report.is_none() {
                let (report, missing_phy) = sess.run_checks_non_blocking();
                if !missing_phy.is_empty() && omni_session::global_asset_catalog().has_live_models()
                {
                    for model in missing_phy {
                        let _ = self.asset_streamer.request_model_phy(&model);
                    }
                    self.ui_state.studio_43b.streaming_pending =
                        self.asset_streamer.pending_count();
                }
                self.cached_check_report = Some(report);
                self.cached_check_key = Some(key);
            }
            let report_ref = self.cached_check_report.as_ref();
            draw_studio_ui_with_report(ui, &mut self.ui_state, &sess, report_ref, |vp_ui| {
                let avail = vp_ui.available_size();
                let ppp = vp_ui.ctx().pixels_per_point().max(1.0);
                let w = if avail.x.is_finite() {
                    (avail.x * ppp).round().clamp(64.0, 4096.0) as u32
                } else {
                    64
                };
                let h = if avail.y.is_finite() {
                    (avail.y * ppp).round().clamp(64.0, 4096.0) as u32
                } else {
                    64
                };
                desired_px = (w, h);
                if let Some(tex_id) = viewport_tex_id {
                    if quad_view {
                        let mut behavior = QuadTileBehavior {
                            tex_id,
                            lang: ui_lang,
                            active_pane,
                            clicked_pane: &mut clicked_quad_pane,
                            rendered_px,
                            marquee,
                            input: &mut vp_input,
                        };
                        tile_tree.ui(&mut behavior, vp_ui);
                    } else {
                        let full_uv =
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                        paint_interactive_viewport_pane(
                            vp_ui,
                            tex_id,
                            active_view,
                            full_uv,
                            false,
                            rendered_px,
                            marquee,
                            &mut vp_input,
                        );
                    }
                }
            })
        };
        self.paint_selection_hud(ui, &vp_input, &mut actions);
        self.viewport_desired_px = desired_px;
        if let Some(pane) = clicked_quad_pane {
            self.ui_state.active_pane = pane;
        }
        self.last_viewport_panes = vp_input.panes.clone();
        self.sync_ui_state_deltas(prev_ui);
        self.hovered_pane = vp_input.hovered_pane;
        if let Some((_, r, _)) = vp_input
            .hovered_pane
            .and_then(|hp| vp_input.panes.iter().find(|(v, _, _)| *v == hp))
            .or_else(|| vp_input.panes.first())
        {
            self.tools.set_pane_h_px(f64::from(r.height().max(64.0)));
        }
        {
            let sess_arc = self.backend.session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            self.update_screen_space_gizmo_scale(&sess);
        }
        self.process_viewport_input(&vp_input);

        for action in actions {
            self.execute_ui_action(action);
        }
        if ui.ctx().input(|i| i.pointer.any_released()) {
            ui.ctx().request_repaint();
        }

        metrics
    }
}
