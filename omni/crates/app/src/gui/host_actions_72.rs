//! Paket 7.2 action dispatch, Realtime-3D optics sync (`Viewport` + `ViewLookProvider`),
//! non-destructive Playtest lifecycle, overlay/hidden-door wiring, and test helpers on [`StudioHost`].

use std::collections::BTreeSet;
use std::sync::Arc;

use omni_session::{
    CommanderCursorEval, Entity, PlaytestInput, PlaytestMode, PlaytestSession, Session,
    collect_map_phy_hulls_for_playtest, get_empires_vehicle, global_asset_catalog,
    vehicle_rig_parts,
};
use omni_view::{
    CommanderCursorOverlay, OverlayState, PlaytestModelPlacement, PlaytestOverlay,
    RealtimeOpticsConfig, SelectionState,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::look_adapter::ViewLookProvider;
use crate::gui::state::PaneKind;
use crate::gui::studio_72_state::UiAction72;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    /// Connects the shared [`ViewLookProvider`] so offscreen MCP captures use identical live optics.
    pub fn set_look_provider(&mut self, provider: Arc<ViewLookProvider>) {
        provider.set_realtime_optics(self.realtime_optics_config_72());
        self.look_provider = Some(provider);
    }

    /// Returns whether live Playtest (`F5` / `Shift+F5` / `F6`) is currently active.
    pub const fn is_playtest_active(&self) -> bool {
        self.playtest_session.is_some()
    }

    /// Returns the active [`RealtimeOpticsConfig`] shared by `ViewRenderer` and `ViewLookProvider`.
    pub fn realtime_optics_config_72(&self) -> RealtimeOpticsConfig {
        self.ui_state.studio_42b.playtest_72.optics.to_view_config()
    }

    pub(crate) fn sync_look_provider_optics_72(&self) {
        if let Some(provider) = &self.look_provider {
            provider.set_realtime_optics(self.realtime_optics_config_72());
        }
    }

    /// Dispatches `UiAction::Action72(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_72(&mut self, action: &UiAction) -> bool {
        let UiAction::Action72(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction72::EnterPlaytest(mode) => self.enter_playtest_72(mode),
            UiAction72::ExitPlaytest => self.exit_playtest_72(),
            UiAction72::SelectVehicle(id) => {
                self.ui_state.studio_42b.playtest_72.selected_vehicle_id = id.clone();
                if let Some(ps) = self.playtest_session.as_mut() {
                    ps.select_vehicle(&id);
                    self.request_playtest_vehicle_models_72();
                    self.sync_playtest_camera_and_summary();
                    self.bump_camera();
                    self.bump_overlay();
                }
            }
            UiAction72::CycleVehicle(delta) => {
                if let Some(ps) = self.playtest_session.as_mut() {
                    ps.cycle_vehicle(delta);
                    let id = ps.state().vehicle_id.clone();
                    self.ui_state.studio_42b.playtest_72.selected_vehicle_id = id;
                    self.request_playtest_vehicle_models_72();
                    self.sync_playtest_camera_and_summary();
                    self.bump_camera();
                    self.bump_overlay();
                }
            }
            UiAction72::CycleCommanderBuilding(delta) => {
                if let Some(ps) = self.playtest_session.as_mut() {
                    ps.cycle_commander_building(delta);
                    self.sync_playtest_camera_and_summary();
                    self.bump_overlay();
                }
            }
            UiAction72::RotateCommanderBuilding(delta_deg) => {
                if let Some(ps) = self.playtest_session.as_mut() {
                    ps.rotate_commander_building(delta_deg);
                    self.sync_playtest_camera_and_summary();
                    self.bump_overlay();
                }
            }
            UiAction72::ToggleCommanderFaction => {
                if let Some(ps) = self.playtest_session.as_mut() {
                    ps.toggle_commander_faction();
                    self.sync_playtest_camera_and_summary();
                    self.bump_overlay();
                }
            }
            UiAction72::PlaytestInteractFront => {
                let _ = self.interact_playtest_front_72();
            }
            UiAction72::PlaytestInteractRay { origin, dir } => {
                let _ = self.interact_playtest_ray_72(origin, dir, 512.0);
            }
            UiAction72::PlaytestStepDemo { input, dt } => {
                self.step_playtest_72(input, dt);
            }
            UiAction72::ToggleSunShadows => {
                let o = &mut self.ui_state.studio_42b.playtest_72.optics;
                o.sun_shadows = !o.sun_shadows;
                self.sync_look_provider_optics_72();
                self.bump_overlay();
            }
            UiAction72::ToggleLiveLights => {
                let o = &mut self.ui_state.studio_42b.playtest_72.optics;
                o.live_lights = !o.live_lights;
                self.sync_look_provider_optics_72();
                self.bump_overlay();
            }
            UiAction72::ToggleSkybox3dPreview => {
                let o = &mut self.ui_state.studio_42b.playtest_72.optics;
                o.skybox_3d_preview = !o.skybox_3d_preview;
                self.sync_look_provider_optics_72();
                self.bump_overlay();
            }
        }
        true
    }

    /// Enters or switches non-destructive Playtest (`Infantry`, `Vehicle`, `Commander`) without
    /// mutating `Session::map()` or Undo history.
    pub fn enter_playtest_72(&mut self, mode: PlaytestMode) {
        self.cancel_active_interaction();
        self.ui_state.close_overlays();
        self.ui_state.studio_42b.close_overlay();
        let prev_quad_view = self.ui_state.quad_view;
        self.ui_state.quad_view = false;
        self.ui_state.active_pane = PaneKind::Perspective3D;

        if let Some(ps) = self.playtest_session.as_mut() {
            ps.switch_mode(mode);
        } else {
            self.playtest_saved_camera = Some(self.cameras.perspective);
            self.playtest_saved_quad_view = Some(prev_quad_view);
            let (fwd, _, _) = self.cameras.perspective.basis();
            let eye = self.cameras.perspective.position.to_array();
            // Convert editor yaw (0=+X, +90=+Y) to Playtest compass yaw (0=+Y, 90=+X).
            let yaw_deg =
                (90.0 - glam::DVec2::new(fwd.x, fwd.y).to_angle().to_degrees()).rem_euclid(360.0);
            let veh_id = self
                .ui_state
                .studio_42b
                .playtest_72
                .selected_vehicle_id
                .clone();
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let hulls = collect_map_phy_hulls_for_playtest(sess.map());
            self.playtest_session = Some(PlaytestSession::enter(
                sess.map(),
                hulls,
                mode,
                &veh_id,
                eye,
                yaw_deg,
            ));
        }
        self.playtest_keys.clear();
        self.request_playtest_vehicle_models_72();
        self.sync_playtest_camera_and_summary();
        let msg = match (self.ui_state.lang, mode) {
            (Lang::De, PlaytestMode::Infantry) => "Playtest aktiv: Infanterie (Esc beendet)",
            (Lang::De, PlaytestMode::Vehicle) => "Playtest aktiv: Fahrzeug (Esc beendet)",
            (Lang::De, PlaytestMode::Commander) => "Playtest aktiv: Commander (Esc beendet)",
            (Lang::En, PlaytestMode::Infantry) => "Playtest active: Infantry (Esc exits)",
            (Lang::En, PlaytestMode::Vehicle) => "Playtest active: Vehicle (Esc exits)",
            (Lang::En, PlaytestMode::Commander) => "Playtest active: Commander (Esc exits)",
        };
        self.ui_state.compile_log.push(msg.to_owned());
        self.bump_camera();
        self.bump_scene();
    }

    /// Exits Playtest cleanly and restores the pre-playtest editor camera.
    pub fn exit_playtest_72(&mut self) {
        let was_active = self.playtest_session.take().is_some();
        self.playtest_keys.clear();
        self.ui_state.studio_42b.playtest_72.summary.active = false;
        self.ui_state.studio_42b.playtest_72.summary.interact_hint = None;
        self.ui_state
            .studio_42b
            .playtest_72
            .summary
            .commander_cursor = None;
        if let Some(saved) = self.playtest_saved_camera.take() {
            self.cameras.perspective = saved;
        }
        if let Some(qv) = self.playtest_saved_quad_view.take() {
            self.ui_state.quad_view = qv;
        }
        if was_active {
            self.bump_camera();
            self.bump_scene();
        }
    }

    /// Tears down Playtest when switching documents (`New` / `Open`).
    pub(crate) fn exit_playtest_for_document_switch(&mut self) {
        self.playtest_session = None;
        self.playtest_saved_camera = None;
        self.playtest_saved_quad_view = None;
        self.playtest_keys.clear();
        self.ui_state.studio_42b.playtest_72.reset_session();
    }

    /// Deterministically advances active Playtest physics by `dt` seconds.
    pub fn step_playtest_72(&mut self, input: PlaytestInput, dt: f64) {
        let Some(ps) = self.playtest_session.as_mut() else {
            return;
        };
        ps.step(&input, dt);
        self.advance_playtest_water_clock(dt);
        self.sync_playtest_camera_and_summary();
        self.bump_camera();
        self.bump_overlay();
    }

    /// Fires `E` interaction in front of the active Infantry camera (`<= 192 HU`).
    pub fn interact_playtest_front_72(&mut self) -> Option<String> {
        let prev_doors = self.open_door_ids_72();
        let entry = self.playtest_session.as_mut()?.interact_front()?;
        let next_doors = self.open_door_ids_72();
        self.ui_state.compile_log.push(entry.summary.clone());
        self.sync_playtest_camera_and_summary();
        if next_doors != prev_doors {
            self.bump_scene();
        } else {
            self.bump_overlay();
        }
        Some(entry.summary)
    }

    /// Fires an Entity I/O interaction along an arbitrary world ray.
    pub fn interact_playtest_ray_72(
        &mut self,
        origin: [f64; 3],
        dir: [f64; 3],
        max_dist: f64,
    ) -> Option<String> {
        let prev_doors = self.open_door_ids_72();
        let entry = self
            .playtest_session
            .as_mut()?
            .interact_at_ray(origin, dir, max_dist)?;
        let next_doors = self.open_door_ids_72();
        self.ui_state.compile_log.push(entry.summary.clone());
        self.sync_playtest_camera_and_summary();
        if next_doors != prev_doors {
            self.bump_scene();
        } else {
            self.bump_overlay();
        }
        Some(entry.summary)
    }

    /// Evaluates the Empires `0x4600402B` Commander build cursor along a world ray.
    pub fn evaluate_commander_ray_72(
        &mut self,
        origin: [f64; 3],
        dir: [f64; 3],
    ) -> Option<CommanderCursorEval> {
        let eval = self
            .playtest_session
            .as_mut()?
            .evaluate_commander_ray(origin, dir)
            .cloned();
        self.sync_playtest_camera_and_summary();
        self.bump_overlay();
        eval
    }

    fn request_playtest_vehicle_models_72(&mut self) {
        if !global_asset_catalog().has_live_models() {
            return;
        }
        let vid = self
            .playtest_session
            .as_ref()
            .map(|p| p.state().vehicle_id.clone())
            .unwrap_or_else(|| {
                self.ui_state
                    .studio_42b
                    .playtest_72
                    .selected_vehicle_id
                    .clone()
            });
        let spec = get_empires_vehicle(&vid);
        for raw in [Some(spec.hull_model), spec.turret_model, spec.cannon_model]
            .into_iter()
            .flatten()
        {
            let norm = raw.trim().replace('\\', "/").to_ascii_lowercase();
            let key = format!("model:{norm}#skin=0");
            if self.attempted_models.insert(key.clone()) {
                let _ = self.asset_streamer.request_model(&key, &norm, 0);
            }
        }
        self.ui_state.studio_43b.streaming_pending = self.asset_streamer.pending_count();
    }

    /// Converts active `PlaytestSession::overlay_snapshot()` into `omni_view::PlaytestOverlay`.
    pub fn playtest_overlay_view_72(&self) -> Option<PlaytestOverlay> {
        let ps = self.playtest_session.as_ref()?;
        let snap = ps.overlay_snapshot();
        let st = ps.state();
        let yaw_deg = st.comm_building_yaw_deg;
        let commander_cursor = snap.commander_cursor.map(|c| CommanderCursorOverlay {
            pos: c.world_pos,
            half_extents: c.half_extents,
            yaw_deg,
            ring_points: c.ring_points,
            valid: c.valid,
        });
        let mut dynamic_models = Vec::new();
        if st.mode == PlaytestMode::Vehicle && global_asset_catalog().has_live_models() {
            let spec = get_empires_vehicle(&st.vehicle_id);
            for part in vehicle_rig_parts(
                spec,
                [st.x, st.y, st.z],
                st.yaw_deg,
                st.hull_pitch_deg,
                st.hull_roll_deg,
                st.turret_yaw_deg,
                st.gun_elevation_deg,
            ) {
                dynamic_models.push(PlaytestModelPlacement {
                    model_key: format!("model:{}#skin=0", part.model_path.to_ascii_lowercase()),
                    origin: part.origin,
                    angles_deg: part.angles_deg,
                });
            }
        }
        Some(PlaytestOverlay {
            active: snap.active,
            vehicle_hull_center: snap.vehicle_hull_center.unwrap_or([0.0; 3]),
            vehicle_yaw_deg: snap.vehicle_yaw_deg,
            vehicle_pitch_deg: snap.vehicle_pitch_deg,
            vehicle_roll_deg: snap.vehicle_roll_deg,
            vehicle_half_extents: snap.vehicle_half_extents,
            vehicle_blocked: snap.vehicle_blocked,
            wheel_rays: snap.wheel_rays,
            commander_cursor,
            open_door_bounds: snap.open_door_bounds,
            io_pulse_points: snap.io_pulse_points,
            dynamic_models,
        })
    }

    /// Returns currently open `func_door*` entity IDs from the cloned Playtest world.
    pub fn open_door_ids_72(&self) -> BTreeSet<String> {
        self.playtest_session
            .as_ref()
            .map(|ps| ps.open_door_ids().clone())
            .unwrap_or_default()
    }

    /// Returns formatted Playtest Entity I/O event log lines.
    pub fn playtest_io_log_72(&self) -> Vec<String> {
        self.playtest_session
            .as_ref()
            .map(|ps| ps.io_log().iter().map(|e| e.summary.clone()).collect())
            .unwrap_or_default()
    }

    /// Populates `OverlayState::playtest_overlay` during live Playtest and suppresses all
    /// editor-only 3D overlays (tactical rings, heatmaps, grid, gizmos, portals, chalk, etc.).
    pub(crate) fn sync_72_overlays(&self, _sess: &Session, overlays: &mut OverlayState) {
        let pt = self.playtest_overlay_view_72();
        let active = pt.as_ref().is_some_and(|p| p.active);
        overlays.playtest_overlay = pt;
        if active {
            overlays.show_grid = false;
            overlays.show_move_gizmo = false;
            overlays.render_3d_gizmo_handles = false;
            overlays.leak_polyline.clear();
            overlays.z_cutaway_max = None;
            overlays.box_preview = None;
            overlays.clip_plane_preview = None;
            overlays.portal_edges.clear();
            overlays.cordon_box = None;
            overlays.instance_preview_edges.clear();
            overlays.fgd_helper_edges.clear();
            overlays.sculpt_brush_preview = None;
            overlays.water_depth_markers.clear();
            overlays.road_spline_preview.clear();
            overlays.show_collision_ghost = false;
            overlays.collision_ghost_hulls.clear();
            overlays.collision_ghost_blocked_ids.clear();
            overlays.heatmap_cells.clear();
            overlays.emp_tactical_overlays.clear();
            overlays.artillery_rings.clear();
            overlays.sightline_overlays.clear();
            overlays.symmetry_axis = None;
            overlays.zone_preview = None;
            overlays.chalk_overlays.clear();
            overlays.ghost_preview = None;
        }
    }

    /// Merges open Playtest `func_door*` entity IDs AND in-game invisible Source tool/trigger
    /// brushes (`TOOLS/TOOLSTRIGGER`, `TOOLS/TOOLSCLIP`, `TOOLS/TOOLSPLAYERCLIP`, `func_viscluster`,
    /// `emp_comm_restrict`, etc.) into `SelectionState::hidden_ids` during active Playtest without
    /// altering `Session::map()` or `PlaytestWorld` collision.
    pub(crate) fn apply_playtest_hidden_ids(
        &self,
        map: &omni_session::Map,
        sel: &mut SelectionState,
    ) {
        if let Some(ps) = self.playtest_session.as_ref() {
            sel.selected_blocks.clear();
            sel.selected_faces.clear();
            sel.selected_entities.clear();
            sel.hidden_ids.extend(ps.open_door_ids().iter().cloned());
            for b in &map.blocks {
                if omni_view::is_ingame_invisible_tool_block(b) {
                    sel.hidden_ids.insert(b.id.clone());
                }
            }
            for e in &map.entities {
                if (e.is_brush_entity()
                    && !e.blocks.is_empty()
                    && e.blocks
                        .iter()
                        .all(omni_view::is_ingame_invisible_tool_block))
                    || is_ingame_invisible_helper_entity(e)
                {
                    sel.hidden_ids.insert(e.id.clone());
                }
            }
        }
    }
}

/// Returns `true` for editor-only Source/Empires point entities (spawns, cubemaps, lights,
/// fog/sky controllers, logic helpers) that render invisibly in-game during live Playtest.
pub fn is_ingame_invisible_helper_entity(entity: &Entity) -> bool {
    if entity.is_brush_entity() {
        return false;
    }
    matches!(
        entity.classname.to_ascii_lowercase().as_str(),
        "emp_info_player_imp"
            | "emp_info_player_nf"
            | "info_player_start"
            | "info_player_teamspawn"
            | "info_player_terrorist"
            | "info_player_counterterrorist"
            | "info_observer_point"
            | "emp_info_params"
            | "emp_info_map_overview"
            | "emp_resource_point"
            | "env_cubemap"
            | "env_fog_controller"
            | "env_sun"
            | "env_tonemap_controller"
            | "shadow_control"
            | "water_lod_control"
            | "sky_camera"
            | "light"
            | "light_spot"
            | "light_environment"
            | "logic_auto"
            | "logic_relay"
            | "logic_timer"
            | "logic_case"
            | "logic_compare"
            | "logic_branch"
            | "math_counter"
            | "path_track"
            | "move_rope"
            | "keyframe_rope"
            | "emp_logic_playercount_listener"
            | "emp_logic_research_listener"
            | "emp_logic_resource_drain"
            | "emp_logic_resource_listener"
            | "emp_logic_ticket_listener"
            | "ambient_generic"
            | "env_soundscape"
            | "env_soundscape_proxy"
            | "env_soundscape_triggerable"
            | "info_target"
            | "info_lighting"
            | "info_null"
            | "info_node"
    )
}
