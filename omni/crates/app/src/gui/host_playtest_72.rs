//! Paket 7.2 live keyboard/mouse Playtest input handling, per-frame physics tick,
//! animated water clock, and `PlaytestUiSummary` / camera synchronization on [`StudioHost`].

use glam::DVec3;
use omni_session::{EmpBuildingKind, EmpFaction, PlaytestInput, PlaytestMode, get_empires_vehicle};
use omni_view::ViewKind;
use winit::keyboard::{KeyCode, ModifiersState};

use crate::gui::i18n::Lang;
use crate::gui::studio_72_state::PlaytestUiSummary;
use crate::gui::workspace_host::StudioHost;

const MAX_FRAME_DT_S: f64 = 0.05;
const SOURCE_MPH_TO_HU_S: f64 = 17.6;
const WATER_CLOCK_WRAP_S: f32 = 3600.0;
const LOOK_SENSITIVITY_DEG_PER_PX: f64 = 0.22;
const PLAYTEST_RAY_INTERACT_DIST_HU: f64 = 256.0;
const COMMANDER_RAY_INTERACT_DIST_HU: f64 = 8192.0;

/// Zero-allocation held-key tracker active during live Playtest (`F5`/`Shift+F5`/`F6`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PlaytestHeldKeys {
    w: bool,
    a: bool,
    s: bool,
    d: bool,
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    jump: bool,
    sprint: bool,
    crouch: bool,
}

impl PlaytestHeldKeys {
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn set(&mut self, code: KeyCode, pressed: bool) -> bool {
        match code {
            KeyCode::KeyW => self.w = pressed,
            KeyCode::KeyA => self.a = pressed,
            KeyCode::KeyS => self.s = pressed,
            KeyCode::KeyD => self.d = pressed,
            KeyCode::ArrowUp => self.up = pressed,
            KeyCode::ArrowDown => self.down = pressed,
            KeyCode::ArrowLeft => self.left = pressed,
            KeyCode::ArrowRight => self.right = pressed,
            KeyCode::Space => self.jump = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.sprint = pressed,
            KeyCode::ControlLeft | KeyCode::ControlRight | KeyCode::KeyC => self.crouch = pressed,
            _ => return false,
        }
        true
    }

    pub(crate) const fn to_input(self) -> PlaytestInput {
        let fwd = (self.w || self.up) as i32 - (self.s || self.down) as i32;
        let right = (self.d || self.right) as i32 - (self.a || self.left) as i32;
        PlaytestInput {
            forward: fwd as f64,
            right: right as f64,
            jump: self.jump,
            crouch: self.crouch,
            sprint: self.sprint,
            look_yaw_delta_deg: 0.0,
            look_pitch_delta_deg: 0.0,
        }
    }
}

impl StudioHost {
    /// Clears held Playtest movement keys (e.g. on focus loss).
    pub(crate) fn clear_playtest_keys(&mut self) {
        self.playtest_keys.clear();
    }

    /// Processes a physical keyboard event during active Playtest. Returns `true` if consumed.
    /// Blocks all non-allowlisted editor shortcuts (only `Ctrl+K` falls through) so live Playtest
    /// can never mutate `Session::map()`.
    pub fn handle_playtest_key_72(
        &mut self,
        code: KeyCode,
        pressed: bool,
        repeat: bool,
        mods: ModifiersState,
    ) -> bool {
        if !self.is_playtest_active() {
            return false;
        }
        // Keep Ctrl+K Quick Search reachable while Playtest is active.
        if pressed
            && mods.control_key()
            && !mods.shift_key()
            && !mods.alt_key()
            && matches!(code, KeyCode::KeyK)
        {
            return false;
        }
        if pressed && !repeat {
            match code {
                KeyCode::Escape => {
                    self.exit_playtest_72();
                    return true;
                }
                KeyCode::F5 if !mods.control_key() && !mods.alt_key() => {
                    let mode = if mods.shift_key() {
                        PlaytestMode::Vehicle
                    } else {
                        PlaytestMode::Infantry
                    };
                    self.enter_playtest_72(mode);
                    return true;
                }
                KeyCode::F6 if !mods.control_key() && !mods.shift_key() && !mods.alt_key() => {
                    self.enter_playtest_72(PlaytestMode::Commander);
                    return true;
                }
                KeyCode::KeyE if !mods.control_key() && !mods.alt_key() => {
                    let _ = self.interact_playtest_front_72();
                    return true;
                }
                KeyCode::KeyR
                    if !mods.control_key()
                        && !mods.alt_key()
                        && self
                            .playtest_session
                            .as_ref()
                            .is_some_and(|ps| ps.state().mode == PlaytestMode::Commander) =>
                {
                    if let Some(ps) = self.playtest_session.as_mut() {
                        ps.rotate_commander_building(45.0);
                        self.sync_playtest_camera_and_summary();
                        self.bump_overlay();
                    }
                    return true;
                }
                _ => {}
            }
        }
        let _ = self.playtest_keys.set(code, pressed);
        true
    }

    /// Adjusts Commander altitude (`700..=3600 HU`) or Vehicle chase distance (`240..=920 HU`).
    pub fn adjust_playtest_zoom_72(&mut self, scroll_steps: f64) -> bool {
        let Some(ps) = self.playtest_session.as_mut() else {
            return false;
        };
        ps.adjust_zoom(scroll_steps);
        self.sync_playtest_camera_and_summary();
        self.bump_camera();
        true
    }

    /// Applies mouse-look deltas in active Playtest (`Infantry`, `Vehicle`, or `Commander`).
    pub(crate) fn playtest_mouse_look(&mut self, dx: f64, dy: f64) {
        let Some(ps) = self.playtest_session.as_mut() else {
            return;
        };
        let input = PlaytestInput {
            look_yaw_delta_deg: dx * LOOK_SENSITIVITY_DEG_PER_PX,
            look_pitch_delta_deg: dy * LOOK_SENSITIVITY_DEG_PER_PX,
            ..PlaytestInput::default()
        };
        ps.step(&input, 0.0);
        self.sync_playtest_camera_and_summary();
        self.bump_camera();
    }

    /// Advances live Playtest physics and animated water time by `dt_secs` when active.
    pub(crate) fn tick_playtest_frame(&mut self, dt_secs: f64) -> bool {
        if !self.is_playtest_active() {
            return false;
        }
        let dt = if dt_secs.is_finite() {
            dt_secs.clamp(0.0, MAX_FRAME_DT_S)
        } else {
            0.0
        };
        let input = self.playtest_keys.to_input();
        if let Some(ps) = self.playtest_session.as_mut() {
            ps.step(&input, dt);
        }
        self.advance_playtest_water_clock(dt);
        self.sync_playtest_camera_and_summary();
        self.bump_camera();
        self.bump_overlay();
        true
    }

    /// Updates Commander placement preview cursor on viewport hover during Playtest.
    pub(crate) fn playtest_pointer_hover(
        &mut self,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        let is_comm = self
            .playtest_session
            .as_ref()
            .is_some_and(|ps| ps.state().mode == PlaytestMode::Commander);
        if !is_comm {
            return false;
        }
        let ray = self.cameras.get(view).screen_ray(norm[0], norm[1], aspect);
        let _ = self.evaluate_commander_ray_72(ray.origin.to_array(), ray.dir.to_array());
        true
    }

    /// Runs live Entity I/O ray testing on viewport primary click during Playtest.
    pub(crate) fn playtest_pointer_click(
        &mut self,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        let Some(mode) = self.playtest_session.as_ref().map(|ps| ps.state().mode) else {
            return false;
        };
        let ray = self.cameras.get(view).screen_ray(norm[0], norm[1], aspect);
        let max_dist = if mode == PlaytestMode::Commander {
            COMMANDER_RAY_INTERACT_DIST_HU
        } else {
            PLAYTEST_RAY_INTERACT_DIST_HU
        };
        let _ = self.interact_playtest_ray_72(ray.origin.to_array(), ray.dir.to_array(), max_dist);
        true
    }

    pub(crate) fn advance_playtest_water_clock(&mut self, dt_secs: f64) {
        if dt_secs <= 0.0 || !dt_secs.is_finite() {
            return;
        }
        let clock = &mut self.ui_state.studio_42b.playtest_72.optics.water_time_sec;
        *clock = (*clock + dt_secs as f32).rem_euclid(WATER_CLOCK_WRAP_S);
        self.sync_look_provider_optics_72();
    }

    /// Mirrors `PlaytestSession` camera pose & telemetry into `cameras.perspective` and HUD summary.
    pub(crate) fn sync_playtest_camera_and_summary(&mut self) {
        let Some(ps) = self.playtest_session.as_ref() else {
            self.ui_state.studio_42b.playtest_72.summary.active = false;
            return;
        };
        let pose = ps.camera_pose();
        let eye = DVec3::from_array(pose.eye);
        let target = DVec3::from_array(pose.target);
        if eye.is_finite() && target.is_finite() && eye.distance_squared(target) > 1e-4 {
            self.cameras.perspective.look_at(eye, target);
            self.cameras.perspective.fov_y_deg = pose.fov_deg.clamp(30.0, 120.0);
        }

        let st = ps.state();
        let spec = get_empires_vehicle(&st.vehicle_id);
        let water_depth_hu = ps
            .world()
            .sample_water_z(st.x, st.y, st.z)
            .map_or(0.0, |wz| (wz - st.z).max(0.0));
        let interact_hint = ps.last_interactable().map(|h| {
            if !h.targetname.trim().is_empty() {
                format!("{} ({})", h.targetname.trim(), h.classname)
            } else {
                h.classname.clone()
            }
        });
        let de = self.ui_state.lang == Lang::De;
        let comm_label = building_kind_label(st.comm_building_kind, de).to_owned();
        let recent_io_log = ps.io_log().iter().map(|e| e.summary.clone()).collect();
        self.ui_state.studio_42b.playtest_72.selected_vehicle_id = st.vehicle_id.clone();
        self.ui_state.studio_42b.playtest_72.summary = PlaytestUiSummary {
            active: true,
            mode: st.mode,
            vehicle_id: st.vehicle_id.clone(),
            vehicle_label: spec.label.to_owned(),
            speed_hu_s: st.speed_hu_s,
            speed_mph: st.speed_hu_s / SOURCE_MPH_TO_HU_S,
            slope_deg: st.slope_deg,
            hull_pitch_deg: st.hull_pitch_deg,
            hull_roll_deg: st.hull_roll_deg,
            belly_clearance_hu: st.belly_clearance_hu,
            water_depth_hu,
            traction: st.traction,
            blocked_by: st.blocker_id.clone(),
            grounded: st.grounded,
            crouching: st.crouching,
            submerged: st.submerged,
            interact_hint,
            commander_faction_be: st.comm_faction == EmpFaction::Be,
            commander_building_label: comm_label,
            commander_build_yaw: st.comm_building_yaw_deg,
            commander_cursor: ps.last_cursor_eval().cloned(),
            open_door_count: ps.open_door_ids().len(),
            recent_io_log,
        };
    }
}

const fn building_kind_label(kind: EmpBuildingKind, de: bool) -> &'static str {
    use EmpBuildingKind as K;
    match (kind, de) {
        (K::VehicleFactory, true) => "Fahrzeugfabrik",
        (K::VehicleFactory, false) => "Vehicle Factory",
        (K::Barracks, true) => "Kaserne",
        (K::Barracks, false) => "Barracks",
        (K::Refinery, true) => "Raffinerie",
        (K::Refinery, false) => "Refinery",
        (K::Radar, _) => "Radar",
        (K::Armory, true) => "Waffenkammer",
        (K::Armory, false) => "Armory",
        (K::RepairPad, true) => "Reparaturplatz",
        (K::RepairPad, false) => "Repair Pad",
        (K::MgTurret, _) => "MG Turret",
        (K::MlTurret, _) => "ML Turret",
    }
}
