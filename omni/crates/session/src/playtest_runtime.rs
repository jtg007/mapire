//! Non-destructive live Playtest runtime for `omni-session` (Phase 7, Paket 7.2).
//!
//! Clones [`Map`] on [`PlaytestSession::enter`] so walking, driving, opening doors, firing
//! Entity I/O, or evaluating Commander cursors never mutates `Session::map()` or Undo history.

use std::collections::{BTreeMap, BTreeSet};

use omni_logic::{IoSimulator, IoTraceEvent};
use omni_map::{
    CollisionMask, CommanderCursorEval, EmpiresVehicleSpec, INFANTRY_EYE_STAND_HU,
    INFANTRY_MAX_SLOPE_DEG, INFANTRY_WATER_WADE_DEPTH_HU, InteractableHit, Map, PhyModelHulls,
    PlaytestCameraPose, PlaytestInput, PlaytestMode, PlaytestState, PlaytestWorld, TractionState,
    adjust_playtest_zoom, camera_pose_for_state, cycle_commander_building,
    evaluate_commander_cursor, find_interactable_entity, get_empires_vehicle,
    next_empires_vehicle_id, probe_vehicle_ground, rotate_commander_building, spawn_playtest_state,
    step_playtest, toggle_commander_faction,
};
use serde::{Deserialize, Serialize};

use crate::asset_global::global_asset_catalog;
use crate::playtest_runtime_support::{
    collect_pending_door_events, compute_wheel_rays, initial_open_door_ids,
    open_door_ids_from_states, summarize_io_event,
};

const IO_LOG_CAP: usize = 8;
const INTERACT_RANGE_HU: f64 = 192.0;
const DELAYED_IO_WINDOW_S: f64 = 15.0;
const IO_PULSE_WINDOW_S: f64 = 4.0;
const MAX_SIM_DT: f64 = 0.05;
const COMM_ZOOM_MIN: f64 = 700.0;
const COMM_ZOOM_MAX: f64 = 3600.0;
const COMM_DEFAULT_PITCH: f64 = 58.0;

/// Compact ring-buffer entry describing an interactive Entity I/O trigger fired in Playtest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestIoEventLog {
    pub entity_id: String,
    pub targetname: String,
    pub classname: String,
    pub output: String,
    pub summary: String,
    pub world_pos: [f64; 3],
    pub time_s: f64,
}

/// Pure-session snapshot mirroring `omni_view::PlaytestOverlay` without depending on `omni-view`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestOverlaySnapshot {
    pub active: bool,
    pub mode: PlaytestMode,
    pub vehicle_hull_center: Option<[f64; 3]>,
    pub vehicle_yaw_deg: f64,
    pub vehicle_pitch_deg: f64,
    pub vehicle_roll_deg: f64,
    pub vehicle_half_extents: [f64; 3],
    pub vehicle_blocked: bool,
    /// `(ray_start, ray_end, state)` where `0 = planted`, `1 = unloaded`, `2 = belly_scrape`.
    pub wheel_rays: Vec<([f64; 3], [f64; 3], u8)>,
    pub commander_cursor: Option<CommanderCursorEval>,
    pub open_door_ids: BTreeSet<String>,
    pub open_door_bounds: Vec<([f64; 3], [f64; 3])>,
    pub io_pulse_points: Vec<[f64; 3]>,
}

/// Stateful, strictly non-destructive Playtest runtime for Infantry, Vehicle, and RTS modes.
pub struct PlaytestSession {
    map: Map,
    phy_hulls: BTreeMap<String, PhyModelHulls>,
    world: PlaytestWorld,
    state: PlaytestState,
    open_door_ids: BTreeSet<String>,
    io_sim: IoSimulator,
    pending_io_events: Vec<(f64, IoTraceEvent)>,
    io_log: Vec<PlaytestIoEventLog>,
    last_cursor_eval: Option<CommanderCursorEval>,
    last_interactable: Option<InteractableHit>,
    sim_time_s: f64,
}

/// Loads `.phy` convex collision hulls from the global catalog for solid `prop_static` models.
pub fn collect_map_phy_hulls_for_playtest(map: &Map) -> BTreeMap<String, PhyModelHulls> {
    global_asset_catalog().collect_map_phy_hulls(map)
}

impl PlaytestSession {
    /// Clones `map` and enters Playtest without touching the caller's `Session` or Undo history.
    pub fn enter(
        map: &Map,
        phy_hulls: BTreeMap<String, PhyModelHulls>,
        mode: PlaytestMode,
        vehicle_id: &str,
        fallback_eye: [f64; 3],
        fallback_yaw_deg: f64,
    ) -> Self {
        let map = map.clone();
        let open_door_ids = initial_open_door_ids(&map);
        let world = PlaytestWorld::build(&map, &phy_hulls, &open_door_ids);
        let state = spawn_playtest_state(
            &map,
            &world,
            mode,
            vehicle_id,
            fallback_eye,
            fallback_yaw_deg,
        );
        let io_sim = IoSimulator::new(&map);
        let mut s = Self {
            map,
            phy_hulls,
            world,
            state,
            open_door_ids,
            io_sim,
            pending_io_events: Vec::new(),
            io_log: Vec::new(),
            last_cursor_eval: None,
            last_interactable: None,
            sim_time_s: 0.0,
        };
        s.refresh_front_interactable();
        s
    }

    /// Switches between `Infantry` (`F5`), `Vehicle` (`Shift+F5`), and `Commander` (`F6`).
    pub fn switch_mode(&mut self, mode: PlaytestMode) {
        let st = &mut self.state;
        let yaw = if st.mode == PlaytestMode::Commander {
            st.comm_yaw_deg
        } else {
            st.yaw_deg
        };
        (st.mode, st.yaw_deg, st.turret_yaw_deg) = (mode, yaw, yaw);
        (st.vx, st.vy, st.vz, st.speed_hu_s) = (0.0, 0.0, 0.0, 0.0);
        (st.lateral_speed_hu_s, st.steer_angle) = (0.0, 0.0);
        (st.blocker_id, st.crouching) = (None, false);
        match mode {
            PlaytestMode::Infantry => {
                let g = self
                    .world
                    .sample_ground(st.x, st.y, st.z, CollisionMask::Infantry);
                let mut z = if g.found { g.z_hu } else { st.z };
                let wz = self.world.sample_water_z(st.x, st.y, z);
                let wet = wz.is_some_and(|w| (w - z) > INFANTRY_WATER_WADE_DEPTH_HU);
                if let Some(w) = wz.filter(|_| wet) {
                    z = z.max(w - INFANTRY_WATER_WADE_DEPTH_HU);
                }
                (st.z, st.look_pitch_deg) = (z, 3.0);
                (st.hull_pitch_deg, st.hull_roll_deg) = (0.0, 0.0);
                (st.grounded, st.submerged, st.slope_deg) = (!wet, wet, g.slope_deg);
                (st.eye_height_hu, st.third_person) = (INFANTRY_EYE_STAND_HU, false);
                st.traction = if wet {
                    TractionState::Swimming
                } else if g.slope_deg > INFANTRY_MAX_SLOPE_DEG {
                    TractionState::Stall
                } else {
                    TractionState::Ok
                };
                self.last_cursor_eval = None;
                self.refresh_front_interactable();
            }
            PlaytestMode::Vehicle => {
                let spec = get_empires_vehicle(&st.vehicle_id);
                (st.look_pitch_deg, st.grounded, st.third_person) = (12.0, true, true);
                st.follow_dist_hu = spec.follow_dist_default_hu;
                self.apply_vehicle_ground_probe(spec);
                (self.last_cursor_eval, self.last_interactable) = (None, None);
            }
            PlaytestMode::Commander => {
                let g = self
                    .world
                    .sample_ground(st.x, st.y, st.z, CollisionMask::BuildCursor);
                st.z = if g.found { g.z_hu } else { st.z };
                st.comm_yaw_deg = yaw;
                st.comm_pitch_deg = COMM_DEFAULT_PITCH;
                st.comm_zoom_hu = st.comm_zoom_hu.clamp(COMM_ZOOM_MIN, COMM_ZOOM_MAX);
                (st.look_pitch_deg, st.grounded, st.submerged) = (COMM_DEFAULT_PITCH, true, false);
                (st.hull_pitch_deg, st.hull_roll_deg) = (0.0, 0.0);
                st.traction = TractionState::Ok;
                self.last_interactable = None;
            }
        }
    }

    /// Selects an Empires vehicle preset and re-grounds when active in Vehicle mode.
    pub fn select_vehicle(&mut self, vehicle_id: &str) {
        let spec = get_empires_vehicle(vehicle_id);
        self.state.vehicle_id = spec.vehicle_id.to_owned();
        self.state.follow_dist_hu = spec.follow_dist_default_hu;
        if self.state.mode == PlaytestMode::Vehicle {
            self.apply_vehicle_ground_probe(spec);
        }
    }

    pub fn cycle_vehicle(&mut self, delta: isize) {
        self.select_vehicle(next_empires_vehicle_id(&self.state.vehicle_id, delta));
    }

    pub fn cycle_commander_building(&mut self, delta: isize) {
        cycle_commander_building(&mut self.state, delta);
    }

    pub fn rotate_commander_building(&mut self, delta_deg: f64) {
        rotate_commander_building(&mut self.state, delta_deg);
    }

    pub fn toggle_commander_faction(&mut self) {
        toggle_commander_faction(&mut self.state);
    }

    /// Zooms the Commander RTS camera or Vehicle chase camera by `scroll_steps`.
    pub fn adjust_zoom(&mut self, scroll_steps: f64) {
        adjust_playtest_zoom(&mut self.state, scroll_steps);
    }

    /// Steps physics deterministically by `dt` seconds, flushes due I/O events, and updates hints.
    pub fn step(&mut self, input: &PlaytestInput, dt: f64) -> &PlaytestState {
        let sim_dt = if dt.is_finite() {
            dt.clamp(0.0, MAX_SIM_DT)
        } else {
            0.0
        };
        self.sim_time_s += sim_dt;
        self.flush_pending_io_events();
        self.state = step_playtest(&self.state, &self.world, input, sim_dt);
        self.refresh_front_interactable();
        &self.state
    }

    pub fn camera_pose(&self) -> PlaytestCameraPose {
        camera_pose_for_state(&self.state)
    }

    /// Evaluates the Empires `0x4600402B` Commander build cursor along a world ray.
    pub fn evaluate_commander_ray(
        &mut self,
        orig: [f64; 3],
        dir: [f64; 3],
    ) -> Option<&CommanderCursorEval> {
        let ev = evaluate_commander_cursor(
            &self.map,
            &self.world,
            &self.phy_hulls,
            orig,
            dir,
            &self.state,
        );
        self.last_cursor_eval = ev;
        self.last_cursor_eval.as_ref()
    }

    /// Interacts (`E`) with the nearest entity in front of the Infantry eye (`<= 192 HU`).
    pub fn interact_front(&mut self) -> Option<PlaytestIoEventLog> {
        if self.state.mode != PlaytestMode::Infantry {
            return None;
        }
        let (eye, dir) = self.infantry_aim_ray();
        self.interact_at_ray(eye, dir, INTERACT_RANGE_HU)
    }

    /// Fires Entity I/O on the nearest interactable entity along a ray and rebuilds
    /// `PlaytestWorld` immediately whenever any `func_door*` toggles open/closed.
    pub fn interact_at_ray(
        &mut self,
        orig: [f64; 3],
        dir: [f64; 3],
        max_dist: f64,
    ) -> Option<PlaytestIoEventLog> {
        let hit = find_interactable_entity(&self.map, &self.world, orig, dir, max_dist)?;
        let cls = hit.classname.trim().to_ascii_lowercase();
        let tn = hit.targetname.trim();
        let key = if tn.is_empty() {
            hit.entity_id.as_str()
        } else {
            tn
        };
        let mut preview_sim = self.io_sim.clone();
        let (res, preview_res, default_out) = match cls.as_str() {
            "func_button" => (
                self.io_sim.simulate_input(key, "Press", "", 0.0),
                preview_sim.simulate_input(key, "Press", "", DELAYED_IO_WINDOW_S),
                "OnPressed",
            ),
            "trigger_multiple" | "trigger_once" => (
                self.io_sim.simulate_input(key, "StartTouch", "", 0.0),
                preview_sim.simulate_input(key, "StartTouch", "", DELAYED_IO_WINDOW_S),
                "OnTrigger",
            ),
            "emp_cap_point" => {
                let ent = self.map.entities.iter().find(|e| e.id == hit.entity_id);
                let out = ["OnCapTeam1", "OnImpCap", "OnNFCap"]
                    .into_iter()
                    .find(|c| {
                        ent.is_some_and(|e| {
                            e.connections
                                .iter()
                                .any(|x| x.output.eq_ignore_ascii_case(c))
                        })
                    })
                    .unwrap_or("OnImpCap");
                (
                    self.io_sim.simulate_trigger(key, out, 0.0),
                    preview_sim.simulate_trigger(key, out, DELAYED_IO_WINDOW_S),
                    out,
                )
            }
            "func_door" | "func_door_rotating" => (
                self.io_sim.simulate_input(key, "Toggle", "", 0.0),
                preview_sim.simulate_input(key, "Toggle", "", DELAYED_IO_WINDOW_S),
                "OnOpen",
            ),
            _ => return None,
        };

        let next_open = open_door_ids_from_states(&res.final_states);
        let opened: Vec<_> = next_open.difference(&self.open_door_ids).cloned().collect();
        let closed: Vec<_> = self.open_door_ids.difference(&next_open).cloned().collect();
        let changed_doors: BTreeSet<&str> =
            opened.iter().chain(&closed).map(String::as_str).collect();
        if !changed_doors.is_empty() {
            // Supersede stale auto-close timers for doors that just transitioned immediately.
            self.pending_io_events
                .retain(|(_, ev)| !changed_doors.contains(ev.target_id.as_str()));
            self.open_door_ids = next_open;
            self.world = PlaytestWorld::build(&self.map, &self.phy_hulls, &self.open_door_ids);
        }
        collect_pending_door_events(
            &self.map,
            &preview_res,
            self.sim_time_s,
            &mut self.pending_io_events,
        );
        let (output, summary) = summarize_io_event(
            &cls,
            &hit,
            default_out,
            &preview_res,
            &self.open_door_ids,
            &opened,
            &closed,
        );
        let entry = PlaytestIoEventLog {
            entity_id: hit.entity_id,
            targetname: hit.targetname,
            classname: hit.classname,
            output: output.to_owned(),
            summary,
            world_pos: hit.hit_point,
            time_s: self.sim_time_s,
        };
        self.push_io_log(entry.clone());
        Some(entry)
    }

    /// Returns a pure-session overlay snapshot (vehicle hull, wheel rays, RTS cursor, open doors).
    pub fn overlay_snapshot(&self) -> PlaytestOverlaySnapshot {
        let is_veh = self.state.mode == PlaytestMode::Vehicle;
        let (center, half, rays) = if is_veh {
            let sp = get_empires_vehicle(&self.state.vehicle_id);
            let hz = (sp.gunner_eye_z_hu * 0.5).max(24.0);
            let c = [
                self.state.x,
                self.state.y,
                self.state.z + sp.ground_clearance_hu + hz,
            ];
            (
                Some(c),
                [sp.half_length_hu, sp.half_width_hu, hz],
                compute_wheel_rays(&self.world, &self.state, sp),
            )
        } else {
            (None, [0.0; 3], Vec::new())
        };
        let blocked = is_veh
            && matches!(
                self.state.traction,
                TractionState::Blocked
                    | TractionState::HighCentered
                    | TractionState::Flooded
                    | TractionState::Tipping
            );
        let open_door_bounds = self
            .map
            .entities
            .iter()
            .filter(|e| self.open_door_ids.contains(&e.id))
            .flat_map(|e| &e.blocks)
            .filter_map(|b| {
                let bb = b.reconstruct().ok()?.bounds;
                Some((bb.min.to_array(), bb.max.to_array()))
            })
            .collect();
        let io_pulse_points = self
            .io_log
            .iter()
            .filter(|e| self.sim_time_s - e.time_s <= IO_PULSE_WINDOW_S)
            .map(|e| e.world_pos)
            .collect();
        let comm_cursor = (self.state.mode == PlaytestMode::Commander)
            .then(|| self.last_cursor_eval.clone())
            .flatten();
        PlaytestOverlaySnapshot {
            active: true,
            mode: self.state.mode,
            vehicle_hull_center: center,
            vehicle_yaw_deg: self.state.yaw_deg,
            vehicle_pitch_deg: self.state.hull_pitch_deg,
            vehicle_roll_deg: self.state.hull_roll_deg,
            vehicle_half_extents: half,
            vehicle_blocked: blocked,
            wheel_rays: rays,
            commander_cursor: comm_cursor,
            open_door_ids: self.open_door_ids.clone(),
            open_door_bounds,
            io_pulse_points,
        }
    }

    pub fn state(&self) -> &PlaytestState {
        &self.state
    }
    pub fn io_log(&self) -> &[PlaytestIoEventLog] {
        &self.io_log
    }
    pub fn open_door_ids(&self) -> &BTreeSet<String> {
        &self.open_door_ids
    }
    pub fn last_interactable(&self) -> Option<&InteractableHit> {
        self.last_interactable.as_ref()
    }
    pub fn last_cursor_eval(&self) -> Option<&CommanderCursorEval> {
        self.last_cursor_eval.as_ref()
    }
    pub fn world(&self) -> &PlaytestWorld {
        &self.world
    }

    fn apply_vehicle_ground_probe(&mut self, sp: &EmpiresVehicleSpec) {
        let p = probe_vehicle_ground(
            &self.world,
            self.state.x,
            self.state.y,
            self.state.yaw_deg,
            sp,
            self.state.z,
        );
        let deep = self
            .world
            .sample_water_z(self.state.x, self.state.y, p.z_support)
            .is_some_and(|w| (w - p.z_support) > sp.max_ford_depth_hu);
        let st = &mut self.state;
        (st.z, st.hull_pitch_deg, st.hull_roll_deg) =
            (p.z_support, p.hull_pitch_deg, p.hull_roll_deg);
        (st.slope_deg, st.wheel_contact) = (p.effective_slope_deg, p.wheel_contact);
        (st.belly_clearance_hu, st.submerged) = (p.belly_clearance_hu, deep);
        st.traction = if deep {
            TractionState::Flooded
        } else if p.belly_clearance_hu < -8.0 {
            TractionState::HighCentered
        } else if p.hull_roll_deg.abs() >= sp.rollover_angle_deg {
            TractionState::Tipping
        } else if p.effective_slope_deg > sp.stall_slope_deg {
            TractionState::Stall
        } else if p.effective_slope_deg > sp.full_speed_slope_deg {
            TractionState::Slow
        } else {
            TractionState::Ok
        };
    }

    fn infantry_aim_ray(&self) -> ([f64; 3], [f64; 3]) {
        let p = self.camera_pose();
        let d = [
            p.target[0] - p.eye[0],
            p.target[1] - p.eye[1],
            p.target[2] - p.eye[2],
        ];
        (p.eye, d)
    }

    fn refresh_front_interactable(&mut self) {
        if self.state.mode != PlaytestMode::Infantry {
            self.last_interactable = None;
            return;
        }
        let (eye, dir) = self.infantry_aim_ray();
        self.last_interactable =
            find_interactable_entity(&self.map, &self.world, eye, dir, INTERACT_RANGE_HU);
    }

    fn push_io_log(&mut self, entry: PlaytestIoEventLog) {
        if self.io_log.len() >= IO_LOG_CAP {
            self.io_log.drain(0..(self.io_log.len() + 1 - IO_LOG_CAP));
        }
        self.io_log.push(entry);
    }

    fn flush_pending_io_events(&mut self) {
        let mut due_count = 0usize;
        while due_count < self.pending_io_events.len()
            && self.pending_io_events[due_count].0 <= self.sim_time_s + 1e-9
        {
            due_count += 1;
        }
        if due_count == 0 {
            return;
        }
        let due: Vec<_> = self.pending_io_events.drain(0..due_count).collect();
        let mut rebuilt = false;
        for (_, ev) in due {
            let res = self
                .io_sim
                .simulate_input(&ev.target_id, &ev.input, &ev.parameter, 0.0);
            let next_open = open_door_ids_from_states(&res.final_states);
            if next_open != self.open_door_ids {
                self.open_door_ids = next_open;
                rebuilt = true;
                let pos = self
                    .map
                    .entities
                    .iter()
                    .find(|e| e.id == ev.target_id)
                    .and_then(|e| e.blocks.first()?.reconstruct().ok())
                    .map_or([self.state.x, self.state.y, self.state.z], |r| {
                        (0.5 * (r.bounds.min + r.bounds.max)).to_array()
                    });
                let state_lbl = if self.open_door_ids.contains(&ev.target_id) {
                    "opened"
                } else {
                    "closed"
                };
                self.push_io_log(PlaytestIoEventLog {
                    entity_id: ev.target_id.clone(),
                    targetname: ev.target_name.clone(),
                    classname: "func_door".to_owned(),
                    output: ev.input.clone(),
                    summary: format!(
                        "{}->{}({}) | {state_lbl}",
                        ev.source_name, ev.target_name, ev.input
                    ),
                    world_pos: pos,
                    time_s: self.sim_time_s,
                });
            }
        }
        if rebuilt {
            self.world = PlaytestWorld::build(&self.map, &self.phy_hulls, &self.open_door_ids);
        }
    }
}
