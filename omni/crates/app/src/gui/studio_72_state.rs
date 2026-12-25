//! Paket 7.2 UI state, Realtime-3D optics toggles, Playtest HUD summary, actions, and
//! `Ctrl+K` Quick Search integration (routed via `studio_61a_state.rs`).

use omni_session::{
    CommanderCursorEval, DEFAULT_VEHICLE_ID, PlaytestInput, PlaytestMode, TractionState,
};
use omni_view::RealtimeOpticsConfig;

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state.rs` so
/// `quick_search.rs` and `overlays.rs` stay completely untouched.
pub const SEARCH_PLAYTEST_INFANTRY_ID: &str = "__omni_72:playtest_infantry";
pub const SEARCH_PLAYTEST_VEHICLE_ID: &str = "__omni_72:playtest_vehicle";
pub const SEARCH_PLAYTEST_COMMANDER_ID: &str = "__omni_72:playtest_commander";
pub const SEARCH_TOGGLE_SUN_SHADOWS_ID: &str = "__omni_72:toggle_sun_shadows";
pub const SEARCH_TOGGLE_LIVE_LIGHTS_ID: &str = "__omni_72:toggle_live_lights";
pub const SEARCH_TOGGLE_SKYBOX_3D_ID: &str = "__omni_72:toggle_skybox_3d";

/// User-controlled Realtime-3D viewport optics toggles shared with `ViewLookProvider`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealtimeOpticsState {
    pub sun_shadows: bool,
    pub live_lights: bool,
    pub skybox_3d_preview: bool,
    pub water_time_sec: f32,
}

impl Default for RealtimeOpticsState {
    fn default() -> Self {
        Self {
            sun_shadows: true,
            live_lights: true,
            skybox_3d_preview: true,
            water_time_sec: 0.0,
        }
    }
}

impl RealtimeOpticsState {
    /// Converts UI optics state directly into `omni_view::RealtimeOpticsConfig`.
    pub const fn to_view_config(self) -> RealtimeOpticsConfig {
        RealtimeOpticsConfig {
            enable_sun_shadows: self.sun_shadows,
            enable_live_lights: self.live_lights,
            enable_3d_skybox_preview: self.skybox_3d_preview,
            water_time_sec: self.water_time_sec,
        }
    }
}

/// Actions emitted by shortcuts, the `Welt` dock card, Playtest HUD, and `Ctrl+K` Quick Search.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction72 {
    EnterPlaytest(PlaytestMode),
    ExitPlaytest,
    SelectVehicle(String),
    CycleVehicle(isize),
    CycleCommanderBuilding(isize),
    RotateCommanderBuilding(f64),
    ToggleCommanderFaction,
    PlaytestInteractFront,
    PlaytestInteractRay { origin: [f64; 3], dir: [f64; 3] },
    PlaytestStepDemo { input: PlaytestInput, dt: f64 },
    ToggleSunShadows,
    ToggleLiveLights,
    ToggleSkybox3dPreview,
}

/// Lightweight per-frame snapshot synced from `PlaytestSession` for zero-lock HUD rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaytestUiSummary {
    pub active: bool,
    pub mode: PlaytestMode,
    pub vehicle_id: String,
    pub vehicle_label: String,
    pub speed_hu_s: f64,
    pub speed_mph: f64,
    pub slope_deg: f64,
    pub hull_pitch_deg: f64,
    pub hull_roll_deg: f64,
    pub belly_clearance_hu: f64,
    pub water_depth_hu: f64,
    pub traction: TractionState,
    pub blocked_by: Option<String>,
    pub grounded: bool,
    pub crouching: bool,
    pub submerged: bool,
    pub interact_hint: Option<String>,
    pub commander_faction_be: bool,
    pub commander_building_label: String,
    pub commander_build_yaw: f64,
    pub commander_cursor: Option<CommanderCursorEval>,
    pub open_door_count: usize,
    pub recent_io_log: Vec<String>,
}

impl Default for PlaytestUiSummary {
    fn default() -> Self {
        Self {
            active: false,
            mode: PlaytestMode::Infantry,
            vehicle_id: DEFAULT_VEHICLE_ID.to_owned(),
            vehicle_label: "BE Heavy Tank".to_owned(),
            speed_hu_s: 0.0,
            speed_mph: 0.0,
            slope_deg: 0.0,
            hull_pitch_deg: 0.0,
            hull_roll_deg: 0.0,
            belly_clearance_hu: 0.0,
            water_depth_hu: 0.0,
            traction: TractionState::Ok,
            blocked_by: None,
            grounded: true,
            crouching: false,
            submerged: false,
            interact_hint: None,
            commander_faction_be: true,
            commander_building_label: "Vehicle Factory".to_owned(),
            commander_build_yaw: 0.0,
            commander_cursor: None,
            open_door_count: 0,
            recent_io_log: Vec::new(),
        }
    }
}

/// Non-persistent Paket 7.2 UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone, PartialEq)]
pub struct Studio72State {
    pub optics: RealtimeOpticsState,
    pub summary: PlaytestUiSummary,
    pub selected_vehicle_id: String,
}

impl Default for Studio72State {
    fn default() -> Self {
        Self {
            optics: RealtimeOpticsState::default(),
            summary: PlaytestUiSummary::default(),
            selected_vehicle_id: DEFAULT_VEHICLE_ID.to_owned(),
        }
    }
}

impl Studio72State {
    /// Clears transient Playtest HUD state and water clock on New/Open map.
    pub fn reset_session(&mut self) {
        self.optics.water_time_sec = 0.0;
        self.summary = PlaytestUiSummary::default();
    }
}

/// Appends Playtest mode launches and Realtime-3D optics toggles to `Ctrl+K` Quick Search.
pub fn push_72_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "Playtest: Infanterie (F5)"
            } else {
                "Playtest: Infantry (F5)"
            },
            if de {
                "Ego-Test & E-I/O"
            } else {
                "Walk & E I/O"
            },
            "playtest infanterie infantry walk gehen f5 test door tuer",
            SEARCH_PLAYTEST_INFANTRY_ID,
        ),
        (
            if de {
                "Playtest: Fahrzeug (Shift+F5)"
            } else {
                "Playtest: Vehicle (Shift+F5)"
            },
            if de {
                "14 Empires-Fahrzeuge"
            } else {
                "14 Empires vehicles"
            },
            "playtest fahrzeug vehicle tank panzer jeep f5 shift fahren",
            SEARCH_PLAYTEST_VEHICLE_ID,
        ),
        (
            "Playtest: Commander (F6)",
            if de {
                "RTS-Bauraster"
            } else {
                "RTS Build Grid"
            },
            "playtest commander rts f6 bauraster build grid gebaeude",
            SEARCH_PLAYTEST_COMMANDER_ID,
        ),
        (
            if de {
                "Sonnenschatten umschalten"
            } else {
                "Toggle Sun Shadows"
            },
            if de {
                "Echtzeit-Optik"
            } else {
                "Realtime Optics"
            },
            "sonnenschatten sun shadows pcf shadow schatten optik",
            SEARCH_TOGGLE_SUN_SHADOWS_ID,
        ),
        (
            if de {
                "Live-Lichter umschalten"
            } else {
                "Toggle Live Lights"
            },
            if de {
                "Echtzeit-Optik"
            } else {
                "Realtime Optics"
            },
            "live lichter lights light_spot beleuchtung optik",
            SEARCH_TOGGLE_LIVE_LIGHTS_ID,
        ),
        (
            if de {
                "3D-Skybox-Vorschau umschalten"
            } else {
                "Toggle 3D Skybox Preview"
            },
            if de {
                "Echtzeit-Optik"
            } else {
                "Realtime Optics"
            },
            "3d skybox vorschau preview sky_camera optik",
            SEARCH_TOGGLE_SKYBOX_3D_ID,
        ),
    ];
    for (lbl, det, kw, sentinel_id) in entries {
        if q.is_empty() || lbl.to_lowercase().contains(q) || kw.contains(q) {
            hits.push(SearchHit {
                category: if de { "Aktion" } else { "Action" },
                label: lbl.to_owned(),
                detail: det.to_owned(),
                target_id: Some(sentinel_id.to_owned()),
                preset: None,
                command: None,
                tool: None,
            });
        }
    }
}

/// Resolves `__omni_72:*` Quick Search sentinel IDs into [`UiAction::Action72`].
pub fn action72_from_search_id(id: &str) -> Option<UiAction> {
    let sub = match id {
        SEARCH_PLAYTEST_INFANTRY_ID => UiAction72::EnterPlaytest(PlaytestMode::Infantry),
        SEARCH_PLAYTEST_VEHICLE_ID => UiAction72::EnterPlaytest(PlaytestMode::Vehicle),
        SEARCH_PLAYTEST_COMMANDER_ID => UiAction72::EnterPlaytest(PlaytestMode::Commander),
        SEARCH_TOGGLE_SUN_SHADOWS_ID => UiAction72::ToggleSunShadows,
        SEARCH_TOGGLE_LIVE_LIGHTS_ID => UiAction72::ToggleLiveLights,
        SEARCH_TOGGLE_SKYBOX_3D_ID => UiAction72::ToggleSkybox3dPreview,
        _ => return None,
    };
    Some(UiAction::Action72(sub))
}
