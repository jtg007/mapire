//! Paket 6.3b UI state, actions, worker status, and `Ctrl+K` Quick Search integration for the
//! non-modal "3D-Skybox, Atmosphäre & VIS" studio sheet.

use std::path::PathBuf;

use omni_session::{
    AtmosphereFinishConfig, DetailBudgetReport, PanoramaVtfFormat, Session, SkyboxRingConfig,
    VisHelperConfig, WeatherKind,
};

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state.rs` so `quick_search.rs`
/// and `overlays.rs` stay completely untouched.
pub const SEARCH_TOGGLE_WORLD_63B_SHEET_ID: &str = "__omni_63b:toggle_world_sheet";
pub const SEARCH_BUILD_SKYBOX_RING_ID: &str = "__omni_63b:build_skybox_ring";
pub const SEARCH_PLACE_VIS_HELPERS_ID: &str = "__omni_63b:place_vis_helpers";

/// Active tab inside the non-modal "3D-Skybox, Atmosphäre & VIS" floating sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum World63bTab {
    #[default]
    SkyboxPanorama,
    AtmosphereDetail,
    VisAndFx,
}

/// Lifecycle state for off-thread 6.3b panorama import, asset staging, and cubemap baking.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum World63bWorkerStatus {
    #[default]
    Idle,
    Running {
        label_de: String,
        label_en: String,
    },
    Done {
        summary_de: String,
        summary_en: String,
    },
    Error(String),
}

/// Actions emitted by the World dock card, the 6.3b floating sheet, and `Ctrl+K` Quick Search.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction63b {
    ToggleWorld63bSheet,
    OpenCustomSkyboxEditor,
    PickPanoramaFile,
    ImportPanoramaPath(PathBuf),
    Build3dSkyboxRing,
    ApplyAtmosphereFinish,
    StageDetailAndRadAssets,
    PlanOrBakeCubemaps { run_bake: bool },
    PlaceVisHelpers,
    PlaceRopeChain,
    PlaceTracktrain,
    PlaceRoofAwareWeather,
}

/// Non-persistent UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone, PartialEq)]
pub struct World63bState {
    pub open: bool,
    pub tab: World63bTab,
    pub skyname: String,
    pub pano_format: PanoramaVtfFormat,
    pub face_size: u32,
    pub exposure_ev: f32,
    pub rotation_deg: f32,
    pub auto_sync_atmo: bool,
    pub last_panorama_path: Option<PathBuf>,
    pub ring_cfg: SkyboxRingConfig,
    pub atmo_cfg: AtmosphereFinishConfig,
    pub detail_budget: Option<(u64, DetailBudgetReport)>,
    pub bake_hdr: bool,
    pub bake_ldr: bool,
    pub cubemap_plan_summary: String,
    pub vis_cfg: VisHelperConfig,
    pub weather_kind: WeatherKind,
    pub weather_density: u8,
    pub rope_slack: f64,
    pub rope_span_hu: f64,
    pub train_speed: f64,
    pub train_loop: bool,
    pub status: World63bWorkerStatus,
}

impl Default for World63bState {
    fn default() -> Self {
        Self {
            open: false,
            tab: World63bTab::SkyboxPanorama,
            skyname: "omni_custom_sky".to_owned(),
            pano_format: PanoramaVtfFormat::HdrRgba16f,
            face_size: 512,
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            auto_sync_atmo: true,
            last_panorama_path: None,
            ring_cfg: SkyboxRingConfig::default(),
            atmo_cfg: AtmosphereFinishConfig::default(),
            detail_budget: None,
            bake_hdr: true,
            bake_ldr: true,
            cubemap_plan_summary: String::new(),
            vis_cfg: VisHelperConfig::default(),
            weather_kind: WeatherKind::Rain,
            weather_density: 65,
            rope_slack: 128.0,
            rope_span_hu: 768.0,
            train_speed: 220.0,
            train_loop: true,
            status: World63bWorkerStatus::Idle,
        }
    }
}

impl World63bState {
    /// Resets transient sheet state, cached detail budget telemetry, and worker status on New/Open.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.tab = World63bTab::SkyboxPanorama;
        self.last_panorama_path = None;
        self.detail_budget = None;
        self.cubemap_plan_summary.clear();
        self.status = World63bWorkerStatus::Idle;
    }

    /// Returns the revision-cached [`DetailBudgetReport`], recomputing only when `session` changed.
    pub fn cached_detail_budget(&mut self, session: &Session) -> DetailBudgetReport {
        let rev = session.revision();
        if let Some((cached_rev, report)) = self.detail_budget
            && cached_rev == rev
        {
            return report;
        }
        let report = session.detail_sprite_budget_report();
        self.detail_budget = Some((rev, report));
        report
    }
}

/// Appends the 3 Paket 6.3b `Ctrl+K` Quick Search hits in DE and EN.
pub fn push_63b_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "3D-Skybox, Atmosphäre & VIS"
            } else {
                "3D Skybox, Atmosphere & VIS"
            },
            if de {
                "Panorama, Ring, detail.vbsp & Wetter"
            } else {
                "Panorama, ring, detail.vbsp & weather"
            },
            "3d skybox panorama hdr atmo atmosphere vis detail.vbsp detail vbsp rad cubemap wetter weather rope tracktrain",
            SEARCH_TOGGLE_WORLD_63B_SHEET_ID,
        ),
        (
            if de {
                "3D-Skybox-Ring erzeugen"
            } else {
                "Build 3D Skybox Ring"
            },
            if de {
                "1:16-Ring, Horizont-Fade & Wald"
            } else {
                "1:16 ring, horizon fade & forest"
            },
            "3d skybox ring ridge abyss cloud skyboxfade forest wald",
            SEARCH_BUILD_SKYBOX_RING_ID,
        ),
        (
            if de {
                "VIS-Helper erzeugen"
            } else {
                "Place VIS Helpers"
            },
            if de {
                "Mountain-Cores, Hint-Ebene & Viscluster"
            } else {
                "Mountain cores, hint plane & viscluster"
            },
            "vis helper mountain core nodraw toolshint hint viscluster vvis",
            SEARCH_PLACE_VIS_HELPERS_ID,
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

/// Resolves a `__omni_63b:*` Quick Search sentinel ID into a [`UiAction`].
pub fn action63b_from_search_id(id: &str) -> Option<UiAction> {
    match id {
        SEARCH_TOGGLE_WORLD_63B_SHEET_ID => {
            Some(UiAction::Action63b(UiAction63b::ToggleWorld63bSheet))
        }
        SEARCH_BUILD_SKYBOX_RING_ID => Some(UiAction::Action63b(UiAction63b::Build3dSkyboxRing)),
        SEARCH_PLACE_VIS_HELPERS_ID => Some(UiAction::Action63b(UiAction63b::PlaceVisHelpers)),
        _ => None,
    }
}
