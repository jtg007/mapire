//! Paket 7.3 UI state, actions, worker status, and `Ctrl+K` Quick Search integration for the
//! non-modal "BSP-Rescue, Rebase & Server" studio sheet.

use std::collections::BTreeMap;
use std::path::PathBuf;

use omni_session::{
    BotSmokeReport, BspDecompileOptions, BspDecompileStats, BspRescueOptions, BspRescueReport,
    DedicatedServerInstall, IsolatedDeployResult, NavVerificationReport, PhyModelHulls,
    RebaseTargetMode,
};

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state.rs` so `quick_search.rs`
/// and `overlays.rs` stay untouched.
pub const SEARCH_TOGGLE_RESCUE_73_SHEET_ID: &str = "__omni_73:toggle_rescue_sheet";
pub const SEARCH_OPEN_REBASE_73_TAB_ID: &str = "__omni_73:open_rebase_tab";
pub const SEARCH_OPEN_NAV_SERVER_73_TAB_ID: &str = "__omni_73:open_nav_server_tab";

pub const DEFAULT_REBASE_LIMIT_HU: f64 = 16352.0;
pub const DEFAULT_REBASE_GRID_HU: f64 = 16.0;
pub const DEFAULT_SMOKE_BOTS: u32 = 4;
pub const DEFAULT_SMOKE_TIMEOUT_S: u64 = 30;

/// Active tab inside the non-modal "BSP-Rescue, Rebase & Server" floating sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rescue73Tab {
    #[default]
    BspRescue,
    SmartRebase,
    NavServer,
}

/// Target mode chip selector for Hammer++ Smart Rebase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RebaseModeChoice {
    #[default]
    CenterToOrigin,
    NormalizeToLimit,
    ManualDelta,
}

/// Lifecycle state for off-thread Paket 7.3 workers (decompile, rescue scan, nav, server/smoke).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Rescue73WorkerStatus {
    #[default]
    Idle,
    Running {
        label_de: String,
        label_en: String,
    },
    Done {
        msg_de: String,
        msg_en: String,
    },
    Error(String),
}

/// Actions emitted by the Welt dock card, the 7.3 floating sheet, and `Ctrl+K` Quick Search.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction73 {
    ToggleRescue73Sheet,
    OpenRescue73Tab(Rescue73Tab),
    BrowseBspFile,
    DecompileAndOpenBsp,
    AnalyzeBspRescue,
    ApplyBspRescue,
    ApplySmartRebase,
    BrowseNavFile,
    VerifyNavMesh,
    BrowseDeployDir,
    BrowseSmokeBsp,
    DeployIsolatedServer,
    RunBotSmoke,
}

/// Non-persistent UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone)]
pub struct Rescue73State {
    pub open: bool,
    pub tab: Rescue73Tab,
    pub status: Rescue73WorkerStatus,
    pub doc_generation: u64,
    pub bsp_path: Option<PathBuf>,
    pub decompile_opts: BspDecompileOptions,
    pub last_decompile_vmf: Option<PathBuf>,
    pub last_decompile_stats: Option<BspDecompileStats>,
    pub rescue_options: BspRescueOptions,
    pub rescue_report: Option<BspRescueReport>,
    pub rescue_phy_hulls: BTreeMap<String, PhyModelHulls>,
    pub rebase_mode: RebaseModeChoice,
    pub rebase_snap_16: bool,
    pub rebase_keep_z: bool,
    pub rebase_limit_hu: f64,
    pub rebase_manual_delta: [f64; 3],
    pub nav_path: Option<PathBuf>,
    pub nav_report: Option<NavVerificationReport>,
    pub nav_ladder_count: usize,
    pub server_checked: bool,
    pub server_install: Option<DedicatedServerInstall>,
    pub smoke_bsp_path: Option<PathBuf>,
    pub deploy_dir: Option<PathBuf>,
    pub smoke_bot_quota: u32,
    pub smoke_timeout_s: u64,
    pub last_deploy: Option<IsolatedDeployResult>,
    pub last_smoke_report: Option<BotSmokeReport>,
}

impl Default for Rescue73State {
    fn default() -> Self {
        Self {
            open: false,
            tab: Rescue73Tab::BspRescue,
            status: Rescue73WorkerStatus::Idle,
            doc_generation: 0,
            bsp_path: None,
            decompile_opts: BspDecompileOptions::default(),
            last_decompile_vmf: None,
            last_decompile_stats: None,
            rescue_options: BspRescueOptions::default(),
            rescue_report: None,
            rescue_phy_hulls: BTreeMap::new(),
            rebase_mode: RebaseModeChoice::CenterToOrigin,
            rebase_snap_16: true,
            rebase_keep_z: true,
            rebase_limit_hu: DEFAULT_REBASE_LIMIT_HU,
            rebase_manual_delta: [0.0; 3],
            nav_path: None,
            nav_report: None,
            nav_ladder_count: 0,
            server_checked: false,
            server_install: None,
            smoke_bsp_path: None,
            deploy_dir: None,
            smoke_bot_quota: DEFAULT_SMOKE_BOTS,
            smoke_timeout_s: DEFAULT_SMOKE_TIMEOUT_S,
            last_deploy: None,
            last_smoke_report: None,
        }
    }
}

impl Rescue73State {
    /// Resets transient sheet state, findings, and worker status on New/Open.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.tab = Rescue73Tab::BspRescue;
        self.status = Rescue73WorkerStatus::Idle;
        self.doc_generation = self.doc_generation.wrapping_add(1);
        self.bsp_path = None;
        self.smoke_bsp_path = None;
        self.last_decompile_vmf = None;
        self.last_decompile_stats = None;
        self.rescue_report = None;
        self.rescue_phy_hulls.clear();
        self.rebase_manual_delta = [0.0; 3];
        self.nav_report = None;
        self.nav_ladder_count = 0;
        self.last_deploy = None;
        self.last_smoke_report = None;
    }

    /// Converts current Smart Rebase UI controls into the domain [`RebaseTargetMode`].
    pub const fn rebase_target_mode(&self) -> RebaseTargetMode {
        let snap_grid_hu = if self.rebase_snap_16 {
            DEFAULT_REBASE_GRID_HU
        } else {
            0.0
        };
        match self.rebase_mode {
            RebaseModeChoice::CenterToOrigin => RebaseTargetMode::CenterToOrigin {
                snap_grid_hu,
                keep_z: self.rebase_keep_z,
            },
            RebaseModeChoice::NormalizeToLimit => RebaseTargetMode::NormalizeToLimit {
                max_abs_hu: self.rebase_limit_hu,
                snap_grid_hu,
            },
            RebaseModeChoice::ManualDelta => RebaseTargetMode::Delta(self.rebase_manual_delta),
        }
    }

    /// Returns whether a background Paket 7.3 worker is currently running.
    pub const fn is_busy(&self) -> bool {
        matches!(self.status, Rescue73WorkerStatus::Running { .. })
    }
}

/// Appends the 3 Paket 7.3 `Ctrl+K` Quick Search hits in DE and EN.
pub fn push_73_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "BSP -> VMF & 1-Klick Rescue"
            } else {
                "BSP -> VMF & 1-Click Rescue"
            },
            if de {
                "Dekompilieren, Power-4, Props & Fog fixen"
            } else {
                "Decompile, fix Power-4, props & fog"
            },
            "bsp vmf decompile dekompilieren rescue power4 farz sky_camera",
            SEARCH_TOGGLE_RESCUE_73_SHEET_ID,
        ),
        (
            "Hammer++ Smart Rebase",
            if de {
                "Welt, Disp, Cordon & Kameras verschieben"
            } else {
                "Shift world, disp, cordon & cameras"
            },
            "smart rebase shift origin center limit 16352 hammer++ cordon",
            SEARCH_OPEN_REBASE_73_TAB_ID,
        ),
        (
            if de {
                ".nav-Prüfer & Server/Bot-Smoke"
            } else {
                ".nav Verifier & Server/Bot Smoke"
            },
            if de {
                "Mesh-Check, isoliertes Deploy & srcds"
            } else {
                "Mesh check, isolated deploy & srcds"
            },
            "nav navmesh pruefer prüfer server srcds deploy bot smoke dedicated",
            SEARCH_OPEN_NAV_SERVER_73_TAB_ID,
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

/// Resolves a `__omni_73:*` Quick Search sentinel ID into a [`UiAction`].
pub fn action73_from_search_id(id: &str) -> Option<UiAction> {
    match id {
        SEARCH_TOGGLE_RESCUE_73_SHEET_ID => {
            Some(UiAction::Action73(UiAction73::ToggleRescue73Sheet))
        }
        SEARCH_OPEN_REBASE_73_TAB_ID => Some(UiAction::Action73(UiAction73::OpenRescue73Tab(
            Rescue73Tab::SmartRebase,
        ))),
        SEARCH_OPEN_NAV_SERVER_73_TAB_ID => Some(UiAction::Action73(UiAction73::OpenRescue73Tab(
            Rescue73Tab::NavServer,
        ))),
        _ => None,
    }
}
