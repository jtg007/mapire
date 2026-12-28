//! Paket 6.3a UI state, actions, live `384x384` minimap preview cache, interactive editor tool
//! state, and `Ctrl+K` Quick Search integration for the Minimap (1024px), Empires Config & Briefing,
//! and Release/FastDL sheet.

use std::path::PathBuf;

use omni_session::{
    MapConfigPresetId, MapReleaseConfig, MinimapAnnotation, MinimapAnnotationColor,
    MinimapOverview, MinimapZoneOverlayKind, ReleaseStage,
};

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state.rs` so `quick_search.rs`
/// and `overlays.rs` stay completely untouched.
pub const SEARCH_TOGGLE_RELEASE_SHEET_ID: &str = "__omni_63a:toggle_release_sheet";
pub const SEARCH_SYNC_OVERVIEW_CAM_ID: &str = "__omni_63a:sync_overview_camera";
pub const SEARCH_EXPORT_RELEASE_BUNDLE_ID: &str = "__omni_63a:export_release_bundle";

/// Canonical resolution of the in-sheet live minimap preview raster.
pub const MINIMAP_PREVIEW_SIZE_PX: u32 = 384;
/// Maximum retained annotation undo/redo snapshots.
pub const MAX_ANNOTATION_UNDO: usize = 32;

/// Active interactive drawing/navigation tool on the `Minimap (1024px)` editor canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MinimapEditTool {
    #[default]
    View,
    MainRoad,
    FlankRoute,
    TunnelPath,
    Label,
    Zone,
    Erase,
}

/// Active tab inside the non-modal Minimap, Config & Release floating sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReleaseSheetTab {
    #[default]
    Minimap,
    ConfigBriefing,
    ReleaseBump,
}

/// Actions emitted by the World dock card, the Release sheet, and `Ctrl+K` Quick Search.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction63a {
    ToggleReleaseSheet,
    RefreshMinimapPreview,
    SyncOverviewFrom3dCamera,
    ApplyConfigPreset(MapConfigPresetId),
    SaveReleaseConfig,
    AtomicReleaseBump(Option<ReleaseStage>),
    ExportReleaseBundle,
    TeleportFromMinimap([f64; 2]),
    CommitMinimapEdits,
    UndoLastAnnotation,
    RedoLastAnnotation,
    ClearAnnotations,
    ResetMinimapStyle,
}

/// Lifecycle state for the non-blocking background Dedicated Server / FastDL bundle worker.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ReleaseBundleStatus {
    #[default]
    Idle,
    Running {
        map_name: String,
    },
    Done {
        summary_de: String,
        summary_en: String,
        output_dir: String,
    },
    Error(String),
}

/// Non-persistent UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone, PartialEq)]
pub struct Release63aState {
    pub open: bool,
    pub tab: ReleaseSheetTab,
    pub draft: MapReleaseConfig,
    pub draft_synced_rev: Option<u64>,
    pub write_fastdl_bz2: bool,
    pub custom_output_dir: Option<PathBuf>,
    pub edit_tool: MinimapEditTool,
    pub stroke_width_hu: f64,
    pub zone_kind: MinimapZoneOverlayKind,
    pub label_text: String,
    pub label_color: MinimapAnnotationColor,
    pub label_scale: f32,
    pub active_stroke_xy: Vec<[f64; 2]>,
    pub active_zone_start_xy: Option<[f64; 2]>,
    pub hover_readout: Option<(String, [f64; 2])>,
    pub annotation_undo: Vec<Vec<MinimapAnnotation>>,
    pub annotation_redo: Vec<Vec<MinimapAnnotation>>,
    pub preview_overview: Option<MinimapOverview>,
    /// Cache key: `(session_rev, briefing_hash)`.
    pub preview_key: Option<(u64, u64)>,
    /// `(size_px, rgb8)` live `384x384` RGB8 preview raster.
    pub preview_rgb: Option<(u32, Vec<u8>)>,
    pub preview_tunnel_cells: usize,
    pub preview_excluded_skybox: usize,
    pub preview_bounds_label: String,
    pub preview_sector_px: u32,
    pub preview_dirty_tex: bool,
    pub compiled_bsp_found: bool,
    pub(crate) bsp_check_key: Option<(Option<PathBuf>, String)>,
    pub bundle_status: ReleaseBundleStatus,
}

impl Default for Release63aState {
    fn default() -> Self {
        Self {
            open: false,
            tab: ReleaseSheetTab::Minimap,
            draft: MapReleaseConfig::default(),
            draft_synced_rev: None,
            write_fastdl_bz2: true,
            custom_output_dir: None,
            edit_tool: MinimapEditTool::View,
            stroke_width_hu: 192.0,
            zone_kind: MinimapZoneOverlayKind::Tunnel,
            label_text: "MID".to_owned(),
            label_color: MinimapAnnotationColor::Neutral,
            label_scale: 1.0,
            active_stroke_xy: Vec::new(),
            active_zone_start_xy: None,
            hover_readout: None,
            annotation_undo: Vec::new(),
            annotation_redo: Vec::new(),
            preview_overview: None,
            preview_key: None,
            preview_rgb: None,
            preview_tunnel_cells: 0,
            preview_excluded_skybox: 0,
            preview_bounds_label: String::new(),
            preview_sector_px: 256,
            preview_dirty_tex: false,
            compiled_bsp_found: false,
            bsp_check_key: None,
            bundle_status: ReleaseBundleStatus::Idle,
        }
    }
}

impl Release63aState {
    /// Resets transient sheet, editor tools, preview cache, and bundle status on New/Open map.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.tab = ReleaseSheetTab::Minimap;
        self.draft = MapReleaseConfig::default();
        self.draft_synced_rev = None;
        self.write_fastdl_bz2 = true;
        self.custom_output_dir = None;
        self.edit_tool = MinimapEditTool::View;
        self.stroke_width_hu = 192.0;
        self.zone_kind = MinimapZoneOverlayKind::Tunnel;
        self.label_text = "MID".to_owned();
        self.label_color = MinimapAnnotationColor::Neutral;
        self.label_scale = 1.0;
        self.active_stroke_xy.clear();
        self.active_zone_start_xy = None;
        self.hover_readout = None;
        self.annotation_undo.clear();
        self.annotation_redo.clear();
        self.invalidate_preview();
        self.compiled_bsp_found = false;
        self.bsp_check_key = None;
        self.bundle_status = ReleaseBundleStatus::Idle;
    }

    /// Snapshots current annotations onto the bounded undo stack before a mutation.
    pub fn push_annotation_undo(&mut self) {
        if self.annotation_undo.len() >= MAX_ANNOTATION_UNDO {
            self.annotation_undo.remove(0);
        }
        self.annotation_undo
            .push(self.draft.briefing.editor.annotations.clone());
        self.annotation_redo.clear();
    }

    /// Invalidates the cached `384x384` minimap preview so it regenerates on next sync.
    pub fn invalidate_preview(&mut self) {
        self.preview_overview = None;
        self.preview_key = None;
        self.preview_rgb = None;
        self.preview_tunnel_cells = 0;
        self.preview_excluded_skybox = 0;
        self.preview_bounds_label.clear();
        self.preview_sector_px = 256;
        self.preview_dirty_tex = true;
    }
}

/// Appends the 3 Paket 6.3a `Ctrl+K` Quick Search hits in DE and EN.
pub fn push_63a_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "Minimap & Veröffentlichen"
            } else {
                "Minimap & Publish"
            },
            if de {
                "VTF, .cfg, Briefing & .bsp.bz2"
            } else {
                "VTF, .cfg, briefing & .bsp.bz2"
            },
            "minimap release config briefing fastdl bz2 vtf vmt 1024 sektor sector tunnel",
            SEARCH_TOGGLE_RELEASE_SHEET_ID,
        ),
        (
            if de {
                "3D-Kamera -> emp_info_map_overview"
            } else {
                "3D Camera -> emp_info_map_overview"
            },
            if de {
                "Kamerapose uebernehmen (1x Undo)"
            } else {
                "Sync camera pose (1x Undo)"
            },
            "kamera camera overview emp_info_map_overview minimap sync pose angles",
            SEARCH_SYNC_OVERVIEW_CAM_ID,
        ),
        (
            if de {
                "Server-Release-Paket (.vtf/.cfg/.bsp.bz2)"
            } else {
                "Build Server Release Bundle (.vtf/.cfg/.bsp.bz2)"
            },
            if de {
                "Atomarer Export & FastDL"
            } else {
                "Atomic export & FastDL"
            },
            "release bundle paket export server fastdl bz2 bsp vtf cfg res",
            SEARCH_EXPORT_RELEASE_BUNDLE_ID,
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

/// Resolves a `__omni_63a:*` Quick Search sentinel ID into a [`UiAction`].
pub fn action63a_from_search_id(id: &str) -> Option<UiAction> {
    match id {
        SEARCH_TOGGLE_RELEASE_SHEET_ID => {
            Some(UiAction::Action63a(UiAction63a::ToggleReleaseSheet))
        }
        SEARCH_SYNC_OVERVIEW_CAM_ID => {
            Some(UiAction::Action63a(UiAction63a::SyncOverviewFrom3dCamera))
        }
        SEARCH_EXPORT_RELEASE_BUNDLE_ID => {
            Some(UiAction::Action63a(UiAction63a::ExportReleaseBundle))
        }
        _ => None,
    }
}
