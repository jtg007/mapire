//! Paket 6.2 UI state, actions, revision-cached reports, and `Ctrl+K` Quick Search integration
//! for the `Z` Zone tool, Symmetry/Fix-Sym, Economy, Tactics, Seed Sweep, and 2D Minimap Dock.

use omni_session::{
    ArtilleryAnalysis, ArtilleryWeaponId, EconomyReport, MapZoneCategory, MapZoneKind, MapZoneTeam,
    MinimapOverview, RushTimingAnalysis, SeedSweepReport, SightlineAnalysis, SymmetryMode,
    SymmetryReport, SymmetrySourceSide, WalkabilityAnalysis,
};

use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state.rs`.
pub const SEARCH_TOOL_ZONES_ID: &str = "__omni_62:tool_zones";
pub const SEARCH_TOGGLE_TACTICS_SHEET_ID: &str = "__omni_62:toggle_tactics_sheet";
pub const SEARCH_APPLY_SYMMETRY_ID: &str = "__omni_62:apply_symmetry";
pub const SEARCH_TOGGLE_MINIMAP_ID: &str = "__omni_62:toggle_minimap";

/// Active tab inside the non-modal Symmetry, Economy & Tactics floating sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Studio62Tab {
    #[default]
    Symmetry,
    Economy,
    Tactics,
}

/// Interactive drawing geometry mode for the `Z` Zones tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZoneDrawShape {
    #[default]
    Box,
    Polygon,
}

/// Authoritative configuration and live draft state for the 13-zone `Z` tool.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneToolState {
    pub selected_kind: MapZoneKind,
    pub category_filter: Option<MapZoneCategory>,
    pub shape: ZoneDrawShape,
    pub team: MapZoneTeam,
    pub height_hu: f64,
    pub damage: u32,
    pub nav_tags: String,
    pub drag_start_xy: Option<[f64; 2]>,
    pub drag_curr_xy: Option<[f64; 2]>,
    pub ortho_drag_start: Option<[f64; 3]>,
    pub ortho_drag_curr: Option<[f64; 3]>,
    pub ortho_drag_view: Option<u8>,
    pub ortho_depth_center: f64,
    pub polygon_pts_xy: Vec<[f64; 2]>,
    pub hover_xy: Option<[f64; 2]>,
    pub base_z: f64,
}

impl Default for ZoneToolState {
    fn default() -> Self {
        Self {
            selected_kind: MapZoneKind::PlayerClip,
            category_filter: None,
            shape: ZoneDrawShape::Box,
            team: MapZoneTeam::All,
            height_hu: 192.0,
            damage: 50,
            nav_tags: "tank".to_owned(),
            drag_start_xy: None,
            drag_curr_xy: None,
            ortho_drag_start: None,
            ortho_drag_curr: None,
            ortho_drag_view: None,
            ortho_depth_center: 0.0,
            polygon_pts_xy: Vec::new(),
            hover_xy: None,
            base_z: 0.0,
        }
    }
}

impl ZoneToolState {
    /// Clears transient drag/polygon drawing points without altering chosen zone settings.
    pub fn clear_draft(&mut self) {
        self.drag_start_xy = None;
        self.drag_curr_xy = None;
        self.ortho_drag_start = None;
        self.ortho_drag_curr = None;
        self.ortho_drag_view = None;
        self.ortho_depth_center = 0.0;
        self.polygon_pts_xy.clear();
        self.hover_xy = None;
        self.base_z = 0.0;
    }

    pub fn has_draft(&self) -> bool {
        self.drag_start_xy.is_some()
            || self.ortho_drag_start.is_some()
            || !self.polygon_pts_xy.is_empty()
    }
}

/// Cached `40x40` top-down minimap snapshot rebuilt only on `Session::revision()` or framing change.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimapRasterCache {
    pub rev: u64,
    pub cfg_hash: u64,
    pub overview: MinimapOverview,
    pub lo_xy: [f64; 2],
    pub hi_xy: [f64; 2],
    pub grid_dim: usize,
    /// Normalized elevation (`0.0..=1.0`), `None` for void cells.
    pub elev_norm: Vec<Option<f32>>,
    pub water_mask: Vec<bool>,
    pub footprints: Vec<([f64; 2], [f64; 2])>,
    pub zones: Vec<([f64; 2], [f64; 2], [f32; 4])>,
    pub be_points: Vec<[f64; 2]>,
    pub nf_points: Vec<[f64; 2]>,
    pub res_points: Vec<[f64; 2]>,
}

/// Actions emitted by the Zones dock, Tactics/Symmetry sheet, 2D Minimap, and `Ctrl+K`.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction62 {
    ToggleTacticsSheet,
    ToggleMinimapDock,
    OverlayChanged,
    PlaceZoneActive,
    FinishZonePolygon,
    CancelZonePolygon,
    ApplySymmetry,
    SwapSelectionBeNf,
    RunSeedSweep,
    ApplySweepSeed(u64),
    TeleportCameraXy([f64; 2]),
}

/// Non-persistent UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone, PartialEq)]
pub struct Studio62State {
    pub open: bool,
    pub tab: Studio62Tab,
    pub minimap_open: bool,
    pub zone: ZoneToolState,
    pub sym_mode: SymmetryMode,
    pub sym_source: SymmetrySourceSide,
    pub sym_swap_faction: bool,
    pub sym_repair_existing: bool,
    pub show_sym_axis: bool,
    pub show_artillery_rings: bool,
    pub artillery_weapon: ArtilleryWeaponId,
    pub show_sightlines: bool,
    pub camera_pos_xy: [f64; 2],
    pub cached_rev: Option<u64>,
    pub cached_sym: Option<SymmetryReport>,
    pub cached_sym_mode: Option<SymmetryMode>,
    pub cached_econ: Option<EconomyReport>,
    pub cached_arty: Option<(ArtilleryWeaponId, ArtilleryAnalysis)>,
    pub cached_rush: Option<RushTimingAnalysis>,
    pub cached_sight: Option<SightlineAnalysis>,
    pub cached_walk: Option<WalkabilityAnalysis>,
    pub cached_sweep: Option<SeedSweepReport>,
    pub cached_minimap: Option<MinimapRasterCache>,
}

impl Default for Studio62State {
    fn default() -> Self {
        Self {
            open: false,
            tab: Studio62Tab::Symmetry,
            minimap_open: false,
            zone: ZoneToolState::default(),
            sym_mode: SymmetryMode::Point180,
            sym_source: SymmetrySourceSide::Auto,
            sym_swap_faction: true,
            sym_repair_existing: true,
            show_sym_axis: false,
            show_artillery_rings: false,
            artillery_weapon: ArtilleryWeaponId::Ranged,
            show_sightlines: false,
            camera_pos_xy: [0.0, 0.0],
            cached_rev: None,
            cached_sym: None,
            cached_sym_mode: None,
            cached_econ: None,
            cached_arty: None,
            cached_rush: None,
            cached_sight: None,
            cached_walk: None,
            cached_sweep: None,
            cached_minimap: None,
        }
    }
}

impl Studio62State {
    /// Clears transient overlays, drafts, and revision caches on New/Open map.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.tab = Studio62Tab::Symmetry;
        self.minimap_open = false;
        self.zone.clear_draft();
        self.show_sym_axis = false;
        self.show_artillery_rings = false;
        self.show_sightlines = false;
        self.invalidate_caches();
        self.cached_sweep = None;
    }

    /// Invalidates all map-revision caches without discarding user toggle choices.
    pub fn invalidate_caches(&mut self) {
        self.cached_rev = None;
        self.cached_sym = None;
        self.cached_sym_mode = None;
        self.cached_econ = None;
        self.cached_arty = None;
        self.cached_rush = None;
        self.cached_sight = None;
        self.cached_walk = None;
        self.cached_minimap = None;
    }

    /// Invalidates `.phy`-dependent tactical analysis caches after background hull streaming.
    pub fn invalidate_phy_caches(&mut self) {
        self.cached_arty = None;
        self.cached_rush = None;
        self.cached_sight = None;
        self.cached_walk = None;
    }
}

/// Appends the 4 Paket 6.2 `Ctrl+K` Quick Search hits in DE and EN.
pub fn push_62_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "Zonen-Werkzeug (Z)"
            } else {
                "Zones Tool (Z)"
            },
            if de {
                "13 Empires-/Bot-Zonen"
            } else {
                "13 Empires/Bot Zones"
            },
            "zonen zones clip playerclip trigger hurt nav avoid prefer blocker emp restrict",
            SEARCH_TOOL_ZONES_ID,
            if de { "Werkzeug" } else { "Tool" },
        ),
        (
            if de {
                "Symmetrie, Ökonomie & Taktik"
            } else {
                "Symmetry, Economy & Tactics"
            },
            if de {
                "Balance, Artillerie, Rush, Seeds"
            } else {
                "Balance, artillery, rush, seeds"
            },
            "symmetrie symmetry ökonomie economy taktik tactics artillerie artillery rush sightline seed sweep",
            SEARCH_TOGGLE_TACTICS_SHEET_ID,
            if de { "Aktion" } else { "Action" },
        ),
        (
            if de {
                "Symmetrie anwenden (Fix Sym)"
            } else {
                "Apply Symmetry (Fix Sym)"
            },
            if de {
                "BE <-> NF spiegeln & bereinigen"
            } else {
                "Mirror & repair BE <-> NF"
            },
            "symmetrie symmetry fix sym spiegel mirror 180 quad be nf swap",
            SEARCH_APPLY_SYMMETRY_ID,
            if de { "Aktion" } else { "Action" },
        ),
        (
            if de {
                "2D-Topografie-Minimap"
            } else {
                "2D Topography Minimap"
            },
            if de {
                "Klick zum Teleportieren"
            } else {
                "Click to teleport camera"
            },
            "minimap 2d topografie topography karte map teleport übersicht overview",
            SEARCH_TOGGLE_MINIMAP_ID,
            if de { "Aktion" } else { "Action" },
        ),
    ];
    for (lbl, det, kw, sentinel_id, cat) in entries {
        if q.is_empty() || lbl.to_lowercase().contains(q) || kw.contains(q) {
            let is_zone_tool = sentinel_id == SEARCH_TOOL_ZONES_ID;
            hits.push(SearchHit {
                category: cat,
                label: lbl.to_owned(),
                detail: det.to_owned(),
                target_id: (!is_zone_tool).then(|| sentinel_id.to_owned()),
                preset: None,
                command: None,
                tool: is_zone_tool.then_some(crate::gui::state::ToolKind::Zones),
            });
        }
    }
}

/// Resolves a `__omni_62:*` Quick Search sentinel ID into a [`UiAction`].
pub fn action62_from_search_id(id: &str) -> Option<crate::gui::chrome::UiAction> {
    match id {
        SEARCH_TOGGLE_TACTICS_SHEET_ID => Some(crate::gui::chrome::UiAction::Action62(
            UiAction62::ToggleTacticsSheet,
        )),
        SEARCH_APPLY_SYMMETRY_ID => Some(crate::gui::chrome::UiAction::Action62(
            UiAction62::ApplySymmetry,
        )),
        SEARCH_TOGGLE_MINIMAP_ID => Some(crate::gui::chrome::UiAction::Action62(
            UiAction62::ToggleMinimapDock,
        )),
        _ => None,
    }
}

pub(crate) const fn sym_mode_code(mode: SymmetryMode) -> u8 {
    match mode {
        SymmetryMode::Point180 => 0,
        SymmetryMode::MirrorX => 1,
        SymmetryMode::MirrorY => 2,
        SymmetryMode::QuadXY => 3,
    }
}
