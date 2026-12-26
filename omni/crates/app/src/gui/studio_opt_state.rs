//! UI state, actions, revision-cached audit/X-Ray snapshots, and `Ctrl+K` Quick Search
//! entries for the dedicated 4-tab "Karten-Optimierung / Map Optimization" floating sheet.

use omni_session::{
    LightmapQualityPreset, MapOptimizationAudit, Session, VisBuildMode, VisPassConfig,
    VisXraySnapshot, audit_map_optimization,
};

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state::dispatch_search_sentinel`.
pub const SEARCH_OPEN_OPT_PANEL_ID: &str = "__omni_opt:open_panel";
pub const SEARCH_OPT_VIS_XRAY_ID: &str = "__omni_opt:toggle_vis_xray";
pub const SEARCH_OPT_FULL_RUN_ID: &str = "__omni_opt:run_full";

/// Active tab inside the non-modal Map Optimization sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptTab {
    #[default]
    VisAndHints,
    CullingAndDraws,
    TerrainWaterPhysics,
    AuditAndReport,
}

/// Interactive 2D/3D viewport drawing mode launched from the Optimization Panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptDrawMode {
    /// Click corners in top-down/3D view, click start or press Enter to build buried `nodraw` core.
    HillCorePolygon,
    /// Click valley point A then point B to span a vertical `TOOLSSKIP`/`TOOLSHINT` curtain.
    ValleyChokeCurtain,
}

/// Cohesive action enum routed via `UiAction::ActionOpt`.
#[derive(Debug, Clone, PartialEq)]
pub enum UiActionOpt {
    ToggleOptSheet,
    OpenOptSheetTab(OptTab),
    CloseOptSheet,
    RunFullRecommended,
    ApplyVisPass,
    ClearVisHelpers { include_manual: bool },
    StartDrawMode(OptDrawMode),
    CommitHillPolygon,
    CancelDrawMode,
    SnapSelectedHillCores { unify_and_cap: bool },
    SnapAllHillCores { unify_and_cap: bool },
    ToggleVisXray,
    ToggleShowToolBrushes,
    EmbedOccluderSelected,
    AutoEmbedWallOccluders,
    FixOccluderEdges,
    ConvertToAreaportalWindow,
    TightenPropFadesRaycast,
    StripUnseenFacesNodraw,
    ConsolidateRareMaterials,
    TrimBuriedWater,
    AdaptiveDisplacementLod,
    PropPhysicsDiet,
    ApplyLightmapPreset(LightmapQualityPreset),
    SelectIdsAndFocus(Vec<String>),
    RefreshAudit,
}

/// Persistent non-serialized state for the Map Optimization panel & Live VIS X-Ray.
#[derive(Debug, Clone)]
pub struct StudioOptState {
    pub open: bool,
    pub tab: OptTab,
    pub vis_cfg: VisPassConfig,
    pub use_custom_plane_z: bool,
    pub custom_plane_z: f64,
    pub draw_mode: Option<OptDrawMode>,
    pub draft_points_xy: Vec<[f64; 2]>,
    pub draft_base_z: f64,
    pub hover_xy: Option<[f64; 2]>,
    pub show_vis_xray: bool,
    pub areaportal_fade_start: u32,
    pub areaportal_fade_end: u32,
    pub max_auto_occluders: usize,
    pub rare_mat_max_uses: usize,
    pub shore_margin_hu: f64,
    pub disp_flatness_tol_hu: f64,
    pub strip_outer_hull_coll: bool,
    pub lightmap_preset: LightmapQualityPreset,
    pub cached_audit_rev: Option<u64>,
    pub cached_audit: Option<MapOptimizationAudit>,
    pub cached_xray_key: Option<(u64, [i64; 3], i64)>,
    pub cached_xray: Option<VisXraySnapshot>,
    pub cached_plane_eval_key: Option<(u64, i64)>,
    pub cached_plane_eval: Option<(f64, f64)>,
    pub cached_poking_rev: Option<u64>,
    pub cached_poking_pos: Vec<[f64; 3]>,
    pub status_note: Option<(bool, String)>,
}

impl Default for StudioOptState {
    fn default() -> Self {
        Self {
            open: false,
            tab: OptTab::VisAndHints,
            vis_cfg: VisPassConfig::default(),
            use_custom_plane_z: false,
            custom_plane_z: 256.0,
            draw_mode: None,
            draft_points_xy: Vec::new(),
            draft_base_z: 0.0,
            hover_xy: None,
            show_vis_xray: false,
            areaportal_fade_start: 1_400,
            areaportal_fade_end: 2_200,
            max_auto_occluders: 8,
            rare_mat_max_uses: 2,
            shore_margin_hu: 256.0,
            disp_flatness_tol_hu: 6.0,
            strip_outer_hull_coll: true,
            lightmap_preset: LightmapQualityPreset::Performance64p,
            cached_audit_rev: None,
            cached_audit: None,
            cached_xray_key: None,
            cached_xray: None,
            cached_plane_eval_key: None,
            cached_plane_eval: None,
            cached_poking_rev: None,
            cached_poking_pos: Vec::new(),
            status_note: None,
        }
    }
}

impl StudioOptState {
    /// Returns the effective [`VisPassConfig`] applying custom `plane_z` when enabled.
    pub fn effective_vis_cfg(&self) -> VisPassConfig {
        let mut cfg = self.vis_cfg.clone();
        cfg.plane_z_override = self.use_custom_plane_z.then_some(self.custom_plane_z);
        cfg
    }

    /// Returns the revision-cached [`MapOptimizationAudit`] for `session`.
    pub fn cached_audit_for(&mut self, session: &Session) -> &MapOptimizationAudit {
        let rev = session.revision();
        if self.cached_audit_rev != Some(rev) || self.cached_audit.is_none() {
            let audit = audit_map_optimization(session.map());
            if !self.use_custom_plane_z
                && let Some(opt_z) = audit.current_plane_z.or(audit.optimal_plane_z)
            {
                self.custom_plane_z = opt_z;
            }
            self.cached_audit = Some(audit);
            self.cached_audit_rev = Some(rev);
        }
        self.cached_audit
            .as_ref()
            .expect("cached audit initialized")
    }

    pub fn invalidate_caches(&mut self) {
        self.cached_audit_rev = None;
        self.cached_audit = None;
        self.cached_xray_key = None;
        self.cached_xray = None;
        self.cached_plane_eval_key = None;
        self.cached_plane_eval = None;
        self.cached_poking_rev = None;
        self.cached_poking_pos.clear();
    }

    pub fn clear_draw_draft(&mut self) {
        self.draft_points_xy.clear();
        self.hover_xy = None;
    }

    pub fn close_overlay(&mut self) {
        self.open = false;
        self.draw_mode = None;
        self.clear_draw_draft();
    }

    pub fn reset_session(&mut self) {
        self.open = false;
        self.draw_mode = None;
        self.clear_draw_draft();
        self.show_vis_xray = false;
        self.use_custom_plane_z = false;
        self.vis_cfg.mode = VisBuildMode::Hybrid;
        self.invalidate_caches();
        self.status_note = None;
    }
}

/// Appends Map Optimization actions to `Ctrl+K` Quick Search results.
pub fn push_opt_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "Karten-Optimierung (VIS, Hint/Skip & FPS)"
            } else {
                "Map Optimization (VIS, Hint/Skip & FPS)"
            },
            if de { "4-Tab-Panel" } else { "4-Tab Panel" },
            "optimierung optimize vis hint skip nodraw occluder areaportal wasser water lod fps",
            SEARCH_OPEN_OPT_PANEL_ID,
        ),
        (
            if de {
                "Live VIS X-Ray umschalten"
            } else {
                "Toggle Live VIS X-Ray"
            },
            if de {
                "Sichtbarkeits-Vorschau"
            } else {
                "Instant Visibility Preview"
            },
            "vis xray x-ray sichtbarkeit visibility ridge leak hint",
            SEARCH_OPT_VIS_XRAY_ID,
        ),
        (
            if de {
                "Empfohlene Gesamt-Optimierung ausführen"
            } else {
                "Run Full Recommended Optimization"
            },
            "1 Undo",
            "voll optimieren full recommended optimize all vis water lod",
            SEARCH_OPT_FULL_RUN_ID,
        ),
    ];
    for (lbl, det, kw, sentinel_id) in entries {
        if q.is_empty() || lbl.to_lowercase().contains(q) || kw.contains(q) {
            hits.push(SearchHit {
                category: if de { "Optimierung" } else { "Optimize" },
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

/// Resolves `__omni_opt:*` Quick Search sentinel IDs into [`UiAction::ActionOpt`].
pub fn action_opt_from_search_id(id: &str) -> Option<UiAction> {
    match id {
        SEARCH_OPEN_OPT_PANEL_ID => Some(UiAction::ActionOpt(UiActionOpt::ToggleOptSheet)),
        SEARCH_OPT_VIS_XRAY_ID => Some(UiAction::ActionOpt(UiActionOpt::ToggleVisXray)),
        SEARCH_OPT_FULL_RUN_ID => Some(UiAction::ActionOpt(UiActionOpt::RunFullRecommended)),
        _ => None,
    }
}
