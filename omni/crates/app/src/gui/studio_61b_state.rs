//! Paket 6.1b UI state, actions, and `Ctrl+K` Quick Search integration for the Empires 2.39
//! Build Grid (`0x4600402B`), Heatmaps, Roof-Exploit Guard, Clearance Gauge, 57 `emp_*` Templates,
//! Tactical Overlays, and Biome-Camo-Skin Sync.

use omni_session::{
    ClearanceGaugeResult, ClearanceVehicleProfile, EmpBuildingKind, EmpFaction, EmpiresCamoSkin,
    EmpiresTemplateCategory,
};
use omni_view::{EmpTacticalOverlay, HeatmapCellOverlay};

use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state.rs`.
pub const SEARCH_TOGGLE_EMPIRES_TOOLS_ID: &str = "__omni_61b:toggle_empires_tools";
pub const SEARCH_RESTRICT_ROOFS_ID: &str = "__omni_61b:restrict_roofs";
pub const SEARCH_COMMANDER_SWITCH_ID: &str = "__omni_61b:commander_switch";

/// Active tab inside the non-modal Empires Build Grid & Templates sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Empires61bTab {
    #[default]
    BuildGrid,
    Templates,
    CommanderSwitch,
    Camo,
}

/// Interactive 3D viewport heatmap overlay mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HeatmapMode {
    #[default]
    Off,
    CommanderBuild,
    VehicleSlope,
}

/// Actions emitted by the Empires Tools sheet, Welt entry card, and `Ctrl+K` Quick Search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiAction61b {
    ToggleEmpiresSheet,
    OverlayChanged,
    PlaceTemplate(String),
    /// Places a commander switch and connects the selected parts to it.
    PlaceCommanderSwitch,
    /// Opens the sheet on the commander switch tab.
    OpenCommanderSwitch,
    RestrictBuildableRoofs,
    SyncBiomeCamoSkin(u8),
    SyncSkinFromBiome,
}

/// Cache key for revision-cached 3D heatmap cell overlays.
pub type HeatmapCacheKey = (u64, HeatmapMode, EmpFaction, EmpBuildingKind);
/// Cache key for revision- & camera-cached clearance gauge evaluations.
pub type ClearanceCacheKey = (u64, [i64; 3], [i32; 2], ClearanceVehicleProfile);

/// Non-persistent UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone, PartialEq)]
pub struct Empires61bState {
    pub open: bool,
    pub tab: Empires61bTab,
    pub heatmap_mode: HeatmapMode,
    pub faction: EmpFaction,
    pub building: EmpBuildingKind,
    pub clearance_profile: ClearanceVehicleProfile,
    pub show_tactical_overlays: bool,
    pub template_filter: String,
    pub template_category: Option<EmpiresTemplateCategory>,
    pub vf_with_mine_restrict: bool,
    /// `team` value of the next commander switch.
    pub switch_owner: &'static str,
    /// Text on the plate of the next commander switch, also turned into its name.
    pub switch_label: String,
    /// `building` value of the next commander switch.
    pub switch_building: &'static str,
    /// Seconds until the next press of the commander switch counts.
    pub switch_cooldown_s: u32,
    pub selected_skin: EmpiresCamoSkin,
    pub cached_rev: Option<u64>,
    pub cached_heatmap_key: Option<HeatmapCacheKey>,
    pub cached_heatmap_cells: Vec<HeatmapCellOverlay>,
    pub cached_tactical_rev: Option<u64>,
    pub cached_tactical_overlays: Vec<EmpTacticalOverlay>,
    pub cached_roof_count: usize,
    pub cached_roof_rev: Option<u64>,
    pub cached_clearance: Option<ClearanceGaugeResult>,
    pub cached_clearance_key: Option<ClearanceCacheKey>,
}

impl Default for Empires61bState {
    fn default() -> Self {
        Self {
            open: false,
            tab: Empires61bTab::BuildGrid,
            heatmap_mode: HeatmapMode::Off,
            faction: EmpFaction::Be,
            building: EmpBuildingKind::VehicleFactory,
            clearance_profile: ClearanceVehicleProfile::HeavyTank,
            show_tactical_overlays: true,
            template_filter: String::new(),
            template_category: None,
            vf_with_mine_restrict: true,
            switch_owner: "be",
            switch_label: String::new(),
            switch_building: "camera",
            switch_cooldown_s: 10,
            selected_skin: EmpiresCamoSkin::Woodland,
            cached_rev: None,
            cached_heatmap_key: None,
            cached_heatmap_cells: Vec::new(),
            cached_tactical_rev: None,
            cached_tactical_overlays: Vec::new(),
            cached_roof_count: 0,
            cached_roof_rev: None,
            cached_clearance: None,
            cached_clearance_key: None,
        }
    }
}

impl Empires61bState {
    /// Clears transient sheet state and revision caches on New/Open map.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.tab = Empires61bTab::BuildGrid;
        self.heatmap_mode = HeatmapMode::Off;
        self.template_filter.clear();
        self.switch_label.clear();
        self.template_category = None;
        self.cached_rev = None;
        self.cached_heatmap_key = None;
        self.cached_heatmap_cells.clear();
        self.cached_tactical_rev = None;
        self.cached_tactical_overlays.clear();
        self.cached_roof_count = 0;
        self.cached_roof_rev = None;
        self.cached_clearance = None;
        self.cached_clearance_key = None;
    }

    /// Invalidates `.phy`-dependent caches when a background collision hull finishes loading.
    pub fn invalidate_phy_caches(&mut self) {
        self.cached_rev = None;
        self.cached_heatmap_key = None;
        self.cached_roof_rev = None;
        self.cached_clearance_key = None;
    }
}

/// Appends the Paket 6.1b Empires Build Grid & Roof-Restrict commands to `Ctrl+K` Quick Search.
pub fn push_61b_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "Empires-Bauraster & Vorlagen"
            } else {
                "Empires Build Grid & Templates"
            },
            if de {
                "Heatmap, 57 Vorlagen, Camo"
            } else {
                "Heatmap, 57 templates, camo"
            },
            "empires bauraster build grid heatmap vorlagen templates camo skin clearance",
            SEARCH_TOGGLE_EMPIRES_TOOLS_ID,
        ),
        (
            if de {
                "Dächer mit emp_comm_restrict sperren"
            } else {
                "Restrict Roofs (emp_comm_restrict)"
            },
            if de {
                "Dach-Exploit Schutz"
            } else {
                "Roof Exploit Guard"
            },
            "dach daecher roof exploit comm restrict sperren empires",
            SEARCH_RESTRICT_ROOFS_ID,
        ),
        (
            if de {
                "Commander-Schalter"
            } else {
                "Commander Switch"
            },
            if de {
                "Der Commander löst etwas in der Map aus"
            } else {
                "The commander triggers something in the map"
            },
            "commander schalter switch knopf button recycle ausloesen trigger tor gate empires",
            SEARCH_COMMANDER_SWITCH_ID,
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

/// Resolves a `__omni_61b:*` Quick Search sentinel `target_id` into its [`UiAction61b`].
pub fn action61b_from_search_id(id: &str) -> Option<UiAction61b> {
    match id {
        SEARCH_TOGGLE_EMPIRES_TOOLS_ID => Some(UiAction61b::ToggleEmpiresSheet),
        SEARCH_RESTRICT_ROOFS_ID => Some(UiAction61b::RestrictBuildableRoofs),
        SEARCH_COMMANDER_SWITCH_ID => Some(UiAction61b::OpenCommanderSwitch),
        _ => None,
    }
}

pub(crate) const ALL_TEMPLATE_CATEGORIES: [Option<EmpiresTemplateCategory>; 7] = [
    None,
    Some(EmpiresTemplateCategory::CommandersSpawns),
    Some(EmpiresTemplateCategory::BeBuildings),
    Some(EmpiresTemplateCategory::NfBuildings),
    Some(EmpiresTemplateCategory::ResourcesFlags),
    Some(EmpiresTemplateCategory::ZonesRestrict),
    Some(EmpiresTemplateCategory::LogicCratesUtil),
];

pub(crate) const fn building_label(kind: EmpBuildingKind, de: bool) -> &'static str {
    use EmpBuildingKind as K;
    match (kind, de) {
        (K::VehicleFactory, _) => "VF",
        (K::Barracks, true) => "Kaserne",
        (K::Barracks, false) => "Barracks",
        (K::Refinery, true) => "Raffinerie",
        (K::Refinery, false) => "Refinery",
        (K::Radar, _) => "Radar",
        (K::Armory, true) => "Waffenkammer",
        (K::Armory, false) => "Armory",
        (K::RepairPad, true) => "Reparaturpad",
        (K::RepairPad, false) => "Repair Pad",
        (K::MgTurret, _) => "MG",
        (K::MlTurret, _) => "ML",
    }
}
pub(crate) const fn category_label(cat: Option<EmpiresTemplateCategory>, de: bool) -> &'static str {
    use EmpiresTemplateCategory as C;
    match (cat, de) {
        (None, true) => "Alle",
        (None, false) => "All",
        (Some(C::CommandersSpawns), _) => "Cmd/Spawns",
        (Some(C::BeBuildings), _) => "BE",
        (Some(C::NfBuildings), _) => "NF",
        (Some(C::ResourcesFlags), true) => "Res/Flags",
        (Some(C::ResourcesFlags), false) => "Resources",
        (Some(C::ZonesRestrict), true) => "Zonen",
        (Some(C::ZonesRestrict), false) => "Zones",
        (Some(C::LogicCratesUtil), true) => "Logik/Crates",
        (Some(C::LogicCratesUtil), false) => "Logic/Crates",
    }
}
