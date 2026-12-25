//! Dedicated UI state for Paket 4.2a (Batch Inspector, SmartEdit, Targetname Pipette,
//! Map Properties, Entity Report, and inline `light_dynamic` conversion prompt).

use std::collections::BTreeMap;

/// Active 3D viewport pipette waiting for a primary click on a target entity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetnamePipette {
    pub targets: Vec<String>,
    pub key: String,
}

/// Non-modal inline confirmation state for converting `light_dynamic` -> `light_spot`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicLightPromptState {
    pub targets: Vec<String>,
    pub with_glow_sprite: bool,
}

impl DynamicLightPromptState {
    pub fn new(targets: Vec<String>) -> Self {
        Self {
            targets,
            with_glow_sprite: true,
        }
    }
}

/// Edict filter chips inside the non-modal Entity Report sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EdictFilterMode {
    #[default]
    All,
    EdictsOnly,
    ZeroEdictOnly,
    DynamicLightsOnly,
}

/// Sort chips inside the non-modal Entity Report sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EntitySortMode {
    #[default]
    Edicts,
    Class,
    Name,
}

/// Filter and inline batch-edit draft state for the Entity Report sheet.
#[derive(Debug, Clone, Default)]
pub struct EntityReportFilter {
    pub query: String,
    pub key_filter: String,
    pub value_filter: String,
    pub edict_mode: EdictFilterMode,
    pub sort_mode: EntitySortMode,
    pub batch_key: String,
    pub batch_value: String,
}

impl EntityReportFilter {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// All Paket 4.2a transient state kept out of `state.rs` to respect the 600-line ceiling.
#[derive(Debug, Clone, Default)]
pub struct Inspector42aState {
    /// New size of the whole map in percent; `0` until the sheet opens.
    pub map_size_percent: f64,
    /// Current side length of the map.
    pub map_span_hu: f64,
    pub map_properties_open: bool,
    pub entity_report_open: bool,
    pub dynamic_light_prompt: Option<DynamicLightPromptState>,
    pub targetname_pipette: Option<TargetnamePipette>,
    pub add_key_name: String,
    pub add_key_value: String,
    pub world_drafts: BTreeMap<String, String>,
    pub world_draft_rev: u64,
    pub world_add_key: String,
    pub world_add_val: String,
    pub batch_drafts: BTreeMap<String, String>,
    pub batch_sync_key: Option<(Vec<String>, u64)>,
    pub report_filter: EntityReportFilter,
}

impl Inspector42aState {
    /// Returns `true` when any Paket 4.2a inline card or active pipette owns Escape cancellation.
    pub fn has_active_overlay(&self) -> bool {
        self.map_properties_open
            || self.entity_report_open
            || self.dynamic_light_prompt.is_some()
            || self.targetname_pipette.is_some()
    }

    /// Clears document-bound drafts and overlays when switching maps or resetting a session.
    pub fn reset_session(&mut self) {
        self.map_properties_open = false;
        self.entity_report_open = false;
        self.dynamic_light_prompt = None;
        self.targetname_pipette = None;
        self.add_key_name.clear();
        self.add_key_value.clear();
        self.world_drafts.clear();
        self.world_draft_rev = 0;
        self.world_add_key.clear();
        self.world_add_val.clear();
        self.batch_drafts.clear();
        self.batch_sync_key = None;
        self.report_filter.reset();
    }

    /// Closes transient overlays (called from `EditorUiState::close_overlays`).
    pub fn close_overlay(&mut self) {
        self.map_properties_open = false;
        self.entity_report_open = false;
        self.dynamic_light_prompt = None;
        self.targetname_pipette = None;
    }

    /// Opens `Map Properties` while dismissing conflicting inline cards.
    pub fn open_map_properties(&mut self) {
        self.map_properties_open = true;
        self.map_size_percent = 100.0;
        self.entity_report_open = false;
        self.dynamic_light_prompt = None;
        self.world_draft_rev = u64::MAX;
    }

    /// Opens `Entity Report` while dismissing conflicting inline cards.
    pub fn open_entity_report(&mut self) {
        self.entity_report_open = true;
        self.map_properties_open = false;
    }

    /// Returns `true` when the 3D Targetname Pipette is active for the exact `(targets, key)`.
    pub fn pipette_matches(&self, targets: &[String], key: &str) -> bool {
        self.targetname_pipette
            .as_ref()
            .is_some_and(|p| p.targets == targets && p.key == key)
    }
}
