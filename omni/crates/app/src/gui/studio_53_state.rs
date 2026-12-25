//! Paket 5.3 UI state types for the non-modal "Straßen, Vegetation & Wasser" floating sheet.

use omni_session::{BiomeDressingKind, DEFAULT_WATER_MATERIAL};
use omni_view::WaterDepthMarker;

use crate::gui::i18n::Lang;

/// Sentinel `SearchHit.target_id` values emitted by `quick_search.rs` so `state.rs` stays untouched.
pub const SEARCH_TOGGLE_DRESSING_ID: &str = "__omni_53:toggle_dressing";
pub const SEARCH_CREATE_WATER_ID: &str = "__omni_53:create_water";
pub const SEARCH_BIND_WATER_CUBEMAPS_ID: &str = "__omni_53:bind_water_cubemaps";

/// Curated Source water surface material presets offered as chips in the Water tab.
pub const WATER_MATERIAL_PRESETS: [(&str, &str); 3] = [
    ("Canals", "NATURE/WATER_CANALS03"),
    ("Coast", "NATURE/WATER_COAST01"),
    ("Dev Water", "DEV/DEV_WATER2"),
];

/// Active tab inside the non-modal "Straßen, Vegetation & Wasser" floating sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DressingTab {
    Roads,
    Foliage,
    Water,
}

/// Non-persistent UI state nested inside [`crate::gui::studio_51a_state::TerrainSculptState`].
#[derive(Debug, Clone, PartialEq)]
pub struct WorldDressingState {
    pub open: bool,
    pub tab: DressingTab,
    pub road_waypoints: Vec<[f64; 3]>,
    pub road_width_hu: f64,
    pub road_shoulder_hu: f64,
    pub road_max_grade_deg: f64,
    pub place_road_overlays: bool,
    pub place_cliff_overlays: bool,
    pub show_road_preview: bool,
    pub last_road_max_grade_deg: Option<f64>,
    pub biome: BiomeDressingKind,
    pub spray_radius_hu: f64,
    pub spray_spacing_hu: f64,
    pub spray_seed: u64,
    pub align_to_normal: bool,
    pub snap_to_terrain: bool,
    pub apply_four_tier_fades: bool,
    pub water_level_z: f64,
    pub water_half_extent_hu: f64,
    pub water_material: String,
    pub paint_shoreline_alpha: bool,
    pub place_shoreline_overlays: bool,
    pub auto_bind_cubemaps: bool,
    pub show_ford_depth_overlay: bool,
    pub cached_depth_rev: Option<u64>,
    pub cached_depth_markers: Vec<WaterDepthMarker>,
    pub cached_shallow_count: usize,
    pub cached_caution_count: usize,
    pub cached_drown_count: usize,
}

impl Default for WorldDressingState {
    fn default() -> Self {
        Self {
            open: false,
            tab: DressingTab::Roads,
            road_waypoints: Vec::new(),
            road_width_hu: 384.0,
            road_shoulder_hu: 192.0,
            road_max_grade_deg: 28.0,
            place_road_overlays: false,
            // The decal has hard edges and looks pasted on when it lies on grass.
            place_cliff_overlays: false,
            show_road_preview: true,
            last_road_max_grade_deg: None,
            biome: BiomeDressingKind::Alpine,
            spray_radius_hu: 512.0,
            spray_spacing_hu: 160.0,
            spray_seed: 42,
            align_to_normal: false,
            snap_to_terrain: true,
            apply_four_tier_fades: true,
            water_level_z: 48.0,
            water_half_extent_hu: 512.0,
            water_material: DEFAULT_WATER_MATERIAL.to_owned(),
            paint_shoreline_alpha: true,
            place_shoreline_overlays: true,
            auto_bind_cubemaps: true,
            show_ford_depth_overlay: true,
            cached_depth_rev: None,
            cached_depth_markers: Vec::new(),
            cached_shallow_count: 0,
            cached_caution_count: 0,
            cached_drown_count: 0,
        }
    }
}

impl WorldDressingState {
    /// Resets per-document sheet visibility and revision-cached water depth analysis.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.road_waypoints.clear();
        self.last_road_max_grade_deg = None;
        self.invalidate_depth_cache();
    }

    /// Invalidates cached ford/caution/drown analysis so the next overlay build refreshes it.
    pub fn invalidate_depth_cache(&mut self) {
        self.cached_depth_rev = None;
        self.cached_depth_markers.clear();
        self.cached_shallow_count = 0;
        self.cached_caution_count = 0;
        self.cached_drown_count = 0;
    }
}

/// Actions emitted by the floating dressing sheet, World card, Terrain dock button, and Quick Search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiAction53 {
    ToggleDressingSheet,
    AddDefaultValleyRoad,
    AddCameraTargetWaypoint,
    ClearRoadWaypoints,
    GradeRoadSpline,
    SprayProps,
    DressBaseArea,
    ApplyBatchPropFades,
    CreateWaterVolume,
    BindWaterCubemaps,
    OverlayToggleChanged,
}

/// Resolves a Paket 5.3 Quick Search sentinel `target_id` into its [`UiAction53`].
pub fn action53_from_search_id(id: &str) -> Option<UiAction53> {
    match id {
        SEARCH_TOGGLE_DRESSING_ID => Some(UiAction53::ToggleDressingSheet),
        SEARCH_CREATE_WATER_ID => Some(UiAction53::CreateWaterVolume),
        SEARCH_BIND_WATER_CUBEMAPS_ID => Some(UiAction53::BindWaterCubemaps),
        _ => None,
    }
}

/// Localized compact display label for a [`BiomeDressingKind`] (Ubuntu-Light safe umlauts).
pub const fn biome_label(biome: BiomeDressingKind, lang: Lang) -> &'static str {
    match (biome, lang) {
        (BiomeDressingKind::Alpine, Lang::De) => "Alpen-Kiefer",
        (BiomeDressingKind::Alpine, Lang::En) => "Alpine Pine",
        (BiomeDressingKind::Canyon, _) => "Canyon",
        (BiomeDressingKind::Coast, Lang::De) => "Küste",
        (BiomeDressingKind::Coast, Lang::En) => "Coast",
        (BiomeDressingKind::Islands, Lang::De) => "Inseln",
        (BiomeDressingKind::Islands, Lang::En) => "Islands",
        (BiomeDressingKind::Mesa, _) => "Mesa",
        (BiomeDressingKind::MountainFortress, Lang::De) => "Bergfestung",
        (BiomeDressingKind::MountainFortress, Lang::En) => "Mountain Fortress",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_search_ids_and_biome_labels_are_consistent() {
        let mut st = WorldDressingState::default();
        assert!(!st.open);
        assert_eq!(st.tab, DressingTab::Roads);
        assert_eq!(st.road_width_hu, 384.0);
        assert_eq!(st.road_shoulder_hu, 192.0);
        assert_eq!(st.road_max_grade_deg, 28.0);
        assert!(!st.place_road_overlays);
        assert_eq!(st.biome, BiomeDressingKind::Alpine);
        assert_eq!(st.water_material, DEFAULT_WATER_MATERIAL);
        assert_eq!(st.water_level_z, 48.0);
        assert_eq!(st.water_half_extent_hu, 512.0);
        assert_eq!(st.spray_seed, 42);
        assert!(st.show_road_preview && st.show_ford_depth_overlay);

        assert_eq!(
            action53_from_search_id(SEARCH_TOGGLE_DRESSING_ID),
            Some(UiAction53::ToggleDressingSheet)
        );
        assert_eq!(
            action53_from_search_id(SEARCH_CREATE_WATER_ID),
            Some(UiAction53::CreateWaterVolume)
        );
        assert_eq!(
            action53_from_search_id(SEARCH_BIND_WATER_CUBEMAPS_ID),
            Some(UiAction53::BindWaterCubemaps)
        );
        assert_eq!(action53_from_search_id("other"), None);

        st.open = true;
        st.cached_depth_rev = Some(7);
        st.cached_drown_count = 3;
        st.road_waypoints.push([0.0, 0.0, 0.0]);
        st.reset_session();
        assert!(!st.open && st.road_waypoints.is_empty());
        assert_eq!(st.cached_depth_rev, None);
        assert_eq!(st.cached_drown_count, 0);

        for biome in BiomeDressingKind::ALL {
            assert!(!biome_label(biome, Lang::De).is_empty());
            assert!(!biome_label(biome, Lang::En).is_empty());
        }
    }
}
