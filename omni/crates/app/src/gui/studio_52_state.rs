//! Paket 5.2 UI state types for the non-modal "Landschaft einfügen" / "Insert Landscape" sheet.

use glam::DVec2;
use omni_session::{
    CustomHeightmapGrid, ErosionConfig, GroundProps, LandscapeArchetype, LandscapeConfig, PropKind,
    ResolvedPocket, ScatterConfig, default_network,
};

use crate::gui::i18n::Lang;

/// Sentinel `SearchHit.target_id` values emitted by `quick_search.rs` so `state.rs` stays untouched.
pub const SEARCH_TOGGLE_LANDSCAPE_ID: &str = "__omni_52:toggle_landscape";
pub const SEARCH_STITCH_TERRAIN_ID: &str = "__omni_52:stitch_terrain";

/// Preset world spans (Hammer Units) offered as one-click chips in the landscape sheet.
pub const LANDSCAPE_SIZE_PRESETS_HU: [f64; 3] = [2048.0, 4096.0, 8192.0];

/// Preset displacement tile counts per side (`4x4`, `6x6`, `8x8`).
pub const LANDSCAPE_TILE_PRESETS: [usize; 3] = [4, 6, 8];

const WHOLE_MAP_TILE_HU: f64 = 512.0;
const WHOLE_MAP_PLANTS: usize = 2600;

/// Non-persistent UI state for the inline "Landschaft einfügen" / "Insert Landscape" panel.
#[derive(Debug, Clone, PartialEq)]
pub struct LandscapeGenState {
    pub open: bool,
    pub archetype: LandscapeArchetype,
    pub seed: u64,
    /// Fill the map from border to border instead of using `world_span_hu`.
    pub whole_map: bool,
    pub world_span_hu: f64,
    pub tiles_per_side: usize,
    pub amplitude_hu: f64,
    pub erosion_droplets: usize,
    pub cliff_overhangs: bool,
    pub cliff_overhang_depth_hu: f64,
    pub add_corridors: bool,
    pub add_pockets: bool,
    pub props: GroundProps,
    /// Kind whose models are being picked.
    pub choosing: Option<PropKind>,
    pub auto_foundation_structures: bool,
    pub collar_width_hu: f64,
    pub synthesize_textures: bool,
    pub custom_heightmap: Option<CustomHeightmapGrid>,
    pub custom_heightmap_name: Option<String>,
    /// How strongly water and falling rock shape a loaded picture, 0..=1.
    pub heightmap_weather: f64,
    pub last_pockets: Vec<ResolvedPocket>,
}

impl Default for LandscapeGenState {
    fn default() -> Self {
        Self {
            open: false,
            archetype: LandscapeArchetype::Highlands,
            seed: 42,
            whole_map: true,
            world_span_hu: 4096.0,
            tiles_per_side: 4,
            amplitude_hu: 448.0,
            erosion_droplets: 1800,
            cliff_overhangs: true,
            cliff_overhang_depth_hu: 28.0,
            add_corridors: true,
            add_pockets: true,
            props: GroundProps::default(),
            choosing: None,
            auto_foundation_structures: true,
            collar_width_hu: 128.0,
            synthesize_textures: false,
            custom_heightmap: None,
            custom_heightmap_name: None,
            heightmap_weather: 0.5,
            last_pockets: Vec::new(),
        }
    }
}

impl LandscapeGenState {
    /// Builds a deterministic [`LandscapeConfig`] from the current sheet controls.
    ///
    /// `map_area` is the ground of the map; a landscape for the whole map fills it with tiles of the
    /// size that starting maps use.
    pub fn to_landscape_config(
        &self,
        active_blend_mat: &str,
        map_area: Option<(DVec2, DVec2)>,
    ) -> LandscapeConfig {
        let half = DVec2::splat(self.world_span_hu.clamp(512.0, 32_768.0) * 0.5);
        let tiles = self.tiles_per_side.clamp(1, 16);
        let (world_min, world_max, tiles_x, tiles_y, max_props) =
            match map_area.filter(|_| self.whole_map) {
                Some((lo, hi)) => {
                    let count = |span: f64| (span / WHOLE_MAP_TILE_HU).round().clamp(4.0, 32.0);
                    let size = hi - lo;
                    let (x, y) = (count(size.x) as usize, count(size.y) as usize);
                    (lo, hi, x, y, WHOLE_MAP_PLANTS)
                }
                None => (-half, half, tiles, tiles, 1200),
            };
        let trimmed_mat = active_blend_mat.trim();
        let terrain_material = if trimmed_mat.is_empty() {
            self.archetype.default_material().to_owned()
        } else {
            trimmed_mat.to_owned()
        };
        let amplitude_hu = self.amplitude_hu.clamp(64.0, 1600.0);
        let network = default_network(
            self.archetype,
            world_min,
            world_max,
            0.0,
            amplitude_hu,
            self.seed,
        );
        // A picture already shows where the land is flat; nothing is carved into it.
        let corridors = if self.add_corridors && self.custom_heightmap.is_none() {
            network.corridors()
        } else {
            Vec::new()
        };
        let pockets = if self.add_pockets && self.custom_heightmap.is_none() {
            network.pockets()
        } else {
            Vec::new()
        };
        let bare = self.props.is_bare();
        let scatter = (!bare).then(|| ScatterConfig {
            seed: self.seed.wrapping_add(1984),
            max_props,
            // The landscape's own plants in natural places.
            species: Vec::new(),
            props: self.props.clone(),
            ..ScatterConfig::default()
        });

        LandscapeConfig {
            archetype: self.archetype,
            width: tiles_x * 8 + 1,
            height: tiles_y * 8 + 1,
            world_min,
            world_max,
            base_z: 0.0,
            amplitude_hu,
            seed: self.seed,
            tiles_x,
            tiles_y,
            terrain_material,
            erosion: ErosionConfig {
                seed: self.seed,
                droplets: self.erosion_droplets.min(6000),
                ..ErosionConfig::default()
            },
            cliff_overhangs: self.cliff_overhangs,
            cliff_overhang_depth_hu: self.cliff_overhang_depth_hu.clamp(0.0, 96.0),
            corridors,
            pockets,
            custom_heightmap: self.custom_heightmap.clone(),
            scatter,
            auto_foundation_structures: self.auto_foundation_structures,
            collar_width_hu: self.collar_width_hu.clamp(32.0, 256.0),
            synthesize_textures: self.synthesize_textures,
            rim_z: None,
        }
    }

    /// Deterministically advances `seed` using SplitMix64 mixing for the "Random" button.
    pub fn randomize_seed(&mut self) {
        let mut x = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.seed = (x ^ (x >> 31)) % 1_000_000;
    }
}

/// Actions emitted by the inline "Landschaft einfügen" sheet, Build card, and Quick Search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiAction52 {
    ToggleLandscapeSheet,
    InsertLandscape,
    PickCustomHeightmap,
    ClearCustomHeightmap,
    /// Bring the terrain of the map to the loaded picture instead of adding a landscape.
    ReshapeTerrain,
    ExportHeightmap,
    StitchTerrainToStructures,
}

/// Resolves a Paket 5.2 Quick Search sentinel `target_id` into its [`UiAction52`].
pub fn action52_from_search_id(id: &str) -> Option<UiAction52> {
    match id {
        SEARCH_TOGGLE_LANDSCAPE_ID => Some(UiAction52::ToggleLandscapeSheet),
        SEARCH_STITCH_TERRAIN_ID => Some(UiAction52::StitchTerrainToStructures),
        _ => None,
    }
}

/// Localized display label for a [`LandscapeArchetype`] (Ubuntu-Light safe umlauts).
pub const fn archetype_label(archetype: LandscapeArchetype, lang: Lang) -> &'static str {
    match (archetype, lang) {
        (LandscapeArchetype::Canyon, _) => "Canyon",
        (LandscapeArchetype::Coast, Lang::De) => "Küste",
        (LandscapeArchetype::Coast, Lang::En) => "Coast",
        (LandscapeArchetype::Islands, Lang::De) => "Inseln",
        (LandscapeArchetype::Islands, Lang::En) => "Islands",
        (LandscapeArchetype::Highlands, Lang::De) => "Hochland",
        (LandscapeArchetype::Highlands, Lang::En) => "Highlands",
        (LandscapeArchetype::Mesa, _) => "Mesa",
        (LandscapeArchetype::MountainFortress, Lang::De) => "Bergfestung",
        (LandscapeArchetype::MountainFortress, Lang::En) => "Mountain Fortress",
    }
}

#[cfg(test)]
mod tests {
    use omni_session::PropAmount;

    use super::*;

    #[test]
    fn landscape_config_matches_defaults_and_toggles() {
        let mut st = LandscapeGenState::default();
        assert_eq!(
            (st.archetype, st.seed, st.tiles_per_side),
            (LandscapeArchetype::Highlands, 42, 4)
        );
        assert_eq!(
            (st.world_span_hu, st.amplitude_hu, st.erosion_droplets),
            (4096.0, 448.0, 1800)
        );
        assert!(st.cliff_overhangs && st.add_corridors && st.add_pockets);
        assert!(st.auto_foundation_structures && !st.synthesize_textures);

        let cfg = st.to_landscape_config("", None);
        assert!(cfg.pockets.len() >= 6, "two bases and resources");
        assert!(!cfg.corridors.is_empty());
        assert!(cfg.scatter.is_some());
        assert_eq!(cfg.world_max.x - cfg.world_min.x, 4096.0);

        let area = Some((DVec2::new(-4096.0, -8192.0), DVec2::new(4096.0, 8192.0)));
        let whole = st.to_landscape_config("", area);
        assert_eq!((whole.world_min.y, whole.world_max.x), (-8192.0, 4096.0));
        assert_eq!((whole.tiles_x, whole.tiles_y), (16, 32));
        st.whole_map = false;
        assert_eq!(st.to_landscape_config("", area), cfg);

        st.add_corridors = false;
        st.add_pockets = false;
        st.props = GroundProps::of_amount(PropAmount::None);
        let bare = st.to_landscape_config("nature/blenddirtgrass001a", None);
        assert!(bare.corridors.is_empty() && bare.pockets.is_empty() && bare.scatter.is_none());
        assert_eq!(bare.terrain_material, "nature/blenddirtgrass001a");
    }
}
