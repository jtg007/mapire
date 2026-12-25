//! The six Empires landscapes and their default route networks.
//!
//! Terrain shaping lives in [`crate::battlefield`]; it uses only algebraic `f64` operations, so
//! Linux and Windows produce bit-for-bit identical `blake3` heightfield digests.

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::battlefield::{NetworkRequest, RouteNetwork, plan_route_network, shape_battlefield};
use crate::erosion::ErosionConfig;
use crate::heightfield::HeightField;
use crate::tex_synth::SynthTexturePreset;

/// Macro landscape archetype for deterministic Empires battlefield generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LandscapeArchetype {
    Canyon,
    Coast,
    Islands,
    Highlands,
    Mesa,
    MountainFortress,
}

impl LandscapeArchetype {
    pub const ALL: [Self; 6] = [
        Self::Canyon,
        Self::Coast,
        Self::Islands,
        Self::Highlands,
        Self::Mesa,
        Self::MountainFortress,
    ];

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Canyon => "Canyon",
            Self::Coast => "Coast",
            Self::Islands => "Islands",
            Self::Highlands => "Highlands",
            Self::Mesa => "Mesa",
            Self::MountainFortress => "Mountain Fortress",
        }
    }

    pub fn label_de(self) -> &'static str {
        match self {
            Self::Canyon => "Schlucht",
            Self::Coast => "Küste",
            Self::Islands => "Inseln",
            Self::Highlands => "Hochland",
            Self::Mesa => "Tafelberg",
            Self::MountainFortress => "Bergfestung",
        }
    }

    /// Main ground material. A landscape with this material is painted with its whole
    /// [`crate::GroundSet`] (rock, tracks, sand, snow); any other material covers all tiles.
    pub fn default_material(self) -> &'static str {
        self.ground_set().rock
    }

    /// Whether the landscape has a sea at [`crate::LandscapeConfig::shore_z`].
    pub const fn has_sea(self) -> bool {
        matches!(self, Self::Coast | Self::Islands)
    }

    pub fn default_synth_preset(self) -> SynthTexturePreset {
        match self {
            Self::Canyon => SynthTexturePreset::CanyonSandstone,
            Self::Coast => SynthTexturePreset::CoastSandGrass,
            Self::Islands => SynthTexturePreset::IslandTropical,
            Self::Highlands => SynthTexturePreset::AlpineGrassRock,
            Self::Mesa => SynthTexturePreset::MesaTerracotta,
            Self::MountainFortress => SynthTexturePreset::FortressAlpineGranite,
        }
    }
}

/// Generates the terrain of `archetype` around its default routes and pads.
#[allow(clippy::too_many_arguments)]
pub fn generate_archetype_heightfield(
    archetype: LandscapeArchetype,
    width: usize,
    height: usize,
    world_min: DVec2,
    world_max: DVec2,
    base_z: f64,
    amplitude_hu: f64,
    seed: u64,
) -> HeightField {
    let mut hf = HeightField::flat(width, height, world_min, world_max, base_z);
    if amplitude_hu.abs() < 1.0 {
        return hf;
    }
    let network = default_network(archetype, world_min, world_max, base_z, amplitude_hu, seed);
    let erosion = ErosionConfig {
        seed,
        droplets: 0,
        ..ErosionConfig::default()
    };
    shape_battlefield(
        &mut hf,
        archetype,
        amplitude_hu,
        seed,
        &network.corridors(),
        &network.pockets(),
        &erosion,
        false,
    );
    hf
}

/// Route network for a landscape of any size: corner bases, resource points and tank routes.
pub fn default_network(
    archetype: LandscapeArchetype,
    world_min: DVec2,
    world_max: DVec2,
    base_z: f64,
    amplitude_hu: f64,
    seed: u64,
) -> RouteNetwork {
    let reach = ((world_max - world_min) * 0.5).min_element().max(128.0);
    plan_route_network(&NetworkRequest {
        archetype,
        world_min,
        world_max,
        base_z,
        amplitude_hu,
        seed,
        base_radius_hu: (reach * 0.17).clamp(96.0, 1600.0),
        resource_radius_hu: (reach * 0.055).clamp(64.0, 512.0),
    })
}
