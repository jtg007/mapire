//! What a starting map can be: ground, size, sky and terrain seed.

use omni_source::AtmospherePreset;
use omni_terrain::{GroundProps, LandscapeArchetype, PropAmount};
use serde::{Deserialize, Serialize};

/// Ground of a starting map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StarterGround {
    Flat,
    Landscape(LandscapeArchetype),
}

impl StarterGround {
    pub const ALL: [Self; 7] = [
        Self::Flat,
        Self::Landscape(LandscapeArchetype::Highlands),
        Self::Landscape(LandscapeArchetype::Canyon),
        Self::Landscape(LandscapeArchetype::Coast),
        Self::Landscape(LandscapeArchetype::Islands),
        Self::Landscape(LandscapeArchetype::Mesa),
        Self::Landscape(LandscapeArchetype::MountainFortress),
    ];

    /// Stable name used on the command line and over MCP.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Landscape(LandscapeArchetype::Highlands) => "highlands",
            Self::Landscape(LandscapeArchetype::Canyon) => "canyon",
            Self::Landscape(LandscapeArchetype::Coast) => "coast",
            Self::Landscape(LandscapeArchetype::Islands) => "islands",
            Self::Landscape(LandscapeArchetype::Mesa) => "mesa",
            Self::Landscape(LandscapeArchetype::MountainFortress) => "fortress",
        }
    }

    /// Edge length of a map with this ground.
    pub const fn span_hu(self, size: StarterSize) -> f64 {
        match (self, size) {
            (Self::Flat, StarterSize::Small) => 8192.0,
            (Self::Flat, StarterSize::Medium) | (_, StarterSize::Small) => 12_288.0,
            (Self::Flat, StarterSize::Large) | (_, StarterSize::Medium) => 16_384.0,
            (_, StarterSize::Large) => 20_480.0,
            (Self::Flat, StarterSize::Huge) => 24_576.0,
            (_, StarterSize::Huge) => 26_624.0,
        }
    }

    /// Size that suits this ground best and is preselected for it.
    pub const fn suggested_size(self) -> StarterSize {
        match self {
            Self::Flat => StarterSize::Small,
            Self::Landscape(_) => StarterSize::Large,
        }
    }

    /// Sky that matches the landscape; the flat arena keeps the neutral day of `starter.toml`.
    pub const fn matching_sky(self) -> Option<AtmospherePreset> {
        match self {
            Self::Flat => None,
            Self::Landscape(a) => Some(match a {
                LandscapeArchetype::Mesa => AtmospherePreset::DesertSun,
                LandscapeArchetype::Highlands => AtmospherePreset::OvercastTactical,
                _ => AtmospherePreset::AlpineNoon,
            }),
        }
    }
}

/// Edge length of a starting map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StarterSize {
    Small,
    Medium,
    Large,
    Huge,
}

impl StarterSize {
    pub const ALL: [Self; 4] = [Self::Small, Self::Medium, Self::Large, Self::Huge];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
            Self::Huge => "huge",
        }
    }

    /// Displacement tiles per side of a landscape: 512 HU to 832 HU per tile, so valleys and
    /// cliffs stay crisp and even the largest map is far below the limit of 2048 displacements.
    pub(crate) const fn tiles(self) -> usize {
        match self {
            Self::Small => 24,
            _ => 32,
        }
    }

    /// Height of the mountains.
    pub(crate) const fn terrain_height_hu(self) -> f64 {
        match self {
            Self::Small => 960.0,
            Self::Medium => 1152.0,
            Self::Large => 1344.0,
            Self::Huge => 1536.0,
        }
    }
}

/// Complete choice for one starting map. The same options always give the same map.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StarterOptions {
    pub ground: StarterGround,
    pub size: StarterSize,
    /// `None` uses the sky that matches the ground.
    pub sky: Option<AtmospherePreset>,
    /// Different seeds shape the same landscape differently; the flat arena ignores it.
    pub seed: u64,
    /// Amounts of plants and rocks on landscapes.
    pub props: GroundProps,
}

impl Default for StarterOptions {
    fn default() -> Self {
        Self {
            ground: StarterGround::Flat,
            size: StarterSize::Small,
            sky: None,
            seed: 7,
            props: GroundProps::default(),
        }
    }
}

const SKY_SLUGS: [(&str, AtmospherePreset); 4] = [
    ("noon", AtmospherePreset::AlpineNoon),
    ("overcast", AtmospherePreset::OvercastTactical),
    ("dusk", AtmospherePreset::DuskAssault),
    ("desert", AtmospherePreset::DesertSun),
];

fn set_amount(props: &mut GroundProps, what: &str, amount: &str) -> Result<(), String> {
    let amount = PropAmount::ALL
        .into_iter()
        .find(|a| a.slug() == amount)
        .ok_or_else(|| format!("unknown amount `{amount}` (use none, few, normal or many)"))?;
    match what {
        "props" => props.set_all(amount),
        "trees" => props.trees.amount = amount,
        "bushes" => props.bushes.amount = amount,
        "rocks" => props.rocks.amount = amount,
        "beach" => props.beach.amount = amount,
        _ => {
            return Err(format!(
                "unknown starting map option `{what}` (use props, trees, bushes, rocks or beach)"
            ));
        }
    }
    Ok(())
}

impl StarterOptions {
    /// Edge length of the map. Landscapes need more room than the flat arena, because mountains
    /// take part of it; the largest one is as big as the largest official Empires maps.
    pub const fn span_hu(&self) -> f64 {
        self.ground.span_hu(self.size)
    }

    /// Parses `ground[:size][:sky][:seed]`, for example `islands:large:dusk:42`.
    /// The parts after the ground may come in any order. `props=few`, `trees=none`, `bushes=many`,
    /// `rocks=few` and `beach=none` change how much stands around.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut parts = spec.split(':').map(|p| p.trim().to_ascii_lowercase());
        let first = parts.next().unwrap_or_default();
        let ground = match first.as_str() {
            "alpine" | "mountain_fortress" => {
                StarterGround::Landscape(LandscapeArchetype::MountainFortress)
            }
            _ => StarterGround::ALL
                .into_iter()
                .find(|g| g.slug() == first)
                .ok_or_else(|| {
                    let all: Vec<_> = StarterGround::ALL.iter().map(|g| g.slug()).collect();
                    format!(
                        "unknown starting map `{first}` (use {}, alpine)",
                        all.join(", ")
                    )
                })?,
        };
        let mut opts = Self {
            ground,
            size: ground.suggested_size(),
            ..Self::default()
        };
        for part in parts {
            if let Some(size) = StarterSize::ALL.into_iter().find(|s| s.slug() == part) {
                opts.size = size;
            } else if let Some((_, sky)) = SKY_SLUGS.iter().find(|(n, _)| *n == part) {
                opts.sky = Some(*sky);
            } else if let Some((what, amount)) = part.split_once('=') {
                set_amount(&mut opts.props, what, amount)?;
            } else if let Ok(seed) = part.parse() {
                opts.seed = seed;
            } else {
                return Err(format!(
                    "unknown starting map option `{part}` (use small, medium, large, huge, noon, \
                     overcast, dusk, desert or a seed number)"
                ));
            }
        }
        Ok(opts)
    }
}
