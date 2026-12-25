//! Curated VPK-safe Empires biome & base-dressing static-prop catalogs (`Paket 5.3`).
//!
//! All entries are audited safe models (zero `lighttree04*`, zero `palms/palm01..04.mdl`,
//! zero `rockcliff_cluster*` skin 0).

use serde::{Deserialize, Serialize};

use crate::empires_rules::{is_foliage_model, normalize_model_path};

pub(crate) type PropRow = (&'static str, i32, f64);

pub(crate) const NO_VPHYSICS: &[&str] = &[
    "models/common/props_foliage/lake/rockmedium_varc.mdl",
    "models/common/props_foliage/lake/fence.mdl",
];

/// Returns `true` for stock models shipped without a `.phy` vphysics collision mesh
/// (must use `solid "2"`/`"0"` rather than `solid "6"` to avoid Source runtime console errors).
pub fn model_lacks_vphysics(model: &str) -> bool {
    let norm = normalize_model_path(model);
    NO_VPHYSICS.contains(&norm.as_str())
}

pub(crate) const BASE_PROPS_BE: &[PropRow] = &[
    ("models/common/props_general/concretebarrier.mdl", 0, 72.0),
    ("models/props/czechhedgehog.mdl", 0, 56.0),
    ("models/imperial/props/imp_crate1.mdl", 0, 48.0),
    ("models/imperial/props/imp_crate2.mdl", 0, 48.0),
    ("models/props/pallet.mdl", 0, 48.0),
];

pub(crate) const BASE_PROPS_NF: &[PropRow] = &[
    ("models/common/props_general/concretebarrier.mdl", 0, 72.0),
    (
        "models/common/props_urban/roadblocks/roadblock01a.mdl",
        0,
        84.0,
    ),
    ("models/nf/props/nf_crate01.mdl", 0, 48.0),
    ("models/nf/props/nf_barrel01.mdl", 0, 32.0),
    ("models/props/pallet.mdl", 0, 48.0),
];

/// Curated VPK-safe Empires biome dressing palettes (zero banned models or `rockcliff` skin 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiomeDressingKind {
    Alpine,
    Canyon,
    Coast,
    Islands,
    Mesa,
    MountainFortress,
}

impl BiomeDressingKind {
    pub const ALL: [Self; 6] = [
        Self::Alpine,
        Self::Canyon,
        Self::Coast,
        Self::Islands,
        Self::Mesa,
        Self::MountainFortress,
    ];

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Alpine => "Alpine Highlands",
            Self::Canyon => "Temperate Canyon",
            Self::Coast => "Maritime Coast",
            Self::Islands => "Tropical Islands",
            Self::Mesa => "Arid Mesa",
            Self::MountainFortress => "Mountain Fortress",
        }
    }

    pub const fn label_de(self) -> &'static str {
        match self {
            Self::Alpine => "Alpen-Hochland",
            Self::Canyon => "Gemäßigter Canyon",
            Self::Coast => "Meeresküste",
            Self::Islands => "Tropische Inseln",
            Self::Mesa => "Trockene Mesa",
            Self::MountainFortress => "Bergfestung",
        }
    }

    /// Audited models of this biome as `(model, skin, radius in HU)`.
    pub fn palette(self) -> [(&'static str, i32, f64); 5] {
        self.palette_indices().map(|i| BIOME_CATALOG[i])
    }

    pub(crate) fn palette_indices(self) -> [usize; 5] {
        match self {
            Self::Alpine => [0, 1, 2, 10, 13],
            Self::Canyon => [3, 6, 9, 17, 15],
            Self::Coast => [7, 8, 19, 11, 14],
            Self::Islands => [18, 19, 12, 10, 20],
            Self::Mesa => [4, 21, 13, 16, 9],
            Self::MountainFortress => [5, 22, 23, 14, 11],
        }
    }
}

/// Restricts sprayed props to plants or rocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SprayKind {
    #[default]
    All,
    Trees,
    Rocks,
}

impl SprayKind {
    /// Whether `model` is of this kind; [`SprayKind::All`] means any plant or rock.
    pub fn includes(self, model: &str) -> bool {
        let plant = is_foliage_model(model);
        let rock = !plant && model.to_ascii_lowercase().contains("rock");
        match self {
            Self::All => plant || rock,
            Self::Trees => plant,
            Self::Rocks => rock,
        }
    }

    pub(crate) const fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }
}

pub(crate) const BIOME_CATALOG: &[PropRow] = &[
    (
        "models/custom/rappe/props_foliage/trees/rappe_fir01.mdl",
        0,
        138.0,
    ),
    (
        "models/custom/rappe/props_foliage/trees/rappe_fir03.mdl",
        0,
        221.0,
    ),
    (
        "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl",
        0,
        233.0,
    ),
    (
        "models/custom/rappe/props_foliage/trees/rappe_pine02.mdl",
        0,
        190.0,
    ),
    (
        "models/custom/rappe/props_foliage/trees/rappe_pine_dead.mdl",
        0,
        160.0,
    ),
    (
        "models/custom/rappe/props_foliage/trees/rappe_fir02.mdl",
        0,
        80.0,
    ),
    (
        "models/common/props_foliage/trees/tree_orex_static.mdl",
        0,
        210.0,
    ),
    (
        "models/common/props_foliage/trees/tree_orex_static.mdl",
        1,
        210.0,
    ),
    ("models/common/props_foliage/trees/poplar01a.mdl", 0, 130.0),
    ("models/common/props_foliage/shrubs/bigbush2a.mdl", 0, 64.0),
    ("models/common/props_foliage/lake/busha.mdl", 0, 56.0),
    ("models/common/props_foliage/lake/bushb.mdl", 0, 56.0),
    ("models/common/props_foliage/lake/ferna.mdl", 0, 48.0),
    (
        "models/common/props_foliage/misc/rock_large_000.mdl",
        0,
        236.0,
    ),
    ("models/canyonrocks/rockcliff_cluster03b.mdl", 3, 162.0),
    (
        "models/common/props_foliage/lake/rockmedium_vara.mdl",
        0,
        75.0,
    ),
    (
        "models/common/props_foliage/lake/rockmedium_varb.mdl",
        0,
        75.0,
    ),
    ("models/canyonrocks/rockcliff_cluster02a.mdl", 2, 303.0),
    ("models/common/props_foliage/trees/palm01a.mdl", 0, 150.0),
    ("models/common/props_foliage/trees/palm02a.mdl", 0, 140.0),
    ("models/canyonrocks/rockcliff_cluster03c.mdl", 3, 162.0),
    ("models/canyonrocks/rockcliff_cluster02b.mdl", 2, 286.0),
    (
        "models/custom/rappe/props_foliage/trees/rappe_fir04.mdl",
        0,
        129.0,
    ),
    ("models/canyonrocks/rockcliff_cluster02a.mdl", 3, 303.0),
];
