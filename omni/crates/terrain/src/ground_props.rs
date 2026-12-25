//! What the landscape generator places on its own: trees, bushes, rocks and things on the beach.
//! Every landscape has its usual models; the user can change the amounts and pick other models.

use serde::{Deserialize, Serialize};

use crate::archetypes::LandscapeArchetype;

/// How much of something the generator places.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropAmount {
    None,
    Few,
    #[default]
    Normal,
    Many,
}

impl PropAmount {
    pub const ALL: [Self; 4] = [Self::None, Self::Few, Self::Normal, Self::Many];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Few => "few",
            Self::Normal => "normal",
            Self::Many => "many",
        }
    }

    pub(crate) const fn factor(self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Few => 0.3,
            Self::Normal => 1.0,
            Self::Many => 1.8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropKind {
    Trees,
    Bushes,
    Rocks,
    /// Palms, driftwood and the like along the shore.
    Beach,
}

impl PropKind {
    pub const ALL: [Self; 4] = [Self::Trees, Self::Bushes, Self::Rocks, Self::Beach];
}

/// One model that the generator may place.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundProp {
    pub model: String,
    #[serde(default)]
    pub skin: i32,
    /// Bounding radius seen from above.
    pub radius_hu: u32,
}

/// Amount and models of one kind.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PropPick {
    pub amount: PropAmount,
    /// Empty: the usual models of the landscape.
    pub models: Vec<GroundProp>,
}

/// Everything that the generator places on its own.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GroundProps {
    pub trees: PropPick,
    pub bushes: PropPick,
    pub rocks: PropPick,
    pub beach: PropPick,
}

impl GroundProps {
    pub fn of_amount(amount: PropAmount) -> Self {
        let mut props = Self::default();
        props.set_all(amount);
        props
    }

    pub fn set_all(&mut self, amount: PropAmount) {
        for kind in PropKind::ALL {
            self.get_mut(kind).amount = amount;
        }
    }

    pub const fn get(&self, kind: PropKind) -> &PropPick {
        match kind {
            PropKind::Trees => &self.trees,
            PropKind::Bushes => &self.bushes,
            PropKind::Rocks => &self.rocks,
            PropKind::Beach => &self.beach,
        }
    }

    pub const fn get_mut(&mut self, kind: PropKind) -> &mut PropPick {
        match kind {
            PropKind::Trees => &mut self.trees,
            PropKind::Bushes => &mut self.bushes,
            PropKind::Rocks => &mut self.rocks,
            PropKind::Beach => &mut self.beach,
        }
    }

    pub fn is_bare(&self) -> bool {
        PropKind::ALL
            .into_iter()
            .all(|k| self.get(k).amount == PropAmount::None)
    }

    /// Whoever asks for many gets more than usual, even where a large map is already full.
    pub(crate) fn limit(&self, usual: usize) -> usize {
        let many = |k| self.get(k).amount == PropAmount::Many;
        if PropKind::ALL.into_iter().any(many) {
            usual * 3 / 2
        } else {
            usual
        }
    }

    /// Models that crash the game or look broken in it.
    pub(crate) fn check(&self) -> Result<(), String> {
        for prop in PropKind::ALL.into_iter().flat_map(|k| &self.get(k).models) {
            if let Some(reason) = omni_map::check_banned_static_prop(&prop.model, prop.skin) {
                return Err(reason);
            }
        }
        Ok(())
    }
}

/// The models that belong to a landscape, each once.
pub fn usual_props(archetype: LandscapeArchetype, kind: PropKind) -> Vec<GroundProp> {
    let usual = usual(archetype);
    let lists: &[&[Model<'static>]] = match kind {
        PropKind::Trees => &[usual.trees, usual.grove],
        PropKind::Bushes => &[usual.shrubs],
        PropKind::Rocks => &[usual.rocks],
        PropKind::Beach => &[usual.beach],
    };
    collect(lists.iter().copied().flatten())
}

/// All models that suit a kind, whatever the landscape.
pub fn known_props(kind: PropKind) -> Vec<GroundProp> {
    let models: &[Model<'static>] = match kind {
        PropKind::Trees => &[
            FIR1, FIR2, FIR3, FIR4, PINE1, PINE2, DEAD_PINE, POPLAR, OREX_A, OREX_B, PALM_A,
            PALM_B, PALM_GROUP, PALM_LOW, PALM_LOW_B,
        ],
        PropKind::Bushes => &[
            BUSH_A,
            BUSH_C,
            BIG_BUSH,
            FERN_A,
            FERN_B,
            JUNGLE_FERN,
            DESERT_BUSH,
        ],
        PropKind::Rocks => &[
            CLIFF_1, CLIFF_2, CLIFF_3, CLIFF_4, CLIFF_5, BOULDER_A, BOULDER_B, STONE_A, STONE_B,
        ],
        PropKind::Beach => &[
            DRIFTWOOD, DRIFT_PILE, STONE_A, STONE_B, PALM_A, PALM_B, PALM_LOW, PALM_LOW_B,
        ],
    };
    collect(models.iter())
}

fn collect<'a>(models: impl Iterator<Item = &'a Model<'static>>) -> Vec<GroundProp> {
    let mut out: Vec<GroundProp> = Vec::new();
    for &(model, skin, radius) in models {
        let prop = GroundProp {
            model: model.to_owned(),
            skin,
            radius_hu: radius as u32,
        };
        if !out.contains(&prop) {
            out.push(prop);
        }
    }
    out
}

/// The models in use, the user's choice or the usual ones.
pub(crate) struct Kit<'a> {
    pub trees: Vec<Model<'a>>,
    pub grove: Vec<Model<'a>>,
    pub shrubs: Vec<Model<'a>>,
    /// From large to small.
    pub rocks: Vec<Model<'a>>,
    pub beach: Vec<Model<'a>>,
    pub forest: f64,
}

impl<'a> Kit<'a> {
    pub fn of(archetype: LandscapeArchetype, props: &'a GroundProps) -> Self {
        let usual = usual(archetype);
        let take = |pick: &'a PropPick, usual: &'static [Model<'static>]| -> Vec<Model<'a>> {
            if pick.models.is_empty() {
                return usual.to_vec();
            }
            let models = pick.models.iter();
            models
                .map(|m| (m.model.as_str(), m.skin, f64::from(m.radius_hu)))
                .collect()
        };
        let mut rocks = take(&props.rocks, usual.rocks);
        if !props.rocks.models.is_empty() {
            rocks.sort_by(|a, b| b.2.total_cmp(&a.2));
        }
        Self {
            trees: take(&props.trees, usual.trees),
            grove: take(&props.trees, usual.grove),
            shrubs: take(&props.bushes, usual.shrubs),
            rocks,
            beach: take(&props.beach, usual.beach),
            forest: usual.forest,
        }
    }

    /// One of the two smallest rocks.
    pub fn small_rock(&self, second: bool) -> Model<'a> {
        let n = self.rocks.len();
        self.rocks[n - 1 - usize::from(second && n > 1)]
    }
}

/// One model with skin and bounding radius.
pub(crate) type Model<'a> = (&'a str, i32, f64);

/// Plants and rocks of one landscape. All models are `$staticprop`, ship with Empires and have
/// at most about 3000 triangles (`redalder` and `hemlock` need five times as many).
struct Usual {
    trees: &'static [Model<'static>],
    /// Second stand of trees that takes over in some places.
    grove: &'static [Model<'static>],
    shrubs: &'static [Model<'static>],
    rocks: &'static [Model<'static>],
    /// Things that only lie on the beach.
    beach: &'static [Model<'static>],
    /// Share of the map covered by forest (0..1).
    forest: f64,
}

const FIR1: Model<'static> = (
    "models/custom/rappe/props_foliage/trees/rappe_fir01.mdl",
    0,
    135.0,
);
const FIR2: Model<'static> = (
    "models/custom/rappe/props_foliage/trees/rappe_fir02.mdl",
    0,
    78.0,
);
const FIR3: Model<'static> = (
    "models/custom/rappe/props_foliage/trees/rappe_fir03.mdl",
    0,
    215.0,
);
const FIR4: Model<'static> = (
    "models/custom/rappe/props_foliage/trees/rappe_fir04.mdl",
    0,
    120.0,
);
const PINE1: Model<'static> = (
    "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl",
    0,
    212.0,
);
const PINE2: Model<'static> = (
    "models/custom/rappe/props_foliage/trees/rappe_pine02.mdl",
    0,
    188.0,
);
const DEAD_PINE: Model<'static> = (
    "models/custom/rappe/props_foliage/trees/rappe_pine_dead.mdl",
    0,
    86.0,
);
const POPLAR: Model<'static> = ("models/common/props_foliage/trees/poplar01a.mdl", 0, 116.0);
const OREX_A: Model<'static> = (
    "models/common/props_foliage/trees/tree_orex_static.mdl",
    0,
    210.0,
);
const OREX_B: Model<'static> = (
    "models/common/props_foliage/trees/tree_orex_static.mdl",
    1,
    210.0,
);
const PALM_A: Model<'static> = ("models/common/props_foliage/trees/palm01a.mdl", 0, 114.0);
const PALM_B: Model<'static> = ("models/common/props_foliage/trees/palm01b.mdl", 0, 114.0);
const PALM_GROUP: Model<'static> = ("models/common/props_foliage/trees/palm01c.mdl", 0, 231.0);
const PALM_LOW: Model<'static> = ("models/common/props_foliage/trees/palm02a.mdl", 0, 82.0);
const PALM_LOW_B: Model<'static> = ("models/common/props_foliage/trees/palm02d.mdl", 0, 114.0);
const BUSH_A: Model<'static> = ("models/common/props_foliage/lake/busha.mdl", 0, 56.0);
const BUSH_C: Model<'static> = ("models/common/props_foliage/lake/bushc.mdl", 0, 43.0);
const BIG_BUSH: Model<'static> = ("models/common/props_foliage/shrubs/bigbush2a.mdl", 0, 50.0);
const FERN_A: Model<'static> = ("models/common/props_foliage/lake/ferna.mdl", 0, 42.0);
const FERN_B: Model<'static> = ("models/common/props_foliage/lake/fernb.mdl", 0, 28.0);
const JUNGLE_FERN: Model<'static> = ("models/common/props_foliage/wraybies/fern.mdl", 0, 82.0);
const DESERT_BUSH: Model<'static> = ("models/common/props_general/desert_bush.mdl", 0, 84.0);
const CLIFF_1: Model<'static> = ("models/canyonrocks/rockcliff_cluster01b.mdl", 2, 444.0);
const CLIFF_2: Model<'static> = ("models/canyonrocks/rockcliff_cluster02a.mdl", 2, 288.0);
const CLIFF_3: Model<'static> = ("models/canyonrocks/rockcliff_cluster02c.mdl", 2, 249.0);
const CLIFF_4: Model<'static> = ("models/canyonrocks/rockcliff_cluster03a.mdl", 2, 151.0);
const CLIFF_5: Model<'static> = ("models/canyonrocks/rockcliff_cluster03b.mdl", 2, 162.0);
// Not `lake/rocklarge_*`: their collision is one coarse hull into which players walk 24 HU deep
// and more from almost half of all directions.
const BOULDER_A: Model<'static> = (
    "models/common/props_foliage/misc/rock_large_000.mdl",
    0,
    236.0,
);
const BOULDER_B: Model<'static> = ("models/canyonrocks/rockcliff_cluster03b.mdl", 3, 162.0);
const STONE_A: Model<'static> = (
    "models/common/props_foliage/lake/rockmedium_vara.mdl",
    0,
    69.0,
);
const STONE_B: Model<'static> = (
    "models/common/props_foliage/lake/rockmedium_varb.mdl",
    0,
    75.0,
);
const DRIFTWOOD: Model<'static> = ("models/props_foliage/driftwood_01a.mdl", 0, 202.0);
const DRIFT_PILE: Model<'static> = ("models/props_foliage/driftwood_clump_02a.mdl", 0, 195.0);

const fn usual(archetype: LandscapeArchetype) -> Usual {
    match archetype {
        LandscapeArchetype::Canyon => Usual {
            trees: &[FIR1, FIR1, FIR4, FIR3, FIR2, PINE2],
            grove: &[POPLAR, OREX_B, OREX_A, POPLAR, FIR2],
            shrubs: &[BUSH_A, BIG_BUSH, FERN_A, FERN_B, BUSH_C],
            rocks: &[CLIFF_3, CLIFF_4, CLIFF_5, CLIFF_2, STONE_A, STONE_B],
            beach: &[],
            forest: 0.62,
        },
        LandscapeArchetype::Highlands => Usual {
            trees: &[PINE1, PINE2, FIR3, FIR1, PINE2],
            grove: &[POPLAR, OREX_A, FIR2, POPLAR],
            shrubs: &[BUSH_A, FERN_A, BIG_BUSH, BUSH_C],
            rocks: &[BOULDER_A, BOULDER_B, STONE_A, STONE_B, STONE_A],
            beach: &[],
            forest: 0.50,
        },
        LandscapeArchetype::MountainFortress => Usual {
            trees: &[FIR3, FIR1, FIR4, FIR3, FIR2],
            grove: &[PINE1, FIR3, PINE2, DEAD_PINE],
            shrubs: &[FERN_A, BUSH_A, FERN_B],
            rocks: &[BOULDER_A, BOULDER_B, STONE_A, STONE_B],
            beach: &[],
            forest: 0.58,
        },
        LandscapeArchetype::Coast => Usual {
            trees: &[PINE2, FIR1, PINE1, FIR4],
            grove: &[POPLAR, OREX_A, OREX_B, POPLAR],
            shrubs: &[BIG_BUSH, BUSH_A, FERN_A, BUSH_C],
            rocks: &[BOULDER_B, STONE_A, STONE_B, BOULDER_A],
            beach: &[DRIFTWOOD, STONE_A, DRIFT_PILE, STONE_B],
            forest: 0.52,
        },
        LandscapeArchetype::Islands => Usual {
            trees: &[PALM_A, PALM_B, PALM_GROUP, PALM_LOW, PALM_LOW_B],
            grove: &[PALM_LOW, PALM_LOW_B, PALM_A, JUNGLE_FERN],
            shrubs: &[JUNGLE_FERN, BIG_BUSH, FERN_A, BUSH_A],
            rocks: &[BOULDER_B, STONE_A, STONE_B, BOULDER_A],
            beach: &[PALM_A, DRIFTWOOD, PALM_LOW, STONE_A, PALM_B],
            forest: 0.60,
        },
        LandscapeArchetype::Mesa => Usual {
            trees: &[DESERT_BUSH, DEAD_PINE, DESERT_BUSH, BIG_BUSH],
            grove: &[DESERT_BUSH, DESERT_BUSH, BUSH_A],
            shrubs: &[DESERT_BUSH, BUSH_C, BIG_BUSH],
            rocks: &[CLIFF_1, CLIFF_2, CLIFF_4, CLIFF_5, STONE_A, STONE_B],
            beach: &[],
            forest: 0.26,
        },
    }
}
