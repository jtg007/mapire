//! Pure, filesystem-free Empires 2.39 domain rules and cross-crate check context types.
//!
//! Centralizes banned static-prop rules, `rockcliff_cluster*` `$ssbump` skin safety,
//! false-positive-scrubbed foliage detection, mandatory VRAD `-StaticPropPolys` flags,
//! and monotonic 4-tier prop fade distances so `source`, `checks`, `terrain`, and `app`
//! never drift apart.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use serde::{Deserialize, Serialize};

/// Audited model path substrings unconditionally banned as `prop_static` in Empires.
/// Mirrors `omni/games/empires/banned_models.toml` (verified by cross-crate unit test).
pub const BANNED_STATIC_MODEL_SUBSTRINGS: &[&str] = &[
    "lighttree04a",
    "lighttree04b",
    "lighttree04c",
    "palms/palm01.mdl",
    "palms/palm02.mdl",
    "palms/palm03.mdl",
    "palms/palm04.mdl",
    "imp_crateammo",
    "lake/spruce_",
    "shrubs/bigbush1a",
];

/// Audited safe skin index for `rockcliff_cluster*` (`skin 0` uses broken `$ssbump`).
pub const ROCKCLIFF_SAFE_SKIN: i32 = 2;
/// Correctly lit skin whose colour is closest to skin 0; keeps the look of old maps.
pub const ROCKCLIFF_LOOKALIKE_SKIN: i32 = 1;

/// Mandatory VRAD `-StaticPropPolys` key-value pairs required on all foliage static props.
pub const FOLIAGE_VRAD_FLAGS: [(&str, &str); 2] =
    [("disableselfshadowing", "1"), ("ignorenormals", "1")];

const FOLIAGE_FALSE_POSITIVES: &[&str] = &[
    "alpine",
    "street",
    "napalm",
    "ambush",
    "inferno",
    "grasshopper",
    "hedgehog",
    "cloak",
    "soak",
];

const FOLIAGE_EXCLUSIONS: &[&str] = &["rock", "cliff", "cabin", "boat", "bridge", "building"];

const FOLIAGE_KEYWORDS: &[&str] = &[
    "props_foliage",
    "/trees/",
    "tree",
    "foliage",
    "bush",
    "shrub",
    "fern",
    "grass",
    "leaf",
    "conifer",
    "pine",
    "spruce",
    "cedar",
    "birch",
    "larch",
    "oak",
    "cypress",
    "hedge",
    "palm",
    "canopy",
];

const SILHOUETTE_PROP_TOKENS: &[&str] = &[
    "rockcliff_cluster",
    "cliff_rock",
    "cliffwall",
    "mountain",
    "tun_cap",
    "tunnel_cap",
];

/// Normalizes a Source model path (`\` -> `/`, trimmed, ASCII lowercase).
pub fn normalize_model_path(model_path: &str) -> String {
    model_path.trim().replace('\\', "/").to_ascii_lowercase()
}

/// Returns `true` when `model_path` is a `rockcliff_cluster*` model using banned `$ssbump` skin 0.
pub fn is_rockcliff_cluster_skin0(model_path: &str, skin: i32) -> bool {
    skin == 0 && normalize_model_path(model_path).contains("rockcliff_cluster")
}

/// Returns `Some(reason)` if `(model_path, skin)` violates Empires' audited `prop_static` bans.
pub fn check_banned_static_prop(model_path: &str, skin: i32) -> Option<String> {
    let norm = normalize_model_path(model_path);
    // Catch `palms/palm01..04` even if caller omitted `.mdl`.
    let norm_with_ext = if norm.ends_with(".mdl") {
        norm.clone()
    } else {
        format!("{norm}.mdl")
    };
    for &pat in BANNED_STATIC_MODEL_SUBSTRINGS {
        if norm.contains(pat) || norm_with_ext.contains(pat) {
            return Some(format!(
                "model `{model_path}` matches banned Empires static-prop pattern `{pat}`"
            ));
        }
    }
    if norm.contains("rockcliff_cluster") && skin == 0 {
        return Some(format!(
            "model `{model_path}` with skin 0 is banned ($ssbump skin 0 renders broken under VRAD -StaticPropPolys; use skin {ROCKCLIFF_SAFE_SKIN})"
        ));
    }
    None
}

/// A model of the same kind and size that works, for banned models that have one.
pub fn healthy_twin_of_banned_model(model_path: &str) -> Option<String> {
    const TWINS: &[(&str, &str)] = &[
        ("lighttree04a", "lighttree04d"),
        ("lighttree04b", "lighttree04d"),
        ("lighttree04c", "lighttree04d"),
        ("shrubs/bigbush1a", "shrubs/bigbush2a"),
    ];
    let model = normalize_model_path(model_path);
    let (bad, good) = TWINS.iter().find(|(bad, _)| model.contains(bad))?;
    Some(model.replace(bad, good))
}

/// Convenience boolean wrapper around [`check_banned_static_prop`].
pub fn is_banned_static_prop(model_path: &str, skin: i32) -> bool {
    check_banned_static_prop(model_path, skin).is_some()
}

/// Returns the audited safe default skin for `model_path` (`2` for `rockcliff_cluster*`, else `0`).
pub fn safe_default_skin_for_model(model_path: &str) -> i32 {
    if normalize_model_path(model_path).contains("rockcliff_cluster") {
        ROCKCLIFF_SAFE_SKIN
    } else {
        0
    }
}

/// Returns `true` when `model_path` is a foliage model requiring `disableselfshadowing=1`
/// and `ignorenormals=1` under VRAD `-StaticPropPolys`.
///
/// Scrubs substring false positives (`alpine` -> `pine`, `street` -> `tree`, `ambush` -> `bush`,
/// `cloak` -> `oak`, `grasshopper` -> `grass`) and excludes structural/rock paths.
pub fn is_foliage_model(model_path: &str) -> bool {
    let mut scrubbed = normalize_model_path(model_path);
    if FOLIAGE_EXCLUSIONS.iter().any(|ex| scrubbed.contains(ex)) {
        return false;
    }
    for fp in FOLIAGE_FALSE_POSITIVES {
        if scrubbed.contains(fp) {
            scrubbed = scrubbed.replace(fp, "_");
        }
    }
    FOLIAGE_KEYWORDS.iter().any(|kw| scrubbed.contains(kw))
}

/// Strictly monotonic 4-tier static-prop `(fademindist, fademaxdist)` in Hammer Units
/// ordered by approximate bounding radius / diagonal extent.
pub const fn four_tier_fade_distances(radius_hu: f64) -> (u32, u32) {
    // Railings, stairs and crates vanished in plain sight with the older, shorter values.
    if radius_hu < 96.0 {
        (3_500, 5_000)
    } else if radius_hu < 180.0 {
        (6_000, 9_000)
    } else if radius_hu < 260.0 {
        (8_500, 12_000)
    } else if radius_hu < 520.0 {
        (10_000, 17_000)
    } else {
        (13_000, 22_500)
    }
}

/// Fade distances of a tree with this radius.
pub const fn tree_fade_distances(radius_hu: f64) -> (u32, u32) {
    let (fade_min, fade_max) = four_tier_fade_distances(radius_hu);
    (fade_min * 9 / 5, fade_max * 9 / 5)
}

/// Model-aware Empires fade distance recommendation returning `(fademindist, fademaxdist)`:
/// - Massive terrain silhouettes (`rockcliff_cluster*`, etc.) return `(-1, 0)` (never pop).
/// - Trees stay visible longer, because forests close the horizon ([`tree_fade_distances`]).
/// - Small foliage (`< 180 HU`) uses aggressive `(2500, 3500)` culling.
/// - All other props follow [`four_tier_fade_distances`].
pub fn recommended_prop_fade(model_path: &str, radius_hu: f64) -> (i32, u32) {
    let norm = normalize_model_path(model_path);
    if SILHOUETTE_PROP_TOKENS.iter().any(|tok| norm.contains(tok)) {
        return (-1, 0);
    }
    if is_tree_model(&norm) {
        let (fmin, fmax) = tree_fade_distances(radius_hu);
        return (fmin as i32, fmax);
    }
    if is_foliage_model(&norm) && radius_hu < 180.0 {
        return (2_500, 3_500);
    }
    let (fmin, fmax) = four_tier_fade_distances(radius_hu);
    (fmin as i32, fmax)
}

/// Longest fade distance of bushes, stones and other small things.
const SMALL_PROP_FADE_HU: u32 = 5_000;

const TREE_KEYWORDS: &[&str] = &[
    "/trees/",
    "palm_tree",
    "tree",
    "conifer",
    "pine",
    "spruce",
    "cedar",
    "birch",
    "larch",
    "oak",
    "cypress",
    "poplar",
    "fir0",
    "fir_",
    "willow",
    "redwood",
    "maple",
    "aspen",
];

/// Whether `model_path` is a tree (stock or custom/scaled) that should stay visible far out.
pub fn is_tree_model(model_path: &str) -> bool {
    let mut scrubbed = normalize_model_path(model_path);
    if FOLIAGE_EXCLUSIONS.iter().any(|ex| scrubbed.contains(ex)) {
        return false;
    }
    for fp in FOLIAGE_FALSE_POSITIVES {
        if scrubbed.contains(fp) {
            scrubbed = scrubbed.replace(fp, "_");
        }
    }
    TREE_KEYWORDS.iter().any(|kw| scrubbed.contains(kw))
}

/// Whether a small prop has to go without a baked shadow. The shadow is part of the ground and does
/// not fade with the prop, so from afar it would be a black spot with nothing on it.
pub fn shadow_outlives_prop(model_path: &str, fade_max_hu: u32) -> bool {
    (1..=SMALL_PROP_FADE_HU).contains(&fade_max_hu) && !is_tree_model(model_path)
}

/// Local-space bounding box of a resolved StudioMDL / `.phy` hull (passed via [`CheckContext`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelHullBounds {
    pub min: DVec3,
    pub max: DVec3,
    pub static_prop_ok: bool,
}

/// Pure, filesystem-free schema of one FGD entity class (all names ASCII-lowercased)
/// passed via [`CheckContext`] into `omni-checks` and `omni-logic`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FgdClassSchema {
    pub is_solid: bool,
    pub properties: BTreeSet<String>,
    pub inputs: BTreeSet<String>,
    pub outputs: BTreeSet<String>,
}

/// Pure engine-neutral convex collision hull extracted from a Source VPhysics `.phy` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhyConvexHull {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Collection of convex VPhysics `.phy` hulls and surface metadata for one static model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhyModelHulls {
    pub hulls: Vec<PhyConvexHull>,
    pub surfaceprop: String,
    pub concave: bool,
}

/// Pure, filesystem-free snapshot of FGD class schemas and resolved model hulls passed from
/// `omni-session` into `omni-checks` and `omni-logic` (`BAUPLAN.md` §3 context bridge).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckContext {
    pub known_fgd_classes: BTreeSet<String>,
    pub fgd_schemas: BTreeMap<String, FgdClassSchema>,
    pub model_bounds: BTreeMap<String, ModelHullBounds>,
    #[serde(default)]
    pub model_phy_hulls: BTreeMap<String, PhyModelHulls>,
    /// Ground materials projected from three sides (`$seamless_scale`), in lower case. The value
    /// names the setting that keeps the build from simplifying them on flat ground, if any.
    #[serde(default)]
    pub projected_ground: BTreeMap<String, Option<String>>,
    /// The class list is the one of the game, so a class missing in it is a mistake.
    #[serde(default)]
    pub knows_all_classes: bool,
    /// Files and effects used by the map that neither the game nor the project has.
    #[serde(default)]
    pub missing_assets: Vec<MissingAsset>,
}

/// What kind of file or effect a map uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetKind {
    Model,
    Material,
    Sound,
    Soundscape,
    Particle,
}

/// One file or effect that does not exist, and the objects that use it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingAsset {
    pub kind: AssetKind,
    pub name: String,
    pub used_by: Vec<String>,
}

/// Curated 1-click Source & Empires brush-entity preset for `Tie to Entity` (`Ctrl+T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrushEntityPreset {
    pub classname: &'static str,
    pub category: &'static str,
    pub label_de: &'static str,
    pub label_en: &'static str,
    pub needs_origin: bool,
    pub default_props: &'static [(&'static str, &'static str)],
}

/// Authoritative Source + Empires 2.39 `@SolidClass` 1-click presets (`BAUPLAN.md` Paket 4.1a).
pub const BRUSH_ENTITY_PRESETS: &[BrushEntityPreset] = &[
    BrushEntityPreset {
        classname: "func_detail",
        category: "Source",
        label_de: "Detail-Block (kein VVIS-Schnitt)",
        label_en: "Detail Brush (no VVIS cut)",
        needs_origin: false,
        default_props: &[],
    },
    BrushEntityPreset {
        classname: "func_door",
        category: "Source",
        label_de: "Schiebetür / Tor",
        label_en: "Sliding Door / Gate",
        needs_origin: false,
        default_props: &[("movedir", "0 90 0"), ("speed", "100"), ("wait", "4")],
    },
    BrushEntityPreset {
        classname: "func_areaportal",
        category: "Source",
        label_de: "Areaportal (Sicht-Schott)",
        label_en: "Areaportal (VIS occlusion)",
        needs_origin: false,
        default_props: &[("PortalVersion", "1"), ("StartOpen", "1")],
    },
    BrushEntityPreset {
        classname: "func_brush",
        category: "Source",
        label_de: "Schaltbarer Block",
        label_en: "Toggleable Brush",
        needs_origin: false,
        default_props: &[],
    },
    BrushEntityPreset {
        classname: "trigger_multiple",
        category: "Trigger",
        label_de: "Mehrfach-Auslöser",
        label_en: "Multiple Trigger",
        needs_origin: false,
        default_props: &[("wait", "1"), ("spawnflags", "1")],
    },
    BrushEntityPreset {
        classname: "trigger_once",
        category: "Trigger",
        label_de: "Einmal-Auslöser",
        label_en: "Once Trigger",
        needs_origin: false,
        default_props: &[("spawnflags", "1")],
    },
    BrushEntityPreset {
        classname: "trigger_hurt",
        category: "Trigger",
        label_de: "Schadenszone",
        label_en: "Hurt Volume",
        needs_origin: false,
        default_props: &[("damage", "20"), ("damagetype", "0"), ("spawnflags", "1")],
    },
    BrushEntityPreset {
        classname: "emp_cap_point",
        category: "Empires",
        label_de: "Flagge / Eroberungspunkt",
        label_en: "Capture Point",
        needs_origin: true,
        default_props: &[
            ("pointNumber", "1"),
            ("locationName", "Capture Point 1"),
            ("teamOwner", "0"),
            ("timeToCap", "5"),
            ("timeToNeutral", "5"),
            ("playersRequiredNF", "1"),
            ("playersRequiredImp", "1"),
            ("canNFCap", "1"),
            ("canImpCap", "1"),
        ],
    },
    BrushEntityPreset {
        classname: "emp_comm_restrict",
        category: "Empires",
        label_de: "Commander-Bauverbot",
        label_en: "Commander Build Restrict",
        needs_origin: false,
        default_props: &[],
    },
    BrushEntityPreset {
        classname: "emp_eng_restrict",
        category: "Empires",
        label_de: "Pionier-Bauverbot",
        label_en: "Engineer Build Restrict",
        needs_origin: false,
        default_props: &[
            ("restrictNF", "2"),
            ("restrictImp", "2"),
            ("turretRestrict", "3"),
        ],
    },
    BrushEntityPreset {
        classname: "emp_infantry_restrict",
        category: "Empires",
        label_de: "Infanterie-Sperrzone",
        label_en: "Infantry Restrict",
        needs_origin: false,
        default_props: &[("allowNF", "1"), ("allowBE", "1")],
    },
    BrushEntityPreset {
        classname: "emp_mine_restrict",
        category: "Empires",
        label_de: "Minen-Sperrzone",
        label_en: "Mine Restrict",
        needs_origin: false,
        default_props: &[],
    },
    BrushEntityPreset {
        classname: "emp_eng_map_brush",
        category: "Empires",
        label_de: "Baubare Pionier-Struktur",
        label_en: "Buildable Engineer Brush",
        needs_origin: false,
        default_props: &[
            ("initialOwner", "1"),
            ("STFU", "0"),
            ("Health", "25"),
            ("MaximumHealth", "100"),
        ],
    },
    BrushEntityPreset {
        classname: "emp_vehicle_repair_brush",
        category: "Empires",
        label_de: "Fahrzeug-Reparaturzone",
        label_en: "Vehicle Repair Brush",
        needs_origin: false,
        default_props: &[
            ("Enabled", "1"),
            ("BEEnabled", "1"),
            ("NFEnabled", "1"),
            ("AmountToRepair", "1"),
        ],
    },
    BrushEntityPreset {
        classname: "emp_vehicle_spawn_brush",
        category: "Empires",
        label_de: "Fahrzeug-Spawnzone",
        label_en: "Vehicle Spawn Brush",
        needs_origin: false,
        default_props: &[("Enabled", "1"), ("BEEnabled", "1"), ("NFEnabled", "1")],
    },
    BrushEntityPreset {
        classname: "func_nav_blocker",
        category: "Bot/Nav",
        label_de: "Bot-Nav-Blocker",
        label_en: "Nav Blocker",
        needs_origin: false,
        default_props: &[("teamToBlock", "-1")],
    },
    BrushEntityPreset {
        classname: "func_nav_avoid",
        category: "Bot/Nav",
        label_de: "Bot-Meidezone",
        label_en: "Nav Avoid",
        needs_origin: false,
        default_props: &[("team", "-2")],
    },
    BrushEntityPreset {
        classname: "func_nav_prefer",
        category: "Bot/Nav",
        label_de: "Bot-Vorzugsroute",
        label_en: "Nav Prefer",
        needs_origin: false,
        default_props: &[("team", "-2")],
    },
];

/// Looks up a curated 1-click brush-entity preset by case-insensitive classname.
pub fn find_brush_entity_preset(classname: &str) -> Option<&'static BrushEntityPreset> {
    let want = classname.trim();
    BRUSH_ENTITY_PRESETS
        .iter()
        .find(|p| p.classname.eq_ignore_ascii_case(want))
}
