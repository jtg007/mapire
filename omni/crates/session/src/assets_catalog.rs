//! Categorized Empires Prop & Entity classification for the pre-placement Asset Browser.

use omni_map::{CheckContext, FgdClassSchema};
use omni_source::{BannedModelsConfig, FgdCatalog, is_foliage_model, safe_default_skin};
use serde::{Deserialize, Serialize};

/// Curated built-in Empires prop fallback when local VPKs are unavailable (e.g. Wine / CI).
pub(crate) const BUILTIN_FALLBACK_PROPS: &[&str] = &[
    "models/common/props_general/concretebarrier.mdl",
    "models/common/props_general/bridge_support.mdl",
    "models/common/props_general/girder1.mdl",
    "models/common/props_general/woodcrate.mdl",
    "models/common/props_general/noreturn_rock1.mdl",
    "models/common/props_urban/roadblocks/roadblock01a.mdl",
    "models/common/props_urban/post01/post01.mdl",
    "models/common/props_urban/urban_acbox2.mdl",
    "models/common/props_foliage/lake/blackcw_tall.mdl",
    "models/common/props_foliage/lake/busha.mdl",
    "models/canyonrocks/rockcliff_cluster01b.mdl",
    "models/canyonrocks/rockcliff_cluster02a.mdl",
    "models/imperial/props/imp_crate1.mdl",
    "models/nf/props/nf_crate01.mdl",
    "models/common/props_system/flagpole01_neutral.mdl",
];

/// High-level Empires Prop browser categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PropCategory {
    #[default]
    All,
    Foliage,
    Rocks,
    CoverProps,
    Structures,
    Vehicles,
    Military,
}

impl PropCategory {
    pub const ALL_TABS: &'static [Self] = &[
        Self::All,
        Self::Foliage,
        Self::Rocks,
        Self::CoverProps,
        Self::Structures,
        Self::Vehicles,
        Self::Military,
    ];
}

/// High-level Empires FGD Entity browser categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EntityCategory {
    #[default]
    All,
    CommandSpawns,
    Buildings,
    ResourcesFlags,
    LightsAtmo,
    LogicTriggers,
}

impl EntityCategory {
    pub const ALL_TABS: &'static [Self] = &[
        Self::All,
        Self::CommandSpawns,
        Self::Buildings,
        Self::ResourcesFlags,
        Self::LightsAtmo,
        Self::LogicTriggers,
    ];
}

/// One browsable `.mdl` prop entry for the Pre-Placement Prop Picker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropCatalogEntry {
    pub model: String,
    pub label: String,
    pub folder: String,
    pub category: PropCategory,
    pub is_foliage: bool,
    pub default_skin: i32,
    pub static_banned: bool,
}

/// Returns `true` for non-map models (first-person viewmodels, held weapons, ragdoll characters,
/// NPCs, gibs, skybox-only miniatures) that should stay hidden in the level-prop browser.
pub(crate) fn is_non_map_prop_model(model_path: &str) -> bool {
    let low = model_path.replace('\\', "/").to_ascii_lowercase();
    low.contains("/weapons/")
        || low.contains("/characters/")
        || low.contains("/npcs/")
        || low.contains("/gibs/")
        || low.contains("models/humans/")
        || low.contains("models/police")
        || low.contains("models/combine_")
        || low.contains("models/player/")
        || low.contains("models/shells/")
        || low.contains("models/effects/")
        || low.contains("props_skybox/")
        || low.contains("_skybox.mdl")
        || low.contains("_vehiclephysbox.mdl")
        || low.contains("_preview.mdl")
        || low.contains("/v_")
        || low.contains("/w_")
}

/// Classifies a `.mdl` path into its primary Empires Prop browser category.
pub fn classify_prop_category(model_path: &str) -> PropCategory {
    let low = model_path.replace('\\', "/").to_ascii_lowercase();
    if low.contains("rock") || low.contains("cliff") || low.contains("boulder") {
        return PropCategory::Rocks;
    }
    if is_foliage_model(&low) || low.contains("props/nature") {
        return PropCategory::Foliage;
    }
    if low.contains("vehicle")
        || low.contains("tank")
        || low.contains("jeep")
        || low.contains("apc")
        || low.contains("truck")
        || low.contains("boat")
    {
        return PropCategory::Vehicles;
    }
    if low.contains("/buildings/")
        || low.contains("structures_")
        || low.contains("cabin")
        || low.contains("bridge")
        || low.contains("tower")
        || low.contains("bunker")
    {
        return PropCategory::Structures;
    }
    if low.contains("imperial/")
        || low.contains("nf/")
        || low.contains("turret")
        || low.contains("flagpole")
        || low.contains("props_system")
        || low.contains("roadblock")
        || low.contains("sandbag")
        || low.contains("barricade")
        || low.contains("concretebarrier")
    {
        return PropCategory::Military;
    }
    PropCategory::CoverProps
}

/// Builds a `PropCatalogEntry` for `model_path`, honoring `banned_models.toml` and VRAD rules.
pub(crate) fn build_prop_entry(model_path: &str, banned: &BannedModelsConfig) -> PropCatalogEntry {
    let norm = model_path.replace('\\', "/");
    let fname = norm.rsplit('/').next().unwrap_or(&norm);
    let label = fname
        .strip_suffix(".mdl")
        .or_else(|| fname.strip_suffix(".MDL"))
        .unwrap_or(fname)
        .to_owned();
    let folder = norm
        .strip_prefix("models/")
        .unwrap_or(&norm)
        .rsplit_once('/')
        .map_or_else(String::new, |(dir, _)| dir.to_owned());
    let default_skin = safe_default_skin(&norm, banned);
    let static_banned = banned.check_static_prop(&norm, default_skin).is_some();
    PropCatalogEntry {
        model: norm.clone(),
        label,
        folder,
        category: classify_prop_category(&norm),
        is_foliage: is_foliage_model(&norm),
        default_skin,
        static_banned,
    }
}

/// Classifies an FGD entity classname into its Empires browser category.
pub fn classify_entity_category(classname: &str) -> EntityCategory {
    let low = classname.to_ascii_lowercase();
    if low.starts_with("emp_logic_") {
        return EntityCategory::LogicTriggers;
    }
    if low.contains("commander")
        || low.starts_with("emp_info_player")
        || low.starts_with("info_player")
        || low == "emp_info_params"
    {
        return EntityCategory::CommandSpawns;
    }
    if low.starts_with("emp_building_") || low.contains("turret") {
        return EntityCategory::Buildings;
    }
    if low.contains("resource")
        || low.contains("cap_point")
        || low.contains("cap_model")
        || low.contains("capture")
        || low.contains("flag")
    {
        return EntityCategory::ResourcesFlags;
    }
    if low.starts_with("light")
        || low.starts_with("env_")
        || low == "sky_camera"
        || low == "shadow_control"
        || low == "water_lod_control"
        || low == "color_correction"
    {
        return EntityCategory::LightsAtmo;
    }
    EntityCategory::LogicTriggers
}

/// Returns `true` for HL2 singleplayer AI/NPC/weapon/scripted point entities that clutter the
/// Empires browser when browsing without a specific query.
pub fn is_hl2_singleplayer_entity(classname: &str) -> bool {
    let low = classname.to_ascii_lowercase();
    low.starts_with("ai_")
        || low.starts_with("aiscripted_")
        || low.starts_with("assault_")
        || low.starts_with("npc_")
        || (low.starts_with("weapon_") && !low.starts_with("weapon_emp_"))
        || low.starts_with("item_")
        || low.starts_with("scripted_")
        || low.starts_with("combine_")
        || low.starts_with("hl2_")
        || low.starts_with("monster_")
        || low.starts_with("cycler")
        || low.starts_with("info_node")
        || low.starts_with("info_npc_")
        || low.starts_with("info_radial_link")
        || low.starts_with("point_antlion")
        || low.starts_with("point_bugbait")
        || low.starts_with("point_combine")
        || low.starts_with("point_citadel")
        || low.starts_with("prop_combine_")
        || low.starts_with("logic_choreographed")
        || matches!(
            low.as_str(),
            "generic_actor"
                | "info_hint"
                | "info_snipertarget"
                | "env_headcrabcanister"
                | "prop_thumper"
                | "prop_vehicle_airboat"
                | "prop_vehicle_crane"
                | "prop_vehicle_jeep"
                | "prop_vehicle_prisoner_pod"
        )
}

/// Returns `true` when the user's search query explicitly asks for an HL2 singleplayer class.
pub(crate) fn query_requests_hl2_entity(q: &str) -> bool {
    q.starts_with("ai_")
        || q.starts_with("npc_")
        || q.starts_with("weapon_")
        || q.starts_with("item_")
        || q.contains("scripted")
        || q.contains("combine")
        || q.contains("headcrab")
        || q.contains("antlion")
        || q.contains("airboat")
        || q.contains("jeep")
        || q.contains("node")
        || q.contains("choreo")
        || q.contains("assault")
        || q.contains("cycler")
        || q.contains("crane")
        || q.contains("thumper")
        || q.contains("monster")
        || q.contains("citadel")
        || q.contains("hint")
}

/// Empires-first relevance sort key `(tier, sub_rank)` so Command Vehicles, Spawns, Resource
/// Nodes, Buildings, Lighting, and Core Source entities appear ahead of obscure FGD classes.
pub fn entity_relevance_rank(classname: &str) -> (u8, u8) {
    let low = classname.to_ascii_lowercase();
    match low.as_str() {
        "emp_imp_commander" => (0, 0),
        "emp_nf_commander" => (0, 1),
        "emp_info_player_imp" => (0, 2),
        "emp_info_player_nf" => (0, 3),
        "emp_info_params" => (0, 4),
        "emp_resource_point" => (0, 5),
        "emp_resource_point_prop" => (0, 6),
        "emp_cap_model" | "emp_cap_point" | "emp_capture_point" => (0, 7),
        "emp_info_map_overview" => (0, 8),
        "emp_building_imp_barracks" => (1, 0),
        "emp_building_nf_barracks" => (1, 1),
        "emp_building_imp_vehiclefactory" | "emp_building_imp_vf" => (1, 2),
        "emp_building_nf_vehiclefactory" | "emp_building_nf_vf" => (1, 3),
        "emp_building_imp_refinery" => (1, 4),
        "emp_building_nf_refinery" => (1, 5),
        "emp_building_imp_armory" | "emp_building_imp_armoury" => (1, 6),
        "emp_building_nf_armory" | "emp_building_nf_armoury" => (1, 7),
        "emp_building_imp_radar" => (1, 8),
        "emp_building_nf_radar" => (1, 9),
        "emp_building_imp_repairstation" | "emp_building_imp_repairpad" => (1, 10),
        "emp_building_nf_repairstation" | "emp_building_nf_repairpad" => (1, 11),
        "light" => (2, 0),
        "light_spot" => (2, 1),
        "light_environment" => (2, 2),
        "env_fog_controller" => (2, 3),
        "sky_camera" => (2, 4),
        "env_cubemap" => (2, 5),
        "shadow_control" => (2, 6),
        "env_sun" => (2, 7),
        "prop_static" => (2, 8),
        "prop_dynamic" => (2, 9),
        "prop_physics" => (2, 10),
        "ambient_generic" => (2, 11),
        "env_soundscape" => (2, 12),
        "water_lod_control" => (2, 13),
        "color_correction" => (2, 14),
        "info_player_start" => (3, 0),
        "info_target" => (3, 1),
        "info_observer_point" => (3, 2),
        "info_overlay" => (3, 3),
        "infodecal" => (3, 4),
        "logic_auto" => (3, 5),
        "logic_relay" => (3, 6),
        "logic_timer" => (3, 7),
        "logic_branch" => (3, 8),
        "logic_case" => (3, 9),
        "math_counter" => (3, 10),
        "point_template" => (3, 11),
        "logic_measure_movement" => (3, 12),
        "material_modify_control" => (3, 13),
        "trigger_vphysics_motion" => (3, 14),
        "trigger_portal" => (3, 15),
        "func_water_analog" => (3, 16),
        "momentary_rot_button" => (3, 17),
        "emp_filter_activator_chassisname" => (1, 21),
        "emp_team_sound_pointentity" => (1, 22),
        "emp_eng_map_model" => (1, 23),
        _ if low.starts_with("emp_building_") => (1, 20),
        _ if low.starts_with("emp_") => (1, 30),
        _ if low.starts_with("weapon_emp_") => (5, 1),
        _ if is_hl2_singleplayer_entity(&low) => (9, 0),
        _ if low.starts_with("light") || low.starts_with("env_") => (4, 0),
        _ if low.starts_with("info_") || low.starts_with("logic_") => (4, 1),
        _ => (5, 0),
    }
}

/// Empires-first relevance sort key for `.mdl` props so native Empires barriers, cover props,
/// canyon rocks, foliage, and faction props surface before generic HL2 stock models.
pub fn prop_relevance_rank(model_path: &str) -> u8 {
    let low = model_path.replace('\\', "/").to_ascii_lowercase();
    if low.starts_with("models/common/props_general/") {
        0
    } else if low.starts_with("models/canyonrocks/")
        || low.starts_with("models/common/props_urban/")
        || low.starts_with("models/common/props_foliage/")
    {
        1
    } else if low.starts_with("models/imperial/")
        || low.starts_with("models/nf/")
        || low.starts_with("models/common/")
    {
        2
    } else if low.starts_with("models/props_foliage/")
        || low.starts_with("models/props_nature/")
        || low.starts_with("models/props_wasteland/")
        || low.starts_with("models/props_industrial/")
    {
        3
    } else {
        4
    }
}

/// Builds a pure, lowercase `CheckContext` schema index from a resolved `FgdCatalog`.
pub(crate) fn build_check_context(fgd: &FgdCatalog) -> CheckContext {
    let mut ctx = CheckContext::default();
    for cls in fgd.all_classes() {
        let key = cls.classname.to_ascii_lowercase();
        ctx.known_fgd_classes.insert(key.clone());
        let schema = FgdClassSchema {
            is_solid: cls.is_solid,
            properties: cls
                .properties
                .iter()
                .map(|p| p.name.to_ascii_lowercase())
                .collect(),
            inputs: cls
                .inputs
                .iter()
                .map(|p| p.name.to_ascii_lowercase())
                .collect(),
            outputs: cls
                .outputs
                .iter()
                .map(|p| p.name.to_ascii_lowercase())
                .collect(),
        };
        ctx.fgd_schemas.insert(key, schema);
    }
    ctx
}
