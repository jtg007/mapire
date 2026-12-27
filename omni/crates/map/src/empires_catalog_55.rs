//! Canonical registry of all 57 Empires 2.39 `emp_*` entity classes (48 `PointClass` + 9
//! `SolidClass` verified against `bin/empires.fgd`) and Biome-Camo-Skin mapping (`Paket 6.1b`).

use serde::{Deserialize, Serialize};

use crate::disp_prop_catalog::BiomeDressingKind;

/// Editor palette grouping for Empires 2.39 entity templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmpiresTemplateCategory {
    CommandersSpawns,
    BeBuildings,
    NfBuildings,
    ResourcesFlags,
    ZonesRestrict,
    LogicCratesUtil,
}

/// Complete placement, property, and overlay metadata for one Empires 2.39 `emp_*` entity class.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmpiresEntityTemplate {
    pub classname: &'static str,
    pub category: EmpiresTemplateCategory,
    pub is_solid: bool,
    pub default_size_hu: [f64; 3],
    pub default_material: &'static str,
    pub ground_offset_hu: f64,
    pub default_props: &'static [(&'static str, &'static str)],
    pub overlay_color: [f32; 4],
    pub overlay_radius_hu: Option<f64>,
    pub has_vf_exit_lane: bool,
}

const COL_BE: [f32; 4] = [0.22, 0.52, 0.96, 0.85];
const COL_NF: [f32; 4] = [0.92, 0.28, 0.22, 0.85];
const COL_RES: [f32; 4] = [0.95, 0.78, 0.18, 0.90];
const COL_ZONE: [f32; 4] = [0.92, 0.45, 0.15, 0.55];
const COL_LOGIC: [f32; 4] = [0.42, 0.82, 0.62, 0.85];
const COL_CRATE: [f32; 4] = [0.35, 0.88, 0.45, 0.85];

const BLDG_PROPS: &[(&str, &str)] = &[("startBuilt", "1"), ("recycleGivesRefund", "1")];
const TURRET_PROPS: &[(&str, &str)] = &[
    ("startBuilt", "1"),
    ("recycleGivesRefund", "1"),
    ("level", "1"),
];
const REF_PROPS: &[(&str, &str)] = &[
    ("startBuilt", "1"),
    ("recycleGivesRefund", "1"),
    ("target", ""),
];
const SPAWN_PROPS: &[(&str, &str)] = &[("pointNumber", "0"), ("spawnEnabled", "1")];
/// Invisible Empires brush volumes whose C++ `Spawn()` does NOT hide `TOOLS/TOOLSTRIGGER`.
const NODRAW: &str = "TOOLS/TOOLSNODRAW";

macro_rules! emp_entries {
    ($( ( $($item:tt)* ) ; )* ) => { &[ $( emp_item!($($item)*) ),* ] };
}

macro_rules! emp_item {
    (pt $cls:literal, $cat:ident, $off:expr, $props:expr, $col:expr, $rad:expr, $vf:expr) => {
        EmpiresEntityTemplate {
            classname: $cls,
            category: EmpiresTemplateCategory::$cat,
            is_solid: false,
            default_size_hu: [0.0, 0.0, 0.0],
            default_material: "",
            ground_offset_hu: $off,
            default_props: $props,
            overlay_color: $col,
            overlay_radius_hu: $rad,
            has_vf_exit_lane: $vf,
        }
    };
    (sol $cls:literal, $cat:ident, $sz:expr, $mat:expr, $props:expr, $col:expr) => {
        EmpiresEntityTemplate {
            classname: $cls,
            category: EmpiresTemplateCategory::$cat,
            is_solid: true,
            default_size_hu: $sz,
            default_material: $mat,
            ground_offset_hu: 0.0,
            default_props: $props,
            overlay_color: $col,
            overlay_radius_hu: None,
            has_vf_exit_lane: false,
        }
    };
}

/// Complete canonical registry of all 57 real Empires 2.39 `emp_*` classes (48 Point + 9 Solid).
pub const EMPIRES_ENTITY_TEMPLATES: &[EmpiresEntityTemplate] = emp_entries! {
    // BE Buildings (11)
    (pt "emp_building_imp_airfactory", BeBuildings, 0.0, BLDG_PROPS, COL_BE, None, false);
    (pt "emp_building_imp_armory", BeBuildings, 0.0, BLDG_PROPS, COL_BE, None, false);
    (pt "emp_building_imp_barracks", BeBuildings, 0.0, BLDG_PROPS, COL_BE, None, false);
    (pt "emp_building_imp_eng_camera", BeBuildings, 0.0, BLDG_PROPS, COL_BE, Some(1200.0), false);
    (pt "emp_building_imp_eng_radar", BeBuildings, 0.0, BLDG_PROPS, COL_BE, Some(1800.0), false);
    (pt "emp_building_imp_mgturret", BeBuildings, 0.0, TURRET_PROPS, COL_BE, Some(1500.0), false);
    (pt "emp_building_imp_mlturret", BeBuildings, 0.0, TURRET_PROPS, COL_BE, Some(2200.0), false);
    (pt "emp_building_imp_radar", BeBuildings, 0.0, BLDG_PROPS, COL_BE, Some(3200.0), false);
    (pt "emp_building_imp_refinery", BeBuildings, 0.0, REF_PROPS, COL_BE, None, false);
    (pt "emp_building_imp_repairstation", BeBuildings, 0.0, BLDG_PROPS, COL_BE, None, false);
    (pt "emp_building_imp_vehiclefactory", BeBuildings, 0.0, BLDG_PROPS, COL_BE, None, true);
    // NF Buildings (11)
    (pt "emp_building_nf_airfactory", NfBuildings, 0.0, BLDG_PROPS, COL_NF, None, false);
    (pt "emp_building_nf_armory", NfBuildings, 0.0, BLDG_PROPS, COL_NF, None, false);
    (pt "emp_building_nf_barracks", NfBuildings, 0.0, BLDG_PROPS, COL_NF, None, false);
    (pt "emp_building_nf_eng_camera", NfBuildings, 0.0, BLDG_PROPS, COL_NF, Some(1200.0), false);
    (pt "emp_building_nf_eng_radar", NfBuildings, 0.0, BLDG_PROPS, COL_NF, Some(1800.0), false);
    (pt "emp_building_nf_mgturret", NfBuildings, 0.0, TURRET_PROPS, COL_NF, Some(1500.0), false);
    (pt "emp_building_nf_mlturret", NfBuildings, 0.0, TURRET_PROPS, COL_NF, Some(2200.0), false);
    (pt "emp_building_nf_radar", NfBuildings, 0.0, BLDG_PROPS, COL_NF, Some(3200.0), false);
    (pt "emp_building_nf_refinery", NfBuildings, 0.0, REF_PROPS, COL_NF, None, false);
    (pt "emp_building_nf_repairstation", NfBuildings, 0.0, BLDG_PROPS, COL_NF, None, false);
    (pt "emp_building_nf_vehiclefactory", NfBuildings, 0.0, BLDG_PROPS, COL_NF, None, true);
    // Commanders & Spawns (6)
    (pt "emp_imp_commander", CommandersSpawns, 16.0, &[], COL_BE, Some(256.0), false);
    (pt "emp_nf_commander", CommandersSpawns, 16.0, &[], COL_NF, Some(256.0), false);
    (pt "emp_info_player_imp", CommandersSpawns, 8.0, SPAWN_PROPS, COL_BE, None, false);
    (pt "emp_info_player_nf", CommandersSpawns, 8.0, SPAWN_PROPS, COL_NF, None, false);
    (pt "emp_info_map_overview", CommandersSpawns, 0.0, &[], COL_LOGIC, None, false);
    (pt "emp_commander_auto_target", CommandersSpawns, 0.0, &[("targetEntityName", "")], COL_LOGIC, None, false);
    // Resources & Flags (4; 1 Solid)
    (pt "emp_cap_model", ResourcesFlags, 0.0, &[("pointNumber", "0"), ("model", "models/Common/props_system/flagpole01_neutral.mdl"), ("VisibleOnMap", "1"), ("fademindist", "-1"), ("fademaxdist", "0")], COL_RES, None, false);
    (sol "emp_cap_point", ResourcesFlags, [256.0, 256.0, 128.0], NODRAW, &[("pointNumber", "1"), ("locationName", "Capture Point 1"), ("teamOwner", "0"), ("timeToCap", "5"), ("timeToNeutral", "5"), ("playersRequiredNF", "1"), ("playersRequiredImp", "1"), ("canNFCap", "1"), ("canImpCap", "1")], COL_RES);
    (pt "emp_resource_point", ResourcesFlags, 0.0, &[("Enabled", "1"), ("ResourcesSecond", "1")], COL_RES, Some(280.0), false);
    (pt "emp_resource_point_prop", ResourcesFlags, 0.0, &[("Enabled", "1"), ("skin", "0"), ("model", ""), ("fademindist", "-1"), ("fademaxdist", "0")], COL_RES, None, false);
    // Zones & Restrictions (7; all Solid)
    (sol "emp_comm_restrict", ZonesRestrict, [256.0, 256.0, 128.0], NODRAW, &[], [0.95, 0.18, 0.22, 0.55]);
    (sol "emp_eng_restrict", ZonesRestrict, [256.0, 256.0, 128.0], NODRAW, &[("restrictNF", "2"), ("restrictImp", "2"), ("turretRestrict", "3")], COL_ZONE);
    (sol "emp_env_embers", ZonesRestrict, [256.0, 256.0, 128.0], NODRAW, &[("particletype", "0"), ("density", "50"), ("lifetime", "4"), ("speed", "32"), ("start_size", "1"), ("end_size", "0"), ("rendercolor", "255 255 255"), ("spawnflags", "1")], [0.98, 0.55, 0.16, 0.55]);
    (sol "emp_infantry_restrict", ZonesRestrict, [256.0, 256.0, 128.0], NODRAW, &[("allowScout", "1"), ("allowRifleman", "1"), ("allowGrenadier", "1"), ("allowEngineer", "1"), ("allowNF", "1"), ("allowBE", "1")], COL_ZONE);
    (sol "emp_mine_restrict", ZonesRestrict, [256.0, 256.0, 128.0], NODRAW, &[], [0.86, 0.26, 0.65, 0.55]);
    (sol "emp_vehicle_repair_brush", ZonesRestrict, [384.0, 384.0, 128.0], NODRAW, &[("Enabled", "1"), ("BEEnabled", "1"), ("NFEnabled", "1"), ("AmountToRepair", "1"), ("AmmoToGive", "1")], [0.22, 0.85, 0.55, 0.55]);
    (sol "emp_vehicle_spawn_brush", ZonesRestrict, [384.0, 384.0, 128.0], NODRAW, &[("Enabled", "1"), ("BEEnabled", "1"), ("NFEnabled", "1")], [0.30, 0.65, 0.96, 0.55]);
    // Logic, Crates & Utilities (18; 1 Solid)
    (sol "emp_eng_map_brush", LogicCratesUtil, [256.0, 64.0, 128.0], "DEV/DEV_MEASUREGENERIC01B", &[("initialOwner", "1"), ("STFU", "0"), ("Health", "25"), ("MaximumHealth", "100"), ("timeToRespawn", "120")], COL_LOGIC);
    (pt "emp_eng_map_model", LogicCratesUtil, 0.0, &[("model", "models/Imperial/Buildings/Walls/imp_wall1.mdl"), ("initialOwner", "1"), ("solidOnSpawn", "0"), ("Health", "25"), ("MaximumHealth", "100")], COL_LOGIC, None, false);
    (pt "emp_imp_ammo_crate", LogicCratesUtil, 0.0, &[("model", "models/Imperial/Props/imp_crateammo.mdl"), ("pointNumber", "0"), ("startDisabled", "0"), ("fademindist", "-1"), ("fademaxdist", "0")], COL_CRATE, Some(192.0), false);
    (pt "emp_imp_health_crate", LogicCratesUtil, 0.0, &[("model", "models/Imperial/Props/imp_cratehealth.mdl"), ("pointNumber", "0"), ("startDisabled", "0"), ("fademindist", "-1"), ("fademaxdist", "0")], COL_CRATE, Some(192.0), false);
    (pt "emp_info_params", LogicCratesUtil, 0.0, &[("AllowedTeams", "0"), ("Skin", "0"), ("AutoResearch", "0"), ("NFRes", "400"), ("ImpRes", "400"), ("NFReinf", "100"), ("ImpReinf", "100")], COL_LOGIC, None, false);
    (pt "emp_logic_playercount_listener", LogicCratesUtil, 0.0, &[("TeamNum", "0"), ("AliveOnly", "0")], COL_LOGIC, None, false);
    (pt "emp_logic_research_listener", LogicCratesUtil, 0.0, &[("TeamNum", "0"), ("ResearchName", "All"), ("ListenForCompleted", "1")], COL_LOGIC, None, false);
    (pt "emp_logic_resource_drain", LogicCratesUtil, 0.0, &[("TeamNum", "2"), ("DrainAmount", "1"), ("DrainPriority", "1"), ("ResourceLimit", "-1")], COL_LOGIC, None, false);
    (pt "emp_logic_resource_listener", LogicCratesUtil, 0.0, &[("TeamNum", "0")], COL_LOGIC, None, false);
    (pt "emp_logic_ticket_listener", LogicCratesUtil, 0.0, &[("TeamNum", "0")], COL_LOGIC, None, false);
    (pt "emp_nf_ammo_crate", LogicCratesUtil, 0.0, &[("model", "models/NF/Props/nf_crateammo.mdl"), ("pointNumber", "0"), ("startDisabled", "0"), ("fademindist", "-1"), ("fademaxdist", "0")], COL_CRATE, Some(192.0), false);
    (pt "emp_nf_health_crate", LogicCratesUtil, 0.0, &[("model", "models/NF/Props/nf_cratehealth.mdl"), ("pointNumber", "0"), ("startDisabled", "0"), ("fademindist", "-1"), ("fademaxdist", "0")], COL_CRATE, Some(192.0), false);
    (pt "emp_team_sound_pointentity", LogicCratesUtil, 0.0, &[("team", "2"), ("soundvolume", "1"), ("soundduration", "0"), ("soundradius", "500")], COL_LOGIC, None, false);
    (pt "emp_teamtext_pointentity", LogicCratesUtil, 0.0, &[("team", "2"), ("text", "")], COL_LOGIC, None, false);
    (pt "emp_tutorial_bot_spawner", LogicCratesUtil, 0.0, &[("team", "2"), ("class", "1"), ("desiredBotCount", "10"), ("respawnTime", "10")], COL_LOGIC, None, false);
    (pt "emp_tutorial_entity", LogicCratesUtil, 0.0, &[], COL_LOGIC, None, false);
    (pt "emp_vehicle_preset", LogicCratesUtil, 0.0, &[("teamNumber", "2"), ("spawnPoint", "0"), ("cost", "0"), ("chassisType", "0")], COL_LOGIC, None, false);
    (pt "emp_vehicle_spawner", LogicCratesUtil, 0.0, &[("enabled", "1"), ("autorespawn", "0"), ("autorespawndelay", "0"), ("CostsResources", "1")], COL_LOGIC, None, false);
};

/// Looks up an Empires 2.39 entity template by case-insensitive classname.
pub fn find_empires_template(classname: &str) -> Option<&'static EmpiresEntityTemplate> {
    let want = classname.trim();
    EMPIRES_ENTITY_TEMPLATES
        .iter()
        .find(|t| t.classname.eq_ignore_ascii_case(want))
}

/// Empires `emp_info_params.Skin` camouflage theme index (0..=6 from `empires.fgd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EmpiresCamoSkin {
    Default = 0,
    Woodland = 1,
    Snow = 2,
    Desert = 3,
    Urban = 4,
    Custom = 5,
    Custom2 = 6,
}

impl EmpiresCamoSkin {
    pub const ALL: [Self; 7] = [
        Self::Default,
        Self::Woodland,
        Self::Snow,
        Self::Desert,
        Self::Urban,
        Self::Custom,
        Self::Custom2,
    ];

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Default),
            1 => Some(Self::Woodland),
            2 => Some(Self::Snow),
            3 => Some(Self::Desert),
            4 => Some(Self::Urban),
            5 => Some(Self::Custom),
            6 => Some(Self::Custom2),
            _ => None,
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Woodland => "Woodland",
            Self::Snow => "Snow",
            Self::Desert => "Desert",
            Self::Urban => "Urban",
            Self::Custom => "Custom",
            Self::Custom2 => "Custom 2",
        }
    }

    pub const fn label_de(self) -> &'static str {
        match self {
            Self::Default => "Standard",
            Self::Woodland => "Wald",
            Self::Snow => "Schnee",
            Self::Desert => "Wüste",
            Self::Urban => "Stadt",
            Self::Custom => "Eigene",
            Self::Custom2 => "Eigene 2",
        }
    }
}

/// Maps a [`BiomeDressingKind`] to the matching Empires `emp_info_params.Skin` camouflage theme.
pub const fn camo_skin_for_biome(biome: BiomeDressingKind) -> EmpiresCamoSkin {
    match biome {
        BiomeDressingKind::Alpine | BiomeDressingKind::MountainFortress => EmpiresCamoSkin::Snow,
        BiomeDressingKind::Canyon | BiomeDressingKind::Coast | BiomeDressingKind::Islands => {
            EmpiresCamoSkin::Woodland
        }
        BiomeDressingKind::Mesa => EmpiresCamoSkin::Desert,
    }
}
