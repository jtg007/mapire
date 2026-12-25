//! Canonical registry of the 13 verified Empires 2.39 & Bot map zones (`Paket 6.2`).
//!
//! Covers worldspawn clip brushes, Empires gameplay/restriction brush entities, and Source/Bot
//! `func_nav_*` volumes with FGD-verified keyvalues and minimap/UI classification helpers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{Block, Entity};

/// High-level palette category for a map zone brush or brush entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapZoneCategory {
    Clip,
    Empires,
    Bot,
}

/// All 13 verified Empires 2.39 and Bot map zone kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapZoneKind {
    ClipAll,
    PlayerClip,
    BlockBullets,
    CommRestrict,
    EngRestrict,
    MineRestrict,
    InfantryRestrict,
    TriggerHurt,
    VehicleRepair,
    VehicleSpawn,
    NavAvoid,
    NavPrefer,
    NavBlocker,
}

impl MapZoneKind {
    /// Complete ordered list of all 13 verified map zone kinds.
    pub const ALL: [Self; 13] = [
        Self::ClipAll,
        Self::PlayerClip,
        Self::BlockBullets,
        Self::CommRestrict,
        Self::EngRestrict,
        Self::MineRestrict,
        Self::InfantryRestrict,
        Self::TriggerHurt,
        Self::VehicleRepair,
        Self::VehicleSpawn,
        Self::NavAvoid,
        Self::NavPrefer,
        Self::NavBlocker,
    ];
}

/// Team filter for team-aware Empires and Bot map zones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapZoneTeam {
    All,
    Be,
    Nf,
}

impl MapZoneTeam {
    /// Swaps Brenodi Empire (`Be`) and Northern Faction (`Nf`); leaves `All` unchanged.
    pub const fn swap(self) -> Self {
        match self {
            Self::All => Self::All,
            Self::Be => Self::Nf,
            Self::Nf => Self::Be,
        }
    }
}

/// Authoritative specification for one [`MapZoneKind`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapZoneSpec {
    pub kind: MapZoneKind,
    pub category: MapZoneCategory,
    pub classname: Option<&'static str>,
    pub brush_material: &'static str,
    pub color_rgba: [f32; 4],
    pub supports_team: bool,
    pub default_height_hu: f64,
    pub label_en: &'static str,
    pub label_de: &'static str,
}

const TRIG: &str = "TOOLS/TOOLSTRIGGER";
/// Empires restriction/repair/spawn brush entities do not hide `TOOLSTRIGGER` in C++ `Spawn()`.
const NODRAW: &str = "TOOLS/TOOLSNODRAW";

const ZONE_SPECS: [MapZoneSpec; 13] = [
    MapZoneSpec {
        kind: MapZoneKind::ClipAll,
        category: MapZoneCategory::Clip,
        classname: None,
        brush_material: "TOOLS/TOOLSCLIP",
        color_rgba: [0.90, 0.22, 0.22, 0.45],
        supports_team: false,
        default_height_hu: 128.0,
        label_en: "Clip (All)",
        label_de: "Clip (Alle)",
    },
    MapZoneSpec {
        kind: MapZoneKind::PlayerClip,
        category: MapZoneCategory::Clip,
        classname: None,
        brush_material: "TOOLS/TOOLSPLAYERCLIP",
        color_rgba: [0.96, 0.48, 0.72, 0.45],
        supports_team: false,
        default_height_hu: 128.0,
        label_en: "Player Clip",
        label_de: "Spieler-Clip",
    },
    MapZoneSpec {
        kind: MapZoneKind::BlockBullets,
        category: MapZoneCategory::Clip,
        classname: None,
        brush_material: "TOOLS/TOOLSBLOCKBULLETS",
        color_rgba: [0.95, 0.62, 0.16, 0.45],
        supports_team: false,
        default_height_hu: 128.0,
        label_en: "Block Bullets",
        label_de: "Kugelsperre",
    },
    MapZoneSpec {
        kind: MapZoneKind::CommRestrict,
        category: MapZoneCategory::Empires,
        classname: Some("emp_comm_restrict"),
        brush_material: NODRAW,
        color_rgba: [0.95, 0.18, 0.22, 0.50],
        supports_team: false,
        default_height_hu: 128.0,
        label_en: "Comm Build Restrict",
        label_de: "Comm-Bauverbot",
    },
    MapZoneSpec {
        kind: MapZoneKind::EngRestrict,
        category: MapZoneCategory::Empires,
        classname: Some("emp_eng_restrict"),
        brush_material: NODRAW,
        color_rgba: [0.92, 0.45, 0.15, 0.50],
        supports_team: true,
        default_height_hu: 128.0,
        label_en: "Eng Build Restrict",
        label_de: "Pionier-Bauverbot",
    },
    MapZoneSpec {
        kind: MapZoneKind::MineRestrict,
        category: MapZoneCategory::Empires,
        classname: Some("emp_mine_restrict"),
        brush_material: NODRAW,
        color_rgba: [0.86, 0.26, 0.65, 0.50],
        supports_team: false,
        default_height_hu: 64.0,
        label_en: "Mine Restrict",
        label_de: "Minen-Sperrzone",
    },
    MapZoneSpec {
        kind: MapZoneKind::InfantryRestrict,
        category: MapZoneCategory::Empires,
        classname: Some("emp_infantry_restrict"),
        brush_material: NODRAW,
        color_rgba: [0.92, 0.34, 0.28, 0.50],
        supports_team: true,
        default_height_hu: 128.0,
        label_en: "Infantry Restrict",
        label_de: "Infanterie-Sperre",
    },
    MapZoneSpec {
        kind: MapZoneKind::TriggerHurt,
        category: MapZoneCategory::Empires,
        classname: Some("trigger_hurt"),
        brush_material: TRIG,
        color_rgba: [0.88, 0.12, 0.12, 0.55],
        supports_team: true,
        default_height_hu: 128.0,
        label_en: "Trigger Hurt",
        label_de: "Schadenszone",
    },
    MapZoneSpec {
        kind: MapZoneKind::VehicleRepair,
        category: MapZoneCategory::Empires,
        classname: Some("emp_vehicle_repair_brush"),
        brush_material: NODRAW,
        color_rgba: [0.22, 0.85, 0.55, 0.50],
        supports_team: true,
        default_height_hu: 160.0,
        label_en: "Vehicle Repair",
        label_de: "Fahrzeug-Reparatur",
    },
    MapZoneSpec {
        kind: MapZoneKind::VehicleSpawn,
        category: MapZoneCategory::Empires,
        classname: Some("emp_vehicle_spawn_brush"),
        brush_material: NODRAW,
        color_rgba: [0.30, 0.65, 0.96, 0.50],
        supports_team: true,
        default_height_hu: 160.0,
        label_en: "Vehicle Spawn",
        label_de: "Fahrzeug-Spawn",
    },
    MapZoneSpec {
        kind: MapZoneKind::NavAvoid,
        category: MapZoneCategory::Bot,
        classname: Some("func_nav_avoid"),
        brush_material: TRIG,
        color_rgba: [0.96, 0.78, 0.20, 0.45],
        supports_team: true,
        default_height_hu: 128.0,
        label_en: "Bot Nav Avoid",
        label_de: "Bot-Meidezone",
    },
    MapZoneSpec {
        kind: MapZoneKind::NavPrefer,
        category: MapZoneCategory::Bot,
        classname: Some("func_nav_prefer"),
        brush_material: TRIG,
        color_rgba: [0.36, 0.86, 0.40, 0.45],
        supports_team: true,
        default_height_hu: 128.0,
        label_en: "Bot Nav Prefer",
        label_de: "Bot-Vorzugsroute",
    },
    MapZoneSpec {
        kind: MapZoneKind::NavBlocker,
        category: MapZoneCategory::Bot,
        classname: Some("func_nav_blocker"),
        brush_material: TRIG,
        color_rgba: [0.64, 0.26, 0.88, 0.48],
        supports_team: true,
        default_height_hu: 128.0,
        label_en: "Bot Nav Blocker",
        label_de: "Bot-Nav-Blocker",
    },
];

/// Returns the static specification for `kind`.
pub fn map_zone_spec(kind: MapZoneKind) -> &'static MapZoneSpec {
    &ZONE_SPECS[kind as usize]
}

/// Builds FGD-verified entity keyvalues for `kind`, `team`, `damage`, and `nav_tags`.
pub fn build_zone_entity_keyvalues(
    kind: MapZoneKind,
    team: MapZoneTeam,
    damage: u32,
    nav_tags: &str,
) -> BTreeMap<String, String> {
    let mut kv = BTreeMap::new();
    let mut set = |k: &str, v: &str| {
        kv.insert(k.to_owned(), v.to_owned());
    };
    let be_flag = matches!(team, MapZoneTeam::All | MapZoneTeam::Be);
    let nf_flag = matches!(team, MapZoneTeam::All | MapZoneTeam::Nf);
    match kind {
        MapZoneKind::ClipAll
        | MapZoneKind::PlayerClip
        | MapZoneKind::BlockBullets
        | MapZoneKind::CommRestrict
        | MapZoneKind::MineRestrict => {}
        MapZoneKind::EngRestrict => {
            set("restrictImp", if be_flag { "2" } else { "0" });
            set("restrictNF", if nf_flag { "2" } else { "0" });
            set("turretRestrict", "3");
        }
        MapZoneKind::InfantryRestrict => {
            set("allowBE", if team == MapZoneTeam::Be { "1" } else { "0" });
            set("allowNF", if team == MapZoneTeam::Nf { "1" } else { "0" });
            set("allowScout", "1");
            set("allowRifleman", "1");
            set("allowGrenadier", "1");
            set("allowEngineer", "1");
        }
        MapZoneKind::TriggerHurt => {
            let flags = match team {
                MapZoneTeam::Be => "16385", // 1 | 16384
                MapZoneTeam::Nf => "8193",  // 1 | 8192
                MapZoneTeam::All => "67",   // 1 | 2 | 64
            };
            let dmg = damage.to_string();
            let cap = damage.saturating_mul(2).max(200).to_string();
            set("StartDisabled", "0");
            set("spawnflags", flags);
            set("damage", &dmg);
            set("damagecap", &cap);
            set("damagetype", "0");
            set("damagemodel", "0");
            set("nodmgforce", "0");
        }
        MapZoneKind::VehicleRepair => {
            set("Enabled", "1");
            set("BEEnabled", if be_flag { "1" } else { "0" });
            set("NFEnabled", if nf_flag { "1" } else { "0" });
            set("AmountToRepair", "1");
            set("AmmoToGive", "1");
            set("ThinkTime", "0");
        }
        MapZoneKind::VehicleSpawn => {
            set("Enabled", "1");
            set("BEEnabled", if be_flag { "1" } else { "0" });
            set("NFEnabled", if nf_flag { "1" } else { "0" });
        }
        MapZoneKind::NavAvoid | MapZoneKind::NavPrefer => {
            let team_val = match team {
                MapZoneTeam::Be => "3",
                MapZoneTeam::Nf => "2",
                MapZoneTeam::All => "-2",
            };
            set("team", team_val);
            set("tags", nav_tags.trim());
            set("start_disabled", "0");
        }
        MapZoneKind::NavBlocker => {
            let team_val = match team {
                MapZoneTeam::Be => "3",
                MapZoneTeam::Nf => "2",
                MapZoneTeam::All => "-1",
            };
            set("teamToBlock", team_val);
            set("affectsFlow", "1");
        }
    }
    kv
}

/// Classifies a brush entity into its [`MapZoneKind`] for 2D minimap and UI overlays.
pub fn classify_entity_zone_kind(ent: &Entity) -> Option<MapZoneKind> {
    match ent.classname.trim().to_ascii_lowercase().as_str() {
        "emp_comm_restrict" => Some(MapZoneKind::CommRestrict),
        "emp_eng_restrict" => Some(MapZoneKind::EngRestrict),
        "emp_mine_restrict" => Some(MapZoneKind::MineRestrict),
        "emp_infantry_restrict" => Some(MapZoneKind::InfantryRestrict),
        "trigger_hurt" => Some(MapZoneKind::TriggerHurt),
        "emp_vehicle_repair_brush" => Some(MapZoneKind::VehicleRepair),
        "emp_vehicle_spawn_brush" => Some(MapZoneKind::VehicleSpawn),
        "func_nav_avoid" => Some(MapZoneKind::NavAvoid),
        "func_nav_prefer" => Some(MapZoneKind::NavPrefer),
        "func_nav_blocker" => Some(MapZoneKind::NavBlocker),
        _ => None,
    }
}

/// Classifies a worldspawn brush into one of the 3 clip [`MapZoneKind`] variants when all faces
/// are matching clip tools or `TOOLS/TOOLSNODRAW`.
pub fn classify_block_zone_kind(blk: &Block) -> Option<MapZoneKind> {
    if blk.faces.is_empty() {
        return None;
    }
    let (mut has_clip, mut has_player_clip, mut has_block_bullets) = (false, false, false);
    for face in &blk.faces {
        let norm = face.material.trim().replace('\\', "/").to_ascii_lowercase();
        let base = norm
            .trim_start_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("");
        match base {
            "toolsclip" => has_clip = true,
            "toolsplayerclip" => has_player_clip = true,
            "toolsblockbullets" => has_block_bullets = true,
            "toolsnodraw" => {}
            _ => return None,
        }
    }
    if has_clip {
        Some(MapZoneKind::ClipAll)
    } else if has_player_clip {
        Some(MapZoneKind::PlayerClip)
    } else if has_block_bullets {
        Some(MapZoneKind::BlockBullets)
    } else {
        None
    }
}
