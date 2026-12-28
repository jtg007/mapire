//! Source 2013 BSP budgets, runtime edict counting, and player-scaled vehicle headroom.

use omni_map::Map;

use crate::empires::{names_in_templates, prop_ci};
use crate::model::{CheckCategory, CheckConfig, CheckFinding, Severity, VehicleHeadroom};

pub const LIMIT_EDICTS: usize = 2048;
pub const LIMIT_BRUSHES: usize = 8192;
pub const LIMIT_BRUSH_SIDES: usize = 65536;
pub const LIMIT_PROP_STATIC: usize = 4096;
pub const SOURCE_MAX_COORD_HU: f64 = 16_352.0;

const BUILDING_RESERVED_EDICTS: usize = 180;
const EDICTS_PER_PLAYER: usize = 5;
const EDICTS_PER_VEHICLE: usize = 8;

/// Entity classnames stripped at compile time or never occupying a networked edict slot.
pub const NON_EDICT_ENTITY_CLASSES: &[&str] = &[
    "func_detail",
    "func_viscluster",
    "func_occluder",
    "func_areaportal",
    "func_areaportalwindow",
    "prop_static",
    "info_lighting",
    "info_overlay",
    "info_overlay_accessor",
    "infodecal",
    "env_cubemap",
    "light",
    "light_environment",
    "light_spot",
    "light_projected",
    "light_directional",
    "info_null",
    "info_no_dynamic_shadow",
    "info_node",
    "info_node_air",
    "info_node_hint",
    "info_node_air_hint",
    "info_node_climb",
];

pub fn is_non_edict_class(classname: &str) -> bool {
    let lower = classname.trim().to_ascii_lowercase();
    NON_EDICT_ENTITY_CLASSES.contains(&lower.as_str())
}

/// Summary counters gathered during the budget & edict pass.
#[derive(Debug, Clone, Copy)]
pub struct BudgetSnapshot {
    pub headroom: VehicleHeadroom,
    pub brush_count: usize,
    pub brush_side_count: usize,
    pub static_prop_count: usize,
}

/// Compute player-scaled Empires edict & vehicle headroom.
///
/// Anchored at 64 players (`warn = 350`, `max = 600` static map edicts) and scales cleanly
/// for `2..=64` players (matching Empires' 64-player cap) so smaller servers get proportionally
/// higher static map headroom while 64p servers preserve full vehicle/building capacity.
pub fn compute_vehicle_headroom(used_edicts: usize, config: &CheckConfig) -> VehicleHeadroom {
    let target_players = config.clamped_players();
    let delta_players = 64i64 - i64::from(target_players);
    let warn_static_edicts = (350i64 + delta_players * 7).clamp(120, 1200) as usize;
    let max_static_edicts = (600i64 + delta_players * 7).clamp(250, 1450) as usize;
    let player_reserved_edicts = (target_players as usize) * EDICTS_PER_PLAYER;
    let building_reserved_edicts = BUILDING_RESERVED_EDICTS;
    let free_edicts = LIMIT_EDICTS.saturating_sub(used_edicts);
    let estimated_buildable_vehicles = free_edicts
        .saturating_sub(player_reserved_edicts + building_reserved_edicts)
        / EDICTS_PER_VEHICLE;

    let status = if used_edicts > LIMIT_EDICTS || used_edicts > max_static_edicts {
        Severity::Error
    } else if used_edicts > warn_static_edicts {
        Severity::Warning
    } else {
        Severity::Ok
    };

    VehicleHeadroom {
        target_players,
        used_edicts,
        max_edicts: LIMIT_EDICTS,
        free_edicts,
        warn_static_edicts,
        max_static_edicts,
        player_reserved_edicts,
        building_reserved_edicts,
        estimated_buildable_vehicles,
        status,
    }
}

/// Check networked edicts, vehicle headroom, Source brush/prop budgets, bounds, and micro-solids.
pub fn check_edicts_and_budgets(
    map: &Map,
    config: &CheckConfig,
    findings: &mut Vec<CheckFinding>,
) -> BudgetSnapshot {
    let mut used_edicts = 1usize; // worldspawn always occupies edict 0
    let mut static_prop_count = 0usize;
    let mut brush_count = map.blocks.len();
    let mut brush_side_count: usize = map.blocks.iter().map(|b| b.faces.len()).sum();

    let templates = names_in_templates(map);
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        // The game takes the parts of a `point_template` off the map and makes copies later.
        let is_waiting = prop_ci(ent, "targetname")
            .is_some_and(|n| templates.contains(&n.trim().to_ascii_lowercase()));
        if cls == "prop_static" {
            static_prop_count += 1;
        } else if !cls.is_empty() && !is_waiting && !is_non_edict_class(&cls) {
            used_edicts += 1;
        }
        brush_count += ent.blocks.len();
        brush_side_count += ent.blocks.iter().map(|b| b.faces.len()).sum::<usize>();
    }

    let mut headroom = compute_vehicle_headroom(used_edicts, config);
    // The lower limit keeps room for vehicles. Teams on foot never build any.
    if headroom.status == Severity::Warning && crate::empires::is_on_foot(map) {
        headroom.warn_static_edicts = headroom.max_static_edicts;
        headroom.status = Severity::Ok;
    }
    emit_edict_findings(&headroom, findings);

    check_limit(
        "brushes",
        "Brushes",
        "Blöcke",
        brush_count,
        LIMIT_BRUSHES,
        findings,
    );
    check_limit(
        "brush_sides",
        "Brush sides",
        "Blockflächen",
        brush_side_count,
        LIMIT_BRUSH_SIDES,
        findings,
    );
    check_limit(
        "prop_static",
        "Static props",
        "Statische Props",
        static_prop_count,
        LIMIT_PROP_STATIC,
        findings,
    );

    check_geometry_bounds_and_slivers(map, findings);

    BudgetSnapshot {
        headroom,
        brush_count,
        brush_side_count,
        static_prop_count,
    }
}

fn emit_edict_findings(h: &VehicleHeadroom, findings: &mut Vec<CheckFinding>) {
    if h.used_edicts > h.max_edicts {
        findings.push(CheckFinding {
            code: "edicts_exceed_source_limit".to_owned(),
            category: CheckCategory::EdictsAndVehicles,
            severity: Severity::Error,
            message_en: format!(
                "Map uses {}/{} networked edicts — server will crash on load.",
                h.used_edicts, h.max_edicts
            ),
            message_de: format!(
                "Die Karte nutzt {}/{} Netzwerk-Edicts — der Server stürzt beim Laden ab.",
                h.used_edicts, h.max_edicts
            ),
            target_ids: Vec::new(),
            fix: None,
        });
    } else if h.used_edicts > h.max_static_edicts {
        findings.push(CheckFinding {
            code: "edicts_starve_vehicles".to_owned(),
            category: CheckCategory::EdictsAndVehicles,
            severity: Severity::Error,
            message_en: format!(
                "Static map edicts ({}) exceed the {}p Empires safety cap ({}). Only {} free (~{} vehicles) — commanders may be unable to build vehicles/buildings in late-game!",
                h.used_edicts,
                h.target_players,
                h.max_static_edicts,
                h.free_edicts,
                h.estimated_buildable_vehicles
            ),
            message_de: format!(
                "Statische Karten-Edicts ({}) überschreiten das {}p-Empires-Limit ({}). Nur {} frei (~{} Fahrzeuge) — Commander können im späten Spiel ggf. keine Fahrzeuge/Gebäude mehr bauen!",
                h.used_edicts,
                h.target_players,
                h.max_static_edicts,
                h.free_edicts,
                h.estimated_buildable_vehicles
            ),
            target_ids: Vec::new(),
            fix: None,
        });
    } else if h.used_edicts > h.warn_static_edicts {
        findings.push(CheckFinding {
            code: "edicts_high_for_vehicles".to_owned(),
            category: CheckCategory::EdictsAndVehicles,
            severity: Severity::Warning,
            message_en: format!(
                "Static map edicts ({}) exceed the {}p recommended target ({}). {} free (~{} buildable vehicles remaining).",
                h.used_edicts,
                h.target_players,
                h.warn_static_edicts,
                h.free_edicts,
                h.estimated_buildable_vehicles
            ),
            message_de: format!(
                "Statische Karten-Edicts ({}) liegen über dem {}p-Zielwert ({}). {} frei (~{} baubare Fahrzeuge verbleibend).",
                h.used_edicts,
                h.target_players,
                h.warn_static_edicts,
                h.free_edicts,
                h.estimated_buildable_vehicles
            ),
            target_ids: Vec::new(),
            fix: None,
        });
    }
}

fn check_limit(
    key: &str,
    label_en: &str,
    label_de: &str,
    used: usize,
    limit: usize,
    findings: &mut Vec<CheckFinding>,
) {
    let warn_at = (limit * 4) / 5;
    if used > limit {
        findings.push(CheckFinding {
            code: format!("limit_exceeded_{key}"),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Error,
            message_en: format!("{label_en} ({used}) exceed Source Engine limit ({limit})."),
            message_de: format!("{label_de} ({used}) überschreiten das Source-Limit ({limit})."),
            target_ids: Vec::new(),
            fix: None,
        });
    } else if used >= warn_at {
        findings.push(CheckFinding {
            code: format!("limit_high_{key}"),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Warning,
            message_en: format!("{label_en} ({used}/{limit}) are above 80% of the Source limit."),
            message_de: format!("{label_de} ({used}/{limit}) liegen über 80 % des Source-Limits."),
            target_ids: Vec::new(),
            fix: None,
        });
    }
}

fn check_geometry_bounds_and_slivers(map: &Map, findings: &mut Vec<CheckFinding>) {
    let mut out_of_bounds = Vec::new();
    let mut slivers = Vec::new();
    let mut invalid = Vec::new();

    let all_blocks = map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()));

    for block in all_blocks {
        match block.validate() {
            Ok(metrics) => {
                if metrics.is_micro {
                    slivers.push(block.id.clone());
                }
                let b = metrics.bounds;
                let max_abs = b.min.abs().max_element().max(b.max.abs().max_element());
                if max_abs > SOURCE_MAX_COORD_HU {
                    out_of_bounds.push(block.id.clone());
                }
            }
            Err(_) => invalid.push(block.id.clone()),
        }
    }

    if !invalid.is_empty() {
        findings.push(CheckFinding {
            code: "invalid_convex_blocks".to_owned(),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Error,
            message_en: format!(
                "{} block(s) failed convex geometry validation and may break VBSP.",
                invalid.len()
            ),
            message_de: format!(
                "{} Block/Blöcke sind geometrisch ungültig und können VBSP abbrechen lassen.",
                invalid.len()
            ),
            target_ids: invalid,
            fix: None,
        });
    }
    if !slivers.is_empty() {
        findings.push(CheckFinding {
            code: "micro_sliver_blocks".to_owned(),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Warning,
            message_en: format!(
                "{} micro-sliver block(s) (< 1 HU) detected — remove or thicken them.",
                slivers.len()
            ),
            message_de: format!(
                "{} sehr dünne(r) Block/Blöcke (< 1 HU) erkannt — bitte entfernen oder verdicken.",
                slivers.len()
            ),
            target_ids: slivers,
            fix: None,
        });
    }
    if !out_of_bounds.is_empty() {
        findings.push(CheckFinding {
            code: "blocks_outside_source_coord_limit".to_owned(),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Error,
            message_en: format!(
                "{} block(s) exceed Source's ±{} HU world coordinate limit.",
                out_of_bounds.len(),
                SOURCE_MAX_COORD_HU as i32
            ),
            message_de: format!(
                "{} Block/Blöcke überschreiten die Source-Weltgrenze von ±{} HU.",
                out_of_bounds.len(),
                SOURCE_MAX_COORD_HU as i32
            ),
            target_ids: out_of_bounds,
            fix: None,
        });
    }
}
