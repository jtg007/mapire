//! Mistakes that the game swallows without a word: objects below the ground, triggers nobody can
//! trigger, and a second sun or master fog.

use glam::DVec3;
use omni_map::{Block, Entity, Map, block_has_displacement, sample_displacement_height_at};

use crate::empires::prop_ci;
use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

/// Deeper than this below the terrain, an object no longer stands on uneven ground.
const BURIED_HU: f64 = 40.0;
/// A floor this far below an object still carries it, for example in a tunnel.
const FLOOR_BELOW_HU: f64 = 256.0;
const MAX_BURIED: usize = 8;
/// Triggers that do nothing without a flag that says who may trigger them.
const NEEDS_FLAGS: &[&str] = &[
    "trigger_multiple",
    "trigger_once",
    "trigger_hurt",
    "trigger_push",
    "trigger_teleport",
    "trigger_look",
];

pub(crate) fn check_common_mistakes(map: &Map, findings: &mut Vec<CheckFinding>) {
    check_buried(map, findings);
    check_triggers_for_nobody(map, findings);
    let suns = of_class(map, "light_environment").map(|e| e.id.clone());
    push_double(
        findings,
        "several_suns",
        suns.collect(),
        "`light_environment` objects: the map gets light and shadows from only one of them. Delete the others.",
        "`light_environment`-Objekte: Die Map bekommt Licht und Schatten nur von einem davon. Die anderen löschen.",
    );
    let masters = of_class(map, "env_fog_controller").filter(|e| flags(e) & 1 == 1);
    let (stand_ins, real): (Vec<&Entity>, Vec<&Entity>) = masters.partition(|e| is_stand_in(e));
    let ids = |all: &[&Entity]| all.iter().map(|e| e.id.clone()).collect::<Vec<_>>();
    let before = findings.len();
    push_double(
        findings,
        "several_master_fogs",
        [ids(&real), ids(&stand_ins)].concat(),
        "`env_fog_controller` objects are the master (spawnflags 1): which fog players see is left to chance. Keep one master.",
        "`env_fog_controller`-Objekte sind Hauptnebel (spawnflags 1): Welchen Nebel die Spieler sehen, ist Zufall. Nur einen behalten.",
    );
    if let ([_], Some(double)) = (&real[..], findings.get_mut(before)) {
        double.fix = Some(SuggestedFix::SetEntityProperty {
            entity_ids: ids(&stand_ins),
            key: "spawnflags".to_owned(),
            value: "0".to_owned(),
        });
    }
}

/// The fog that the auto-fix put into a map without one, untouched since.
fn is_stand_in(e: &Entity) -> bool {
    let is = |key, value| prop_ci(e, key).is_some_and(|v| v.trim() == value);
    e.name.is_none()
        && is("fogstart", "4096")
        && is("fogend", "24576")
        && is("fogcolor", "180 198 220")
}

/// Players see this fog; a map may hold more fogs that a trigger switches to.
pub(crate) fn is_master_fog(e: &Entity) -> bool {
    flags(e) & 1 == 1 && prop_ci(e, "fogenable").is_some_and(|v| v.trim() == "1")
}

pub(crate) fn of_class<'a>(map: &'a Map, class: &'a str) -> impl Iterator<Item = &'a Entity> {
    map.entities
        .iter()
        .filter(move |e| e.classname.eq_ignore_ascii_case(class))
}

fn flags(e: &Entity) -> i64 {
    prop_ci(e, "spawnflags")
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

fn push_double(findings: &mut Vec<CheckFinding>, code: &str, ids: Vec<String>, en: &str, de: &str) {
    if ids.len() > 1 {
        let count = ids.len();
        findings.push(finding(
            code,
            Severity::Warning,
            (format!("{count} {en}"), format!("{count} {de}")),
            ids,
            None,
        ));
    }
}

fn finding(
    code: &str,
    severity: Severity,
    (message_en, message_de): (String, String),
    target_ids: Vec<String>,
    fix: Option<SuggestedFix>,
) -> CheckFinding {
    CheckFinding {
        code: code.to_owned(),
        category: CheckCategory::EmpiresRules,
        severity,
        message_en,
        message_de,
        target_ids,
        fix,
    }
}

fn check_triggers_for_nobody(map: &Map, findings: &mut Vec<CheckFinding>) {
    let ids: Vec<String> = map
        .entities
        .iter()
        .filter(|e| {
            let class = e.classname.to_ascii_lowercase();
            NEEDS_FLAGS.contains(&class.as_str()) && flags(e) == 0
        })
        .map(|e| e.id.clone())
        .collect();
    if ids.is_empty() {
        return;
    }
    let count = ids.len();
    let text = (
        format!(
            "{count} trigger(s) have no spawnflags, so nobody can set them off. 1 = players, 8 = physics objects."
        ),
        format!(
            "{count} Auslöser ohne spawnflags: Niemand kann sie auslösen. 1 = Spieler, 8 = Physikobjekte."
        ),
    );
    let fix = SuggestedFix::SetEntityProperty {
        entity_ids: ids.clone(),
        key: "spawnflags".to_owned(),
        value: "1".to_owned(),
    };
    findings.push(finding(
        "trigger_for_nobody",
        Severity::Warning,
        text,
        ids,
        Some(fix),
    ));
}

fn must_stand_free(class: &str) -> bool {
    let class = class.to_ascii_lowercase();
    class.starts_with("emp_building_")
        || class.starts_with("emp_info_player_")
        || matches!(
            class.as_str(),
            "emp_nf_commander" | "emp_imp_commander" | "emp_resource_point"
        )
}

/// Commanders, buildings and spawns below the terrain without a floor of their own.
fn check_buried(map: &Map, findings: &mut Vec<CheckFinding>) {
    let objects: Vec<(&Entity, DVec3)> = map
        .entities
        .iter()
        .filter(|e| e.blocks.is_empty() && must_stand_free(&e.classname))
        .filter_map(|e| Some((e, e.origin()?)))
        .collect();
    if objects.is_empty() {
        return;
    }
    let (ground, blocks): (Vec<&Block>, Vec<&Block>) =
        map.blocks.iter().partition(|b| block_has_displacement(b));
    let floors: Vec<(DVec3, DVec3)> = blocks
        .into_iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
        .filter(|b| {
            let tool = |m: &str| m.to_ascii_uppercase().starts_with("TOOLS/");
            b.faces.iter().any(|f| !tool(&f.material))
        })
        .filter_map(|b| b.bounds().ok().map(|b| (b.min, b.max)))
        .collect();
    let mut buried = 0;
    for (e, at) in objects {
        let carries = |z: f64| z <= at.z + BURIED_HU && z >= at.z - FLOOR_BELOW_HU;
        let on_floor = floors.iter().any(|(low, high)| {
            at.x >= low.x && at.x <= high.x && at.y >= low.y && at.y <= high.y && carries(high.z)
        });
        if on_floor {
            continue;
        }
        let heights = ground.iter().filter_map(|b| {
            sample_displacement_height_at(std::slice::from_ref(*b), at.x, at.y, None)
        });
        let heights: Vec<f64> = heights.collect();
        if heights.is_empty() || heights.iter().any(|z| carries(*z)) {
            continue;
        }
        let above = heights.iter().copied().filter(|z| *z > at.z);
        let surface = above.fold(f64::INFINITY, f64::min);
        if !surface.is_finite() {
            continue;
        }
        buried += 1;
        if buried > MAX_BURIED {
            break;
        }
        let (name, depth) = (e.name.as_deref().unwrap_or(&e.id), (surface - at.z).round());
        let text = (
            format!(
                "`{name}` ({}) is {depth} HU below the ground and stuck there.",
                e.classname
            ),
            format!(
                "`{name}` ({}) liegt {depth} HU unter dem Boden und steckt dort fest.",
                e.classname
            ),
        );
        let fix = SuggestedFix::SetEntityProperty {
            entity_ids: vec![e.id.clone()],
            key: "origin".to_owned(),
            value: format!("{} {} {}", at.x, at.y, surface.ceil() + 2.0),
        };
        findings.push(finding(
            "object_below_ground",
            Severity::Error,
            text,
            vec![e.id.clone()],
            Some(fix),
        ));
    }
}
