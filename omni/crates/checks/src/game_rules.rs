//! Rules of the game that no FGD tells, each one seen in the running game.
//!
//! One line per rule. `describe` shows them next to the fields of a class, so that nobody has to
//! find them out twice; [`check_game_rules`] reports those that a map can break unnoticed.

use omni_map::{Entity, IoConnection, Map};

use crate::empires::{names_in_templates, prop_ci};
use crate::empires_fgd_traps::push_empires_finding;
use crate::model::{CheckFinding, Severity, SuggestedFix};

/// A rule that holds for one entity class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GameRule {
    pub classname: &'static str,
    pub text: &'static str,
}

const fn rule(classname: &'static str, text: &'static str) -> GameRule {
    GameRule { classname, text }
}

pub const GAME_RULES: &[GameRule] = &[
    rule(
        "emp_cap_point",
        "Needs canNFCap/canImpCap 1 and playersRequiredNF/Imp >= 1, or nobody can capture it. Use TOOLS/TOOLSNODRAW: the game draws TOOLSTRIGGER on it.",
    ),
    rule(
        "emp_info_player_nf",
        "Needs spawnEnabled 1. pointNumber = flag that must be owned, 0 = always.",
    ),
    rule(
        "emp_info_player_imp",
        "Needs spawnEnabled 1. pointNumber = flag that must be owned, 0 = always.",
    ),
    rule(
        "emp_info_params",
        "InputNFWin/InputImpWin end the round. Ask for money with Get..., feed OnGet... into logic_compare SetValue, then Compare 0.1 s later.",
    ),
    rule(
        "logic_auto",
        "Never fires inside a point_template; use a logic_timer that kills itself.",
    ),
    rule(
        "logic_relay",
        "Spawnflag 1 removes it after the first Trigger; a second one is a console error. If several things trigger it, leave the flag off and send Disable.",
    ),
    rule(
        "env_cubemap",
        "A build only packs placeholders. Bake reflections in the game after the final build; every new build throws them away.",
    ),
    rule(
        "logic_branch_listener",
        "Fires only when the overall state changes, or on Test.",
    ),
    rule(
        "point_template",
        "Renames its parts to name&0001. A target of name* still finds them all. OnEntitySpawned fires once per ForceSpawn.",
    ),
    rule(
        "generic_actor",
        "Walks only with info_node every ~180 HU. Spawns with 8 health, SetHealth cannot exceed it: send AddOutput `max_health 70`, then `health 70`.",
    ),
    rule(
        "aiscripted_schedule",
        "goalent !pvsplayer hunts a player that this object can see. Fire StartSchedule again every 4 s, not more often, and only once an actor exists, or the console fills with errors.",
    ),
    rule(
        "func_tracktrain",
        "Drives through closed doors and brushes. StartBackward needs velocitytype 0; orientationtype 2 with angles on every path_track keeps it from turning round.",
    ),
    rule(
        "env_wind",
        "Never moves models: this engine has no $treesway. A banner that waves needs its own animated prop_dynamic.",
    ),
    rule(
        "trigger_multiple",
        "With parentname it follows a train. OnEndTouchAll fires when the last one leaves.",
    ),
];

/// What the running game has taught about `classname`.
pub fn game_rules_for(classname: &str) -> impl Iterator<Item = &'static str> {
    GAME_RULES
        .iter()
        .filter(move |r| r.classname.eq_ignore_ascii_case(classname))
        .map(|r| r.text)
}

/// Reports what breaks a rule and would only show in the game.
pub(crate) fn check_game_rules(map: &Map, findings: &mut Vec<CheckFinding>) {
    let is = |e: &Entity, class: &str| e.classname.trim().eq_ignore_ascii_case(class);
    let ids = |keep: &dyn Fn(&Entity) -> bool| -> Vec<String> {
        let kept = map.entities.iter().filter(|e| keep(e));
        kept.map(|e| e.id.clone()).collect()
    };
    let mut report = |code: &str, severity, ids: Vec<String>, en: &str, de: &str, fix| {
        if !ids.is_empty() {
            let n = ids.len();
            let (en, de) = (format!("{n} {en}"), format!("{n} {de}"));
            push_empires_finding(findings, code, severity, en, de, ids, fix);
        }
    };

    let shown = ids(&|e| {
        is(e, "emp_cap_point")
            && e.blocks.iter().flat_map(|b| &b.faces).any(|f| {
                let material = f.material.replace('\\', "/");
                material.eq_ignore_ascii_case("TOOLS/TOOLSTRIGGER")
            })
    });
    let fix = SuggestedFix::HideFlagZones {
        entity_ids: shown.clone(),
    };
    report(
        "flag_zone_visible",
        Severity::Error,
        shown,
        "`emp_cap_point` zone(s) use TOOLS/TOOLSTRIGGER. The game draws that as an orange box; TOOLS/TOOLSNODRAW stays invisible.",
        "`emp_cap_point`-Bereich(e) tragen TOOLS/TOOLSTRIGGER. Das Spiel zeichnet das als orangen Kasten; TOOLS/TOOLSNODRAW bleibt unsichtbar.",
        Some(fix),
    );

    report(
        "switched_brush_bakes_light",
        Severity::Warning,
        ids(&|e| {
            let off = prop_ci(e, "StartDisabled").is_some_and(|v| v.trim() == "1");
            let lit = |material: &str| {
                let material = material.replace('\\', "/").to_ascii_uppercase();
                material.starts_with("LIGHTS/")
            };
            let mut faces = e.blocks.iter().flat_map(|b| &b.faces);
            is(e, "func_brush") && off && faces.any(|f| lit(&f.material))
        }),
        "`func_brush` start switched off but use a LIGHTS/ material. The compiler bakes its light anyway, everything around stays bright. Use a self-lit material outside LIGHTS/.",
        "`func_brush` sind am Anfang aus, tragen aber ein Material aus LIGHTS/. Die Berechnung lässt sie trotzdem leuchten, ringsum bleibt es hell. Besser ein selbst leuchtendes Material außerhalb von LIGHTS/.",
        None,
    );

    report(
        "weather_box_covers_more",
        Severity::Info,
        ids(&|e| {
            let area = |a: glam::DVec3, b: glam::DVec3| (b.x - a.x) * (b.y - a.y);
            let boxes = || e.blocks.iter().filter_map(|b| b.bounds().ok());
            let own: f64 = boxes().map(|b| area(b.min, b.max)).sum();
            let around = boxes().map(|b| (b.min, b.max));
            let around = around.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
            is(e, "func_precipitation") && around.is_some_and(|(a, b)| area(a, b) > own * 1.1)
        }),
        "`func_precipitation` with gaps between their brushes. The game rains in the whole box around the entity, also inside halls higher than 512 HU. Place the weather again to split it.",
        "`func_precipitation` mit Lücken zwischen den Blöcken. Das Spiel lässt es im ganzen Kasten darum regnen, auch in Hallen über 512 HU. Wetter neu setzen, dann wird es aufgeteilt.",
        None,
    );

    let in_templates = names_in_templates(map);
    report(
        "logic_auto_in_template",
        Severity::Warning,
        ids(&|e| {
            is(e, "logic_auto")
                && prop_ci(e, "targetname")
                    .is_some_and(|n| in_templates.contains(&n.trim().to_ascii_lowercase()))
        }),
        "`logic_auto` inside a `point_template` never fires. Use a `logic_timer` that kills itself.",
        "`logic_auto` in einer `point_template` löst nie aus. Besser eine `logic_timer`, die sich selbst entfernt.",
        None,
    );

    let actors: Vec<&str> = map
        .entities
        .iter()
        .filter(|e| is(e, "generic_actor"))
        .filter_map(|e| prop_ci(e, "targetname"))
        .collect();
    let has_nodes = map.entities.iter().any(|e| is(e, "info_node"));
    report(
        "actor_without_nodes",
        Severity::Warning,
        ids(&|e| !has_nodes && is(e, "generic_actor")),
        "`generic_actor` on a map without `info_node`: they stand still. Place one about every 180 HU.",
        "`generic_actor` auf einer Map ohne `info_node`: Sie bleiben stehen. Etwa alle 180 HU einen setzen.",
        None,
    );

    report(
        "wildcard_inside_name",
        Severity::Warning,
        ids(&|e| {
            let inside = |name: &str| name.trim().trim_end_matches('*').contains('*');
            e.connections.iter().any(|c| inside(&c.target))
                || prop_ci(e, "m_iszEntity").is_some_and(inside)
        }),
        "object(s) use a target with `*` in the middle. The game ignores everything behind the `*` and hits too much.",
        "Objekt(e) nutzen ein Ziel mit `*` in der Mitte. Das Spiel beachtet nicht, was hinter dem `*` steht, und trifft zu viel.",
        None,
    );

    let capped = |target: &str| {
        let sent = |c: &IoConnection| {
            let value = c.parameter.trim().to_ascii_lowercase();
            c.input.eq_ignore_ascii_case("AddOutput") && value.starts_with("max_health")
        };
        let mut all = map.entities.iter().flat_map(|e| &e.connections);
        actors.iter().any(|name| hits(target, name))
            && !all.any(|c| sent(c) && c.target.trim().eq_ignore_ascii_case(target.trim()))
    };
    report(
        "actor_health_capped",
        Severity::Warning,
        ids(&|e| {
            e.connections.iter().any(|c| {
                let more = c.parameter.trim().parse::<f64>().is_ok_and(|v| v > 8.0);
                more && c.input.eq_ignore_ascii_case("SetHealth") && capped(&c.target)
            })
        }),
        "object(s) raise the health of a `generic_actor` with SetHealth. The game stops at its maximum of 8, one bullet kills it. Send AddOutput `max_health 70` and AddOutput `health 70` instead.",
        "Objekt(e) erhöhen das Leben eines `generic_actor` mit SetHealth. Das Spiel hört beim Höchstwert 8 auf, ein Schuss genügt. Stattdessen AddOutput `max_health 70` und AddOutput `health 70` senden.",
        None,
    );

    let once = |e: &Entity| {
        let flags = prop_ci(e, "spawnflags").and_then(|v| v.trim().parse::<u32>().ok());
        is(e, "logic_relay") && flags.unwrap_or(0) & 1 == 1
    };
    report(
        "relay_gone_after_first_trigger",
        Severity::Info,
        ids(&|e| {
            let Some(name) = prop_ci(e, "targetname").filter(|_| once(e)) else {
                return false;
            };
            let triggers = |c: &IoConnection| {
                c.input.eq_ignore_ascii_case("Trigger")
                    && c.target.trim().eq_ignore_ascii_case(name.trim())
            };
            let from = map
                .entities
                .iter()
                .filter(|o| o.connections.iter().any(triggers));
            from.count() > 1
        }),
        "`logic_relay` with \"only trigger once\" are triggered from several places. The first Trigger removes them, the next one is a console error. If that can happen, leave the flag off and send Disable.",
        "`logic_relay` mit „nur einmal auslösen“ werden von mehreren Stellen ausgelöst. Das erste Mal entfernt sie, das nächste Mal meldet die Konsole einen Fehler. Kann das passieren, die Einstellung weglassen und Disable senden.",
        None,
    );
}

/// Does a target, with an optional `*` at its end, mean this name?
fn hits(target: &str, name: &str) -> bool {
    let (target, name) = (
        target.trim().to_ascii_lowercase(),
        name.trim().to_ascii_lowercase(),
    );
    match target.strip_suffix('*') {
        Some(start) => name.starts_with(start),
        None => target == name,
    }
}
