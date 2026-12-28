//! Warns when a commander cannot fit the buildings every round needs next to the main base.

use omni_map::{BaseRoom, CheckContext, EmpFaction, Map, find_base_room};

use crate::empires_fgd_traps::push_empires_finding;
use crate::{CheckFinding, Severity, SuggestedFix};

pub(crate) fn check_base_room(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    for room in find_base_room(map, ctx) {
        report(&room, findings);
    }
}

fn report(room: &BaseRoom, findings: &mut Vec<CheckFinding>) {
    let team = match room.faction {
        EmpFaction::Nf => "NF",
        EmpFaction::Be => "BE",
    };
    if room.factory.is_none() {
        let blockers = room.in_the_way.len();
        let (hint_en, hint_de) = if blockers > 0 {
            (
                format!("Move {blockers} object(s) out of the way, clicking here selects them."),
                format!("{blockers} Objekt(e) stehen im Weg, ein Klick hier wählt sie aus."),
            )
        } else {
            (
                "It needs an area of 1200 x 1200 units that is almost level: nothing in it higher than 24 units, and at its edge nothing lower than 36.".to_owned(),
                "Sie braucht eine fast ebene Fläche von 1200 x 1200 Einheiten: nichts darin höher als 24 Einheiten und am Rand nichts tiefer als 36.".to_owned(),
            )
        };
        push_empires_finding(
            findings,
            "base_without_factory_room",
            Severity::Warning,
            format!(
                "{team} base: the commander finds no room for a vehicle factory, so the team gets no tanks. {hint_en}"
            ),
            format!(
                "{team}-Basis: Der Commander findet keinen Platz für eine Fahrzeugfabrik, das Team bekommt also keine Panzer. {hint_de}"
            ),
            room.in_the_way.clone(),
            Some(SuggestedFix::MakeBaseRoom),
        );
    } else if room.radar.is_none() {
        push_empires_finding(
            findings,
            "base_without_radar_room",
            Severity::Warning,
            format!(
                "{team} base: a vehicle factory fits, but then there is no room left for the radar, which the team needs for research. Make the level area larger."
            ),
            format!(
                "{team}-Basis: Eine Fahrzeugfabrik passt, danach ist aber kein Platz mehr für das Radar, das das Team zum Forschen braucht. Die ebene Fläche vergrößern."
            ),
            Vec::new(),
            Some(SuggestedFix::MakeBaseRoom),
        );
    } else if let Some(places) = room.factory_places.filter(|_| room.few_factory_places()) {
        push_empires_finding(
            findings,
            "base_room_tight",
            Severity::Warning,
            format!(
                "{team} base: a vehicle factory fits in only {places} spot(s), which a commander hardly finds. Make the level area larger."
            ),
            format!(
                "{team}-Basis: Eine Fahrzeugfabrik passt nur an {places} Stelle(n), die ein Commander kaum findet. Die ebene Fläche vergrößern."
            ),
            Vec::new(),
            Some(SuggestedFix::MakeBaseRoom),
        );
    } else if room.spare.is_none() {
        push_empires_finding(
            findings,
            "base_room_tight",
            Severity::Warning,
            format!(
                "{team} base: vehicle factory and radar fit, but nothing else does. A little more level ground gives the commander a choice."
            ),
            format!(
                "{team}-Basis: Fahrzeugfabrik und Radar passen, mehr aber nicht. Etwas mehr ebener Boden lässt dem Commander eine Wahl."
            ),
            Vec::new(),
            Some(SuggestedFix::MakeBaseRoom),
        );
    }
}
