//! Whole battlefields: players must stay inside, and nothing invisible may stand in the way.

use omni_map::{
    HillState, Map, hidden_ground_in_the_way, hill_state, lift_off_origin, needs_boundary_wall,
    plan_hill_limits,
};

use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

pub(crate) fn check_battlefield(map: &Map, findings: &mut Vec<CheckFinding>) {
    if needs_boundary_wall(map) {
        findings.push(CheckFinding {
            code: "missing_boundary_wall".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Info,
            message_en: "Players could leave this map by a bug or by climbing: it has no invisible wall all around. The repair adds one that starts inside the cliffs."
                .to_owned(),
            message_de: "Spieler könnten diese Karte durch einen Fehler oder durch Klettern verlassen: Ihr fehlt eine unsichtbare Mauer ringsum. Die Reparatur ergänzt sie, sie beginnt erst im Fels."
                .to_owned(),
            target_ids: Vec::new(),
            fix: Some(SuggestedFix::AddBoundaryWall),
        });
    }
    if let Some(lift_hu) = lift_off_origin(map).map(|hu| hu as i32) {
        findings.push(CheckFinding {
            code: "ground_at_origin".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Info,
            message_en: format!(
                "Players can walk and drive through the zero point (0 0 0) of this map. Mappers report that Empires leaves the invisible collision of ammo crates there. The button lifts the whole map by {lift_hu} HU."
            ),
            message_de: format!(
                "Spieler können durch den Nullpunkt (0 0 0) dieser Karte laufen und fahren. Laut Mappern lässt Empires dort die unsichtbare Kollision von Munitionskisten liegen. Der Knopf hebt die ganze Karte um {lift_hu} HU an."
            ),
            target_ids: Vec::new(),
            fix: Some(SuggestedFix::LiftMap { lift_hu }),
        });
    }
    if plan_hill_limits(map).no_build.is_some() {
        findings.push(CheckFinding {
            code: "hills_without_limits".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Info,
            message_en: "Commanders can build on hills of this map that no soldier can walk onto. The repair keeps buildings and climbing players off them."
                .to_owned(),
            message_de: "Commander können auf Hügeln dieser Karte bauen, auf die kein Soldat zu Fuß kommt. Die Reparatur sperrt sie für Gebäude und für kletternde Spieler."
                .to_owned(),
            target_ids: Vec::new(),
            fix: Some(SuggestedFix::LimitHills),
        });
    }
    let texts = match hill_state(map) {
        HillState::Fine => None,
        HillState::Empty => Some((
            "hills_without_blocks",
            "The hills of this map do not block the view for the game: it draws everything behind them. The repair fills them with hidden blocks, which players never notice.",
            "Die Hügel dieser Karte verdecken für das Spiel nichts: Es zeichnet alles dahinter mit. Die Reparatur füllt sie mit versteckten Blöcken, die im Spiel niemand bemerkt.",
        )),
        HillState::Outdated => Some((
            "hills_changed",
            "This map has new hills since its hidden blocks were made. The repair fills the new ones too, so that the game does not draw what lies behind them.",
            "Diese Karte hat neue Hügel, seit die versteckten Blöcke entstanden sind. Die Reparatur füllt auch die neuen, damit das Spiel nichts dahinter mitzeichnet.",
        )),
    };
    if let Some((code, en, de)) = texts {
        findings.push(CheckFinding {
            code: code.to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Info,
            message_en: en.to_owned(),
            message_de: de.to_owned(),
            target_ids: Vec::new(),
            fix: Some(SuggestedFix::FillHills),
        });
    }
    let hidden = hidden_ground_in_the_way(map);
    if !hidden.is_empty() {
        findings.push(CheckFinding {
            code: "hidden_ground_in_hole".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Warning,
            message_en: format!(
                "{} hidden ground block(s) stick out of a dug hole. In the game that is an invisible floor.",
                hidden.len()
            ),
            message_de: format!(
                "{} verdeckte Bodenblöcke ragen in ein gegrabenes Loch. Im Spiel ist das ein unsichtbarer Boden.",
                hidden.len()
            ),
            target_ids: hidden.into_iter().map(|(id, _)| id).collect(),
            fix: Some(SuggestedFix::LowerHiddenGround),
        });
    }
}
