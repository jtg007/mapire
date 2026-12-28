//! Tab 1 (`Map`) for [`crate::gui::rescue_73_sheet`]: one button turns an old `.bsp` into a project
//! of its own. Below it the open map is searched for damage, and every kind can be repaired alone.

use std::path::PathBuf;

use egui::{CollapsingHeader, Label, RichText, Ui};
use omni_session::{BspRescueFinding, BspRescueOutcome, BspRescueSeverity, CompilerTrial};

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::telemetry_pill;
use crate::gui::rescue_73_sheet::short_dir_label;
use crate::gui::studio_73_state::{Rescue73State, UiAction73};
use crate::gui::tactics_sym_widgets::{checkbox, pill_box};
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

type Colors = (egui::Color32, egui::Color32, egui::Color32);
const GOOD: Colors = (
    theme::SUCCESS_BG,
    theme::SUCCESS_BORDER,
    theme::SUCCESS_TEXT,
);
const WARN: Colors = (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT);
const BAD: Colors = (theme::ERROR_BG, theme::ERROR_BORDER, theme::ERROR_TEXT);

pub(crate) fn draw_map_rescue_tab(
    ui: &mut Ui,
    st: &mut Rescue73State,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = st.is_busy();
    let mut emit = |action| actions.push(UiAction::Action73(action));

    caption(ui, t("ALTE KARTE", "OLD MAP"));
    note(
        ui,
        t(
            "Macht aus einer .bsp wieder eine Karte zum Bearbeiten und behebt dabei alte Fehler. Geht auch mit Karten aus GMod, CS, TF2, Half-Life 1 und 2, Quake, Doom und Duke Nukem 3D. Die Datei selbst bleibt unverändert.",
            "Turns a .bsp back into a map you can edit and fixes old faults on the way. Also works with maps from GMod, CS, TF2, Half-Life 1 and 2, Quake, Doom and Duke Nukem 3D. The file itself is not changed.",
        ),
    );
    if action_btn(
        ui,
        cw,
        t("Alte Karte retten...", "Rescue an Old Map..."),
        !busy,
        true,
    )
    .clicked()
    {
        emit(UiAction73::RescueMap);
    }
    if let Some(outcome) = &st.last_rescue {
        draw_outcome(ui, outcome, cw, de);
        if let Some(other) = pick_other_map(ui, &outcome.other_maps, cw, de, !busy) {
            emit(UiAction73::RescueOtherMap(other));
        }
    }
    CollapsingHeader::new(t("Was dabei gemacht wird", "What it does"))
        .id_salt("omni_73_rescue_choices")
        .show(ui, |ui| draw_choices(ui, st, de));

    ui.add_space(4.0);
    caption(ui, t("OFFENE KARTE", "OPEN MAP"));
    let findings = st.rescue_report.as_ref().map(|r| r.findings.as_slice());
    let found = findings.is_some_and(|f| !f.is_empty());
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let half = ((cw - 6.0) * 0.5).max(110.0);
        if action_btn(
            ui,
            half,
            t("Schäden suchen", "Look for Damage"),
            !busy,
            false,
        )
        .clicked()
        {
            emit(UiAction73::AnalyzeBspRescue);
        }
        if action_btn(
            ui,
            half,
            t("Alles reparieren", "Repair All"),
            found && !busy,
            false,
        )
        .clicked()
        {
            emit(UiAction73::ApplyBspRescue);
        }
    });
    match findings {
        None => {}
        Some([]) => pill(ui, cw, GOOD, t("Nichts gefunden", "Nothing found")),
        Some(findings) => {
            for finding in findings {
                if draw_finding(ui, finding, cw, de, !busy) {
                    emit(UiAction73::RepairOneKind(finding.code.clone()));
                }
            }
        }
    }
}

/// Draws one kind of damage with a button of its own. Returns whether it was pressed.
fn draw_finding(ui: &mut Ui, finding: &BspRescueFinding, cw: f32, de: bool, enabled: bool) -> bool {
    let (background, border, text) = match finding.severity {
        BspRescueSeverity::Error => BAD,
        BspRescueSeverity::Warning => WARN,
    };
    let (title, detail) = if de {
        (&finding.title_de, &finding.detail_de)
    } else {
        (&finding.title_en, &finding.detail_en)
    };
    let mut pressed = false;
    pill_box(ui, cw, background, border, 3, |ui| {
        let line = |s: String, size| RichText::new(s).size(size).color(text);
        ui.add(Label::new(line(title.clone(), 10.0).strong()).wrap());
        ui.add(Label::new(line(detail.clone(), 9.5)).wrap());
        let label = if de {
            "Nur das reparieren"
        } else {
            "Repair Only This"
        };
        let button = ui.add_enabled(enabled, egui::Button::new(RichText::new(label).size(10.0)));
        let name = format!("{label}: {title}");
        button
            .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, enabled, name.as_str()));
        pressed = button.clicked();
    });
    pressed
}

fn draw_choices(ui: &mut Ui, st: &mut Rescue73State, de: bool) {
    let t = |d, e| if de { d } else { e };
    let choices = &mut st.rescue_choices;
    let (parts, repair) = (&mut choices.decompile, &mut choices.repair);
    checkbox(
        ui,
        &mut parts.include_displacements,
        t("Gelände übernehmen", "Bring back terrain"),
    );
    checkbox(
        ui,
        &mut parts.include_static_props,
        t("Modelle übernehmen", "Bring back props"),
    );
    checkbox(
        ui,
        &mut parts.include_overlays,
        t("Aufkleber übernehmen", "Bring back overlays"),
    );
    checkbox(
        ui,
        &mut parts.extract_pakfile_assets,
        t(
            "Eigene Texturen und Modelle übernehmen",
            "Bring back own textures and models",
        ),
    );
    checkbox(
        ui,
        &mut choices.restore_grass,
        t("Gras zurückholen", "Bring back grass"),
    );
    checkbox(
        ui,
        &mut choices.close_gaps,
        t("Löcher abdichten", "Seal holes"),
    );
    checkbox(
        ui,
        &mut choices.fit_for_empires,
        t(
            "Karten aus anderen Spielen für Empires einrichten",
            "Set up maps of other games for Empires",
        ),
    );
    let own_match = choices.fit_for_empires;
    ui.add_enabled_ui(own_match, |ui| {
        checkbox(
            ui,
            &mut choices.build_up,
            t(
                "… und zu einer richtigen Empires-Karte ausbauen",
                "… and build them up to a full Empires map",
            ),
        );
    });
    checkbox(
        ui,
        &mut repair.fix_banned_props,
        t("Kaputte Modelle ersetzen", "Replace broken props"),
    );
    checkbox(
        ui,
        &mut repair.fix_rockcliff_skin0,
        t(
            "Falsch beleuchtete Felsen beheben",
            "Fix rocks with wrong light",
        ),
    );
    checkbox(
        ui,
        &mut repair.prune_micro_brushes,
        t(
            "Winzige Blockreste entfernen",
            "Remove tiny leftover blocks",
        ),
    );
    checkbox(
        ui,
        &mut repair.fix_fog_farz,
        t(
            "Schwarzes Bild in der Ferne verhindern",
            "Prevent a black distance",
        ),
    );
    checkbox(
        ui,
        &mut repair.sync_sky_camera_fog,
        t("Nebel des Himmels angleichen", "Match the fog of the sky"),
    );
    checkbox(
        ui,
        &mut repair.unstick_spawns,
        t(
            "Festhängende Startpunkte befreien",
            "Free stuck spawn points",
        ),
    );
    checkbox(
        ui,
        &mut repair.downsample_power4,
        t(
            "Gelände gröber machen (spart Leistung)",
            "Make terrain coarser (saves performance)",
        ),
    );
}

fn draw_outcome(ui: &mut Ui, outcome: &BspRescueOutcome, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    let stats = &outcome.stats;
    let blocks = stats.world_brushes + stats.detail_brushes + stats.entity_brushes;
    pill(
        ui,
        cw,
        GOOD,
        &format!(
            "{}: {blocks} {}, {} {}, {} {}",
            t("Gerettet", "Rescued"),
            t("Blöcke", "blocks"),
            stats.displacements,
            t("Geländeteile", "terrain pieces"),
            stats.static_props,
            t("Modelle", "props"),
        ),
    );
    match outcome.compiler {
        CompilerTrial::Builds { .. } => pill(
            ui,
            cw,
            GOOD,
            t("Die Karte lässt sich bauen", "The map builds"),
        ),
        CompilerTrial::Leaks => pill(
            ui,
            cw,
            BAD,
            t(
                "Die Karte hat ein Loch, die rote Linie führt hin",
                "The map has a hole; the red line leads to it",
            ),
        ),
        CompilerTrial::Fails => pill(
            ui,
            cw,
            BAD,
            t(
                "Die Karte lässt sich noch nicht bauen",
                "The map does not build yet",
            ),
        ),
        CompilerTrial::NotTried => pill(
            ui,
            cw,
            WARN,
            t(
                "Nicht probegebaut: Spiel nicht gefunden",
                "Not test-built: game not found",
            ),
        ),
    }
    for text in &outcome.warnings {
        let text = if de {
            rescue_note_in_german(text)
        } else {
            text.clone()
        };
        note(ui, &text);
    }
    let place = short_dir_label(Some(&outcome.project_dir), "");
    note(ui, &format!("{}: {place}", t("Gespeichert in", "Saved in")));
}

/// Lets the user take another map of the same file.
fn pick_other_map(
    ui: &mut Ui,
    maps: &[PathBuf],
    cw: f32,
    de: bool,
    enabled: bool,
) -> Option<PathBuf> {
    if maps.is_empty() {
        return None;
    }
    let label = if de {
        "Andere Karte aus derselben Datei"
    } else {
        "Another map of the same file"
    };
    let mut picked = None;
    ui.add_enabled_ui(enabled, |ui| {
        let combo = egui::ComboBox::from_id_salt("omni_73_other_map")
            .width(cw - 8.0)
            .selected_text(RichText::new(label).size(10.0).color(theme::TEXT))
            .show_ui(ui, |ui| {
                for map in maps {
                    let text = map.to_string_lossy();
                    let name = text.rsplit('#').next().unwrap_or("").to_owned();
                    let row = ui.selectable_label(false, RichText::new(&name).size(10.0));
                    row.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &name));
                    if row.clicked() {
                        picked = Some(map.clone());
                    }
                }
            });
        let info = || egui::WidgetInfo::labeled(egui::Role::ComboBox, enabled, label);
        combo.response.widget_info(info);
    });
    picked
}

fn pill(ui: &mut Ui, cw: f32, (background, border, text): Colors, label: &str) {
    telemetry_pill(ui, cw, label, text, background, border);
}

fn note(ui: &mut Ui, text: &str) {
    ui.add(Label::new(RichText::new(text).size(10.0).color(theme::TEXT_MUTED)).wrap());
}

/// The notes come from the rescue and are written in English. `#` stands for the first number.
pub(crate) fn rescue_note_in_german(note: &str) -> String {
    const NOTES: &[(&str, &str)] = &[
        (
            "is from another game",
            "Die Karte stammt aus einem anderen Spiel und ist für Empires eingerichtet.",
        ),
        (
            "No place for the teams",
            "Kein Platz für die Teams gefunden. Setz für beide Teams Startpunkte.",
        ),
        (
            "teams of the other game started; 0",
            "Beide Teams starten dort, wo die Teams des anderen Spiels gestartet sind.",
        ),
        (
            "teams of the other game started",
            "Beide Teams starten dort, wo die Teams des anderen Spiels gestartet sind. Dazwischen stehen # Flaggen.",
        ),
        (
            "two places far away from each other; 0",
            "Beide Teams starten weit voneinander entfernt.",
        ),
        (
            "two places far away from each other",
            "Beide Teams starten weit voneinander entfernt. Dazwischen stehen # Flaggen.",
        ),
        (
            "only the other game has",
            "Weggelassen: # Objekte, die nur das andere Spiel kennt.",
        ),
        (
            "missing texture(s)",
            "Durch ähnliche ersetzt: # Texturen, die Empires nicht hat.",
        ),
        (
            "sign(s) or decal(s)",
            "Weggelassen: # Schilder oder Aufkleber ohne Textur.",
        ),
        (
            "missing prop(s)",
            "Durch ähnliche ersetzt: # Modelle, die Empires nicht hat.",
        ),
        (
            "prop(s) Empires does not have",
            "Weggelassen: # Modelle, die Empires nicht hat.",
        ),
        (
            "the sky of the map",
            "Den Himmel der Karte hat Empires nicht, sie bekam einen ähnlichen.",
        ),
        (
            "came without a texture",
            "# Modellen der Karte fehlte die Textur, sie bekamen eine ähnliche.",
        ),
        (
            "hole in the outer walls",
            "In den Außenwänden ist ein Loch. Ein geschlossener Kasten um die Karte hält sie dicht. Ohne das Loch läuft sie flüssiger.",
        ),
        (
            "are moved inside",
            "Nach innen geholt: # Objekte, die außerhalb der Wände lagen.",
        ),
        (
            "outside the walls are left out",
            "Weggelassen: # Objekte, die außerhalb der Wände lagen.",
        ),
        (
            "do not close an opening",
            "Weggelassen: # unsichtbare Sichtsperren, die keine Öffnung verschließen.",
        ),
        (
            "come along with the map",
            "Mitgenommen: # Dateien, die bei der Karte lagen.",
        ),
        (
            "maps are in the file",
            "In der Datei sind # Karten, eine davon wurde genommen. Die anderen kannst du unten wählen.",
        ),
        (
            "room for commanders",
            "Für Kommandanten ist Platz: Beide Teams haben eine Basis und # Rohstoffquellen.",
        ),
        (
            "give cover on open ground",
            "Auf freien Flächen zwischen den Basen stehen # Objekte als Deckung.",
        ),
        (
            "lie in .wad files",
            "# Texturen liegen in .wad-Dateien, die fehlen. Leg sie neben die Karte, dann kommen die echten mit.",
        ),
        (
            "belong to the old game",
            "# Texturen gehören dem alten Spiel. Leg seine Hauptdatei neben die Karte, dann kommen die echten mit.",
        ),
        (
            "more blocks than the game can build",
            "Die Karte hat mehr Blöcke, als das Spiel bauen kann.",
        ),
        (
            "grass is measured",
            "Das Gras wurde an der alten Karte ausgemessen und neu gesät.",
        ),
        (
            "author asks",
            "Der Autor möchte nicht, dass die Karte zurückgeholt wird. Frag ihn, bevor du sie benutzt.",
        ),
        (
            "pakfile skipped",
            "Eigene Texturen und Modelle in der Datei sind beschädigt und fehlen.",
        ),
        (
            "area portal",
            "Einige unsichtbare Sichtsperren fehlen. Das kostet höchstens etwas Leistung.",
        ),
        (
            "file is damaged",
            "Die Datei ist beschädigt, ein Teil der Karte fehlt.",
        ),
        (
            "damaged and left out",
            "Ein beschädigter Teil der Datei wurde ausgelassen.",
        ),
        (
            "sprp",
            "Die Liste der Modelle ist beschädigt, Modelle fehlen.",
        ),
        (
            "displacement",
            "Einige Geländeteile waren unbrauchbar und fehlen.",
        ),
        ("degenerate", "Einige kaputte Blöcke wurden ausgelassen."),
    ];
    let known = NOTES.iter().find(|(part, _)| note.contains(part));
    let numbers = note.split(|c: char| !c.is_ascii_digit());
    let number = numbers.into_iter().find(|n| !n.is_empty()).unwrap_or("");
    known.map_or_else(
        || note.to_owned(),
        |(_, german)| german.replace('#', number),
    )
}

#[cfg(test)]
mod tests {
    use super::rescue_note_in_german;

    #[test]
    fn numbers_stay_in_the_german_notes() {
        let german = rescue_note_in_german("14 missing texture(s) are replaced by similar ones.");
        assert!(german.contains("14"), "{german}");
        let start = "Both teams start at two places far away from each other;";
        let flags = |n: u32| rescue_note_in_german(&format!("{start} {n} flag(s) are on the way"));
        assert!(flags(3).contains("3 Flaggen"));
        assert!(!flags(0).contains("Flaggen"));
        assert_eq!(rescue_note_in_german("something new"), "something new");
    }
}
