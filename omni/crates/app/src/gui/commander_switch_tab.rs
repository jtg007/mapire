//! "Commander-Schalter" / "Commander Switch" tab of the Empires tools sheet.

use egui::{RichText, Ui};
use omni_session::{CommanderSwitchLinks, label_cell};

use crate::gui::chrome::UiAction;
use crate::gui::empires_tools_sheet::{chip_row, cta_button, pill_box};
use crate::gui::landscape_sheet::caption;
use crate::gui::studio_61b_state::{Empires61bState, UiAction61b};
use crate::gui::theme;

/// As many letters as fit on a plate.
const MAX_LABEL: usize = 24;

pub(crate) fn draw_commander_switch_tab(
    ui: &mut Ui,
    st: &mut Empires61bState,
    links: &CommanderSwitchLinks,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let accent = Some(theme::ACCENT);
    ui.label(
        RichText::new(t(
            "Der Commander klickt das Gebäude von oben an und drückt Recycle. Es wird nicht abgerissen, sondern löst aus, was du verbindest: ein Tor, eine Brücke, einen Alarm.",
            "The commander selects the building from above and clicks Recycle. It is not recycled, it triggers what you connect: a gate, a bridge, an alarm.",
        ))
        .size(11.0)
        .color(theme::TEXT),
    );
    caption(ui, t("NAME DES SCHALTERS", "NAME OF THE SWITCH"));
    ui.add(
        egui::TextEdit::singleline(&mut st.switch_label)
            .hint_text(t("z. B. DOOR BUTTON", "e.g. DOOR BUTTON"))
            .char_limit(MAX_LABEL)
            .desired_width(cw - 10.0),
    )
    .on_hover_text(t(
        "Steht rund um den Schalter. Nur der Commander sieht ihn, von oben. Bitte auf Englisch.",
        "Stands around the switch. Only the commander sees it, from above.",
    ));
    st.switch_label.retain(|c| label_cell(c).is_some());
    caption(ui, t("WER DARF DRÜCKEN?", "WHO MAY PRESS IT?"));
    let fixed = |ui: &mut Ui, text: &str| {
        pill_box(ui, cw, theme::SUCCESS_BG, theme::SUCCESS_BORDER, 5, |ui| {
            ui.label(RichText::new(text).size(11.0).color(theme::SUCCESS_TEXT));
        });
    };
    if links.flag.is_some() {
        fixed(
            ui,
            t(
                "Das Team, dem die ausgewählte Flagge gehört",
                "The team that owns the selected flag",
            ),
        );
    } else {
        let teams = [
            ("be", "BE"),
            ("nf", "NF"),
            ("neutral", t("Noch niemand", "Nobody yet")),
        ];
        chip_row(ui, cw, 24.0, &teams, &mut st.switch_owner, accent);
    }
    caption(ui, t("AUSSEHEN", "LOOK"));
    if links.prop.is_some() {
        fixed(
            ui,
            t("Dein ausgewähltes Modell", "The prop you have selected"),
        );
    } else {
        let looks = [
            ("camera", t("Kamera (klein)", "Camera (small)")),
            ("armory", t("Waffenkammer", "Armory")),
            ("repairstation", t("Reparaturpad", "Repair Pad")),
        ];
        chip_row(ui, cw, 24.0, &looks, &mut st.switch_building, accent);
    }
    caption(ui, t("WARTEZEIT", "WAITING TIME"));
    let pauses = [
        (1, "1 s"),
        (10, "10 s"),
        (30, "30 s"),
        (60, "1 min"),
        (180, "3 min"),
    ];
    chip_row(ui, cw, 24.0, &pauses, &mut st.switch_cooldown_s, accent);

    caption(ui, t("VERBUNDEN MIT", "CONNECTED TO"));
    let (text, bg, border, fg) = if links.actions.is_empty() {
        (
            t(
                "Noch nichts. Wähle zuerst z. B. ein Tor aus. Ein Modell oder eine Flagge kannst du dazu auswählen.",
                "Nothing yet. Select a gate first, for example. You can add a prop or a flag to the selection.",
            )
            .to_owned(),
            theme::WARN_BG,
            theme::WARN_BORDER,
            theme::WARN_TEXT,
        )
    } else {
        let list: Vec<_> = links
            .actions
            .iter()
            .take(4)
            .map(|a| format!("{} ({})", a.target, a.input))
            .collect();
        let more = links.actions.len().saturating_sub(list.len());
        let tail = if more > 0 {
            format!(" +{more}")
        } else {
            String::new()
        };
        (
            format!("{}{tail}", list.join(", ")),
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
        )
    };
    pill_box(ui, cw, bg, border, 5, |ui| {
        ui.label(RichText::new(text).size(11.0).color(fg));
    });
    ui.add_space(4.0);
    if cta_button(ui, cw, t("Schalter setzen", "Place Switch"), true).clicked() {
        actions.push(UiAction::Action61b(UiAction61b::PlaceCommanderSwitch));
    }
}
