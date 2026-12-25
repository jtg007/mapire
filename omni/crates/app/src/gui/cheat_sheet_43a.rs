//! Inline `?` Cheat-Sheet card extracted from `overlays.rs` with `Omni | Hammer | Blender`
//! keymap profile selector pills and dynamic key hints.

use egui::{Align, Layout, RichText, Ui};

use crate::gui::chrome::UiAction;
use crate::gui::dock_cards::dock_eyebrow;
use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::keymap_profiles::{KeymapProfile, bindings_for_profile};
use crate::gui::shortcuts::ShortcutAction as A;
use crate::gui::state::EditorUiState;
use crate::gui::studio_43a_state::UiAction43a;
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::theme;

/// Headings of the key list, German and English. [`section`] returns the index.
const SECTIONS: [(&str, &str); 5] = [
    ("WERKZEUGE", "TOOLS"),
    ("BEARBEITEN", "EDIT"),
    ("BEWEGEN & ANSICHT", "MOVE & VIEW"),
    ("DATEI & SUCHE", "FILE & SEARCH"),
    ("PRÜFEN & SPIELEN", "CHECK & PLAY"),
];

fn section(action: A) -> usize {
    match action {
        A::ToolSelect
        | A::ToolBlock
        | A::ToolClip
        | A::ToolEntity
        | A::ToolMeasure
        | A::ToolTerrain
        | A::ToolZones
        | A::ToolChalk
        | A::ToolOverlay
        | A::ToolDecal
        | A::ModeVertex
        | A::ModeEdge
        | A::ModeFace
        | A::ModeObject
        | A::ToggleFaceEditSheet
        | A::ToggleRotateGizmo => 0,
        A::FlyForward
        | A::FlyBack
        | A::FlyLeft
        | A::FlyRight
        | A::FlyDown
        | A::FlyUp
        | A::ToggleMouseLook
        | A::FrameSelection
        | A::GridFiner
        | A::GridCoarser
        | A::ViewMaximize
        | A::ViewToggleQuad
        | A::ToggleToolBrushes
        | A::HideSelected
        | A::IsolateSelected
        | A::UnhideAll => 2,
        A::OpenFile
        | A::OpenProjectFolder
        | A::Save
        | A::SaveAs
        | A::ExportVmf
        | A::ToggleSearch
        | A::ToggleShelf
        | A::ToggleCheatSheet => 3,
        A::Play
        | A::ToggleCompilePopover
        | A::PlaytestInfantry
        | A::PlaytestVehicle
        | A::PlaytestCommander
        | A::ToggleProblems => 4,
        _ => 1,
    }
}

/// Renders the non-modal inline `?` Cheat-Sheet card with active keymap profile switching.
pub fn draw_cheat_sheet(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
    s: UiStrings,
) {
    let de = state.lang == Lang::De;
    theme::studio_card_frame().show(ui, |ui| {
        let card_w = ui.available_width().clamp(280.0, 420.0);
        ui.set_width(card_w);
        ui.spacing_mut().item_spacing.y = 6.0;

        ui.horizontal(|ui| {
            ui.label(
                RichText::new(s.cheatsheet_title)
                    .size(13.5)
                    .color(theme::TEXT_TITLE)
                    .strong(),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button(s.close).clicked() {
                    state.show_cheatsheet = false;
                }
            });
        });

        let active = state.studio_43a.keymap_profile;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(if de { "Tastenprofil:" } else { "Keymap:" })
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            let items = [
                SegItem {
                    label: "Mapire",
                    active: active == KeymapProfile::Omni,
                    enabled: true,
                },
                SegItem {
                    label: "Hammer",
                    active: active == KeymapProfile::Hammer,
                    enabled: true,
                },
                SegItem {
                    label: "Blender",
                    active: active == KeymapProfile::Blender,
                    enabled: true,
                },
            ];
            let switch_w = (card_w - 76.0).clamp(180.0, 260.0);
            if let Some(idx) = segmented_switch(ui, "omni_keymap_profile", switch_w, 24.0, &items) {
                let next = KeymapProfile::ALL[idx];
                state.studio_43a.keymap_profile = next;
                actions.push(UiAction::Action43a(UiAction43a::SetKeymapProfile(next)));
            }
        });

        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt("omni_cheatsheet_scroll")
            .max_height(340.0)
            .show(ui, |ui| {
                let bindings = bindings_for_profile(active);
                for (i, title) in SECTIONS.iter().enumerate() {
                    if i > 0 {
                        ui.add_space(6.0);
                    }
                    dock_eyebrow(ui, if de { title.0 } else { title.1 });
                    for b in bindings.iter().filter(|b| section(b.action) == i) {
                        let (hint, desc) = if de {
                            (b.key_hint_de, b.label_de)
                        } else {
                            (b.key_hint_en, b.label_en)
                        };
                        ui.horizontal(|ui| {
                            ui.monospace(format!("{hint:<16}"));
                            ui.label(RichText::new(desc).color(theme::TEXT));
                        });
                    }
                }
                ui.add_space(6.0);
                dock_eyebrow(ui, if de { "MAUS" } else { "MOUSE" });
                let alt_wheel = if de {
                    ("Alt + Mausrad", "Z-Schnitt (Etagen-Ansicht)")
                } else {
                    ("Alt + Wheel", "Z-Cutaway (floor slicer)")
                };
                let rmb_wheel = if de {
                    ("RMT + Mausrad", "Fluggeschwindigkeit anpassen")
                } else {
                    ("RMB + Wheel", "Adjust fly speed")
                };
                let rmb_click = if de {
                    ("RMT kurz", "Kontextmenü öffnen")
                } else {
                    ("Short RMB", "Open context menu")
                };
                for (hint, desc) in [alt_wheel, rmb_wheel, rmb_click] {
                    ui.horizontal(|ui| {
                        ui.monospace(format!("{hint:<16}"));
                        ui.label(RichText::new(desc).color(theme::TEXT_MUTED));
                    });
                }
            });
    });
}
