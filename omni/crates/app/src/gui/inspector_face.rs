//! Shared Face Material & UV Essential Card (4 controls `<= 5`) used for both world blocks
//! and brush-entity child blocks in Face Mode (`3`).

use egui::{Button, DragValue, RichText, Stroke, Ui, vec2};
use omni_session::{Block, Command, FaceSelector};

use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::i18n::UiStrings;
use crate::gui::inspector_cards::{draw_card_eyebrow, draw_labeled_row};
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Renders the Material, UV Scale, UV Offset, and `Fit to Face` card targeting `block.id`.
pub(crate) fn draw_face_material_uv_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    s: &UiStrings,
    block: &Block,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let face_idx = state
        .selected_face
        .filter(|&i| i < block.faces.len())
        .unwrap_or(0);
    let cur_face = block.faces.get(face_idx);
    let cur_scale = cur_face.map_or(0.25, |f| f.u_axis.scale);
    let cur_offset = cur_face.map_or(0.0, |f| f.u_axis.offset);
    let pointer_busy = ui.ctx().egui_is_using_pointer();

    let de = state.lang == crate::gui::i18n::Lang::De;
    theme::studio_card_frame().show(ui, |ui| {
        draw_card_eyebrow(ui, s.inspector_material_uv, s.inspector_face_tag);
        ui.add_space(6.0);

        // 1. Material
        metrics.inspector_essential_controls += 1;
        draw_labeled_row(ui, s.inspector_material, |ui, lbl_id| {
            let resp = ui
                .add(
                    egui::TextEdit::singleline(&mut state.inspector_draft_material)
                        .desired_width(f32::INFINITY),
                )
                .labelled_by(lbl_id)
                .on_hover_text(if de {
                    "Material-Pfad dieser Fläche (Enter übernimmt; oder links im Material-Browser per Klick wählen)."
                } else {
                    "Material path on this surface (press Enter to apply, or pick visually in the Material Browser)."
                });
            if resp.lost_focus() && !state.inspector_draft_material.trim().is_empty() {
                actions.push(UiAction::ApplyCommands(vec![Command::Texture {
                    target: block.id.clone(),
                    material: state.inspector_draft_material.clone(),
                    face: state.selected_face.map(FaceSelector::Index),
                    u_offset: None,
                    v_offset: None,
                    u_scale: None,
                    v_scale: None,
                    rotation: None,
                }]));
            }
        });

        // 2. UV Scale (commits 1 Undo step on drag release / text commit)
        metrics.inspector_essential_controls += 1;
        draw_labeled_row(ui, s.inspector_uv_scale, |ui, lbl_id| {
            let resp = ui
                .add(
                    DragValue::new(&mut state.inspector_draft_scale)
                        .speed(0.05)
                        .range(0.05..=16.0),
                )
                .labelled_by(lbl_id)
                .on_hover_text(if de {
                    "Textur-Größe (0.25 = Standard; größerer Wert streckt das Muster größer, kleinerer Wert wiederholt es feiner)."
                } else {
                    "Texture scale (0.25 = Source default; larger stretches the pattern bigger, smaller tiles it finer)."
                });
            let typed_commit = resp.changed() && !resp.dragged() && !pointer_busy;
            if (resp.drag_stopped() || typed_commit)
                && (state.inspector_draft_scale - cur_scale).abs() > 1e-6
            {
                actions.push(UiAction::ApplyCommands(vec![Command::Texture {
                    target: block.id.clone(),
                    material: String::new(),
                    face: state.selected_face.map(FaceSelector::Index),
                    u_offset: None,
                    v_offset: None,
                    u_scale: Some(state.inspector_draft_scale),
                    v_scale: Some(state.inspector_draft_scale),
                    rotation: None,
                }]));
            }
        });

        // 3. UV Offset (commits 1 Undo step on drag release / text commit)
        metrics.inspector_essential_controls += 1;
        draw_labeled_row(ui, s.inspector_uv_offset, |ui, lbl_id| {
            let resp = ui
                .add(DragValue::new(&mut state.inspector_draft_offset).speed(1.0))
                .labelled_by(lbl_id)
                .on_hover_text(if de {
                    "Textur-Verschiebung in Pixeln (für getrennte U/V-Achsen, Drehung und Schatten: Umschalt+A)."
                } else {
                    "Texture shift offset in texels (press Shift+A for separate U/V axes, rotation, and lightmap controls)."
                });
            let typed_commit = resp.changed() && !resp.dragged() && !pointer_busy;
            if (resp.drag_stopped() || typed_commit)
                && (state.inspector_draft_offset - cur_offset).abs() > 1e-6
            {
                actions.push(UiAction::ApplyCommands(vec![Command::Texture {
                    target: block.id.clone(),
                    material: String::new(),
                    face: state.selected_face.map(FaceSelector::Index),
                    u_offset: Some(state.inspector_draft_offset),
                    v_offset: Some(state.inspector_draft_offset),
                    u_scale: None,
                    v_scale: None,
                    rotation: None,
                }]));
            }
        });

        ui.add_space(4.0);
        // 4. Fit to Face
        metrics.inspector_essential_controls += 1;
        let fit_btn = Button::new(RichText::new(s.inspector_fit_face).color(theme::PLAY_TEXT))
            .fill(theme::PLAY_BG)
            .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
            .min_size(vec2(ui.available_width(), 28.0));
        if crate::gui::help_tips::with_help_tip(ui.add(fit_btn), ui, s.inspector_fit_face).clicked()
        {
            actions.push(UiAction::ApplyCommands(vec![Command::FitTexture {
                target: block.id.clone(),
                face: state.selected_face.map(FaceSelector::Index),
                tex_size: Some([256, 256]),
            }]));
        }
    });
}
