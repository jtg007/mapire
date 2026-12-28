//! Non-modal floating top-center viewport banner for translucent Agent Ghost Previews (`Paket 8.1`).

use egui::{Align2, Button, Color32, CornerRadius, Frame, Margin, Rect, RichText, Stroke, pos2};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_81_state::UiAction81;
use crate::gui::theme;

const BANNER_BORDER: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);

/// Draws the top-center floating Ghost Preview confirmation banner ONLY when an agent preview
/// is currently staged.
pub(crate) fn draw_ghost_banner(
    ctx: &egui::Context,
    vp_rect: Rect,
    state: &EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let banner_bg = Color32::from_rgba_unmultiplied(0x0E, 0x1E, 0x2A, 0xEE);
    if !state.agent_has_ghost_preview
        || state.show_agent_popover
        || state.show_guardian_popover
        || state.show_compile_popover
        || vp_rect.width() < 260.0
        || vp_rect.height() < 120.0
    {
        return;
    }
    let de = state.lang == Lang::De;
    let summary = state.agent_ghost_summary.as_deref().unwrap_or("...");
    let title = if de {
        format!("Agenten-Vorschau: {summary}")
    } else {
        format!("Agent preview: {summary}")
    };
    let accept_lbl = if de { "Übernehmen" } else { "Accept" };
    let discard_lbl = if de { "Verwerfen" } else { "Discard" };
    let max_w = (vp_rect.width() - 24.0).clamp(240.0, 520.0);

    let top_off = if state.studio_42b.playtest_72.summary.active {
        108.0
    } else {
        52.0
    };
    egui::Area::new(egui::Id::unique("omni_81_ghost_banner"))
        .pivot(Align2::CENTER_TOP)
        .fixed_pos(pos2(vp_rect.center().x, vp_rect.top() + top_off))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            Frame::NONE
                .fill(banner_bg)
                .stroke(Stroke::new(1.2, BANNER_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            RichText::new(title)
                                .size(11.5)
                                .color(BANNER_BORDER)
                                .strong(),
                        );
                        let accept_btn = Button::new(
                            RichText::new(accept_lbl)
                                .size(11.0)
                                .color(theme::PLAY_TEXT)
                                .strong(),
                        )
                        .fill(theme::PLAY_BG)
                        .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
                        .corner_radius(theme::RADIUS_SM)
                        .min_size(egui::vec2(0.0, 22.0));
                        if crate::gui::help_tips::with_help_tip(ui.add(accept_btn), ui, accept_lbl)
                            .clicked()
                        {
                            actions.push(UiAction::Action81(UiAction81::AcceptGhostPreview));
                        }
                        let discard_btn =
                            Button::new(RichText::new(discard_lbl).size(11.0).color(theme::TEXT))
                                .fill(theme::SURFACE_INPUT)
                                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                                .corner_radius(theme::RADIUS_SM)
                                .min_size(egui::vec2(0.0, 22.0));
                        if crate::gui::help_tips::with_help_tip(
                            ui.add(discard_btn),
                            ui,
                            discard_lbl,
                        )
                        .clicked()
                        {
                            actions.push(UiAction::Action81(UiAction81::DiscardGhostPreview));
                        }
                    });
                });
        });
}
